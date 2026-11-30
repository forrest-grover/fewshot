"""Export a task as a zip (task.json plus its images) and import it into a workspace."""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import struct
import uuid
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

from pydantic import ValidationError

from . import blobs as _blobs
from .embedders import check_embedder, spec_media
from .fsutil import dir_lock, fsync_dir
from .images import image_exts, image_id
from .media import AUDIO_EXTS, NOUN, media_ext
from .models import ClassDef, TaskConfig
from .settings import check_settings, for_new_embedder
from .store import Task, Workspace
from .text import check_class_name, check_description

log = logging.getLogger(__name__)

# Limits on what an export zip may unpack to (guards against zip bombs): per image, for task.json,
# and for all images together.
MAX_IMPORT_IMAGE = 50 * 1024 * 1024
MAX_IMPORT_CONFIG = 64 * 1024 * 1024
MAX_IMPORT_TOTAL = 10 * 1024 * 1024 * 1024
# Files an export zip may list (its images and task.json): checked before zipfile reads the zip's
# directory, which costs about half a kilobyte of memory per file.
MAX_IMPORT_FILES = 250_000
# Images are compressed already (exports store them as they are), so their unpacked size is close
# to their size in the zip: beyond this many times that (plus an allowance for small exports
# compressed by hand) the zip is padded images, made to fill the disk from a small upload.
MAX_IMPORT_RATIO = 20
MAX_IMPORT_SLACK = 256 * 1024 * 1024

_EOCD, _EOCD64, _LOCATOR64, _CENTRAL = b"PK\x05\x06", b"PK\x06\x06", b"PK\x06\x07", b"PK\x01\x02"


def export_task(ws: Workspace, name: str, out: IO[bytes]) -> tuple[int, int]:
    """Write task ``name`` (task.json and images, not its history) as a zip to ``out``; returns
    the number of examples written and of examples left out because their image file was
    missing. Raises ``KeyError`` if there is no such task.

    The task is locked meanwhile (``Task.locked``, which needs no write access), so another
    process can't rename or change it half-way; an image file missing from the task (only if it
    was damaged) is left out with its example.
    """
    t = ws.get(name)
    total, largest = 0, 0
    with t.locked() as cfg, zipfile.ZipFile(out, "w") as z:
        kept: dict[str, list[Any]] = {"examples": [], "inbox": []}
        for field, items in (("examples", cfg.examples), ("inbox", cfg.inbox)):
            for e in items:
                try:
                    data = (t.path / e.file).read_bytes()
                except FileNotFoundError:
                    continue
                z.writestr(e.file, data, zipfile.ZIP_STORED)  # images are compressed already
                kept[field].append(e)
                total, largest = total + len(data), max(largest, len(data))
        z.writestr("task.json", cfg.model_copy(update=kept).model_dump_json(indent=2), zipfile.ZIP_DEFLATED)
        skipped = len(cfg.examples) + len(cfg.inbox) - len(kept["examples"]) - len(kept["inbox"])
    if over := _over_import_limits(len(kept["examples"]) + len(kept["inbox"]), total, largest):
        log.warning("The export of %s %s, more than import accepts: it can't be imported again as it is", name, over)
    return len(kept["examples"]), skipped


def _over_import_limits(images: int, total: int, largest: int) -> str:
    """How an export of ``images`` images, ``total`` bytes in all and the largest ``largest``,
    exceeds what ``import_task`` accepts ("" if it doesn't)."""
    if images + 1 > MAX_IMPORT_FILES:
        return f"holds {images + 1:,} files"
    if total > MAX_IMPORT_TOTAL:
        return f"holds {total / 1024 ** 3:.1f} GB of images"
    if largest > MAX_IMPORT_IMAGE:
        return f"holds an image of {largest / 1024 ** 2:.0f} MB"
    return ""


def import_task(ws: Workspace, src: IO[bytes] | Path, name: str | None = None,  # pylint: disable=too-many-arguments,too-many-positional-arguments
                embedder_ok: Callable[[str], None] | None = None, embedder: str | None = None) -> Task:
    """Create a task from a zip written by ``export_task``, named ``name`` or as exported.

    Every image must decode, have the extension of its real format, and hash to its id; the total
    unpacked size is limited. ``embedder_ok`` is called with the task's embedder spec before
    anything is written and raises to refuse it: by default ``check_embedder``, which loads the
    model (``ValueError`` if it can't be); the server passes one that also applies its model
    allowlist. ``embedder`` replaces the exported embedder (e.g. one this server doesn't allow).
    The images are unpacked into a hidden folder before the task is built from them, so the build,
    which holds the workspace lock, is quick however large the import (see ``cache.prune_unused``).
    Raises ``ValueError`` if the zip isn't a valid export, its embedder can't be loaded, or the
    name is bad or taken.
    """
    if isinstance(src, Path):
        with open(src, "rb") as f:
            return import_task(ws, f, name, embedder_ok, embedder)
    _count_files(src)
    try:
        with zipfile.ZipFile(src) as z:
            cfg, images = _read_export(z, embedder)
            (embedder_ok or check_embedder)(cfg.embedder)
            cfg = cfg.model_copy(update={"name": name or cfg.name, "uid": uuid.uuid4().hex, "revision": 0})
            with _staging(ws.root / "tasks", ws.blobs) as stage:
                return ws.build_task(cfg, _stage_images(ws, z, cfg, images, stage))
    except zipfile.BadZipFile as e:
        raise ValueError(f"Not a task export: {e}") from None


@contextlib.contextmanager
def _staging(tasks: Path, blobs: Path | None) -> Iterator[Path]:
    """A hidden folder in ``tasks`` to unpack an import into, locked (``dir_lock``) so ``gc``
    doesn't take it for a crash's leftover however long it takes, and removed afterwards (by
    ``gc``, after a crash), with the copies in the image store ``blobs`` that no task took."""
    stage = tasks / f".tmp-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        with dir_lock(stage):
            yield stage
    finally:
        staged = [f.name for f in (stage / "images").glob("*")] if (stage / "images").is_dir() else []
        shutil.rmtree(stage, ignore_errors=True)
        for name in staged:  # an import refused (its name taken, say) leaves no images behind
            _blobs.release(_blobs.blob_path(blobs, f"images/{name}"))


def _stage_images(ws: Workspace, z: zipfile.ZipFile, cfg: TaskConfig, images: dict[str, zipfile.ZipInfo],
                  stage: Path) -> list[tuple[str, Path]]:
    """Store each image of ``cfg`` from zip ``z`` in folder ``stage`` (and the shared image store),
    checking again that it hashes to its id, so building the task (with the workspace lock held,
    keeping a waiting ``cache prune``, and every change behind it, waiting) only links them in;
    returns the ``(file, source)`` to build it from."""
    files: list[tuple[str, Path]] = []
    unsynced: set[Path] = set()
    for e in [*cfg.examples, *cfg.inbox]:
        data = _read_member(z, images[e.file])
        if not image_id(data).startswith(e.id):  # not the bytes checked before
            raise ValueError(f"Not a valid task export: {e.file} changed while importing")
        _blobs.store_image(stage, e.file, data, ws.blobs, unsynced)
        files.append((e.file, stage / e.file))
    for folder in unsynced - {stage / "images"}:  # the shared store's: the task syncs its own
        fsync_dir(folder)
    return files


def _central_directory(f: IO[bytes]) -> tuple[int, int] | None:
    """Where the zip in ``f`` has its central directory, ``(start, size)``, found as zipfile
    (``_EndRecData``) finds it: from the end of central directory record, and the Zip64 one if
    there is one. None where zipfile would find none, or refuse the records it found."""
    size = f.seek(0, os.SEEK_END)
    if size < 22:
        return None
    f.seek(size - 22)
    rec, at = f.read(22), size - 22
    if not (rec[:4] == _EOCD and rec[-2:] == b"\0\0"):  # not a record without a comment: search
        tail_at = max(0, size - 22 - 0xFFFF)  # for one followed by a comment of up to 64 KB
        f.seek(tail_at)
        tail = f.read()
        i = tail.rfind(_EOCD)
        if i < 0 or len(tail) - i < 22:
            return None
        rec, at = tail[i : i + 22], tail_at + i
    (cd_size,) = struct.unpack_from("<L", rec, 12)
    end = at  # the directory ends where the record (or the Zip64 one) starts
    if at >= 20:
        f.seek(at - 20)
        locator = f.read(20)
        if locator[:4] == _LOCATOR64:
            # The Zip64 record is where the locator says, or else (data prepended) just before it.
            (where,) = struct.unpack_from("<Q", locator, 8)
            for end in (where, at - 20 - 56):
                f.seek(max(0, end))
                rec64 = f.read(56)
                if end >= 0 and len(rec64) == 56 and rec64[:4] == _EOCD64:
                    (cd_size,) = struct.unpack_from("<Q", rec64, 40)
                    break
            else:
                return None
    return (end - cd_size, cd_size) if end >= cd_size else None


def _count_files(f: IO[bytes]) -> None:
    """``ValueError`` if the zip in ``f`` lists more than ``MAX_IMPORT_FILES`` files, counted by
    walking its central directory's headers (zipfile trusts neither its declared count nor any
    limit, and builds an object per entry)."""
    where = _central_directory(f)
    if where is not None:
        pos, size = where
        end, n = pos + size, 0
        while pos < end:
            f.seek(pos)
            header = f.read(46)
            if len(header) < 46 or header[:4] != _CENTRAL:
                break  # damaged: zipfile reports it
            n += 1
            if n > MAX_IMPORT_FILES:
                raise ValueError(f"Not imported: the zip holds more than {MAX_IMPORT_FILES:,} files")
            name_len, extra_len, comment_len = struct.unpack_from("<HHH", header, 28)
            pos += 46 + name_len + extra_len + comment_len
    f.seek(0)


def _read_member(z: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int | None = None) -> bytes:
    """A zip member's bytes, refusing (``ValueError``) one that unpacks to more than ``limit``
    (default ``MAX_IMPORT_IMAGE``)."""
    limit = limit or MAX_IMPORT_IMAGE
    if info.file_size > limit:
        raise ValueError(f"{info.filename} is larger than {limit // 1024 // 1024} MB")
    return z.read(info)  # zipfile stops at the declared size (and checks the CRC), so this is bounded


def _media_of(filename: str) -> str:
    """What an export member holds by its extension, "audio" or "image" (checked by its bytes later)."""
    return "audio" if "." + filename.rsplit(".", 1)[-1].lower() in AUDIO_EXTS else "image"


def _with_embedder(cfg: TaskConfig, embedder: str) -> TaskConfig:
    """``cfg`` with ``embedder``, without the settings fitted to the old one; mirror-image
    averaging (for images) is turned off for an audio embedder, as Settings does."""
    cfg = cfg.model_copy(update={"embedder": embedder, "flip": cfg.flip and spec_media(embedder) == "image"})
    for_new_embedder(cfg)
    return cfg


def _check_members(z: zipfile.ZipFile, infos: list[zipfile.ZipInfo], embedder: str) -> None:
    """``_check_member`` for each of ``infos``, as the kind of file ``embedder`` embeds; first
    ``ValueError`` if any (by its extension) is of the other kind, which the task couldn't embed."""
    media = spec_media(embedder)
    other = next((m.filename for m in infos if _media_of(m.filename) != media), None)
    if other:
        held = NOUN[_media_of(other)]
        raise ValueError(f"Not imported: the task holds {held}s (e.g. {other}), and {embedder} embeds "
                         f"{media}: choose an embedder for {held}s")
    for info in infos:
        _check_member(z, info, media)


def _check_member(z: zipfile.ZipFile, info: zipfile.ZipInfo, media: str) -> None:
    """``ValueError`` unless the member is a file of ``media`` (an image or an audio file) whose
    content hashes to the id in its name and whose extension matches its real format. An image may
    be in any format a stored one may (see ``images.image_exts``), under the extension earlier
    versions gave it too (``.mpo``), as a task stored then is exported."""
    data = _read_member(z, info)
    filename = info.filename
    name = filename.rsplit("/", 1)[-1]
    if not image_id(data).startswith(name.split(".", 1)[0]):
        raise ValueError(f"Not a valid task export: {filename} doesn't match its id")
    try:
        exts = image_exts(data) if media == "image" else (media_ext(data, media),)
    except ValueError as e:
        raise ValueError(f"Not a valid task export: {filename}: {e}") from None
    if not any(name.endswith("." + ext) for ext in exts):
        ext, kind = exts[0], "file" if media == "audio" else "image"
        raise ValueError(f"Not a valid task export: {filename} is really a .{ext} {kind}")


def _check_unpacked(images: list[zipfile.ZipInfo]) -> None:
    """``ValueError`` if the image members unpack to more than ``MAX_IMPORT_TOTAL``, or to far
    more than their size in the zip (see ``MAX_IMPORT_RATIO``)."""
    unpacked = sum(m.file_size for m in images)
    if unpacked > MAX_IMPORT_TOTAL:
        raise ValueError(f"Not imported: the images unpack to more than {MAX_IMPORT_TOTAL // 1024 ** 3} GB")
    packed = sum(m.compress_size for m in images)
    if unpacked > MAX_IMPORT_RATIO * packed + MAX_IMPORT_SLACK:
        raise ValueError(f"Not imported: the images unpack to {unpacked // max(packed, 1):,} times their size in "
                         "the zip, which images (compressed already) don't")


def _read_export(z: zipfile.ZipFile, embedder: str | None = None) -> tuple[TaskConfig, dict[str, zipfile.ZipInfo]]:
    """The checked config of an export zip and its image members by file name, with ``embedder``
    (if given) in place of the exported one.

    Each image must be present, hash to its example id and be of the kind the embedder takes
    (images or audio files); classes, settings and tags are checked as they would be when made
    through a ``Task``.
    """
    try:
        info = z.getinfo("task.json")
    except KeyError:
        raise ValueError("Not a task export: no task.json") from None
    try:
        cfg = TaskConfig.stored(_read_member(z, info, MAX_IMPORT_CONFIG))
    except ValidationError as err_:
        err = err_.errors()[0]
        raise ValueError(f"task.json is invalid: {'.'.join(map(str, err['loc']))}: {err['msg']}") from None
    check_settings(cfg)
    if embedder and embedder != cfg.embedder:
        cfg = _with_embedder(cfg, embedder)
    classes: dict[str, ClassDef] = {}  # by cleaned-up name; the first of any duplicates wins
    for c in cfg.classes:
        check_description(c.description)
        classes.setdefault(check_class_name(c.name), c.model_copy(update={"name": check_class_name(c.name)}))
    examples = [x.model_copy(update={"label": check_class_name(x.label)})
                for x in {x.id: x for x in cfg.examples}.values()]  # one per id
    labelled = {x.id for x in examples}
    inbox = [x for x in {x.id: x for x in cfg.inbox}.values() if x.id not in labelled]
    for ex in examples:
        classes.setdefault(ex.label, ClassDef(name=ex.label))
    members = {m.filename: m for m in z.infolist()}
    files = [x.file for x in [*examples, *inbox]]
    missing = next((f for f in files if f not in members), None)
    if missing:
        raise ValueError(f"Not a valid task export: {missing} is missing")
    _check_unpacked([members[f] for f in files])
    _check_members(z, [members[f] for f in files], cfg.embedder)
    return cfg.model_copy(update={"classes": list(classes.values()), "examples": examples, "inbox": inbox}), members
