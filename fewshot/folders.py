"""Walking folders of images the way every importer does: ``<folder>/<class>/<image>``.

Hidden entries (``.ipynb_checkpoints``, ``.DS_Store``, macOS ``._*`` files) and the folders
operating systems and archivers add (``__MACOSX``, ``@eaDir``, ``$RECYCLE.BIN``...) are skipped,
so they never become classes or images.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from .images import image_id
from .media import MEDIA_EXTS

# Folders made by operating systems, NAS boxes and archivers, never by a person sorting images.
SYSTEM_NAMES = {"__MACOSX", "@eaDir", "$RECYCLE.BIN", "System Volume Information", "lost+found", "Thumbs.db",
                "desktop.ini", "__pycache__"}


def readable_name(name: str) -> str:
    """``name`` (a file or folder name) as valid Unicode: on Linux a name that isn't UTF-8 comes
    with its bytes escaped as lone surrogates, which can't be saved in task.json or sent. Such a
    name is nearly always in a Windows code page (a zip made on Windows), so it is read as
    Windows-1252 ("caf\\xe9" is "café"), and the five bytes that leaves undefined as Latin-1:
    every byte stays one character, so different names stay different."""
    try:
        raw = name.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:  # a surrogate not from a file name's bytes
        return name.encode("utf-8", "replace").decode("utf-8")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(_cp1252(b) for b in raw)


def _cp1252(byte: int) -> str:
    """One byte as Windows-1252 reads it, or as Latin-1 where Windows-1252 has no character."""
    try:
        return bytes([byte]).decode("cp1252")
    except UnicodeDecodeError:
        return chr(byte)


def skipped(path: Path) -> bool:
    """Whether ``path`` is hidden or a system file or folder, which imports leave out."""
    return path.name.startswith(".") or path.name in SYSTEM_NAMES


def image_files(folder: Path, recursive: bool = False, media: str = "image") -> list[Path]:
    """Image files (or with ``media`` "audio", audio files) in ``folder`` (and with ``recursive``
    its subfolders), sorted; hidden and system entries, and anything that isn't a file with an
    extension of that kind, are left out."""
    found = list(folder.iterdir()) if not recursive else _walk(folder)
    exts = MEDIA_EXTS[media]
    return sorted(f for f in found if f.suffix.lower() in exts and not skipped(f) and f.is_file())


def _walk(folder: Path) -> list[Path]:
    """Every entry but folders under ``folder``, in its subfolders too, symlinked ones included
    (as an import follows a symlinked class folder), but each folder once, so a link to a folder
    above it doesn't loop; hidden and system folders are left out. The real folders are walked
    first and the symlinked ones after, each in sorted order, so a folder that is also reached
    through a link is found at its real path, whatever order the folders were made in."""
    found: list[Path] = []
    seen: set[tuple[int, int]] = set()
    links: list[str] = []

    def walk(top: Path | str, follow: bool) -> None:
        for here, dirs, files in os.walk(top, followlinks=follow):
            try:
                st = os.stat(here)
            except OSError:  # gone since it was listed
                st = None
            if st is None or (st.st_dev, st.st_ino) in seen:
                dirs.clear()
                continue
            seen.add((st.st_dev, st.st_ino))
            dirs[:] = sorted(d for d in dirs if not skipped(Path(d)))
            if not follow:  # os.walk lists links to folders without going into them: they come after
                links.extend(os.path.join(here, d) for d in dirs if os.path.islink(os.path.join(here, d)))
            found.extend(Path(here, f) for f in files)

    walk(folder, False)
    for link in links:
        walk(link, True)
    return found


def class_folders(folder: Path, shots: int | None = None, media: str = "image") -> dict[str, list[Path]]:
    """Each class folder of ``folder`` (``<folder>/<class>/<image>``) mapped to its sorted image
    files, at most ``shots`` of them; classes without images are left out. A folder name that
    isn't UTF-8 is read as by ``readable_name``; if two folders then have the same name (one in a
    Windows code page, one in UTF-8), ``ValueError`` names both, rather than one being dropped."""
    out: dict[str, list[Path]] = {}
    seen: dict[str, Path] = {}
    for d in sorted(p for p in folder.iterdir() if p.is_dir() and not skipped(p)):
        files = image_files(d, media=media)[:shots]
        if not files:
            continue
        name = readable_name(d.name)
        if name in seen:
            raise ValueError(f"Folders {os.fsencode(seen[name].name)!r} and {os.fsencode(d.name)!r} both read as "
                             f"class {name!r} (one of the names isn't UTF-8): rename one of them")
        seen[name], out[name] = d, files
    return out


class Duplicate(NamedTuple):
    """A copy of an image an import leaves out: ``path``, in the class folder of ``label``, is the
    same image (the same bytes) as ``other``, in another class folder, and the image is (or stays)
    an example of class ``kept``; or with ``cut``, it would be a new example of ``kept``, but its
    file there (``other``) is past ``--shots``, so it isn't imported. ``media`` is the task's."""

    path: Path
    label: str
    other: Path
    kept: str
    media: str = "image"
    cut: bool = False

    @property
    def reason(self) -> str:
        """Why this copy was left out, naming the other."""
        one = "image" if self.media == "image" else "audio file"
        where = (f"it goes to {self.kept}, where its file is past --shots, so it wasn't imported" if self.cut
                 else f"the {one} is in {self.kept}")
        return f"the same {one} as {self.other}; an {one} has one class, so this copy was left out of {self.label}, " \
               f"and {where}"

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


class Changed(NamedTuple):
    """A file an import leaves out because it changed between the two times it was read (see
    ``import_files``): which class it goes to, and whether it is a copy, were decided by what it
    was before."""

    path: Path
    media: str = "image"

    @property
    def reason(self) -> str:
        """Why the file was left out."""
        one = "image" if self.media == "image" else "audio file"
        return f"the {one} changed while the folder was imported; import the folder again to add it"

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


def import_files(folder: Path, shots: int | None, media: str, labels: Mapping[str, str],
                 update: Callable[[int, int], None] | None = None,
                 ) -> Iterator[tuple[Path, bytes, str] | Duplicate | Changed]:
    """What importing ``folder`` (``<folder>/<class>/<image>``, see ``class_folders``) adds: each
    image file to add, with its bytes and class, read one at a time, each copy of an image left
    out as a ``Duplicate``, and each file that changed while it was imported as a ``Changed``.
    ``labels`` maps the id of each example the task has already to its class. ``update(done,
    total)`` is called as files are read.

    Every file of every class folder is read first, keeping only its id. An image has one class,
    so each image (each id) is then given one: an example already stays in its class if that
    class's folder has a copy, else it is moved to the class folder that has it if there is just
    one, else it stays in its class; a new image goes to the first class folder (in sorted order)
    that has it. Each class folder is then given at most ``shots`` of the images given to it, in
    sorted order of their files; a copy left out of a folder (one ``Duplicate`` for each folder
    that has the image but doesn't get it) doesn't use up one of its shots, and the same image
    twice in one folder is taken once. Last, those files are read again and given, checking that
    each is still the image it was (if not, it is a ``Changed``); an unreadable file is given with
    empty bytes, so adding it reports it."""
    found = _ids(class_folders(folder, media=media), update)
    done = sum(len(fs) for fs in found.values())
    plan = _plan(found, shots, media, lambda i: labels.get(i, labels.get(i[:16])))  # 16: the id in an older task
    total = done + sum(not isinstance(x, Duplicate) for x in plan)
    for x in plan:
        if isinstance(x, Duplicate):
            yield x
            continue
        if update:
            update(done, total)
        done += 1
        data = read_or_empty(x[0])
        yield Changed(x[0], media) if data and (x[1] is None or image_id(data) != x[1]) else (x[0], data, x[2])


def _ids(classes: dict[str, list[Path]], update: Callable[[int, int], None] | None,
         ) -> dict[str, list[tuple[Path, str | None]]]:
    """Each class folder's files (``classes``) with the id of the image in each (None for one
    that can't be read), each file read once; ``update(done, total)`` counts them, as half of
    the files an import reads until it is known how many it takes."""
    total, done = 2 * sum(len(fs) for fs in classes.values()), 0
    found: dict[str, list[tuple[Path, str | None]]] = {}
    for label, files in classes.items():
        found[label] = []
        for f in files:
            if update:
                update(done, total)
            done += 1
            data = read_or_empty(f)
            found[label].append((f, image_id(data) if data else None))
    return found


def _plan(found: dict[str, list[tuple[Path, str | None]]], shots: int | None, media: str,
          label_of: Callable[[str], str | None]) -> list[tuple[Path, str | None, str] | Duplicate]:
    """``import_files``'s choice, from each class folder's files with their ids (None for one
    that can't be read): the ``(file, id, class)`` to add and the copies to leave out, in order."""
    where: dict[str, dict[str, Path]] = {}  # id -> each class folder that has it -> its first file there
    for label, files in found.items():
        for f, iid in files:
            if iid is not None:
                where.setdefault(iid, {}).setdefault(label, f)
    kept: dict[str, str] = {}
    for iid, at in where.items():
        current = label_of(iid)
        kept[iid] = current if current is not None and (current in at or len(at) > 1) else next(iter(at))
    plan = _per_folder(found, shots, where, kept)
    taken = {f for f, _, _, copy in plan if not copy}

    def left_out(f: Path, iid: str | None, label: str) -> Duplicate:
        assert iid is not None  # a file that can't be read is no copy
        other = where[iid].get(kept[iid]) or next(p for c, p in where[iid].items() if c != label)
        return Duplicate(f, label, other, kept[iid], media, label_of(iid) is None and other not in taken)

    return [left_out(f, iid, label) if copy else (f, iid, label) for f, iid, label, copy in plan]


def _per_folder(found: dict[str, list[tuple[Path, str | None]]], shots: int | None, where: dict[str, dict[str, Path]],
                kept: dict[str, str]) -> list[tuple[Path, str | None, str, bool]]:
    """Each class folder's files to take (at most ``shots``) and copies to leave out, as ``(file,
    id, class folder, whether it is a copy left out)``, given each image's class (``kept``) and
    first file in each folder that has it (``where``)."""
    plan: list[tuple[Path, str | None, str, bool]] = []
    for label, files in found.items():
        n = 0
        for f, iid in files:
            if shots is not None and n >= shots:
                break
            if iid is None or where[iid][label] == f:  # (a repeat in one folder is left out silently)
                copy = iid is not None and kept[iid] != label
                plan.append((f, iid, label, copy))
                n += not copy
    return plan


def add_from_dir(add: Callable[[Iterable[tuple[bytes, str, str]]], Sequence[Any]], folder: Path,
                 shots: int | None, media: str, labels: Mapping[str, str]) -> int:
    """``Task.add_examples_from_dir``: import ``folder`` (see ``import_files``) by ``add`` (the
    task's ``add_examples``), warning of each copy left out; returns how many were added. Raises
    ``ValueError`` for the first file that couldn't be read (or changed while it was imported),
    after adding the others."""
    files: list[Path] = []
    left: list[Duplicate | Changed] = []

    def items() -> Iterator[tuple[bytes, str, str]]:
        for x in import_files(folder, shots, media, labels):
            if isinstance(x, (Duplicate, Changed)):
                left.append(x)
            else:
                files.append(x[0])
                yield x[1], x[2], readable_name(x[0].name)

    results = add(items())
    for d in left:
        if isinstance(d, Duplicate):
            warnings.warn(str(d), stacklevel=3)
    bad = [f"{f}: {r}" for f, r in zip(files, results, strict=True) if isinstance(r, ValueError)]
    if bad := bad + [str(c) for c in left if isinstance(c, Changed)]:
        raise ValueError(bad[0])
    return len(results)


def read_or_empty(path: Path) -> bytes:
    """The bytes of ``path``, or empty bytes if it can't be read: adding them then reports an
    unreadable image, as for any other bad file."""
    try:
        return path.read_bytes()
    except OSError:
        return b""
