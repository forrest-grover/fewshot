"""Walking folders of images the way every importer does: ``<folder>/<class>/<image>``.

Hidden entries (``.ipynb_checkpoints``, ``.DS_Store``, macOS ``._*`` files) and the folders
operating systems and archivers add (``__MACOSX``, ``@eaDir``, ``$RECYCLE.BIN``...) are skipped,
so they never become classes or images.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from .images import image_id
from .media import MEDIA_EXTS
from .text import check_class_name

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
    return {name: files[:shots] for name, files in _class_dirs(folder, media)}


def _class_dirs(folder: Path, media: str) -> Iterator[tuple[str, list[Path]]]:
    """``class_folders`` (without ``shots``), one class folder at a time."""
    seen: dict[str, Path] = {}
    for d in sorted(p for p in folder.iterdir() if p.is_dir() and not skipped(p)):
        files = image_files(d, media=media)
        if not files:
            continue
        name = readable_name(d.name)
        if name in seen:
            raise ValueError(f"Folders {os.fsencode(seen[name].name)!r} and {os.fsencode(d.name)!r} both read as "
                             f"class {name!r} (one of the names isn't UTF-8): rename one of them")
        seen[name] = d
        yield name, files


class Duplicate(NamedTuple):
    """A copy of an image an import leaves out: ``path``, in the class folder of ``label``, is the
    same image (the same bytes, of id ``image``) as ``other``, in another class folder (None if
    no other file of it was looked at: it is an example of ``kept`` already), and the image is (or
    stays) an example of class ``kept``. With ``new``, it isn't in the task yet, so it is in
    ``kept`` only once ``other`` is added; ``lost`` says that adding ``other`` failed, so the image
    went nowhere (see ``with_failed``). ``media`` is the task's."""

    path: Path
    label: str
    other: Path | None
    kept: str
    image: str
    media: str = "image"
    new: bool = False
    lost: bool = False

    @property
    def reason(self) -> str:
        """Why this copy was left out, naming the other."""
        one = "image" if self.media == "image" else "audio file"
        if self.other is None:
            return f"an {one} has one class, and this one is an example of {self.kept} already, so this copy was " \
                   f"left out of {self.label}"
        where = f"{self.other} couldn't be imported (see its error), so the {one} wasn't either" if self.lost \
            else f"the {one} is in {self.kept}"
        return f"the same {one} as {self.other}; an {one} has one class, so this copy was left out of {self.label}, " \
               f"and {where}"

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


def with_failed(copies: Iterable[Duplicate], failed: Collection[str]) -> list[Duplicate]:
    """``copies``, each of a new image whose file taken (``other``) is one of ``failed`` (by path)
    marked ``lost``: that file wasn't added, so the image wasn't imported anywhere."""
    return [d._replace(lost=True) if d.new and str(d.other) in failed else d for d in copies]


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


class _Folder(NamedTuple):
    """A class folder being imported: where it is, its image files' names (sorted), and the ids of
    the images in the first of them, as far as they have been read (None for a file that can't be
    read)."""

    path: Path
    names: list[str]
    ids: list[str | None]


Update = Callable[[int, int, str | None], None]  # update(done, total, stage)
LOOKING = "Looking for copies"  # the stage of an import's first pass, as progress shows it


def import_files(folder: Path, shots: int | None, media: str, labels: Callable[[], Mapping[str, str]],
                 update: Update | None = None) -> Iterator[tuple[Path, bytes, str] | Duplicate | Changed]:
    """What importing ``folder`` (``<folder>/<class>/<image>``, see ``class_folders``) adds: each
    image file to add, with its bytes and class, read one at a time, each copy of an image left
    out as a ``Duplicate``, and each file that changed while it was imported as a ``Changed``.
    ``labels()`` maps the id of each example the task has to its class; it is called (so the task
    can be read again) each time the images found are given their classes, after the files are
    read. ``update(done, total, stage)`` is called as files are read: with ``stage`` ``LOOKING``
    while they are read to find their images, then with None while those taken are read again.

    First each class folder's files are read, keeping only the id of each: all of them, or with
    ``shots`` the first ``shots``. An image has one class, so each image (each id) found is then
    given one: an example already stays in its class, unless its class's folder doesn't have it,
    just one other folder does, and every folder but that one was read in full (and with
    ``shots``, that folder takes fewer than ``shots`` without it), in which case it moves there; a
    new image goes to the first class folder (in sorted order) it was found in. Each class folder
    then takes the images given to it, in sorted order of their files; a copy left out of a folder
    (one ``Duplicate`` for each folder that has the image but doesn't get it) doesn't use up one
    of its shots, and the same image twice in one folder is taken once. With ``shots``, a folder
    that takes fewer than ``shots`` has that many more of its files read, and the images are given
    again, until every folder takes ``shots`` or was read in full: only about ``shots`` files per
    folder (and its copies) are read, and the files after them are never looked at. Last, the
    files taken are read again and given, checking that each is still the image it was (if not,
    it is a ``Changed``); an unreadable file is given with empty bytes, so adding it reports it.
    The files of a folder whose name can't be a class (at most ``shots`` of them) are given first,
    with empty bytes and unread, so adding them reports the name."""
    listing = _listing(folder, media)
    bad = [label for label in listing if not _class_name_ok(label)]
    for label in bad:
        f = listing.pop(label)
        yield from ((f.path / name, b"", label) for name in f.names[:shots])
    plan = _windows(listing, shots, media, labels, update)
    total, done = sum(not isinstance(x, Duplicate) for x in plan), 0
    for x in plan:
        if isinstance(x, Duplicate):
            yield x
            continue
        if update:
            update(done, total, None)
        done += 1
        data = read_or_empty(x[0])
        yield Changed(x[0], media) if data and (x[1] is None or image_id(data) != x[1]) else (x[0], data, x[2])


def _listing(folder: Path, media: str) -> dict[str, _Folder]:
    """``class_folders``, with each folder's file names rather than their paths (fewer bytes)."""
    return {label: _Folder(files[0].parent, [f.name for f in files], []) for label, files in _class_dirs(folder, media)}


def _class_name_ok(label: str) -> bool:
    """Whether a class folder's name can be a class name (see ``text.check_class_name``)."""
    try:
        check_class_name(label)
    except ValueError:
        return False
    return True


def _windows(found: dict[str, _Folder], shots: int | None, media: str, labels: Callable[[], Mapping[str, str]],
             update: Update | None) -> list[tuple[Path, str | None, str] | Duplicate]:
    """``import_files``'s plan: read the first files of each folder of ``found`` (all of them
    without ``shots``), give the images found their classes, and read more of each folder that
    takes fewer than ``shots``, until none can; returns the ``(file, id, class)`` to add and the
    copies to leave out, in order."""
    want = {label: len(f.names) if shots is None else min(shots, len(f.names)) for label, f in found.items()}
    done = 0
    while True:
        total = done + sum(want[label] - len(f.ids) for label, f in found.items())
        for label, f in found.items():
            for name in f.names[len(f.ids):want[label]]:
                if update:
                    update(done, total, LOOKING)
                done += 1
                f.ids.append(file_id(f.path / name))
        plan, taken = _plan(found, shots, media, labels)
        more = {label: min(len(f.names), want[label] + shots - taken[label]) for label, f in found.items()
                if shots is not None and taken[label] < shots}
        if all(want[label] == n for label, n in more.items()):
            return plan
        want.update(more)


def _plan(found: dict[str, _Folder], shots: int | None, media: str, labels: Callable[[], Mapping[str, str]],
          ) -> tuple[list[tuple[Path, str | None, str] | Duplicate], dict[str, int]]:
    """``import_files``'s choice, from the ids read of each class folder's files and the task's
    examples as ``labels()`` gives them now: the ``(file, id, class)`` to add and the copies to
    leave out, in order, and how many files each folder takes."""
    now = labels()

    def label_of(iid: str) -> str | None:
        return now.get(iid, now.get(iid[:16]))  # 16: the id in an older task

    where: dict[str, dict[str, str]] = {}  # id -> each class folder that has it -> its first file name there
    for label, f in found.items():
        for name, iid in zip(f.names, f.ids, strict=False):
            if iid is not None:
                where.setdefault(iid, {}).setdefault(label, name)
    kept, moves = _given(where, label_of, {label for label, f in found.items() if len(f.ids) < len(f.names)})
    taken = {label: sum(iid is None or (kept[iid] == label and where[iid][label] == name)
                        for name, iid in zip(f.names, f.ids, strict=False)) for label, f in found.items()}
    for iid, label in moves:
        if shots is None or taken[label] < shots:
            kept[iid] = label
            taken[label] += 1
    return _ordered(found, where, kept, lambda iid: Duplicate(Path(), "", None, kept[iid], iid, media,
                                                              label_of(iid) is None)), taken


def _given(where: dict[str, dict[str, str]], label_of: Callable[[str], str | None], unread: set[str],
           ) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Each image's class (by id) but for the moves of examples, and those moves that may be
    made: ``(id, the one folder that has the example)``, in sorted order of folders. An example
    moves only if its class's folder doesn't have it, just one other folder does, and every
    other folder was read in full (none is in ``unread``)."""
    kept: dict[str, str] = {}
    moves: list[tuple[str, str]] = []
    for iid, at in where.items():
        current = label_of(iid)
        kept[iid] = next(iter(at)) if current is None else current
        if current is not None and current not in at and len(at) == 1 and unread <= set(at):
            moves.append((iid, next(iter(at))))
    return kept, moves


def _ordered(found: dict[str, _Folder], where: dict[str, dict[str, str]], kept: dict[str, str],
             copy: Callable[[str], Duplicate]) -> list[tuple[Path, str | None, str] | Duplicate]:
    """The files of ``found`` to add, as ``(file, id, class)``, and the copies to leave out (made
    from ``copy(id)``), in order, given each image's class (``kept``) and first file in each folder
    that has it (``where``)."""
    plan: list[tuple[Path, str | None, str] | Duplicate] = []
    for label, f in found.items():
        for name, iid in zip(f.names, f.ids, strict=False):
            if iid is None or (kept[iid] == label and where[iid][label] == name):
                plan.append((f.path / name, iid, label))
            elif where[iid][label] == name:  # (a repeat in one folder is left out silently)
                at = kept[iid] if kept[iid] in where[iid] else next((c for c in where[iid] if c != label), None)
                other = None if at is None else found[at].path / where[iid][at]
                plan.append(copy(iid)._replace(path=f.path / name, label=label, other=other))
    return plan


def add_from_dir(add: Callable[[Iterable[tuple[bytes, str, str]]], Sequence[Any]], folder: Path,
                 shots: int | None, media: str, labels: Callable[[], Mapping[str, str]]) -> int:
    """``Task.add_examples_from_dir``: import ``folder`` (see ``import_files``) by ``add`` (the
    task's ``add_examples``), warning of each copy left out; returns how many images were added or
    moved from another class (not those that were examples of their class already). Raises
    ``ValueError`` for the first file that couldn't be read (or changed while it was imported),
    after adding the others."""
    files: list[Path] = []
    left: list[Duplicate] = []
    changed: list[Changed] = []
    was: dict[str, str] = {}

    def read() -> Mapping[str, str]:
        was.clear()
        was.update(labels())
        return was

    def items() -> Iterator[tuple[bytes, str, str]]:
        for x in import_files(folder, shots, media, read):
            if isinstance(x, Duplicate):
                left.append(x)
            elif isinstance(x, Changed):
                changed.append(x)
            else:
                files.append(x[0])
                yield x[1], x[2], readable_name(x[0].name)

    results = add(items())
    bad = [(str(f), r) for f, r in zip(files, results, strict=True) if isinstance(r, ValueError)]
    for d in with_failed(left, {f for f, _ in bad} | {str(c.path) for c in changed}):
        warnings.warn(str(d), stacklevel=3)
    if errors := [f"{f}: {r}" for f, r in bad] + [str(c) for c in changed]:
        raise ValueError(errors[0])
    return sum(not isinstance(r, ValueError) and was.get(r.id) != r.label for r in results)


def file_id(path: Path) -> str | None:
    """The id of the image in ``path`` (``images.image_id`` of its bytes), read in chunks rather
    than whole; None if it can't be read or is empty."""
    try:
        with path.open("rb") as f:
            if os.fstat(f.fileno()).st_size == 0:
                return None
            return hashlib.file_digest(f, "sha256").hexdigest()[:32]
    except OSError:
        return None


def read_or_empty(path: Path) -> bytes:
    """The bytes of ``path``, or empty bytes if it can't be read: adding them then reports an
    unreadable image, as for any other bad file."""
    try:
        return path.read_bytes()
    except OSError:
        return b""
