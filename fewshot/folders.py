"""Walking folders of images the way every importer does: ``<folder>/<class>/<image>``.

Hidden entries (``.ipynb_checkpoints``, ``.DS_Store``, macOS ``._*`` files) and the folders
operating systems and archivers add (``__MACOSX``, ``@eaDir``, ``$RECYCLE.BIN``...) are skipped,
so they never become classes or images.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import NamedTuple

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
    an example of class ``kept``."""

    path: Path
    label: str
    other: Path
    kept: str

    @property
    def reason(self) -> str:
        """Why this copy was left out, naming the other."""
        return (f"the same image as {self.other}; an image has one class, so this copy was left out of "
                f"{self.label}, and the image is in {self.kept}")

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


def import_files(folder: Path, shots: int | None, media: str, labels: Mapping[str, str],
                 update: Callable[[int, int], None] | None = None) -> Iterator[tuple[Path, bytes, str] | Duplicate]:
    """What importing ``folder`` (``<folder>/<class>/<image>``, see ``class_folders``) adds: each
    image file to add, with its bytes and class, read one at a time, and each copy of an image
    left out as a ``Duplicate``. ``labels`` maps the id of each example the task has already to
    its class. ``update(done, total)`` is called as files are read.

    An image has one class, so one in several class folders is added to one only: an image that
    is an example already stays in its class (an import never moves it for a copy of it in
    another folder; one in a single other folder is moved there, as adding it again would), and
    a new one goes to the first folder in sorted order. Copies are left out before ``shots`` are
    counted, so a class still gets ``shots`` images (the next files) if it has that many others.
    Only the ids of the images read are kept in memory, and their bytes one at a time; an image
    to move is read again at the end, once it is known not to be in another folder too."""
    classes = class_folders(folder, media=media)
    total = sum(len(fs) if shots is None else min(shots, len(fs)) for fs in classes.values())
    done = 0
    sorter = _Sorter(lambda i: labels.get(i, labels.get(i[:16])))  # 16 chars: the id in an older task
    for label, files in classes.items():
        taken = 0
        for f in files:
            if shots is not None and taken >= shots:
                break
            if update:
                update(done, max(total, done + 1))
            done += 1
            out, counted = sorter.sort(f, read_or_empty(f), label)
            yield from out
            taken += counted
    for f, label, _ in sorter.held.values():
        yield f, read_or_empty(f), label


def import_items(folder: Path, shots: int | None, media: str, labels: Mapping[str, str],  # pylint: disable=too-many-arguments,too-many-positional-arguments
                 files: list[Path], duplicates: list[Duplicate]) -> Iterator[tuple[bytes, str, str]]:
    """``import_files`` as the ``(bytes, label, source)`` items ``Task.add_examples`` takes,
    adding the file of each to ``files``, and the copies left out to ``duplicates``."""
    for x in import_files(folder, shots, media, labels):
        if isinstance(x, Duplicate):
            duplicates.append(x)
        else:
            files.append(x[0])
            yield x[1], x[2], readable_name(x[0].name)


class _Sorter:  # pylint: disable=too-few-public-methods  # the state of one import_files
    """Which class an import adds each image to, as ``import_files`` says, as its files are read."""

    def __init__(self, label_of: Callable[[str], str | None]) -> None:
        self.label_of = label_of
        self.where: dict[str, tuple[Path, str]] = {}  # image id -> the file taken and the class it is (or stays) in
        self.held: dict[str, tuple[Path, str, str]] = {}  # id -> its one file so far, its class there and now

    def sort(self, f: Path, data: bytes, label: str) -> tuple[list[tuple[Path, bytes, str] | Duplicate], bool]:
        """What to do with file ``f`` (its bytes ``data``) of class folder ``label``: what to add
        and the copies to leave out, and whether it counts as one of the folder's shots."""
        if not data:  # unreadable: adding it reports it
            return [(f, data, label)], True
        iid = image_id(data)
        out: list[tuple[Path, bytes, str] | Duplicate] = []
        if iid in self.held:  # a second copy of an example of another class: it stays where it is
            first, first_label, kept = self.held.pop(iid)
            out.append(Duplicate(first, first_label, f, kept))
            self.where[iid] = (f if label == kept else first, kept)
            if label == kept:
                return [*out, (f, data, label)], True
        if iid in self.where:
            if self.where[iid][1] != label:
                out.append(Duplicate(f, label, *self.where[iid]))
            return out, False  # or the same image twice in one folder: taken once
        if (current := self.label_of(iid)) is not None and current != label:
            self.held[iid] = (f, label, current)  # moved here only if no other folder has it
        else:
            self.where[iid] = (f, label)
            out.append((f, data, label))
        return out, True


def read_or_empty(path: Path) -> bytes:
    """The bytes of ``path``, or empty bytes if it can't be read: adding them then reports an
    unreadable image, as for any other bad file."""
    try:
        return path.read_bytes()
    except OSError:
        return b""
