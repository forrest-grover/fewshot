"""Walking folders of images the way every importer does: ``<folder>/<class>/<image>``.

Hidden entries (``.ipynb_checkpoints``, ``.DS_Store``, macOS ``._*`` files) and the folders
operating systems and archivers add (``__MACOSX``, ``@eaDir``, ``$RECYCLE.BIN``...) are skipped,
so they never become classes or images.
"""

from __future__ import annotations

import os
from pathlib import Path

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
    above it doesn't loop; hidden and system folders are left out."""
    found: list[Path] = []
    seen: set[tuple[int, int]] = set()
    for here, dirs, files in os.walk(folder, followlinks=True):
        try:
            st = os.stat(here)
        except OSError:  # gone since it was listed
            st = None
        if st is None or (st.st_dev, st.st_ino) in seen:
            dirs.clear()
            continue
        seen.add((st.st_dev, st.st_ino))
        dirs[:] = [d for d in dirs if not skipped(Path(d))]
        found += [Path(here, f) for f in files]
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


def read_or_empty(path: Path) -> bytes:
    """The bytes of ``path``, or empty bytes if it can't be read: adding them then reports an
    unreadable image, as for any other bad file."""
    try:
        return path.read_bytes()
    except OSError:
        return b""
