"""File helpers for the task store: change stamps, cross-process locks and durable atomic writes."""

from __future__ import annotations

import contextlib
import errno
import functools
import importlib
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import exceptions as exc

try:
    import fcntl
except ImportError:  # pragma: no cover  # Windows: msvcrt below
    fcntl = None  # type: ignore[assignment]
msvcrt: Any = None
if fcntl is None:  # pragma: no cover  # Windows only
    msvcrt = importlib.import_module("msvcrt")


log = logging.getLogger(__name__)

_held = threading.local()  # ``count``: the file and workspace locks this thread holds (see ``workspace_lock``)
WAIT_NOTICE_SECONDS = 1.0  # how long an exclusive ``workspace_lock`` waits before saying so
TURNSTILE_SECONDS = 2.0  # how long an exclusive ``workspace_lock`` keeps new changes waiting at a time
TURNSTILE_PATIENCE_SECONDS = 30.0  # after waiting this long in all, each wait is twice as long as the last
TURNSTILE_MAX_SECONDS = 16.0  # up to this
_TURNSTILE_GAP = 0.05  # how long it lets them through between waits before closing the turnstile again
PRUNE_QUEUE = ".prune.lock"  # in the workspace folder: exclusive ``workspace_lock`` holders take turns on it


@contextlib.contextmanager
def _holding() -> Iterator[None]:
    """Count a lock this thread holds for the length of the block."""
    _held.count = getattr(_held, "count", 0) + 1
    try:
        yield
    finally:
        _held.count -= 1

# (inode, mtime_ns, ctime_ns, size): changes whenever task.json is replaced. The ctime (set when the
# new file is renamed into place) guards against a freed inode being reused within one mtime tick.
FileStamp = tuple[int, int, int, int]


def stamp(st: os.stat_result) -> FileStamp:
    """The stamp of a file from its ``os.stat``."""
    return (st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


@contextlib.contextmanager
def file_lock(path: Path, shared: bool = False, guard: Path | None = None) -> Iterator[None]:
    """Hold a lock on ``path`` (created if missing) across processes: ``flock`` on Linux and
    macOS, ``msvcrt.locking`` (always exclusive) on Windows. An exclusive lock waits for every
    other holder; a ``shared`` one only for exclusive holders. Neither needs write access to an
    existing ``path`` (where it can't be created either, as in a read-only folder, nobody can be
    changing what it guards, and a shared lock locks nothing). A new lock file gets the
    permissions an ordinary new file does, so the group can lock it in a shared workspace.

    With ``guard``, a missing ``path`` is only created while ``guard`` exists (a task's lock
    only in a folder holding its task.json): a lock taken late on a deleted task must not leave
    a file in the empty folder a new task of that name is about to replace.

    Raises ``FileNotFoundError`` if the folder holding ``path`` (or ``guard``) is gone.
    """
    while True:
        try:
            fd = _open_lock(path, shared, guard)
        except PermissionError:
            if not shared or path.exists():
                raise
            yield
            return
        try:
            _lock(fd, shared)
            # If the task was deleted (and maybe recreated) while we waited, we hold a lock on a
            # file that is no longer at ``path``; start again on the current one.
            with contextlib.suppress(FileNotFoundError):
                if os.fstat(fd).st_ino == os.stat(path).st_ino:
                    break
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
    try:
        with _holding():
            yield
    finally:
        os.close(fd)  # releases the lock


def _open_lock(path: Path, shared: bool, guard: Path | None = None) -> int:
    # flock needs no write access; msvcrt.locking (exclusive) wants a file open for writing.
    mode = os.O_RDONLY if shared or fcntl is not None else os.O_RDWR
    with contextlib.suppress(FileNotFoundError):
        return os.open(path, mode)
    if guard is not None and not guard.exists():
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(guard))
    try:
        return os.open(path, mode | os.O_CREAT, 0o666)  # the umask applies, as to any new file
    except OSError as e:
        if e.errno == errno.EROFS:  # a read-only file system: as for a folder without write access
            raise PermissionError(e.errno, e.strerror, e.filename) from e
        raise


def _lock(fd: int, shared: bool = False) -> None:
    """Block until this process holds the lock (exclusive unless ``shared``) on open file ``fd``."""
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        return
    while True:  # pragma: no cover  # Windows: LK_LOCK gives up after 10 one-second tries
        try:
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            return
        except OSError:
            continue


@contextlib.contextmanager
def workspace_lock(tasks: Path, shared: bool = False, waiting: Callable[[], None] | None = None,
                   create: bool = True) -> Iterator[None]:
    """Hold the workspace lock: a ``flock`` on its ``tasks/`` folder itself, so no file is made for
    it. Every change to a task, and every create, rename and delete, holds it ``shared``;
    ``cache.prune_unused`` exclusively, to hold every task still at once with one open file. A
    folder this user can't open is locked by no writer either: a shared lock then locks nothing.
    Raises ``FileNotFoundError`` if the folder is missing.

    ``flock`` grants a shared lock while an exclusive one waits, so a steady stream of changes
    could keep a prune waiting for ever. The workspace folder (``tasks/``'s parent) is a
    turnstile: the exclusive lock is waited for holding it exclusively, and a shared one is only
    taken after passing it (taking it shared, and letting go at once), so changes that come after
    a prune started wait for it, while the changes in progress finish. Not for long, though: a
    slow change in progress would hold up every other change in every process, so the prune
    holds the turnstile for ``TURNSTILE_SECONDS`` at a time, then opens it briefly to let the
    changes waiting there through, and closes it again to wait for them. Changes that keep
    overlapping, each longer than that, could still keep it waiting for ever: once it has waited
    ``TURNSTILE_PATIENCE_SECONDS`` in all, each wait is twice as long as the last, up to
    ``TURNSTILE_MAX_SECONDS``. A change waits no longer than the wait it comes in, and once a
    wait outlasts the longest of the changes in progress, the prune gets in, however they overlap
    (unless each takes longer than ``TURNSTILE_MAX_SECONDS``). A thread already holding a task's
    lock or the workspace lock doesn't wait at the turnstile: the prune may be waiting for a change
    that waits for that lock.
    Exclusive holders first take turns on a lock file (``PRUNE_QUEUE``, in the workspace folder,
    beside ``tasks/``), so two prunes don't both hold the turnstile, each taking the other's gap.
    Without ``create`` (a dry run, which writes nothing) that file is used only if it is there
    already; as where it can't be made (a workspace this user can't write to), the turn is
    otherwise skipped, so two prunes may then both hold the turnstile and changes wait up to twice as
    long.
    ``waiting`` is called once if the exclusive lock isn't had within ``WAIT_NOTICE_SECONDS``.

    No-op without ``fcntl`` (Windows, whose locks are only exclusive: there a prune doesn't hold
    the tasks still)."""
    if fcntl is None:  # pragma: no cover  # Windows
        yield
        return
    if shared and not getattr(_held, "count", 0):
        with _turnstile(tasks.parent, shared=True):
            pass
    try:
        fd = os.open(tasks, os.O_RDONLY)
    except PermissionError:
        if not shared:
            raise
        yield
        return
    try:
        with contextlib.ExitStack() as queue:
            if shared:
                fcntl.flock(fd, fcntl.LOCK_SH)
            else:
                tick = _notice(waiting)
                queue.enter_context(_queue(tasks.parent / PRUNE_QUEUE, tick, create))
                _wait_exclusive(fd, tasks.parent, tick)
            with _holding():
                yield
    finally:
        os.close(fd)


def _notice(waiting: Callable[[], None] | None) -> Callable[[], None]:
    """A function to call while waiting: it calls ``waiting`` once ``WAIT_NOTICE_SECONDS`` have passed."""
    notice = time.monotonic() + WAIT_NOTICE_SECONDS

    def tick() -> None:
        nonlocal waiting
        if waiting is not None and time.monotonic() >= notice:
            waiting()
            waiting = None
    return tick


def _poll(fd: int, until: float, tick: Callable[[], None]) -> bool:
    """Try for an exclusive ``flock`` on ``fd`` until ``until`` (``time.monotonic``), calling
    ``tick`` between tries; returns whether it is had."""
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            pass
        tick()
        if time.monotonic() >= until:
            return False
        time.sleep(0.02)


@contextlib.contextmanager
def _queue(path: Path, tick: Callable[[], None], create: bool = True) -> Iterator[None]:
    """Hold an exclusive ``flock`` on lock file ``path`` (created if missing, if ``create``),
    calling ``tick`` while waiting for it; nothing if it can't be opened (missing, or in a
    workspace this user can't write to)."""
    try:
        fd = os.open(path, os.O_RDONLY | (os.O_CREAT if create else 0), 0o666)
    except OSError:
        yield
        return
    try:
        _poll(fd, float("inf"), tick)
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def _turnstile(folder: Path, shared: bool = False) -> Iterator[None]:
    """Hold a ``flock`` on ``folder`` itself (see ``workspace_lock``); nothing if it can't be opened."""
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:  # a folder this user can't open: no turnstile, as before there was one
        yield
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _wait_exclusive(fd: int, turnstile: Path, tick: Callable[[], None]) -> None:
    """Take an exclusive ``flock`` on ``fd``, holding the ``turnstile`` for ``TURNSTILE_SECONDS``
    at a time, then (after ``TURNSTILE_PATIENCE_SECONDS`` in all) twice as long each time, up to
    ``TURNSTILE_MAX_SECONDS``, and calling ``tick`` meanwhile."""
    hold, patient_until = TURNSTILE_SECONDS, time.monotonic() + TURNSTILE_PATIENCE_SECONDS
    while True:
        with _turnstile(turnstile):
            if _poll(fd, time.monotonic() + hold, tick):
                return
        if time.monotonic() >= patient_until:
            hold = min(2 * hold, TURNSTILE_MAX_SECONDS)
        time.sleep(_TURNSTILE_GAP)  # the changes waiting at the turnstile go through


@contextlib.contextmanager
def dir_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive ``flock`` on folder ``path`` itself while a task is built in it, so that
    ``dir_locked`` (and so ``Workspace.gc``) can tell it from a crash's leftover however long the
    build takes. The lock follows the folder when it is renamed. No-op without ``fcntl``."""
    if fcntl is None:  # pragma: no cover  # Windows: gc falls back to the folder's age
        yield
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def claim_dir(path: Path) -> Iterator[bool]:
    """Try to take ``dir_lock`` on folder ``path`` without waiting; yields whether this caller now
    holds it on the folder still at ``path`` (False if another process holds it, or the folder is
    gone or was replaced meanwhile). Without ``fcntl`` it yields True and locks nothing."""
    if fcntl is None:  # pragma: no cover  # Windows
        yield True
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        yield False
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            st, now = os.fstat(fd), os.stat(path)
            held = (st.st_dev, st.st_ino) == (now.st_dev, now.st_ino)
        except OSError:  # BlockingIOError: someone else holds it; FileNotFoundError: gone since
            held = False
        yield held
    finally:
        os.close(fd)


def dir_locked(path: Path) -> bool:
    """Whether some process (this one included) holds ``dir_lock`` on folder ``path``."""
    if fcntl is None:  # pragma: no cover  # Windows
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)  # releases the probe's own lock, never another holder's (flock is per open file)
    return False


def write_locked(path: Path) -> bool:
    """Whether some process (this one included) holds an exclusive ``file_lock`` on ``path``: a
    change to the task it guards is in progress. False if ``path`` can't be opened."""
    if fcntl is None:  # pragma: no cover  # Windows
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def fsync_dir(path: Path) -> None:
    """Make the creation, renaming or removal of entries in folder ``path`` durable (POSIX; a
    no-op where folders can't be opened, such as Windows)."""
    if not hasattr(os, "O_DIRECTORY"):  # pragma: no cover  # Windows
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_synced(fd: int, data: bytes) -> None:
    """Write ``data`` to the new file ``fd`` (closing it) and flush it to disk, so that once it is
    renamed or linked into place a power cut can't leave it empty or partly written."""
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _read_umask() -> int:
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


_UMASK = _read_umask()  # read once: setting it to read it isn't thread-safe


def mkstemp(path: Path) -> tuple[int, str]:
    """A new temporary file next to ``path`` (``.<name>.*.tmp``), open for writing, with the
    permissions an ordinary new file gets (``tempfile`` makes it 0600 whatever the umask, which
    would lock the group out of a shared workspace). Returns its descriptor and path."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    if hasattr(os, "fchmod"):  # pragma: no branch  # POSIX
        try:
            os.fchmod(fd, 0o666 & ~_UMASK)
        except BaseException:
            os.close(fd)
            os.unlink(tmp)
            raise
    return fd, tmp


def write_atomic(path: Path, data: bytes) -> None:
    """Write ``path`` so that readers see either nothing or all of ``data``, and the content is on
    disk before the name points at it. (The rename itself is durable after ``fsync_dir``.)"""
    fd, tmp = mkstemp(path)
    try:
        _write_synced(fd, data)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def create_exclusive(path: Path, data: bytes) -> bool:
    """Create ``path`` with all of ``data`` unless it already exists; returns whether it was
    created. Readers never see it partly written, and its content is on disk before it is linked
    into place. Raises ``OSError`` where hard links aren't supported (the file is written aside
    and linked into place)."""
    fd, tmp = mkstemp(path)
    try:
        _write_synced(fd, data)
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def create_lock_file(folder: Path) -> None:
    """Create the lock file of a task being built in ``folder``: from then on, locking the task
    never creates one (see ``file_lock``'s ``guard``)."""
    os.close(os.open(folder / ".lock", os.O_RDONLY | os.O_CREAT, 0o666))


def replace_reserved(build: Path, p: Path, tries: int = 3) -> None:
    """Move the finished task folder ``build`` onto its empty reserved folder ``p`` (POSIX
    replaces an empty folder). A lock file in ``p``, left by a lock on the deleted task of that
    name taken just as its folder was reserved (a lock is only created beside a task.json, so the
    window is tiny), is no part of anything: it is removed, and the move tried again."""
    for _ in range(tries - 1):
        try:
            os.replace(build, p)
            return
        except OSError as e:
            if e.errno not in (errno.ENOTEMPTY, errno.EEXIST) or [q.name for q in p.iterdir()] != [".lock"]:
                raise
            (p / ".lock").unlink(missing_ok=True)
    os.replace(build, p)


def move_back(dest: Path, src: Path) -> bool:
    """Move folder ``dest`` back to ``src``, a name it had just given up; returns whether it did.
    Another process may have reserved ``src`` (an empty folder) for a new task meanwhile, which a
    plain rename would replace (and whose build would then fail and remove what was moved there):
    the move only goes onto a folder reserved again by this caller."""
    try:
        src.mkdir()
    except FileExistsError:
        return False
    os.replace(dest, src)  # onto our own empty reservation (POSIX)
    return True


@functools.lru_cache(maxsize=64)
def folds_case(folder: Path) -> bool:
    """Whether the file system holding ``folder`` ignores case in names (macOS and Windows by
    default): whether ``folder`` is found under its name in capitals too. Found once per folder."""
    try:
        return os.path.samefile(folder, folder.with_name(folder.name.upper()))
    except OSError:
        return False


def spelt_as_listed(folder: Path, name: str) -> bool:
    """Whether entry ``name`` of ``folder``, if there is one, is spelt as ``name``. Where case is
    ignored, opening ``FOO`` would open ``foo``: a task folder would then be opened as a second
    task under another name (and a save would write that name into its task.json)."""
    if not folds_case(folder):
        return True
    try:
        return name in os.listdir(folder)
    except OSError:
        return True  # the open that follows reports it


def os_reason(e: Exception) -> str:
    """The message of ``e``: an OSError's description (with the file), not its repr."""
    if isinstance(e, OSError) and e.strerror:
        return f"{e.filename}: {e.strerror}" if e.filename else e.strerror
    return str(e)


def name_taken(folder: Path) -> exc.TaskExists:
    """Why a new task can't take the name of ``folder``, which exists: a task has it, or something
    that isn't one is in the way: a file, a link to nothing, a folder whose task.json is a link to
    nothing, a folder holding files but no task.json (see ``abandoned``), or an empty folder too
    new to be taken for a crash's leftover."""
    name = folder.name
    if folder.is_symlink() and not folder.exists():
        return exc.TaskExists(f"tasks/{name} is a link to something that isn't there, not a task, but takes its "
                              "name: remove it or put back what it links to", task=name)
    if folder.exists() and not folder.is_dir():
        return exc.TaskExists(f"tasks/{name} is a file, not a task, but takes its name: move it away", task=name)
    if (folder / "task.json").is_symlink() and not (folder / "task.json").exists():
        return exc.TaskExists(f"tasks/{name}/task.json is a link to something that isn't there, so tasks/{name} "
                              "isn't a task but takes its name: put back what it links to or move the folder "
                              "away", task=name)
    if folder.is_dir() and not (folder / "task.json").exists():
        if holds_files(folder):
            return exc.TaskExists(f"The folder tasks/{name} holds files but no task.json, so it isn't a task but "
                                  "takes its name (a partial restore or sync, say): put back its task.json (its "
                                  "history/ folder may keep earlier versions) or move the folder away", task=name)
        return exc.TaskExists(f"Task {name!r} is being made, or its empty folder tasks/{name} was left behind (a "
                              "folder left alone for a while is taken back): try again later, or remove the folder",
                              task=name)
    return exc.TaskExists(f"Task {name!r} already exists", task=name)


def holds_files(folder: Path) -> bool:
    """Whether ``folder`` holds anything but a task's ``.lock`` (true if it can't be listed)."""
    try:
        return any(entry.name != ".lock" for entry in os.scandir(folder))
    except OSError:
        return True


# Names of the hidden folders tasks are built in (``.tmp-``) and deleted from (``.trash-``): the
# only hidden folders in tasks/ a crash can leave behind.
LEFTOVER_PREFIXES = (".tmp-", ".trash-")


def abandoned(folder: Path, stale_seconds: float, locked: bool = False) -> bool:
    """Whether ``folder`` is a leftover of a crash: a hidden ``.tmp-``/``.trash-`` one (other
    hidden folders, like a ``.git``, never are), or empty but for a ``.lock`` and with no
    task.json, untouched for ``stale_seconds`` (so it isn't a folder just made, before its
    builder locked it) and not locked (``dir_lock``) by a create, duplicate or import still
    building it, however long that takes (unless ``locked``: the caller holds that lock itself).

    A crash leaves a task's name only as an empty folder (tasks are built in hidden ones and moved
    in whole), so a task folder holding files without task.json is no crash's: a partial restore or
    sync, say, whose ``history/`` may still keep the task. It is never taken for a leftover."""
    try:
        age = time.time() - folder.stat().st_mtime
    except FileNotFoundError:
        return False
    return (age > stale_seconds
            and (folder.name.startswith(LEFTOVER_PREFIXES)
                 or not (folder.name.startswith(".") or (folder / "task.json").exists() or holds_files(folder)))
            and (locked or not dir_locked(folder)))


def reclaim_leftovers(tasks: Path, stale_seconds: float, dry_run: bool = False) -> int:
    """``reclaim`` each crash's leftover in folder ``tasks`` (see ``abandoned``); returns how many
    went (with ``dry_run``, would go). A task folder without task.json that holds files is
    logged and left alone."""
    n = 0
    for p in tasks.iterdir() if tasks.is_dir() else []:
        hidden = p.name.startswith(LEFTOVER_PREFIXES)
        # Other hidden folders (a .git, say) are nobody's: never task folders, never leftovers.
        if not p.is_dir() or not (hidden or not (p.name.startswith(".") or (p / "task.json").exists())):
            continue
        if abandoned(p, stale_seconds) if dry_run else reclaim(p, stale_seconds):
            n += 1
        elif not hidden and holds_files(p):
            log.warning("Task folder %s has no task.json but holds files, so it is left alone: put back its "
                        "task.json (history/ may keep earlier versions) or remove the folder", p)
    return n


def reclaim(folder: Path, stale_seconds: float) -> bool:
    """Delete ``folder`` if it is a crash's leftover (see ``abandoned``); returns whether it went.

    Judged again while holding its lock (taken without waiting) and moved aside to a ``.trash-``
    name before it is removed, so a folder that another process took back and started building
    in meanwhile is never the one deleted."""
    if not abandoned(folder, stale_seconds):
        return False
    with claim_dir(folder) as held:
        if not held or not abandoned(folder, stale_seconds, locked=True):
            return False
        trash = folder.parent / f".trash-{uuid.uuid4().hex}"
        try:
            os.rename(folder, trash)
        except FileNotFoundError:  # pragma: no cover  # removed by a process not taking the lock
            return False
    shutil.rmtree(trash, ignore_errors=True)
    return True


# OSErrors about this process or system (out of file descriptors, memory), not the task's files.
_NOT_THE_TASKS = {errno.EMFILE, errno.ENFILE, errno.ENOMEM}


def unreadable_task(name: str, folder: Path, e: Exception) -> exc.TaskUnreadable:
    """Why task ``name`` (in ``folder``) can't be loaded, naming the file but not its folder
    ("task.json: Permission denied"): the message reaches API clients, who mustn't learn where
    the workspace is on the server: any other path within the workspace is cut to the part
    below it, and the folder itself named as "the task folder". The whole error is logged."""
    if isinstance(e, OSError) and e.errno in _NOT_THE_TASKS:  # nothing wrong with the task: raised as it is
        raise e
    log.warning("Task %r can't be loaded: %s", name, os_reason(e))
    if isinstance(e, OSError) and e.strerror:
        reason = f"{Path(os.fsdecode(e.filename)).name}: {e.strerror}" if e.filename else e.strerror
    else:
        reason = str(e)
        for p in dict.fromkeys([folder, folder.resolve()]):
            reason = cut_path(cut_path(reason, p, "the task folder"), p.parent.parent, "the workspace")
    return exc.TaskUnreadable(f"Task {name!r} can't be loaded: {reason}", task=name)


_AROUND_PATH = r"\s'\"`:,;=()\[\]{}<>."  # what can follow a path in a message


def cut_path(text: str, path: Path, name: str) -> str:
    """``text`` with each path below ``path`` cut to the part below it, and ``path`` itself (not
    a longer name it begins: ``/data`` leaves ``/database`` alone) as ``name``. The filesystem
    root reveals nothing, and is left as it is."""
    if path == Path(path.anchor):
        return text
    text = text.replace(f"{path}{os.sep}", "")
    return re.sub(re.escape(str(path)) + rf"(?![^{_AROUND_PATH}])", name, text)
