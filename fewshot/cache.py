"""SQLite cache of embeddings keyed by (embedder spec, content key).

Image keys are the example id (a hash of the file bytes); text keys are
``"text:" + string``. Switching a task's embedder therefore only re-embeds
images that the new model has not seen before.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .embedders import Vectors
from .fsutil import workspace_lock
from .images import CONVERSION_KEYS
from .views import crop_search, views

if TYPE_CHECKING:
    from .store import Task, Workspace

log = logging.getLogger(__name__)

BUSY_TIMEOUT = 30.0  # seconds to wait for another process's write to finish
WRITE_TRY = 0.05  # seconds one try of a write waits for the write lock, holding up this process's reads
# Suffix of the key a flip-averaged image embedding is cached under (as pipeline.FLIP_KEY, which
# writes them); pruning keeps every key of each image in use (see ``image_keys``).
FLIP_KEY = ":flip"
REGION_KEY = ":box="  # begins the suffix of the key of a highlighted region's embedding (see ``region_key``)


def region_key(region: Sequence[float]) -> str:
    """The suffix of the cache key of the embedding of an image's ``region`` (left, top, right,
    bottom), which goes before any of ``CONVERSION_KEYS`` and ``FLIP_KEY``."""
    return REGION_KEY + ",".join(f"{c:.4f}" for c in region)


def image_keys(image_id: str, regions: Iterable[Sequence[float]] = ()) -> tuple[str, ...]:
    """Every key an image's vectors may be cached under: its id, plus one of ``CONVERSION_KEYS``
    if its conversion to RGB has changed (see ``images.conversion_key``), each plus ``FLIP_KEY``
    too; the same for each of ``regions`` of it, with its ``region_key`` after the id."""
    return tuple(image_id + r + c + f for r in ("", *map(region_key, regions))
                 for c in ("", *CONVERSION_KEYS) for f in ("", FLIP_KEY))


def _inode(path: Path) -> int | None:
    try:
        return os.stat(path).st_ino
    except FileNotFoundError:
        return None


# SQLite's primary result codes for a file that isn't a sound database, for one another
# connection is writing, and for one this process can't write (or make).
_SQLITE_CORRUPT, _SQLITE_NOTADB = 11, 26
_SQLITE_BUSY, _SQLITE_LOCKED = 5, 6
_SQLITE_PERM, _SQLITE_READONLY, _SQLITE_CANTOPEN = 3, 8, 14
_SCHEMA = "CREATE TABLE IF NOT EXISTS emb (spec TEXT, key TEXT, vec BLOB, PRIMARY KEY (spec, key))"


def _code(e: sqlite3.Error) -> int | None:
    code = getattr(e, "sqlite_errorcode", None)
    return None if code is None else int(code) & 0xFF


def _damaged(e: sqlite3.DatabaseError) -> bool:
    """Whether ``e`` says the database file itself is damaged, rather than busy or unwritable."""
    return _code(e) in (_SQLITE_CORRUPT, _SQLITE_NOTADB)


def _busy(e: sqlite3.OperationalError) -> bool:
    """Whether ``e`` says another connection holds the database's write lock (past ``BUSY_TIMEOUT``)."""
    return _code(e) in (_SQLITE_BUSY, _SQLITE_LOCKED)


def _unwritable(e: OSError | sqlite3.OperationalError, path: Path) -> bool:
    """Whether ``e`` says the cache file ``path``, or its folder, can't be written (or made) by
    this process. SQLite's "can't open" says so too, but also for a folder at ``path`` or no file
    descriptors left: it counts only where the permissions say this user can't write there."""
    if isinstance(e, OSError):
        return e.errno in (errno.EACCES, errno.EPERM, errno.EROFS)
    code = _code(e)
    if code == _SQLITE_CANTOPEN:
        writable = os.access(path.parent, os.W_OK) and (not path.exists() or os.access(path, os.W_OK))
        return not writable and not path.is_dir()
    return code in (_SQLITE_PERM, _SQLITE_READONLY)


class EmbeddingCache:
    """Thread-safe embedding store; vectors are float32 blobs."""

    def __init__(self, path: Path, read_only: bool = False) -> None:
        """The cache in file ``path``, made if missing. ``read_only`` opens an existing file
        without writing anything to it or beside it, so it works where this user can't write
        (``put_many`` then writes nothing, and a pruning that deletes fails); ``FileNotFoundError``
        if it is missing. Opened without ``read_only`` where the file or its folder can't be
        written, it is opened so all the same (see ``_fall_back_to_read_only``)."""
        self.path = path
        self.read_only = read_only
        self._lock = threading.Lock()
        self._ino: int | None = None  # of the file the connection opened
        self._db: sqlite3.Connection | None = None  # None after ``_recover`` couldn't reopen it: see ``_conn``
        if read_only:
            self._db = self._open_read_only()
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._ino = _inode(path)
            try:
                self._db = self._open()
            except sqlite3.DatabaseError as e:
                if not _damaged(e):  # busy, full, unreadable: the file may be fine, and in use
                    raise
                # It is only a cache: move a damaged file aside (for inspection) and start afresh,
                # rather than leaving the server and CLI unable to start. Another process that found
                # the damage at the same time may have done so already: then its new cache stays.
                if _inode(path) == self._ino:
                    self._move_aside(e)
                self._db = self._open()
        except (OSError, sqlite3.OperationalError) as e:
            if not _unwritable(e, path):
                raise
            self._fall_back_to_read_only(e)

    def _fall_back_to_read_only(self, e: OSError | sqlite3.OperationalError) -> None:
        """Where the cache can't be written (a read-only workspace), read what it holds, if
        anything, and cache nothing new: predicting and serving work, only without new caching."""
        log.warning("Embedding cache %s can't be written (%s); using it read-only, so new embeddings "
                    "aren't cached", self.path, e)
        self.read_only = True
        try:
            self._db = self._open_read_only()
        except FileNotFoundError:  # no cache yet, and none can be made: an empty one in memory
            self._db = sqlite3.connect(":memory:", check_same_thread=False)
            self._conn.execute(_SCHEMA)

    def _open_read_only(self) -> sqlite3.Connection:
        uri = self.path.resolve().as_uri()
        if not self.path.is_file():
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(self.path))
        conn = sqlite3.connect(uri + "?mode=ro", uri=True, check_same_thread=False, timeout=BUSY_TIMEOUT)
        try:
            conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
            return conn
        except sqlite3.OperationalError:
            # A WAL database needs its -shm file to be read, made beside it if missing: where
            # that can't be written, nobody is writing the cache either, so read the file as it is.
            conn.close()
            return sqlite3.connect(uri + "?mode=ro&immutable=1", uri=True, check_same_thread=False)

    def _move_aside(self, e: sqlite3.DatabaseError) -> None:
        # Unique, so a second recovery never overwrites the damaged copy saved by the first.
        aside = self.path.with_name(f"{self.path.name}.corrupt-{int(time.time())}-{uuid.uuid4().hex[:8]}")
        log.warning("Embedding cache %s is unreadable (%s); moved it to %s and starting a new one", self.path, e, aside)
        for suffix in ("", "-wal", "-shm"):
            with contextlib.suppress(FileNotFoundError):
                os.replace(f"{self.path}{suffix}", f"{aside}{suffix}")

    def _recover(self, e: sqlite3.DatabaseError) -> None:
        """After ``e``, damage found in the open cache (a read or write reached a corrupt page),
        move the file aside and continue with a new one; raise ``e`` if it isn't damage. Another
        process that found it first may have done so already: then only reopen. Call holding
        ``_lock``."""
        if not _damaged(e) or self.read_only:  # read-only: nothing may be moved
            raise e
        self._conn.close()
        self._db = None  # if the new one can't be opened now (busy, say), the next use tries again
        if _inode(self.path) == self._ino:
            self._move_aside(e)
        self._db = self._open()

    @property
    def _conn(self) -> sqlite3.Connection:
        """The open connection; opened again if ``_recover`` closed it and couldn't open the new
        file (raising why, if it still can't), never a closed one. Use holding ``_lock``."""
        if self._db is None:
            self._db = self._open()
        return self._db

    def _open(self) -> sqlite3.Connection:
        # The server and CLI may share this file: wait up to BUSY_TIMEOUT for the other's write
        # instead of failing with "database is locked".
        conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=BUSY_TIMEOUT)
        try:
            # WAL: readers never block on a writer, and a writer blocks only other writers.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")  # durable enough for a cache, much faster
            conn.execute(_SCHEMA)
            conn.commit()
            self._ino = os.stat(self.path).st_ino
        except sqlite3.DatabaseError:
            conn.close()
            raise
        return conn

    def get_many(self, spec: str, keys: list[str]) -> dict[str, Vectors]:
        """Return the cached vectors among ``keys`` (missing keys are simply absent).

        A damaged cache file is moved aside and a new one started (see ``_recover``): every key
        is then missing."""
        found: dict[str, Vectors] = {}
        with self._lock:
            try:
                for i in range(0, len(keys), 500):
                    chunk = keys[i : i + 500]
                    q = f"SELECT key, vec FROM emb WHERE spec=? AND key IN ({','.join('?' * len(chunk))})"
                    for k, blob in self._conn.execute(q, [spec, *chunk]):
                        found[k] = np.frombuffer(blob, dtype=np.float32)
            except sqlite3.DatabaseError as e:
                self._recover(e)
                return {}
        return found

    def put_many(self, spec: str, items: dict[str, Vectors]) -> None:
        """Insert or replace vectors for ``spec`` (into a new cache file if the current one turns
        out to be damaged: see ``_recover``). Nothing is written to a read-only cache, or when
        another process holds the cache's write lock longer than ``BUSY_TIMEOUT``: that is
        logged, and the vectors simply aren't cached."""
        if not items or self.read_only:
            return
        rows = [(spec, k, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()]
        deadline = time.monotonic() + BUSY_TIMEOUT
        while True:
            # Each try waits for the write lock only WRITE_TRY seconds, holding ``_lock``: between
            # tries this process's reads (which never wait for a writer) go on.
            with self._lock:
                try:
                    try:
                        self._insert(rows)
                    except sqlite3.DatabaseError as e:
                        self._recover(e)
                        self._insert(rows)
                    return
                except sqlite3.OperationalError as e:
                    if not _busy(e):
                        raise
                    if time.monotonic() >= deadline:
                        # Another process (a vacuum, a long prune) has held the write lock past
                        # BUSY_TIMEOUT: the vectors are only a cache, so the request goes on without them.
                        log.warning("Embedding cache %s is busy (%s); %d vector(s) not cached",
                                    self.path, e, len(rows))
                        return
            time.sleep(WRITE_TRY)

    def _insert(self, rows: list[tuple[str, str, bytes]]) -> None:
        conn = self._conn
        conn.execute(f"PRAGMA busy_timeout = {int(WRITE_TRY * 1000)}")
        try:
            conn.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?, ?)", rows)
            conn.commit()
        except sqlite3.DatabaseError:
            conn.rollback()
            raise
        finally:
            conn.execute(f"PRAGMA busy_timeout = {int(BUSY_TIMEOUT * 1000)}")  # other uses wait as long as before

    def stats(self) -> list[tuple[str, int, int]]:
        """``(namespace, rows, bytes of vectors)`` per namespace, largest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT spec, COUNT(*), SUM(LENGTH(vec)) FROM emb GROUP BY spec ORDER BY 3 DESC").fetchall()
        return [(ns, n, size or 0) for ns, n, size in rows]

    def prune(self, keep: set[str], dry_run: bool = False) -> int:
        """Delete image vectors whose key isn't in ``keep`` (text vectors are kept); returns how
        many rows were (or, with ``dry_run``, would be) deleted. SQLite reuses the space they took;
        ``vacuum`` gives it back to the file system."""
        with self._lock:
            self._conn.execute("CREATE TEMP TABLE IF NOT EXISTS keep (key TEXT PRIMARY KEY)")
            self._conn.execute("DELETE FROM keep")
            self._conn.executemany("INSERT OR IGNORE INTO keep VALUES (?)", [(k,) for k in keep])
            where = "key NOT LIKE 'text:%' AND key NOT IN (SELECT key FROM keep)"
            if dry_run:
                n: int = self._conn.execute(f"SELECT COUNT(*) FROM emb WHERE {where}").fetchone()[0]
            else:
                n = self._conn.execute(f"DELETE FROM emb WHERE {where}").rowcount
            self._conn.execute("DROP TABLE keep")
            self._conn.commit()
        return n

    def vacuum(self) -> None:
        """Rewrite the cache file without its free space. This can take a while for a large cache,
        and other processes can't write to it meanwhile (they wait up to ``BUSY_TIMEOUT``)."""
        with self._lock:
            self._conn.execute("VACUUM")


def _hold_every_task(ws: Workspace, locks: contextlib.ExitStack,
                     waiting: Callable[[], None] | None = None, dry_run: bool = False) -> list[Task]:
    """Every task of ``ws``, all held still until ``locks`` closes: by the workspace lock, which
    every change, create, rename and delete holds shared (``fsutil.workspace_lock``), taken here
    exclusively, so one open file holds any number of tasks; ``waiting`` is called if that takes a
    while (changes in progress finish first, and those that come after wait). A ``dry_run``
    creates no file for it (see ``workspace_lock``). Raises ``ValueError`` naming the tasks that
    can't be read."""
    try:
        locks.enter_context(workspace_lock(ws.root / "tasks", waiting=waiting, create=not dry_run))
    except FileNotFoundError:  # no tasks folder: a workspace not made yet, with no tasks
        return []
    tasks, unreadable = [], []
    for p in ws.task_folders():
        if not (p / "task.json").exists():  # no task (see ``Workspace.gc``)
            continue
        try:
            tasks.append(ws.get(p.name))
        except KeyError:  # unreadable (only a process not taking the lock could have deleted it)
            unreadable.append(p.name)
    if unreadable:
        raise ValueError(f"Can't read task(s) {', '.join(unreadable)}; fix or remove them before pruning")
    return tasks


def prune_unused(ws: Workspace, dry_run: bool = False, vacuum: bool = False,
                 waiting: Callable[[], None] | None = None) -> tuple[int, int]:
    """Delete the vectors in ``ws``'s cache that no task uses: neither its examples and inbox nor
    the images undo or redo may bring back (text vectors are kept). Unless ``dry_run``, stored
    images no task links to go too. Returns how many vectors were (or, with ``dry_run``, would be)
    deleted, and how many stored images. ``vacuum`` then gives the freed space back to the file
    system, which rewrites the whole cache and keeps other writers waiting; without it SQLite
    reuses the space.

    Every task is held still (see ``_hold_every_task``) while the vectors to keep are worked out
    and the others deleted, so an image added meanwhile can't lose its vector, and no task is
    renamed, made or deleted meanwhile: changes wait until then, reads don't. Before that it waits
    for the changes in progress, holding up new ones for ``fsutil.TURNSTILE_SECONDS`` at a time,
    longer if it has to wait long (see ``workspace_lock``), and for any other prune to finish;
    ``waiting`` is called if that takes a second or more. Raises ``ValueError`` if a task can't be
    read, since its vectors would be lost."""
    try:  # a dry run writes nothing, so it works where this user can't write
        cache = EmbeddingCache(ws.cache_path, read_only=dry_run)
    except FileNotFoundError:  # nothing cached yet
        with contextlib.ExitStack() as locks:  # still refuses unreadable tasks
            _hold_every_task(ws, locks, waiting, dry_run)
        return 0, 0
    with contextlib.ExitStack() as locks:
        tasks = _hold_every_task(ws, locks, waiting, dry_run)
        ids = {e.id for t in tasks for e in [*t.config.examples, *t.config.inbox]}
        ids |= {f.split("/", 1)[1].rsplit(".", 1)[0] for t in tasks for f in t.kept_files()}
        keep = {k for i in ids for k in image_keys(i)}
        keep |= {k for t in tasks for e in t.config.examples if e.region for k in image_keys(e.id, [e.region])}
        # With crop search, the views of the examples (evaluation predicts them) and inbox images.
        keep |= {k for t in tasks if crop_search(t.config) != "off"
                 for x in [*t.config.examples, *t.config.inbox] for k in image_keys(x.id, views(t.config.embedder)[1:])}
        n = cache.prune(keep, dry_run=dry_run)
    if dry_run:
        return n, 0
    if vacuum:
        cache.vacuum()
    return n, ws.gc_blobs()
