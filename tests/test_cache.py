"""EmbeddingCache: SQLite persistence of vectors per (spec, key)."""

import errno
import os
import resource
import sqlite3
import threading
import time

import numpy as np
import pytest

import fewshot.cache
from fewshot import fsutil, store
from fewshot.cache import EmbeddingCache, prune_unused
from fewshot.store import Workspace
from tests.conftest import two_each

pytestmark = pytest.mark.posix_fs  # also run on macOS: see .github/workflows/ci.yml


def _rows(path):
    with sqlite3.connect(str(path)) as conn:
        return conn.execute("SELECT spec, key FROM emb ORDER BY spec, key").fetchall()


def test_creates_parent_folder_and_round_trips(tmp_path):
    """Vectors come back as float32 with the same values; unknown keys are absent."""
    path = tmp_path / "deep" / "dir" / "cache.sqlite"
    c = EmbeddingCache(path)
    assert path.exists()
    c.put_many("s", {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([0.5, 0.25], np.float64)})
    got = c.get_many("s", ["a", "b", "missing"])
    assert set(got) == {"a", "b"}
    assert got["a"].dtype == np.float32
    assert got["a"].tolist() == [1.0, 2.0, 3.0]
    assert got["b"].tolist() == [0.5, 0.25]


def test_specs_are_separate_and_put_replaces(tmp_path):
    """The same key under two specs holds two vectors; re-putting overwrites."""
    c = EmbeddingCache(tmp_path / "c.sqlite")
    c.put_many("s1", {"k": np.ones(2, np.float32)})
    c.put_many("s2", {"k": np.zeros(2, np.float32)})
    c.put_many("s1", {"k": np.full(2, 7.0, np.float32)})
    assert c.get_many("s1", ["k"])["k"].tolist() == [7.0, 7.0]
    assert c.get_many("s2", ["k"])["k"].tolist() == [0.0, 0.0]
    assert not c.get_many("s3", ["k"])


def test_empty_inputs(tmp_path):
    """No keys returns nothing; putting nothing writes nothing."""
    path = tmp_path / "c.sqlite"
    c = EmbeddingCache(path)
    c.put_many("s", {})
    assert not _rows(path)
    assert not c.get_many("s", [])


def test_lookup_of_more_keys_than_one_query_chunk(tmp_path):
    """Lookups beyond the 500-parameter chunk size find keys in every chunk."""
    c = EmbeddingCache(tmp_path / "c.sqlite")
    keys = [f"k{i}" for i in range(1203)]
    c.put_many("s", {k: np.array([float(i)]) for i, k in enumerate(keys) if i % 2 == 0})
    got = c.get_many("s", keys)
    assert len(got) == 602
    assert got["k0"].tolist() == [0.0]
    assert got["k600"].tolist() == [600.0]
    assert got["k1202"].tolist() == [1202.0]
    assert "k1" not in got


def test_persists_across_instances(tmp_path):
    """A second cache on the same file sees what the first wrote."""
    path = tmp_path / "c.sqlite"
    EmbeddingCache(path).put_many("s", {"k": np.array([4.0])})
    assert EmbeddingCache(path).get_many("s", ["k"])["k"].tolist() == [4.0]
    assert _rows(path) == [("s", "k")]


def test_wal_mode_and_busy_timeout(tmp_path):
    """The cache uses WAL journaling so the server and CLI can share it."""
    c = EmbeddingCache(tmp_path / "c.sqlite")
    with sqlite3.connect(str(c.path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_stats_and_prune(tmp_path):
    """prune drops image vectors not in ``keep`` (texts stay); stats sums per namespace."""
    c = EmbeddingCache(tmp_path / "c.sqlite")
    c.put_many("s1", {"keep": np.ones(4, np.float32), "old": np.ones(4, np.float32), "text:x": np.ones(4, np.float32)})
    c.put_many("s2", {"old2": np.ones(2, np.float32)})
    assert c.stats() == [("s1", 3, 48), ("s2", 1, 8)]
    assert c.prune({"keep"}, dry_run=True) == 2
    assert len(_rows(c.path)) == 4
    assert c.prune({"keep"}) == 2
    assert _rows(c.path) == [("s1", "keep"), ("s1", "text:x")]
    assert c.prune({"keep"}) == 0


# ---- damaged and busy caches ---------------------------------------------
def test_corrupt_cache_is_moved_aside(tmp_path, caplog):
    """A damaged cache file is renamed (with its WAL files) and a new cache started."""
    path = tmp_path / "cache.sqlite"
    path.write_bytes(b"this is not a database" * 100)
    (tmp_path / "cache.sqlite-wal").write_bytes(b"junk")
    cache = EmbeddingCache(path)
    cache.put_many("s", {"k": np.ones(3, np.float32)})
    assert set(cache.get_many("s", ["k"])) == {"k"}
    names = sorted(p.name for p in tmp_path.iterdir())
    assert any(n.startswith("cache.sqlite.corrupt-") and not n.endswith(("-wal", "-shm")) for n in names)
    assert "unreadable" in caplog.text


def test_busy_cache_is_not_moved_aside(tmp_path, monkeypatch):
    """A cache that is only locked or unwritable is reported, never mistaken for a damaged one."""
    path = tmp_path / "cache.sqlite"
    EmbeddingCache(path).put_many("s", {"k": np.ones(3, np.float32)})

    def locked(_self):
        e = sqlite3.OperationalError("database is locked")
        e.sqlite_errorcode = 5  # SQLITE_BUSY
        raise e

    monkeypatch.setattr(EmbeddingCache, "_open", locked)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        EmbeddingCache(path)
    assert not [p for p in tmp_path.iterdir() if "corrupt" in p.name]


def test_a_write_kept_waiting_too_long_is_skipped(tmp_path, monkeypatch, caplog):
    """If another process holds the write lock past BUSY_TIMEOUT (a vacuum, a long prune), the
    vectors simply aren't cached: the request that computed them isn't failed. Other errors
    still raise."""
    monkeypatch.setattr(fewshot.cache, "BUSY_TIMEOUT", 0.1)
    path = tmp_path / "cache.sqlite"
    cache = EmbeddingCache(path)
    other = sqlite3.connect(str(path))
    other.execute("BEGIN IMMEDIATE")
    other.execute("DELETE FROM emb")
    cache.put_many("s", {"k": np.ones(3, np.float32)})
    assert "is busy" in caplog.text
    assert "1 vector(s) not cached" in caplog.text
    other.rollback()
    assert not cache.get_many("s", ["k"])
    cache.put_many("s", {"k": np.ones(3, np.float32)})
    assert set(cache.get_many("s", ["k"])) == {"k"}

    def full(_rows):
        e = sqlite3.OperationalError("database or disk is full")
        e.sqlite_errorcode = 13  # SQLITE_FULL
        raise e

    monkeypatch.setattr(cache, "_insert", full)
    with pytest.raises(sqlite3.OperationalError, match="full"):
        cache.put_many("s", {"j": np.ones(3, np.float32)})


@pytest.mark.parametrize("case", ["file", "folder", "missing", "missing-folder"])
def test_an_unwritable_cache_is_used_read_only(tmp_path, case, caplog):
    """Where the cache (a read-only file, or one in a read-only folder) can't be written, or
    made, it is opened read-only instead of failing: what it holds is read, and nothing new is
    cached."""
    folder = tmp_path / "ws"
    path = folder / ("sub/cache.sqlite" if case == "missing-folder" else "cache.sqlite")
    if case in ("file", "folder"):
        writer = EmbeddingCache(path)
        writer.put_many("s", {"a": np.ones(3, np.float32)})
        writer._conn.close()  # pylint: disable=protected-access
    else:
        folder.mkdir()
    if case == "file":
        path.chmod(0o444)
    folder.chmod(0o555)
    try:
        cache = EmbeddingCache(path)
        assert cache.read_only
        assert "can't be written" in caplog.text
        cache.put_many("s", {"b": np.ones(3, np.float32)})
        want = set() if case.startswith("missing") else {"a"}
        assert set(cache.get_many("s", ["a", "b"])) == want
        assert cache.stats() == ([("s", 1, 12)] if want else [])
    finally:
        folder.chmod(0o755)
        if case == "file":
            path.chmod(0o644)
    assert not path.exists() or _rows(path) == [("s", "a")]


def test_an_unexpected_error_opening_the_cache_is_raised(tmp_path, monkeypatch):
    """Only an unwritable cache is opened read-only: another failure to open it is raised."""
    def failing(*_args, **_kw):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr("pathlib.Path.mkdir", failing)
    with pytest.raises(OSError, match="I/O error"):
        EmbeddingCache(tmp_path / "x" / "cache.sqlite")


def test_a_cache_that_cant_be_opened_for_another_reason_is_raised(tmp_path, monkeypatch):
    """SQLite's "unable to open" counts as unwritable only where the permissions say so: a folder
    at the cache's path, or no file descriptors left, is raised, not taken for a read-only
    workspace (whose cache would be empty in memory, unknown to the user)."""
    path = tmp_path / "cache.sqlite"
    path.mkdir()
    with pytest.raises(sqlite3.OperationalError):
        EmbeddingCache(path)
    path.rmdir()

    def no_fds(_self):
        e = sqlite3.OperationalError("unable to open database file")
        e.sqlite_errorcode = 14  # SQLITE_CANTOPEN, as when out of file descriptors
        raise e

    monkeypatch.setattr(EmbeddingCache, "_open", no_fds)
    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        EmbeddingCache(path)


def test_a_write_waiting_for_the_lock_does_not_hold_up_reads(tmp_path, monkeypatch):
    """While a write waits for another process's write lock, this process's lookups go on (they
    don't wait for it behind the cache's own lock); the write is made once the lock is free."""
    monkeypatch.setattr(fewshot.cache, "BUSY_TIMEOUT", 5.0)
    path = tmp_path / "cache.sqlite"
    cache = EmbeddingCache(path)
    cache.put_many("s", {"old": np.ones(3, np.float32)})
    other = sqlite3.connect(str(path))
    other.execute("BEGIN IMMEDIATE")
    writer = threading.Thread(target=cache.put_many, args=("s", {"k": np.ones(3, np.float32)}))
    writer.start()
    try:
        time.sleep(0.2)  # the write is waiting
        assert writer.is_alive()
        start = time.monotonic()
        assert set(cache.get_many("s", ["old", "k"])) == {"old"}
        assert time.monotonic() - start < 1.0
    finally:
        other.rollback()
        writer.join(5)
    assert set(cache.get_many("s", ["old", "k"])) == {"old", "k"}


def test_a_cache_recovery_that_cant_reopen_tries_again_next_time(tmp_path, monkeypatch, caplog):
    """If the new cache can't be opened after damage was moved aside (another process holds it
    past BUSY_TIMEOUT), that write isn't cached or that lookup fails, and the next use opens it:
    never a closed connection."""
    monkeypatch.setattr(fewshot.cache, "BUSY_TIMEOUT", 0)  # the write isn't tried again
    path = tmp_path / "cache.sqlite"
    cache = EmbeddingCache(path)
    opened = EmbeddingCache._open  # pylint: disable=protected-access

    def busy_once(_self):
        monkeypatch.setattr(EmbeddingCache, "_open", opened)
        e = sqlite3.OperationalError("database is locked")
        e.sqlite_errorcode = 5  # SQLITE_BUSY
        raise e

    for use in ("put", "get"):
        _break(cache, 11)
        monkeypatch.setattr(EmbeddingCache, "_open", busy_once)
        if use == "put":
            cache.put_many("s", {"k": np.ones(3, np.float32)})
            assert "is busy" in caplog.text
        else:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                cache.get_many("s", ["k"])
        cache.put_many("s", {"j": np.ones(3, np.float32)})
        assert set(cache.get_many("s", ["j", "k"])) == {"j"}


def _corrupt_middle(path):
    """Overwrite the middle of a checkpointed cache file with junk (pages the header doesn't cover)."""
    size = path.stat().st_size
    with open(path, "r+b") as f:
        f.seek(size // 2)
        f.write(b"\xa5" * (64 * 1024))


def test_damage_found_after_opening_is_a_miss_and_a_new_cache(tmp_path, caplog):
    """Corruption that a read reaches only later (the file opened fine) makes the lookup a miss,
    moves the file aside once and starts a new cache, instead of failing every lookup from then on."""
    path = tmp_path / "cache.sqlite"
    cache = EmbeddingCache(path)
    keys = [f"k{i}" for i in range(2000)]
    cache.put_many("s", {k: np.ones(256, np.float32) for k in keys})
    cache._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # pylint: disable=protected-access
    _corrupt_middle(path)
    damaged = EmbeddingCache(path)  # opens fine: the header is intact
    assert not damaged.get_many("s", keys)
    assert len([p for p in tmp_path.glob("cache.sqlite.corrupt-*") if not p.name.endswith(("-wal", "-shm"))]) == 1
    assert "unreadable" in caplog.text
    damaged.put_many("s", {"k0": np.ones(256, np.float32)})
    assert set(damaged.get_many("s", keys)) == {"k0"}


class _Failing:  # pylint: disable=too-few-public-methods
    """A connection whose queries fail with SQLite result ``code`` (11: corrupt; 5: busy)."""

    def __init__(self, conn, code):
        self.conn, self.code = conn, code

    def _fail(self, *_args):
        e = sqlite3.DatabaseError("database disk image is malformed")
        e.sqlite_errorcode = self.code
        raise e

    execute = executemany = _fail

    def __getattr__(self, name):
        return getattr(self.conn, name)


def _break(cache, code):
    """Make ``cache``'s queries fail with SQLite result ``code``."""
    cache.__dict__["_db"] = _Failing(cache.__dict__["_db"], code)


def test_damage_found_by_a_write_moves_the_cache_aside_and_keeps_the_vectors(tmp_path):
    """A write that finds the file damaged goes into the new cache; a busy one is raised as before."""
    path = tmp_path / "cache.sqlite"
    cache = EmbeddingCache(path)
    _break(cache, 11)
    cache.put_many("s", {"k": np.ones(3, np.float32)})
    assert set(EmbeddingCache(path).get_many("s", ["k"])) == {"k"}
    assert [p for p in tmp_path.iterdir() if p.name.startswith("cache.sqlite.corrupt-")]
    _break(cache, 5)
    with pytest.raises(sqlite3.DatabaseError):
        cache.get_many("s", ["k"])
    with pytest.raises(sqlite3.DatabaseError):
        cache.put_many("s", {"k": np.ones(3, np.float32)})


def test_damage_another_process_dealt_with_only_reopens(tmp_path):
    """If the damaged file was already replaced (or removed) by another process, the new cache
    there is opened, not moved aside too."""
    path = tmp_path / "cache.sqlite"
    cache = EmbeddingCache(path)
    path.rename(tmp_path / "moved-by-other")
    EmbeddingCache(path).put_many("s", {"k": np.ones(3, np.float32)})
    _break(cache, 11)
    assert not cache.get_many("s", ["k"])  # this lookup misses ...
    assert set(cache.get_many("s", ["k"])) == {"k"}  # ... then the other's cache is used
    assert not [p for p in tmp_path.iterdir() if "corrupt" in p.name]
    path.unlink()
    _break(cache, 26)
    assert not cache.get_many("s", ["k"])
    assert path.exists()


# ---- pruning -------------------------------------------------------------
def test_prune_cache_holds_every_task_still(ws, monkeypatch):
    """Pruning decides what to keep and deletes the rest holding the workspace lock exclusively:
    changes, creates, renames and deletes (in any process) wait, reads don't."""
    t = two_each(ws)
    other = Workspace(ws.root)  # stands in for another process
    seen: list[object] = []
    done: list[object] = []
    real = EmbeddingCache.prune

    def prune(self, keep, dry_run=False):
        """Start a change, a create, a rename and a delete from "another process", and a read."""
        with t.locked():  # reads get in
            seen.append("read")
        jobs = [lambda: other.get("t").upsert_class("x"), lambda: other.create("u"),
                lambda: other.rename("v", "w"), lambda: other.delete("d")]
        threads = [threading.Thread(target=lambda j=j: done.append(j())) for j in jobs]
        for th in threads:
            th.start()
        for th in threads:
            th.join(0.3)
        seen.append(len(done))
        return real(self, keep, dry_run)

    ws.create("v")
    ws.create("d")
    monkeypatch.setattr(EmbeddingCache, "prune", prune)
    assert prune_unused(ws) == (0, 0)
    assert seen == ["read", 0]
    for _ in range(50):
        if len(done) == 4:
            break
        time.sleep(0.1)
    assert len(done) == 4
    assert sorted(p.name for p in ws.task_folders()) == ["t", "u", "w"]
    assert "x" in Workspace(ws.root).get("t").class_names()


def test_prune_is_not_starved_by_a_stream_of_changes(ws, monkeypatch):
    """flock grants new shared locks while an exclusive one waits; changes that start after a
    prune began waiting still wait for it, and the prune says it is waiting. A change made while
    holding a task's lock (a duplicate reads its source held still) gets in: the change the prune
    waits for may wait for that lock."""
    t = two_each(ws)
    other = Workspace(ws.root)  # stands in for another process
    monkeypatch.setattr(fsutil, "WAIT_NOTICE_SECONDS", 0.1)
    monkeypatch.setattr(fsutil, "TURNSTILE_SECONDS", 30)
    order: list[str] = []
    waited = threading.Event()
    hold = fewshot.cache._hold_every_task  # pylint: disable=protected-access

    def holding(*args, **kw):  # noted while the prune holds the lock: once it lets go, x may come first
        tasks = hold(*args, **kw)
        order.append("holding")
        return tasks

    monkeypatch.setattr(fewshot.cache, "_hold_every_task", holding)
    with fsutil.workspace_lock(ws.root / "tasks", shared=True):  # a change in progress
        pruning = threading.Thread(target=lambda: order.append(f"pruned {prune_unused(ws, waiting=waited.set)}"))
        pruning.start()
        assert waited.wait(5)
        later = threading.Thread(target=lambda: order.append(other.get("t").upsert_class("x").name))
        later.start()
        later.join(0.3)
        assert later.is_alive()  # waits at the turnstile, not let past the waiting prune

        def duplicating():  # a change holding a task's lock isn't kept waiting
            with t.locked(), fsutil.workspace_lock(ws.root / "tasks", shared=True):
                order.append("nested")

        nested = threading.Thread(target=duplicating)
        nested.start()
        nested.join(5)
        assert not nested.is_alive()
    pruning.join(5)
    later.join(5)
    order.remove("pruned (0, 0)")  # appended once the prune is done, maybe after x
    assert order == ["nested", "holding", "x"]


def test_a_slow_change_holds_up_other_changes_only_briefly(ws, monkeypatch):
    """A prune waiting for a slow change keeps each change that comes after it waiting for no
    longer than ``TURNSTILE_SECONDS``, then lets it through and waits again, for as long as
    ``TURNSTILE_PATIENCE_SECONDS``: it says once that it is waiting, and prunes when the slow
    change is done."""
    two_each(ws)
    ws.create("u", embedder="fake:color")
    other = Workspace(ws.root)  # stands in for another process
    monkeypatch.setattr(fsutil, "WAIT_NOTICE_SECONDS", 0.1)
    monkeypatch.setattr(fsutil, "TURNSTILE_SECONDS", 0.2)
    order: list[str] = []
    waited: list[bool] = []
    waits: list[float] = []

    def prune():
        order.append(f"pruned {prune_unused(ws, waiting=lambda: waited.append(True))}")

    with fsutil.workspace_lock(ws.root / "tasks", shared=True):  # a slow change in progress
        pruning = threading.Thread(target=prune)
        pruning.start()
        time.sleep(0.15)
        for i, name in enumerate("tuttut"):  # each gets through within the bound
            start = time.monotonic()
            later = threading.Thread(target=lambda n=name, c=f"c{i}": order.append(other.get(n).upsert_class(c).name))
            later.start()
            later.join(5)
            waits.append(time.monotonic() - start)
            assert not later.is_alive()
            time.sleep(0.1)  # the next comes in a later wait
        assert pruning.is_alive()
    pruning.join(5)
    assert order == [f"c{i}" for i in range(6)] + ["pruned (0, 0)"]
    assert waited == [True]
    assert max(waits) < 0.2 + 0.25  # the waits don't grow before the prune has waited long


def _overlapping_changes(ws, hold, stop):
    """Two "processes" each making a change that holds the workspace lock ``hold`` seconds, again
    and again, half a change apart, so one is always in progress; returns their threads and the
    longest any of them waited to get in."""
    waits = [0.0]

    def changing(delay):
        time.sleep(delay)
        while not stop.is_set():
            start = time.monotonic()
            with fsutil.workspace_lock(ws.root / "tasks", shared=True):
                waits[0] = max(waits[0], time.monotonic() - start)
                time.sleep(hold)

    threads = [threading.Thread(target=changing, args=(i * hold / 2,)) for i in range(2)]
    for th in threads:
        th.start()
    time.sleep(hold * 0.75)  # both are in
    return threads, waits


def test_overlapping_slow_changes_cannot_starve_a_prune(ws, monkeypatch):
    """Changes each longer than the turnstile's first wait, always one in progress, would keep a
    prune waiting for ever were the waits all as long: once the prune has waited
    ``TURNSTILE_PATIENCE_SECONDS`` they double until one outlasts a change, and no change waits
    longer than the wait it came in. (The defaults, scaled down to be quick.)"""
    two_each(ws)
    scale = 0.1
    turnstile, longest = fsutil.TURNSTILE_SECONDS * scale, fsutil.TURNSTILE_MAX_SECONDS * scale
    patience = fsutil.TURNSTILE_PATIENCE_SECONDS * scale
    monkeypatch.setattr(fsutil, "TURNSTILE_SECONDS", turnstile)
    monkeypatch.setattr(fsutil, "TURNSTILE_PATIENCE_SECONDS", patience)
    monkeypatch.setattr(fsutil, "TURNSTILE_MAX_SECONDS", longest)
    monkeypatch.setattr(fsutil, "_TURNSTILE_GAP", fsutil._TURNSTILE_GAP * scale)  # pylint: disable=protected-access
    hold = turnstile * 1.5
    stop = threading.Event()
    threads, waits = _overlapping_changes(ws, hold, stop)
    start = time.monotonic()
    done: list[tuple[int, int]] = []
    pruning = threading.Thread(target=lambda: done.append(prune_unused(ws)))
    pruning.start()
    pruning.join(patience + 10 * turnstile)
    stop.set()
    for th in [pruning, *threads]:
        th.join(10)
    assert done == [(0, 0)]
    assert time.monotonic() - start < patience + 2 * turnstile + 2 * hold + 1  # a doubled wait outlasts a change
    assert waits[0] < 2 * turnstile + 0.5  # a change waits at most the wait it comes in


def test_concurrent_prunes_take_turns(ws, monkeypatch):
    """A prune first waits its turn behind any other prune, on a lock file beside the tasks folder
    (not a task), without holding up changes meanwhile; then it prunes."""
    two_each(ws)
    monkeypatch.setattr(fsutil, "WAIT_NOTICE_SECONDS", 0.1)
    waited = threading.Event()
    done: list[tuple[int, int]] = []
    with fsutil.file_lock(ws.root / fsutil.PRUNE_QUEUE):  # another prune's turn
        pruning = threading.Thread(target=lambda: done.append(prune_unused(ws, waiting=waited.set)))
        pruning.start()
        assert waited.wait(5)
        assert not done
        start = time.monotonic()
        Workspace(ws.root).get("t").upsert_class("x")  # changes aren't held up by it
        assert time.monotonic() - start < 0.5
    pruning.join(5)
    assert done == [(0, 0)]
    assert sorted(p.name for p in ws.task_folders()) == ["t"]


def test_a_dry_run_makes_no_prune_queue(ws, monkeypatch):
    """A dry run writes nothing, not even the prune queue's lock file; one already there it waits
    its turn on all the same."""
    two_each(ws)
    queue = ws.root / fsutil.PRUNE_QUEUE
    assert prune_unused(ws, dry_run=True) == (0, 0)
    assert not queue.exists()
    assert prune_unused(ws) == (0, 0)
    assert queue.exists()
    monkeypatch.setattr(fsutil, "WAIT_NOTICE_SECONDS", 0.1)
    waited = threading.Event()
    done: list[tuple[int, int]] = []
    with fsutil.file_lock(queue):  # another prune's turn
        pruning = threading.Thread(target=lambda: done.append(prune_unused(ws, dry_run=True, waiting=waited.set)))
        pruning.start()
        assert waited.wait(5)
        assert not done
    pruning.join(5)
    assert done == [(0, 0)]


def test_prune_needs_no_turnstile_it_cannot_open(ws, monkeypatch):
    """A workspace folder this user can't open has no turnstile, nor a prune queue; locking goes on
    without them."""
    two_each(ws)
    real = os.open

    def no_root(path, *args, **kw):
        if os.fspath(path) in (os.fspath(ws.root), os.fspath(ws.root / fsutil.PRUNE_QUEUE)):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *args, **kw)

    monkeypatch.setattr(os, "open", no_root)
    assert prune_unused(ws, waiting=lambda: pytest.fail("nothing to wait for")) == (0, 0)
    ws.get("t").upsert_class("x")


def test_prune_holds_any_number_of_tasks_with_one_file(ws):
    """Holding every task still takes one open file, not one per task: a workspace of more tasks
    than the process may open files prunes all the same."""
    for i in range(40):
        ws.create(f"t{i:02d}")
    EmbeddingCache(ws.cache_path).put_many("x", {"gone": np.ones(1, np.float32)})
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    opened = len(os.listdir("/dev/fd")) if os.path.isdir("/dev/fd") else 0
    resource.setrlimit(resource.RLIMIT_NOFILE, (opened + 30, hard))
    try:
        assert prune_unused(Workspace(ws.root)) == (1, 0)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_prune_without_a_tasks_folder(tmp_path):
    """A workspace not made yet has no tasks: all its cached image vectors go."""
    ws = Workspace(tmp_path / "ws", create=False)
    EmbeddingCache(ws.cache_path).put_many("x", {"gone": np.ones(1, np.float32)})
    assert prune_unused(ws) == (1, 0)


def test_running_out_of_files_is_no_unreadable_task(ws, monkeypatch):
    """A task that can't be loaded because this process has run out of open files (or memory) is
    no damaged task: the OSError is raised as it is, not as "fix or remove" the task."""
    ws.create("t")
    fresh = Workspace(ws.root)

    def no_files(path):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(store, "_read_config", no_files)
    with pytest.raises(OSError, match="Too many open files") as e:
        prune_unused(fresh)
    assert not isinstance(e.value, KeyError)
    t = ws.get("t")
    (t.path / "task.json").touch()  # changed since: the cached task re-reads it
    os.utime(t.path / "task.json", ns=(1, 1))
    with pytest.raises(OSError, match="Too many open files") as e:
        ws.get("t")
    assert not isinstance(e.value, KeyError)


def test_prune_cache_vacuums_only_when_asked(ws, monkeypatch):
    """VACUUM, which blocks other writers, runs only with vacuum=True."""
    two_each(ws)
    cache = EmbeddingCache(ws.cache_path)
    cache.put_many("fake:color", {"gone": np.array([1.0, 0.0, 0.0], np.float32)})
    vacuums: list[int] = []
    monkeypatch.setattr(EmbeddingCache, "vacuum", lambda self: vacuums.append(1))
    assert prune_unused(ws, dry_run=True) == (1, 0)
    assert prune_unused(ws, ) == (1, 0)
    assert not vacuums
    cache.put_many("fake:color", {"gone": np.array([1.0, 0.0, 0.0], np.float32)})
    monkeypatch.undo()
    assert prune_unused(ws, vacuum=True) == (1, 0)
    with sqlite3.connect(ws.cache_path) as db:
        assert db.execute("SELECT COUNT(*) FROM emb WHERE key='gone'").fetchone() == (0,)


def test_prune_skips_folders_without_a_task(ws):
    """A folder without task.json is no task, not an unreadable one."""
    ws.create("a")
    (ws.root / "tasks" / "empty").mkdir()
    assert prune_unused(ws) == (0, 0)


# ---- read-only use and concurrent recovery ---------------------------------
def test_a_read_only_cache_is_read_without_writing(tmp_path):
    """A cache opened read-only needs no write access to the file or its folder, even with its
    WAL side files gone (as after the last writer closed it); it never moves a damaged file."""
    path = tmp_path / "c" / "cache.sqlite"
    writer = EmbeddingCache(path)
    writer.put_many("s", {"a": np.ones(3, np.float32), "b": np.ones(3, np.float32)})
    writer._conn.close()  # pylint: disable=protected-access
    assert sorted(p.name for p in path.parent.iterdir()) == ["cache.sqlite"]
    path.chmod(0o444)
    path.parent.chmod(0o555)
    try:
        ro = EmbeddingCache(path, read_only=True)
        assert set(ro.get_many("s", ["a", "b"])) == {"a", "b"}
        assert ro.prune({"a"}, dry_run=True) == 1
    finally:
        path.parent.chmod(0o755)
        path.chmod(0o644)
    live = EmbeddingCache(path)  # with a writer's side files there, read-only use reads them
    live.put_many("s", {"c": np.ones(3, np.float32)})
    assert set(EmbeddingCache(path, read_only=True).get_many("s", ["a", "c"])) == {"a", "c"}
    with pytest.raises(FileNotFoundError):
        EmbeddingCache(tmp_path / "missing.sqlite", read_only=True)
    ro = EmbeddingCache(path, read_only=True)
    _break(ro, 11)
    with pytest.raises(sqlite3.DatabaseError):
        ro.get_many("s", ["a"])
    assert not [p for p in path.parent.iterdir() if "corrupt" in p.name]


def test_a_dry_run_prune_works_without_write_access(ws):
    """``prune_unused(dry_run=True)`` works where nothing in the workspace can be written, the
    cache file included; without a cache there is nothing to prune."""
    two_each(ws)
    assert prune_unused(ws, dry_run=True) == (0, 0)
    assert not ws.cache_path.exists()  # a dry run doesn't make one
    cache = EmbeddingCache(ws.cache_path)
    cache.put_many("x", {"gone": np.ones(1, np.float32)})
    # Closed before listing: closing removes SQLite's -wal and -shm files, which would vanish
    # between the listing and their chmod if the garbage collector closed it then (seen on macOS).
    cache._conn.close()  # pylint: disable=protected-access
    paths = [*sorted(ws.root.rglob("*"), reverse=True), ws.root]
    for p in paths:
        p.chmod(0o555 if p.is_dir() else 0o444)
    try:
        assert prune_unused(Workspace(ws.root, create=False), dry_run=True) == (1, 0)
    finally:
        for p in reversed(paths):
            p.chmod(0o755 if p.is_dir() else 0o644)


def test_two_processes_finding_the_damage_at_once_keep_one_new_cache(tmp_path, monkeypatch):
    """Two processes open a damaged cache at the same time: the first moves it aside and starts a
    new one; the second, finding the file already replaced, uses that one instead of moving it
    aside too. Each move keeps its damaged copy under its own name."""
    path = tmp_path / "cache.sqlite"
    path.write_bytes(b"this is not a database" * 100)
    real_open = EmbeddingCache._open  # pylint: disable=protected-access
    raced: list[bool] = []

    def racing(self):
        if not raced:  # this process's open fails on the damaged file, once the other has recovered
            raced.append(True)
            EmbeddingCache(self.path).put_many("s", {"k": np.ones(3, np.float32)})
            e = sqlite3.DatabaseError("file is not a database")
            e.sqlite_errorcode = 26
            raise e
        return real_open(self)

    monkeypatch.setattr(EmbeddingCache, "_open", racing)
    second = EmbeddingCache(path)
    assert set(second.get_many("s", ["k"])) == {"k"}  # the first's new cache, not moved aside
    assert len([p for p in tmp_path.iterdir() if "corrupt" in p.name]) == 1
