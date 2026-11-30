"""Predicting at an earlier revision, streaming predict output, and `fewshot watch`."""

import csv
import errno
import io
import json
import os
import shutil
import time

import pytest

from fewshot import cli_predict
from fewshot.cli_common import images_in
from fewshot.store import Workspace
from tests.conftest import BLUE, RED, api_client, png, write_images

pytestmark = pytest.mark.posix_fs  # also run on macOS: see .github/workflows/ci.yml


@pytest.fixture(name="task")
def task_fixture(root):
    """Task 't' with three red and three blue examples."""
    t = Workspace(root).create("t", embedder="fake:color")
    for i in range(3):
        t.add_example(png(RED, noise=15, seed=i), "red")
        t.add_example(png(BLUE, noise=15, seed=i), "blue")
    return "t"


# ---- Task.version -------------------------------------------------------
def test_version_returns_kept_versions(root, task):
    """version gives the current config, a kept earlier one, or KeyError; a damaged one is not kept."""
    t = Workspace(root).get(task)
    before = t.config.revision
    t.upsert_class("green")
    assert t.version(t.config.revision) is t.config
    old = t.version(before)
    assert (old.revision, old.name, [c.name for c in old.classes]) == (before, task, ["red", "blue"])
    with pytest.raises(KeyError, match="is not kept"):
        t.version(9999)
    (t.path / "history" / f"{before:010d}.json").write_text("{bad")
    with pytest.raises(KeyError, match=f"Revision {before} of 't' is not kept"):
        t.version(before)


# ---- CLI predict ----------------------------------------------------------
def test_predict_jsonl_from_file_in_chunks(run, task, tmp_path, monkeypatch):
    """--jsonl prints a line per image as each chunk finishes; --from-file - reads paths from stdin."""
    monkeypatch.setattr(cli_predict, "PREDICT_CHUNK", 1)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(png(RED, seed=9))
    b.write_bytes(png(BLUE, seed=9))
    r = run("predict", task, "--from-file", "-", "--jsonl", "--top", "1", stdin=f"{a}\n\n{b}\n")
    assert r.exit_code == 0, r.output
    rows = [json.loads(line) for line in r.stdout.splitlines()]
    assert [(x["file"], x["label"], list(x["scores"])) for x in rows] == [(str(a), "red", ["red"]),
                                                                          (str(b), "blue", ["blue"])]
    assert {x["revision"] for x in rows} == {Workspace(tmp_path / "ws").get(task).config.revision}
    listing = tmp_path / "list.txt"
    listing.write_text(f"{b}\n")
    r = run("predict", task, a, "--from-file", listing, "--csv")
    assert [row["label"] for row in csv.DictReader(io.StringIO(r.output))] == ["red", "blue"]  # one header


def test_predict_argument_errors(run, task, tmp_path):
    """Several output formats, no images, or a revision that isn't kept are errors."""
    q = tmp_path / "q.png"
    q.write_bytes(png(RED, seed=9))
    assert "at most one of" in run("predict", task, q, "--json", "--csv").output
    assert "Give images to classify" in run("predict", task).output
    r = run("predict", task, q, "--revision", "9999")
    assert (r.exit_code, "is not kept" in r.output) == (1, True)


def test_predict_at_an_earlier_revision(run, task, root, tmp_path):
    """--revision classifies with a kept earlier version: here, before the blue examples went."""
    t = Workspace(root).get(task)
    before = t.config.revision
    t.delete_class("blue")
    q = tmp_path / "q.png"
    q.write_bytes(png(BLUE, seed=9))
    now = json.loads(run("predict", task, q, "--json").output)[0]
    assert now["label"] != "blue"
    then = json.loads(run("predict", task, q, "--json", "--revision", before).output)[0]
    assert (then["label"], then["revision"]) == ("blue", before)


def test_predict_value_error(run, task, tmp_path, monkeypatch):
    """A ValueError from the pipeline is reported as an error."""

    def boom(*_a, **_k):
        raise ValueError("no classes")

    monkeypatch.setattr("fewshot.pipeline.Pipeline.predict", boom)
    q = tmp_path / "q.png"
    q.write_bytes(png(RED, seed=9))
    r = run("predict", task, q)
    assert (r.exit_code, "no classes" in r.output) == (1, True)


# ---- CLI watch -------------------------------------------------------------
def _age(path, seconds=10.0):
    """Date ``path`` back ``seconds``: watch handles only files last changed an interval ago."""
    then = time.time() - seconds
    os.utime(path, (then, then))
    return path


def test_watch_once_sorts_and_logs(run, task, tmp_path):
    """--once moves each image into OUT/<class>, OUT/_unknown or OUT/_error and logs a JSON line each."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png(RED, seed=9))
    (inbox / "b.png").write_bytes(png(BLUE, seed=9))
    (inbox / "broken.png").write_bytes(b"not an image")
    (inbox / "empty.png").write_bytes(b"")  # still being written: waits
    r = run("watch", task, inbox, "--out", out, "--once")
    assert r.exit_code == 1, r.output  # one file went to _error
    assert "1 of 3 images could not be read or moved" in r.output
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.png")) == [
        "_error/broken.png", "blue/b.png", "red/r.png"]
    assert [p.name for p in inbox.iterdir()] == ["empty.png"]
    log = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert {x["to"] for x in log} == {str(out / "_error/broken.png"), str(out / "blue/b.png"), str(out / "red/r.png")}
    assert all(x["task"] == task and "revision" in x for x in log)


@pytest.mark.parametrize(("label", "folder"), [
    ("_unknown", "_class__unknown"), ("_error", "_class__error"), ("predictions.jsonl", "_class_predictions.jsonl"),
    ("_class_x", "_class__class_x"), ("_other", "_other"),
    ("_Unknown", "_class__Unknown"), ("Predictions.JSONL", "_class_Predictions.JSONL"), ("_CLASS_x", "_class__CLASS_x"),
])
def test_watch_keeps_classes_apart_from_its_own_folders(run, root, tmp_path, label, folder):
    """A class named like watch's own outputs (_unknown, _error, predictions.jsonl) gets a folder
    of its own, and the log stays a file."""
    Workspace(root).create("c", embedder="fake:color").add_examples(
        [(png(RED, noise=15, seed=i), label, "") for i in range(2)] + [(png(BLUE, noise=15), "blue", "")])
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png(RED, seed=9))
    r = run("watch", "c", inbox, "--out", out, "--once")
    assert r.exit_code == 0, r.output
    assert [p.relative_to(out).as_posix() for p in out.rglob("*.png")] == [f"{folder}/r.png"]
    assert (out / "predictions.jsonl").is_file()


def test_watch_copy_min_confidence_and_free_names(run, task, tmp_path):
    """--copy leaves the originals; below --min-confidence goes to _unknown; names are never overwritten."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png((125, 30, 125), seed=9))  # purple: between red and blue
    for _ in range(2):
        assert run("watch", task, inbox, "--out", out, "--once", "--copy", "--min-confidence", "0.99").exit_code == 0
    assert sorted(p.name for p in (out / "_unknown").iterdir()) == ["r-1.png", "r.png"]
    assert (inbox / "r.png").exists()


def test_watch_waits_for_stable_size_until_interrupted(run, task, tmp_path, monkeypatch):
    """Without --once a file is handled once its size is unchanged for an interval, and only once
    with --copy; Ctrl+C stops the watch."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png(RED, seed=9))
    _age(inbox / "r.png")
    looks = []

    def sleep(_seconds):
        looks.append(sorted(p.name for p in out.rglob("*.png")) if out.exists() else [])
        if len(looks) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr("fewshot.cli_predict.time.sleep", sleep)
    r = run("watch", task, inbox, "--out", out, "--copy", "--interval", "0.1")
    assert r.exit_code == 0, r.output
    assert looks == [[], ["r.png"], ["r.png"]]  # first look only notes the size; copied once
    assert r.output.strip().endswith("Stopped")


def _watch_looks(monkeypatch, n, each=None):
    """Make watch stop (as by Ctrl+C) at its ``n``-th sleep, calling ``each(look)`` at every one."""
    looks: list[int] = []

    def sleep(_seconds):
        looks.append(len(looks))
        if each:
            each(len(looks))
        if len(looks) == n:
            raise KeyboardInterrupt

    monkeypatch.setattr("fewshot.cli_predict.time.sleep", sleep)


def test_watch_waits_for_a_task_that_can_predict(run, root, tmp_path, monkeypatch):
    """With no examples yet, --once fails and a watch waits (and sorts once there are some)."""
    t = Workspace(root).create("empty", embedder="fake:color")
    t.upsert_class("red")
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png(RED, seed=9))
    _age(inbox / "r.png")
    r = run("watch", "empty", inbox, "--out", out, "--once")
    assert (r.exit_code, "Need at least 1 class" in r.output) == (1, True)
    _watch_looks(monkeypatch, 4, lambda look: look == 2 and t.add_example(png(RED), "red"))
    r = run("watch", "empty", inbox, "--out", out)
    assert (r.exit_code, "Waiting: Need at least 1 class" in r.output) == (0, True)
    assert (out / "red" / "r.png").exists()


def test_watch_stops_on_an_error_waiting_wont_fix(run, task, tmp_path, monkeypatch):
    """Any other ValueError (a bad device, a model that can't load) stops a watch with an error
    rather than printing "Waiting" for ever."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png(RED, seed=9))

    def broken(*_a, **_k):
        raise ValueError("FEWSHOT_DEVICE='cuda:7' isn't available")

    monkeypatch.setattr("fewshot.pipeline.Pipeline.predict", broken)
    _age(inbox / "r.png")
    _watch_looks(monkeypatch, 5)  # a watch that waits would stop here, exiting 0
    r = run("watch", task, inbox, "--out", out)
    assert (r.exit_code, "Error: FEWSHOT_DEVICE='cuda:7'" in r.output, "Waiting" in r.output) == (1, True, False)
    assert (inbox / "r.png").exists()


def test_watch_survives_files_that_vanish(run, task, tmp_path, monkeypatch):
    """A file gone before its size is read, or before it is moved, is skipped with a message."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png(RED, seed=9))
    (inbox / "b.png").write_bytes(png(BLUE, seed=9))
    real_move = os.rename
    monkeypatch.setattr("fewshot.cli_predict.images_in",
                        lambda folder, recursive, media="image": [folder / "gone.png", *images_in(folder, recursive)])

    def move(src, dest):
        if str(src).endswith("b.png"):
            raise FileNotFoundError(f"No such file: {src}")
        return real_move(src, dest)

    monkeypatch.setattr("fewshot.cli_predict.os.rename", move)
    r = run("watch", task, inbox, "--out", out, "--once")
    assert r.exit_code == 1, r.output  # one file couldn't be moved
    assert "b.png: No such file" in r.output
    assert (out / "red" / "r.png").exists()
    assert len((out / "predictions.jsonl").read_text().splitlines()) == 1


def test_watch_retries_unreadable_files_until_settled(run, task, tmp_path, monkeypatch):
    """An unreadable file that just changed is left in place (it may still be arriving); once it is
    older than WATCH_SETTLE it goes to _error."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "half.png").write_bytes(b"not yet an image")
    _age(inbox / "half.png")  # settled for watch's interval, but not WATCH_SETTLE
    _watch_looks(monkeypatch, 3)
    assert run("watch", task, inbox, "--out", out).exit_code == 0
    assert (inbox / "half.png").exists()
    monkeypatch.setattr(cli_predict, "WATCH_SETTLE", 0.0)
    _watch_looks(monkeypatch, 3)
    assert run("watch", task, inbox, "--out", out).exit_code == 0
    assert (out / "_error" / "half.png").exists()


def test_watch_stops_when_the_task_goes(run, task, root, tmp_path, monkeypatch):
    """A task deleted while watching stops the watch with a message."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png(RED, seed=9))
    def delete(look):
        if look == 1:
            Workspace(root).delete(task)

    _age(inbox / "r.png")
    _watch_looks(monkeypatch, 5, delete)
    r = run("watch", task, inbox, "--out", out)
    assert (r.exit_code, "is gone (renamed or deleted)" in r.output) == (1, True)


def test_watch_needs_a_folder(run, task, tmp_path):
    """FOLDER must be a directory."""
    r = run("watch", task, tmp_path / "nope", "--out", tmp_path / "out")
    assert (r.exit_code, "Not a directory" in r.output) == (1, True)


# ---- API -------------------------------------------------------------------
def test_api_predict_at_a_revision(tmp_path):
    """?revision= predicts with a kept version, 404 for one that isn't kept; predictions carry it."""
    client = api_client(tmp_path)
    client.post("/api/tasks", json={"name": "c", "embedder": "fake:color"})
    for label, rgb in (("red", RED), ("blue", BLUE)):
        files = [("files", (f"{label}{i}.png", png(rgb, noise=15, seed=i), "image/png")) for i in range(2)]
        client.post("/api/tasks/c/examples", data={"label": label}, files=files)
    before = client.get("/api/tasks/c").json()["revision"]
    assert client.delete("/api/tasks/c/classes/blue").status_code == 200
    q = [("files", ("q.png", png(BLUE, seed=9), "image/png"))]
    p = client.post("/api/tasks/c/predict", params={"revision": before}, files=q).json()[0]
    assert (p["label"], p["revision"]) == ("blue", before)
    assert client.post("/api/tasks/c/predict", files=q).json()[0]["revision"] > before
    r = client.post("/api/tasks/c/predict", params={"revision": 9999}, files=q)
    assert r.status_code == 404


# ---- CLI predict --from-file ---------------------------------------------
@pytest.mark.usefixtures("task")
def test_from_file_is_read_as_it_arrives(run, tmp_path, monkeypatch):
    """Each batch is classified as soon as its lines have been read, before the list ends."""
    monkeypatch.setattr(cli_predict, "PREDICT_CHUNK", 1)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(png(RED, seed=9))
    b.write_bytes(png(BLUE, seed=9))
    order = []
    real = cli_predict._named_in  # pylint: disable=protected-access

    def lines(src, media="image"):
        for x in real(src, media):
            order.append(("read", str(x).rsplit("/", 1)[-1]))
            yield x

    monkeypatch.setattr(cli_predict, "_named_in", lines)
    monkeypatch.setattr(cli_predict, "_output_predictions",
                        lambda part, *_a, **_k: order.append(("out", part[0].name)))
    assert run("predict", "t", "--from-file", "-", "--jsonl", stdin=f"{a}\n{b}\n").exit_code == 0
    assert order == [("read", "a.png"), ("out", "a.png"), ("read", "b.png"), ("out", "b.png")]


@pytest.mark.usefixtures("task")
def test_from_file_entries_that_cant_be_read(run, tmp_path):
    """A listed path that is missing gets an error row (the rest are still classified); a folder is
    expanded; a missing list file or an empty list is an error."""
    a = tmp_path / "a.png"
    a.write_bytes(png(RED, seed=9))
    folder = tmp_path / "more"
    folder.mkdir()
    (folder / "b.png").write_bytes(png(BLUE, seed=9))
    listing = tmp_path / "list.txt"
    listing.write_text(f"{tmp_path / 'gone.png'}\n{a}\n{folder}\nhttp://127.0.0.1:1/x.png\n")
    r = run("predict", "t", "--from-file", listing, "--jsonl")
    rows = [json.loads(line) for line in r.stdout.splitlines()]
    assert [(x["label"], x["error"] is not None) for x in rows] == [
        (None, True), ("red", False), ("blue", False), (None, True)]
    assert rows[3]["file"] == "http://127.0.0.1:1/x.png"
    assert (r.exit_code, "2 of 4 images could not be read" in r.stderr) == (1, True)
    r = run("predict", "t", "--from-file", tmp_path / "nope.txt")
    assert (r.exit_code, "Can't read" in r.output) == (1, True)
    (tmp_path / "empty.txt").write_text("\n")
    r = run("predict", "t", "--from-file", tmp_path / "empty.txt")
    assert (r.exit_code, "No images to classify" in r.output) == (1, True)
    r = run("predict", "t", "--from-file", listing, "--json")
    assert [x["file"] for x in json.loads(r.stdout)][:3] == [str(tmp_path / "gone.png"), str(a), str(folder / "b.png")]


# ---- CLI watch: failed moves ---------------------------------------------
def test_watch_backs_off_from_a_file_it_cannot_move(tmp_path, monkeypatch):
    """Failures double the wait before the next try, up to a maximum."""
    retry = cli_predict.Backoff(1.0)
    f = tmp_path / "a.png"
    assert not retry.waiting(f)
    assert [retry.failed(f) for _ in range(3)] == [1.0, 2.0, 4.0]
    assert retry.waiting(f)
    for _ in range(20):
        retry.failed(f)
    assert retry.failed(f) == cli_predict.WATCH_MAX_BACKOFF
    retry.keep([])
    assert not retry.waiting(f)
    retry.failed(f)
    retry.succeeded(f)
    assert not retry.waiting(f)
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    retry.failed(f)
    clock[0] = 1.5
    assert not retry.waiting(f)  # due again


def test_watch_retries_a_failed_move_later(run, task, tmp_path, monkeypatch):
    """watch doesn't retry a file it couldn't move at every look."""
    inbox = tmp_path / "in"
    write_images(inbox, RED, 1)
    for f in inbox.iterdir():
        _age(f, 1000)
    tries = []

    def place(f, folder, copy):  # pylint: disable=unused-argument
        """Fail to move anything."""
        tries.append(f.name)
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(cli_predict, "_place", place)
    sleeps = []

    def sleep(_s):
        """Stop after a few looks."""
        sleeps.append(1)
        if len(sleeps) > 6:
            raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", sleep)
    r = run("watch", task, inbox, "--out", tmp_path / "out", "--interval", "100")
    assert "trying again in 100 s" in r.output
    assert len(tries) == 1  # waits out its back-off instead of retrying every look


# ---- CLI watch: settling, long class names, moves across filesystems ----------
def test_watch_waits_for_a_file_changed_within_an_interval(run, task, tmp_path, monkeypatch):
    """A file of unchanged size is handled only once its modification time is unchanged too and
    an interval old: a file rewritten in place, or changed just now, waits."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    fresh, rewritten = inbox / "fresh.png", inbox / "rewritten.png"
    fresh.write_bytes(png(RED, seed=9))
    rewritten.write_bytes(png(BLUE, seed=9))
    _age(rewritten, 100)

    def look(n):
        if n == 1:  # the same size, written again since the first look
            _age(rewritten, 50)
        if n == 3:
            _age(fresh, 50)

    _watch_looks(monkeypatch, 4, look)
    assert run("watch", task, inbox, "--out", out, "--interval", "10").exit_code == 0
    assert [p.name for p in out.rglob("*.png")] == ["rewritten.png"]  # handled at the third look
    assert fresh.exists()  # too new until the third look, and changed then



def test_watch_handles_a_file_dated_in_the_future(run, task, tmp_path, monkeypatch):
    """A file whose time is ahead of the clock (a camera's clock ahead, a zip's local times) is
    handled once it stays unchanged for a look, instead of waiting for the clock to catch up."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    ahead = inbox / "ahead.png"
    ahead.write_bytes(png(RED, seed=9))
    _age(ahead, -3600)
    _watch_looks(monkeypatch, 3, lambda n: None)
    assert run("watch", task, inbox, "--out", out, "--interval", "10").exit_code == 0
    assert [p.name for p in out.rglob("*.png")] == ["ahead.png"]


def test_watch_moves_a_long_named_file_across_filesystems(run, task, tmp_path, monkeypatch):
    """A file name at the length limit still moves onto another filesystem: the hidden copy's
    name doesn't grow from it."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    name = "猫" * 83 + ".png"  # 253 bytes
    (inbox / name).write_bytes(png(RED, seed=9))
    _across_filesystems(monkeypatch, inbox)
    assert run("watch", task, inbox, "--out", out, "--once").exit_code == 0
    assert [p.name for p in (out / "red").iterdir()] == [name]

def test_class_folder_cuts_long_names_short(run, root, tmp_path):
    """A class name over 255 bytes (100 Chinese characters are 300) gets a folder name cut to fit,
    between characters, and ended by a hash, so two long names that start alike stay apart."""
    long = "猫" * 100
    a, b = cli_predict.class_folder(long), cli_predict.class_folder(long + "x")
    assert a != b
    assert all(len(x.encode()) <= 255 and x.startswith("猫" * 80) and x[-9] == "~" for x in (a, b))
    assert cli_predict.class_folder("猫" * 85) == "猫" * 85  # 255 bytes: fits
    t = Workspace(root).create("c", embedder="fake:color")
    t.add_examples([(png(RED, noise=15, seed=i), long, "") for i in range(2)] + [(png(BLUE, noise=15), "b", "")])
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png(RED, seed=9))
    assert run("watch", "c", inbox, "--out", out, "--once").exit_code == 0
    assert (out / a / "r.png").exists()


def _across_filesystems(monkeypatch, inbox):
    """Make renaming a file out of ``inbox`` fail as it does onto another filesystem."""
    real = os.rename

    def rename(src, dest):
        if os.path.dirname(src) == str(inbox):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real(src, dest)

    monkeypatch.setattr("fewshot.cli_predict.os.rename", rename)


def test_watch_moves_across_filesystems_by_copy(run, task, tmp_path, monkeypatch):
    """Onto another filesystem a file is copied to a hidden name beside its place, renamed into
    place, and only then removed from the inbox."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    (inbox / "r.png").write_bytes(png(RED, seed=9))
    _across_filesystems(monkeypatch, inbox)
    assert run("watch", task, inbox, "--out", out, "--once").exit_code == 0
    assert [p.name for p in (out / "red").iterdir()] == ["r.png"]
    assert not list(inbox.iterdir())


def test_watch_leaves_a_file_written_to_while_it_is_copied(run, task, tmp_path, monkeypatch):
    """A file that changes while it is copied to another filesystem stays where it is, for the
    next look, and leaves no copy behind."""
    inbox, out = tmp_path / "in", tmp_path / "out"
    inbox.mkdir()
    src = inbox / "r.png"
    src.write_bytes(png(RED, seed=9))
    _across_filesystems(monkeypatch, inbox)
    real_copy = shutil.copy2

    def copy_while_written(a, b):
        real_copy(a, b)
        with open(a, "ab") as f:  # the writer isn't done
            f.write(b"more")

    monkeypatch.setattr("fewshot.cli_predict.shutil.copy2", copy_while_written)
    r = run("watch", task, inbox, "--out", out, "--once")
    assert r.exit_code == 1, r.output
    assert "changed while it was being moved" in r.output
    assert src.exists()
    assert not list((out / "red").iterdir())
