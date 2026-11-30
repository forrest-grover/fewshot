"""Tests for the command line's edge cases: output that streams, can't be written or names files
that aren't UTF-8, paths with spaces or symlinks, images given twice, runs that are skipped."""

import csv
import errno
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
import typer

from fewshot import cli, cli_common, cli_eval, services
from fewshot import exceptions as exc
from fewshot.classifiers import check_params
from fewshot.store import Workspace
from tests.conftest import BLUE, RED, png, write_images


@pytest.fixture(name="task")
def task_fixture(run, tmp_path):
    """Task 't' with 3 red and 3 blue images imported."""
    folder = tmp_path / "photos"
    write_images(folder / "red", RED, 3)
    write_images(folder / "blue", BLUE, 3, start=10)
    assert run("create", "t", "--embedder", "fake:color").exit_code == 0
    assert run("import", "t", folder).exit_code == 0
    return "t"


@pytest.fixture(name="bench_data")
def bench_data_fixture(tmp_path):
    """Three classes of 4 images."""
    folder = tmp_path / "bench"
    for i, rgb in enumerate((RED, BLUE, (30, 220, 30))):
        write_images(folder / f"c{i}", rgb, 4, start=10 * i)
    return folder


# ---- predict and watch output --------------------------------------------------------
def test_csv_rows_reach_a_pipe_as_they_are_written(monkeypatch):
    """write_csv flushes stdout, so predict --csv and bench --csv stream a batch at a time."""
    out = mock.Mock(wraps=io.StringIO())
    monkeypatch.setattr(sys, "stdout", out)
    cli_common.write_csv(["a"], [[1]])
    out.flush.assert_called_once()


def test_predict_csv_leaves_an_unreadable_images_scores_empty_and_lists_evidence(run, task, tmp_path):
    """In CSV an unreadable image's top label, confidence and similarity are empty (null in JSON),
    and --evidence adds an evidence column holding the evidence as JSON, which keeps a class name
    with ':' or ';' in it whole."""
    q = tmp_path / "q.png"
    q.write_bytes(png(RED, seed=9))
    rows = list(csv.DictReader(io.StringIO(run("predict", task, q, tmp_path / "missing.png", "--csv").stdout)))
    assert (rows[1]["top_label"], rows[1]["confidence"], rows[1]["similarity"]) == ("", "", "")
    assert (rows[0]["top_label"], "evidence" in rows[0]) == ("red", False)
    assert run("class", "rename", task, "red", "r:e;d").exit_code == 0
    r = run("predict", task, q, tmp_path / "missing.png", "--csv", "--evidence", "2")
    rows = list(csv.DictReader(io.StringIO(r.stdout)))
    evidence = json.loads(rows[0]["evidence"])
    assert [(len(e["id"]), e["label"]) for e in evidence] == [(32, "r:e;d"), (32, "r:e;d")]
    assert evidence[0]["similarity"] > 0.9
    assert rows[1]["evidence"] == ""


@pytest.mark.skipif(sys.platform != "linux", reason="needs file names that aren't UTF-8")
def test_machine_readable_output_names_files_in_valid_unicode(run, task, tmp_path):
    """A file name that isn't UTF-8 is read as Windows-1252 in JSON, CSV and watch's log, one path
    component at a time (a UTF-8 folder name stays as it is)."""
    folder = tmp_path / "ünï"
    folder.mkdir()
    (folder / os.fsdecode(b"caf\xe9.png")).write_bytes(png(RED, seed=9))
    line = run("predict", task, folder, "--jsonl").stdout
    line.encode("utf-8")  # no lone surrogates
    assert json.loads(line)["file"] == str(folder / "café.png")
    assert json.loads(run("predict", task, folder, "--json").stdout)[0]["file"] == str(folder / "café.png")
    assert f"{folder / 'café.png'}," in run("predict", task, folder, "--csv").stdout
    url = "https://example.invalid/" + os.fsdecode(b"\xe9.png")
    with mock.patch("fewshot.services.fetch_urls", lambda urls, _max: [services.Blob(urls[0], None, "no")]):
        assert json.loads(run("predict", task, url, "--jsonl").stdout)["file"] == "https://example.invalid/é.png"
    assert run("watch", task, folder, "--out", tmp_path / "out", "--once").exit_code == 0
    log = json.loads((tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8"))
    assert (log["file"], log["to"]) == (str(folder / "café.png"), str(tmp_path / "out" / "red" / "café.png"))


def test_from_file_keeps_spaces_in_names(run, task, tmp_path):
    """--from-file strips only line endings, so a name may start or end with spaces; blank lines
    are skipped."""
    q = tmp_path / "spaced.png "  # a trailing space
    q.write_bytes(png(RED, seed=9))
    listing = tmp_path / "list.txt"
    listing.write_bytes(f"{q}\r\n\n   \n".encode())
    r = run("predict", task, "--from-file", listing, "--jsonl")
    assert r.exit_code == 0, r.output
    assert [json.loads(line)["file"] for line in r.stdout.splitlines()] == [str(q)]


def test_predict_follows_symlinked_folders_once(run, task, tmp_path):
    """A folder's symlinked subfolders are searched too, each folder once, even in a loop."""
    q, other = tmp_path / "q", tmp_path / "other"
    write_images(q, RED, 1)
    write_images(other, BLUE, 1)
    (q / "linked").symlink_to(other)
    (q / "loop").symlink_to(q)
    r = run("predict", task, q, "--jsonl")
    assert sorted(json.loads(line)["file"] for line in r.stdout.splitlines()) == [str(q / "0.png"),
                                                                                  str(q / "linked" / "0.png")]


def test_watch_once_exits_1_when_a_file_couldnt_be_read(run, task, tmp_path):
    """watch --once exits 1 if any file went to _error, as other commands do on a partial failure."""
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "broken.png").write_bytes(b"not an image")
    (tmp_path / "in" / "ok.png").write_bytes(png(RED, seed=3))
    r = run("watch", task, tmp_path / "in", "--out", tmp_path / "out", "--once")
    assert r.exit_code == 1
    assert "1 of 2 images could not be read or moved" in r.stderr
    assert (tmp_path / "out" / "_error" / "broken.png").exists()


# ---- adding images ---------------------------------------------------------------------
def test_inbox_add_counts_an_image_given_twice_once(run, task, tmp_path):
    """The same file named twice is added to the inbox once, and counted once."""
    g = tmp_path / "g.png"
    g.write_bytes(png((30, 220, 30), seed=5))
    r = run("inbox", "add", task, g, g)
    assert r.exit_code == 0, r.output
    assert "Added 1 image to the inbox of t, skipped 1 labelled or waiting already; 1 waiting" in r.stderr


def test_import_leaves_out_an_image_in_two_class_folders(run, task, root, tmp_path):
    """The same image in two class folders goes to the first only; the later copy is named as
    left out, with the first, as a warning: the import succeeds, and importing the same folder
    again says there is nothing new (and isn't an error)."""
    folder = tmp_path / "more"
    write_images(folder / "red", RED, 1, start=40)
    write_images(folder / "zz", RED, 1, start=40)  # the same bytes as red/40.png
    write_images(folder / "zz", BLUE, 1, start=41)
    r = run("import", task, folder, "--new-class")
    assert r.exit_code == 0, r.output
    assert (f"left out {folder / 'zz' / '40.png'}: the same image as {folder / 'red' / '40.png'}; an image has "
            "one class, so this copy was left out of zz, and the image is in red") in r.stderr
    assert "Imported 2 images into t, left out 1 as a copy (see above); t now has 8 examples in 3 classes" in r.stderr
    assert "moved" not in r.stderr
    examples = Workspace(root).get("t").config.examples
    assert [e.label for e in examples if e.source == "40.png"] == ["red"]
    again = run("import", task, folder)
    assert again.exit_code == 0, again.output
    assert ("Nothing new: all 2 images are already in t; left out 1 image as a copy of one in another class "
            "(see above)") in again.stderr
    assert f"left out {folder / 'zz' / '40.png'}" in again.stderr
    assert run("import", task, folder, "--strict").exit_code == 1  # --strict: nothing may be left out


def test_import_takes_the_next_file_for_a_copy_left_out(run, root, tmp_path):
    """--shots counts the images taken, not the copies left out: a class whose first file is a
    copy of another class's still gets its shot, from its next file. --strict fails on the copy."""
    folder = tmp_path / "d"
    write_images(folder / "a", RED, 1)
    write_images(folder / "b", RED, 1)  # b/0.png is a/0.png
    write_images(folder / "b", BLUE, 1, start=5)
    assert run("create", "t", "--embedder", "fake:color").exit_code == 0
    r = run("import", "t", folder, "--shots", "1", "--strict")
    assert r.exit_code == 1  # with --strict, a copy left out fails the import (after importing the rest)
    assert "Error: Left out 1 image as a copy of one in another class (--strict)" in r.stderr
    assert "t now has 2 examples in 2 classes" in r.stderr
    examples = Workspace(root).get("t").config.examples
    assert sorted((e.label, e.source) for e in examples) == [("a", "0.png"), ("b", "5.png")]


def test_import_keeps_an_example_in_its_class(run, root, tmp_path):
    """An image that is an example already isn't moved by a copy of it in another class folder,
    whichever comes first (as in a task an older version imported such copies into the last
    folder of); one in a single other folder is moved there, as adding it again would."""
    folder = tmp_path / "d"
    for label in ("a", "b", "c"):
        write_images(folder / label, RED, 1)  # the same image in all three
    write_images(folder / "a", BLUE, 1, start=5)
    assert run("create", "t", "--embedder", "fake:color").exit_code == 0
    t = Workspace(root).get("t")
    t.add_example((folder / "b" / "0.png").read_bytes(), "b", "0.png")
    t.add_example((folder / "a" / "5.png").read_bytes(), "z", "5.png")  # only in a/: moves there
    r = run("import", "t", folder, "--new-class")
    assert r.exit_code == 0, r.output
    assert f"left out {folder / 'a' / '0.png'}: the same image as {folder / 'b' / '0.png'}" in r.stderr
    assert f"left out {folder / 'c' / '0.png'}: the same image as {folder / 'b' / '0.png'}" in r.stderr
    assert "(1 moved from z)" in r.stderr
    assert sorted((e.label, e.source) for e in Workspace(root).get("t").config.examples) == [("a", "5.png"),
                                                                                           ("b", "0.png")]


def test_import_leaves_an_example_where_it_is_if_two_other_folders_have_it(run, root, tmp_path):
    """An example in neither of the class folders that have it stays in its own class, and both
    copies are named; with nothing else to import, that is said (the image is in the task), and
    isn't an error."""
    folder = tmp_path / "d"
    write_images(folder / "a", RED, 1)
    write_images(folder / "b", RED, 1)
    assert run("create", "t", "--embedder", "fake:color").exit_code == 0
    Workspace(root).get("t").add_example((folder / "a" / "0.png").read_bytes(), "z", "0.png")
    r = run("import", "t", folder, "--new-class")
    assert r.exit_code == 0, r.output
    assert (f"left out {folder / 'a' / '0.png'}: the same image as {folder / 'b' / '0.png'}; an image has one "
            "class, so this copy was left out of a, and the image is in z") in r.stderr
    assert f"left out {folder / 'b' / '0.png'}: the same image as {folder / 'a' / '0.png'}" in r.stderr
    assert ("Nothing new: the image is already in t; left out 2 images as copies of ones in other classes "
            "(see above)") in r.stderr
    assert [e.label for e in Workspace(root).get("t").config.examples] == ["z"]


# ---- bench -----------------------------------------------------------------------------
def test_bench_says_which_runs_it_skips(run, bench_data):
    """0-shot runs need a text embedder and --text-template: bench says it skips them, and fails
    if nothing is left to run; text options an embedder can't use are warned of."""
    args = [bench_data, "-e", "fake:color", "--way", "3", "--query", "2", "--episodes", "2"]
    r = run("bench", *args, "--shots", "0")
    assert r.exit_code == 1
    assert "Skipping the 0-shot runs of fake:color: they need an embedder with text (CLIP)" in r.stderr
    assert "Nothing to run" in r.stderr
    r = run("bench", *args, "--shots", "0", "--shots", "1", "--names")
    assert r.exit_code == 0, r.output
    assert "fake:color has no text encoder: --text-template and --names are ignored for it" in r.stderr
    assert "1-shot" in r.stdout


def test_bench_skips_0_shot_runs_of_a_text_embedder_without_a_template(run, bench_data, monkeypatch):
    """A text embedder's 0-shot runs need --text-template too."""
    monkeypatch.setattr(cli_eval, "spec_supports_text", lambda spec: True)
    r = run("bench", bench_data, "-e", "fake:color", "--shots", "0")
    assert r.exit_code == 1
    assert "Skipping the 0-shot runs of fake:color: they need --text-template" in r.stderr


# ---- output that can't be written --------------------------------------------------------
class _Unwritable(io.StringIO):
    """A stdout whose writes fail when flushed, like a full disk or a closed pipe."""

    def __init__(self, error, fd):
        super().__init__()
        self.error, self.fd = error, fd

    def flush(self):
        raise self.error

    def fileno(self):
        if self.fd is None:
            raise io.UnsupportedOperation("fileno")
        return self.fd


@pytest.mark.parametrize(("error", "said"), [(OSError(28, "No space left on device"), True),
                                             (BrokenPipeError(32, "Broken pipe"), False)])
def test_output_that_cant_be_written_exits_1(monkeypatch, capsys, tmp_path, error, said):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """Output that can't be written is an error (exit 1), and stdout is pointed at the null
    device, so nothing fails again at exit; a reader that went away isn't reported."""
    fd = os.open(tmp_path / "stdout", os.O_WRONLY | os.O_CREAT)
    monkeypatch.setattr(sys, "stdout", _Unwritable(error, fd))
    monkeypatch.setattr(cli, "app", lambda: None)
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 1
    assert ("Error: stdout: No space left on device" in capsys.readouterr().err) == said
    os.write(fd, b"gone")
    os.close(fd)
    assert not (tmp_path / "stdout").read_bytes()  # fd now writes to the null device


def test_a_stdout_without_a_file_descriptor_is_still_reported(monkeypatch, capsys):
    """With no file descriptor to point elsewhere, the failure is still an error."""
    monkeypatch.setattr(sys, "stdout", _Unwritable(OSError(28, "No space left on device"), None))
    monkeypatch.setattr(cli, "app", lambda: None)
    with pytest.raises(SystemExit):
        cli.main()
    assert "Error: stdout: No space left on device" in capsys.readouterr().err


def test_a_closed_stdout_is_no_error(tmp_path):
    """`fewshot models >&-` (stdout closed, so sys.stdout is None) exits 0, output dropped."""
    p = subprocess.run(["sh", "-c", 'exec "$0" -m fewshot --root "$1" models >&-', sys.executable, str(tmp_path)],
                       stderr=subprocess.PIPE, text=True, check=False, timeout=120)
    assert (p.returncode, p.stderr) == (0, "")


def test_list_with_stdout_closed(root):
    """`fewshot list >&-` exits 0, its output dropped, without a traceback."""
    Workspace(root).create("t", embedder="fake:color")
    p = subprocess.run(["sh", "-c", 'exec "$0" -m fewshot --root "$1" list >&-', sys.executable, str(root)],
                       stderr=subprocess.PIPE, text=True, check=False, timeout=120)
    assert (p.returncode, p.stderr) == (0, "t: Add classes and examples to start\n")


@pytest.mark.parametrize(("args", "said"), [
    (["delete", "t"], "Error: Refusing to delete task t without confirmation; pass --yes"),
    (["import-task", "-"], "Error: Can't read the zip from stdin: it is closed;"),
    (["predict", "t", "--from-file", "-"], "Error: Can't read the list of images from stdin: it is closed;"),
])
def test_a_closed_stdin_fails_cleanly(root, args, said):
    """With stdin closed (`<&-`, so sys.stdin is None), what would ask or read from it fails with
    an error message, not a traceback."""
    Workspace(root).create("t", embedder="fake:color")
    p = subprocess.run(["sh", "-c", 'exec "$0" -m fewshot --root "$@" <&-', sys.executable, str(root), *args],
                       stderr=subprocess.PIPE, text=True, check=False, timeout=120)
    assert p.returncode == 1
    assert p.stderr.startswith(said)
    assert "Traceback" not in p.stderr


def test_a_closed_stdin_is_no_terminal_and_cant_be_read(monkeypatch, capsys):
    """With sys.stdin None, stdin is no terminal, and reading from it exits with a message."""
    monkeypatch.setattr(sys, "stdin", None)
    assert not cli_common.stdin_is_terminal()
    with pytest.raises(typer.Exit):
        cli_common.stdin("the zip")
    assert capsys.readouterr().err.startswith("Error: Can't read the zip from stdin: it is closed;")


def test_export_to_a_closed_stdout_fails_saying_so(monkeypatch, capsys, root):
    """`fewshot export t - >&-` has nowhere to write the zip: it fails saying so."""
    Workspace(root).create("t", embedder="fake:color")
    monkeypatch.setattr(sys, "stdout", None)
    with pytest.raises(typer.Exit) as e:
        cli.export(name="t", file_arg="-", root=root)
    assert e.value.exit_code == 1
    assert capsys.readouterr().err.startswith("Error: Nothing exported: stdout is closed;")


def test_csv_with_stdout_closed_is_dropped(monkeypatch):
    """CSV rows (`predict --csv >&-`) are dropped with stdout closed, as other output is."""
    monkeypatch.setattr(sys, "stdout", None)
    cli_common.write_csv(["a"], [[1]])
    assert not cli_common.stdout_is_terminal()


def test_a_closed_stdout_isnt_flushed(monkeypatch):
    """With no stdout (closed), a command that succeeds returns normally."""
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(cli, "app", lambda: None)
    cli.main()


def test_an_error_with_stdout_closed_isnt_blamed_on_stdout(monkeypatch, capsys, tmp_path):
    """With no stdout, a file system error is reported as about its own file."""
    monkeypatch.setattr(sys, "stdout", None)

    def app():
        raise PermissionError(13, "Permission denied", str(tmp_path / "ws"))

    monkeypatch.setattr(cli, "app", app)
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 1
    assert f"Error: {tmp_path / 'ws'}: Permission denied" in capsys.readouterr().err


def test_a_task_deleted_during_a_command_is_an_error_message(monkeypatch, capsys, root, task, tmp_path):
    """A task renamed or deleted while a command changes it is "Error: No task ...", exit 1, not a
    traceback (the library raises it from deep inside the change); --debug shows the traceback."""
    add = services.add_examples

    def deleted_first(t, *args, **kw):
        shutil.rmtree(t.path)
        return add(t, *args, **kw)

    monkeypatch.setattr(services, "add_examples", deleted_first)
    (tmp_path / "x.png").write_bytes(png(RED, seed=77))
    monkeypatch.setattr(sys, "argv", ["fewshot", "add", task, "red", str(tmp_path / "x.png"), "--root", str(root)])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert "Error: No task 't'" in err
    assert "Traceback" not in err
    monkeypatch.setattr(cli, "app", mock.Mock(side_effect=exc.TaskNotFound("No task 'x'")))
    monkeypatch.setattr(cli_common.FLAGS, "debug", True)
    with pytest.raises(exc.TaskNotFound):
        cli.main()


@pytest.mark.parametrize("how", ["after", "before", "env"])
def test_debug_shows_the_traceback_of_an_error_main_handles(monkeypatch, root, task, tmp_path, how):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """--debug (after the command or before it) and FEWSHOT_DEBUG reach main, which then raises the
    errors it would otherwise report as a message, for their traceback: the command's end, which
    resets the run's options, doesn't hide them."""
    add = services.add_examples

    def deleted_first(t, *args, **kw):
        shutil.rmtree(t.path)
        return add(t, *args, **kw)

    monkeypatch.setattr(services, "add_examples", deleted_first)
    (tmp_path / "x.png").write_bytes(png(RED, seed=77))
    args = ["add", task, "red", str(tmp_path / "x.png"), "--root", str(root)]
    if how == "env":
        monkeypatch.setenv("FEWSHOT_DEBUG", "1")
    argv = {"after": [*args, "--debug"], "before": ["--debug", *args], "env": args}[how]
    monkeypatch.setattr(sys, "argv", ["fewshot", *argv])
    with pytest.raises(exc.TaskNotFound):
        cli.main()
    assert cli_common.FLAGS.ran_with_debug
    # Not for what runs next in this process: without --debug, the error is a message.
    monkeypatch.delenv("FEWSHOT_DEBUG", raising=False)
    monkeypatch.setattr(sys, "argv", ["fewshot", *args])
    with pytest.raises(SystemExit):
        cli.main()


def test_a_reader_that_goes_away_exits_1_quietly(root, task, tmp_path):
    """`fewshot predict ... | head`: once the reader has gone, the command exits 1 with nothing on
    stderr, through click's own handling of the broken pipe while the command writes."""
    write_images(tmp_path / "q", RED, 300)
    code = ("import sys; sys.path.insert(0, sys.argv.pop(1)); from tests.conftest import ColorEmbedder; "
            "from fewshot.embedders import register_embedder; register_embedder('fake:color', ColorEmbedder()); "
            "from fewshot import cli; cli.main()")
    args = ["--root", str(root), "predict", task, str(tmp_path / "q"), "--jsonl"]
    read, write = os.pipe()
    os.close(read)  # a reader that has gone already
    try:
        p = subprocess.run([sys.executable, "-c", code, str(Path(__file__).parents[1]), *args], stdout=write,
                           stderr=subprocess.PIPE, text=True, check=False, timeout=300,
                           env={**os.environ, "PYTHONUNBUFFERED": "1"})
    finally:
        os.close(write)
    assert (p.returncode, p.stderr) == (1, "")


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_writing_to_a_full_device_exits_1_without_noise(tmp_path):
    """`fewshot models > /dev/full` exits 1 with one error line, not Python's "Exception ignored"."""
    with open("/dev/full", "w", encoding="utf-8") as full:
        p = subprocess.run([sys.executable, "-m", "fewshot", "--root", str(tmp_path), "models"], stdout=full,
                           stderr=subprocess.PIPE, text=True, check=False, timeout=120)
    assert (p.returncode, p.stderr.strip()) == (1, "Error: stdout: No space left on device")


def test_json_too_long_to_buffer_that_cant_be_written_is_said_to_be_stdout(monkeypatch):
    """JSON longer than stdout's buffer (`eval --json`) fails while it is written, not when it is
    flushed at the end; the error still names stdout. A reader gone (`| head`) stays quiet."""
    for error, filename in ((OSError(errno.ENOSPC, "No space left on device"), "stdout"),
                            (BrokenPipeError(errno.EPIPE, "Broken pipe"), None)):
        monkeypatch.setattr(typer, "echo", mock.Mock(side_effect=error))
        with pytest.raises(OSError, match=r"No space|Broken pipe") as e:
            cli_common.echo_json({"a": 1})
        assert e.value.filename == filename


def test_csv_too_long_to_buffer_that_cant_be_written_is_said_to_be_stdout(monkeypatch):
    """CSV (`predict --csv`) that fails while it is written names stdout too, as JSON does."""
    for error, filename in ((OSError(errno.ENOSPC, "No space left on device"), "stdout"),
                            (BrokenPipeError(errno.EPIPE, "Broken pipe"), None)):
        monkeypatch.setattr(sys, "stdout", mock.Mock(write=mock.Mock(side_effect=error)))
        with pytest.raises(OSError, match=r"No space|Broken pipe") as e:
            cli_common.write_csv(["a"], [[1]])
        assert e.value.filename == filename


def test_progress_and_messages_with_stderr_closed(monkeypatch, capsys):
    """With stderr closed (`2>&-`, so ``sys.stderr`` is None), progress, messages and warnings
    show nothing instead of failing, so a command still runs and writes its results."""
    monkeypatch.setattr(sys, "stderr", None)
    with cli_common.progress("Importing") as update:
        update(1, 2, "Looking for copies")
    cli_common.say("said")
    cli_common.note("noted")
    assert capsys.readouterr().out == ""


@pytest.mark.usefixtures("task")
def test_import_counts_examples_and_classes_in_words(run, tmp_path):
    """What an import says the task now has is "1 example in 1 class", not "1 examples in 1 classes"."""
    write_images(tmp_path / "one" / "solo", RED, 1, start=70)
    r = run("import", "t", tmp_path / "one", "--new-class")
    assert "t now has 7 examples in 3 classes" in r.stderr
    assert run("create", "u", "--embedder", "fake:color").exit_code == 0
    r = run("import", "u", tmp_path / "one")
    assert "u now has 1 example in 1 class" in r.stderr


# ---- other messages ----------------------------------------------------------------------
def test_export_to_a_folder_that_doesnt_exist_yet_is_refused(run, task, tmp_path):
    """`export t backups/` with no backups folder is a usage error, not a file named backups."""
    r = run("export", task, f"{tmp_path / 'backups'}/")
    assert r.exit_code == 2
    assert "is a folder; give the zip file's name" in r.output
    assert not (tmp_path / "backups").exists()


def test_an_unknown_parameter_lists_only_classifier_parameters():
    """The choices named for an unknown parameter leave out task settings, which have options of
    their own."""
    with pytest.raises(ValueError, match="choose from") as e:
        check_params("knn", {"bogus": 1})
    assert ("text_weight" in str(e.value), "'k'" in str(e.value)) == (False, True)


def test_an_example_that_cant_be_read_is_warned_of_and_left_out(run, task, root, tmp_path, caplog):
    """A stored example whose file is damaged doesn't stop predict or eval: both use the rest, and
    each warns naming the example, its class and its file (predict through the log, on stderr)."""
    t = Workspace(root).get(task)
    ex = t.config.examples[0]
    (t.path / ex.file).write_bytes(b"junk")
    warning = f"Example {ex.id} of class {ex.label!r} ({ex.file}) is left out: Not a readable image"
    q = tmp_path / "q.png"
    q.write_bytes(png(RED, seed=5))
    r = run("predict", task, q)
    assert (r.exit_code, f"{q}: red" in r.output, warning in caplog.text) == (0, True, True)
    r = run("eval", task)
    assert r.exit_code == 0
    assert f"Warning: {warning}" in r.output
    assert "on 5/5 examples" in r.output
