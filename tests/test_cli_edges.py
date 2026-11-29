"""Tests for the command line's edge cases: output that streams, can't be written or names files
that aren't UTF-8, paths with spaces or symlinks, images given twice, runs that are skipped."""

import csv
import io
import json
import os
import subprocess
import sys
from unittest import mock

import pytest

from fewshot import cli, cli_common, cli_eval, services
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
    and --evidence adds an evidence column of id:label:similarity."""
    q = tmp_path / "q.png"
    q.write_bytes(png(RED, seed=9))
    rows = list(csv.DictReader(io.StringIO(run("predict", task, q, tmp_path / "missing.png", "--csv").stdout)))
    assert (rows[1]["top_label"], rows[1]["confidence"], rows[1]["similarity"]) == ("", "", "")
    assert (rows[0]["top_label"], "evidence" in rows[0]) == ("red", False)
    r = run("predict", task, q, tmp_path / "missing.png", "--csv", "--evidence", "2")
    rows = list(csv.DictReader(io.StringIO(r.stdout)))
    evidence = [e.split(":") for e in rows[0]["evidence"].split(";")]
    assert [(len(i), label) for i, label, _ in evidence] == [(32, "red"), (32, "red")]
    assert float(evidence[0][2]) > 0.9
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
    left out, with the first, and isn't counted as moved or imported twice."""
    folder = tmp_path / "more"
    write_images(folder / "red", RED, 1, start=40)
    write_images(folder / "zz", RED, 1, start=40)  # the same bytes as red/40.png
    write_images(folder / "zz", BLUE, 1, start=41)
    r = run("import", task, folder, "--new-class")
    assert r.exit_code == 1
    assert (f"skip {folder / 'zz' / '40.png'}: the same image as {folder / 'red' / '40.png'}, imported into "
            "class red") in r.stderr
    assert "Imported 2 images into t; " in r.stderr
    assert "moved" not in r.stderr
    examples = Workspace(root).get("t").config.examples
    assert [e.label for e in examples if e.source == "40.png"] == ["red"]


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


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_writing_to_a_full_device_exits_1_without_noise(tmp_path):
    """`fewshot models > /dev/full` exits 1 with one error line, not Python's "Exception ignored"."""
    with open("/dev/full", "w", encoding="utf-8") as full:
        p = subprocess.run([sys.executable, "-m", "fewshot", "--root", str(tmp_path), "models"], stdout=full,
                           stderr=subprocess.PIPE, text=True, check=False, timeout=120)
    assert (p.returncode, p.stderr.strip()) == (1, "Error: stdout: No space left on device")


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
