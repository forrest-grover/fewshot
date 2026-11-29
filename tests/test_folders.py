"""Walking image folders (fewshot.folders): hidden and system entries, unreadable files."""

import pytest

from fewshot import services
from fewshot.folders import class_folders, image_files, import_files, read_or_empty
from tests.conftest import BLUE, RED, png, two_each, write_images


def _messy(folder):
    """A dataset with one real class among hidden and system folders and files."""
    for label in ("cat", ".ipynb_checkpoints", "__MACOSX", "@eaDir"):
        write_images(folder / label, RED, 2)
    (folder / "cat" / "._0.png").write_bytes(b"AppleDouble junk")
    (folder / "cat" / ".hidden.png").write_bytes(png(BLUE))
    write_images(folder / "cat" / ".ipynb_checkpoints", RED, 1)


def test_folder_walks_skip_hidden_and_system_entries(tmp_path):
    """The folder helpers leave out hidden and system entries and honour shots."""
    _messy(tmp_path)
    assert list(class_folders(tmp_path)) == ["cat"]
    assert [f.name for f in class_folders(tmp_path)["cat"]] == ["0.png", "1.png"]
    assert [f.name for f in class_folders(tmp_path, shots=1)["cat"]] == ["0.png"]
    assert [f.name for f in image_files(tmp_path / "cat", recursive=True)] == ["0.png", "1.png"]


def test_import_skips_system_folders_in_the_library_and_cli(ws, run, tmp_path):
    """Neither the library nor `fewshot import` makes classes of __MACOSX and the like."""
    _messy(tmp_path / "data")
    t = ws.create("lib", embedder="fake:color")
    assert t.add_examples_from_dir(tmp_path / "data", shots=1) == 1
    assert t.class_names() == ["cat"]
    assert run("create", "cli", "--embedder", "fake:color").exit_code == 0
    assert run("import", "cli", tmp_path / "data").exit_code == 0
    assert run("show", "cli", "--json").output.count('"name": "cat"') == 1
    assert ".ipynb" not in run("show", "cli").output


def test_add_examples_from_dir_reports_an_unreadable_file(ws, tmp_path):
    """The library import names the file it couldn't read, after adding the others."""
    write_images(tmp_path / "cat", RED, 1)
    (tmp_path / "cat" / "1.png").write_bytes(b"not an image")
    t = ws.create("t", embedder="fake:color")
    with pytest.raises(ValueError, match=r"1\.png"):
        t.add_examples_from_dir(tmp_path)
    assert len(t.config.examples) == 1


def test_an_unreadable_file_reads_as_empty(tmp_path):
    """A file that can't be read gives no bytes (and so an unreadable image), not an exception."""
    assert read_or_empty(tmp_path) == b""  # a folder


def test_import_folder_reports_images_left_out_and_moved(ws, tmp_path):
    """services.import_folder adds each class folder's images under its name, in one undo step,
    and reports by path the images it couldn't add and those it moved from another class."""
    t = two_each(ws)
    (tmp_path / "blue").mkdir()
    (tmp_path / "blue" / "r0.png").write_bytes(png(RED, noise=10, seed=0))  # now red: moves
    (tmp_path / "blue" / "bad.png").write_bytes(b"junk")
    write_images(tmp_path / "green", BLUE, 2, start=50)
    before = t.config.revision
    r = services.import_folder(t, tmp_path)
    assert len(r.added) == 3
    assert [(ex.label, was) for ex, was in r.moved] == [("blue", "red")]
    assert [f for f, _ in r.errors] == [str(tmp_path / "blue" / "bad.png")]
    assert t.config.revision == before + 1


def test_a_folder_gone_while_walking_is_left_out(tmp_path, monkeypatch):
    """A subfolder removed between being listed and being looked at is skipped, not an error."""
    write_images(tmp_path / "a", RED, 1)
    walked = [(str(tmp_path / "gone"), ["sub"], ["x.png"]), (str(tmp_path / "a"), [], ["0.png"])]
    monkeypatch.setattr("fewshot.folders.os.walk", lambda folder, followlinks: iter(walked))
    assert image_files(tmp_path, recursive=True) == [tmp_path / "a" / "0.png"]


def test_import_files_takes_an_image_once_per_folder_and_counts_progress(tmp_path):
    """The same image twice in one class folder is taken once, without a warning, and the next
    file takes its shot; an empty file is passed on to be reported; progress counts every file
    read, even past the total expected."""
    (tmp_path / "a").mkdir()
    for name in ("0.png", "1.png"):
        (tmp_path / "a" / name).write_bytes(png(RED))
    (tmp_path / "a" / "2.png").write_bytes(b"")
    write_images(tmp_path / "a", BLUE, 1, start=3)
    seen = []
    out = list(import_files(tmp_path, 2, "image", {}, lambda done, total: seen.append((done, total))))
    assert [(x[0].name, bool(x[1]), x[2]) for x in out] == [("0.png", True, "a"), ("2.png", False, "a")]
    assert seen == [(0, 2), (1, 2), (2, 3)]


def test_a_folder_also_reached_through_a_link_is_found_at_its_real_path(tmp_path):
    """Real folders are walked before symlinked ones, each in sorted order, so a folder reached
    both ways is found where it is, not through the link, whichever was made first; one reached
    through two links only is found through the first in sorted order."""
    r = tmp_path / "r"
    write_images(r / "n" / "target", RED, 1)
    (r / "a").symlink_to(r / "n" / "target")  # sorts before n
    (r / "m").mkdir()
    (r / "m" / "l").symlink_to(r / "n" / "target")  # in a real folder walked before n
    write_images(tmp_path / "outside", BLUE, 1, start=5)
    (r / "n" / "x").symlink_to(tmp_path / "outside")
    (r / "n" / "w").symlink_to(tmp_path / "outside")
    assert image_files(r, recursive=True) == [r / "n" / "target" / "0.png", r / "n" / "w" / "5.png"]
