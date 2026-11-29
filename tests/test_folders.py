"""Walking image folders (fewshot.folders): hidden and system entries, unreadable files."""

import pytest

from fewshot import folders, services
from fewshot.folders import Changed, Duplicate, class_folders, image_files, import_files, read_or_empty
from fewshot.images import image_id
from fewshot.store import Workspace
from tests.conftest import BLUE, GREEN, HIGH, LOW, RED, png, two_each, wav, write_images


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
    file takes its shot; an empty file is passed on to be reported; progress counts each file read
    to find its image, then each taken read again."""
    (tmp_path / "a").mkdir()
    for name in ("0.png", "1.png"):
        (tmp_path / "a" / name).write_bytes(png(RED))
    (tmp_path / "a" / "2.png").write_bytes(b"")
    write_images(tmp_path / "a", BLUE, 1, start=3)
    seen = []
    out = list(import_files(tmp_path, 2, "image", {}, lambda done, total: seen.append((done, total))))
    assert [(x[0].name, bool(x[1]), x[2]) if isinstance(x, tuple) and len(x) == 3 else x
            for x in out] == [("0.png", True, "a"), ("2.png", False, "a")]
    assert seen == [(0, 8), (1, 8), (2, 8), (3, 8), (4, 6), (5, 6)]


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


def _files(root, layout):
    """Write ``layout`` ({class: {file name: bytes}}) under ``root``."""
    for label, files in layout.items():
        (root / label).mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (root / label / name).write_bytes(data)


def _sorted(out, root):
    """``import_files``'s output, with paths relative to ``root``: ("add", file, class) for each
    file taken, ("copy", file, class, other, kept, cut) for each copy left out."""

    def rel(p):
        return p.relative_to(root).as_posix()

    return [("copy", rel(x.path), x.label, rel(x.other), x.kept, x.cut) if isinstance(x, Duplicate)
            else ("add", rel(x[0]), x[2]) for x in out]


X, Y, Z, W = (png(c, noise=9, seed=i) for i, c in enumerate((RED, BLUE, GREEN, RED)))


def test_shots_never_move_an_example_out_of_its_own_folder(tmp_path):
    """An example whose own class folder has a copy past --shots stays in its class: a copy of it
    in another folder is left out (and doesn't take a shot there), and it isn't moved."""
    _files(tmp_path, {"a": {"0.png": Y, "1.png": Z, "2.png": X}, "b": {"0.png": X, "1.png": W}})
    out = _sorted(import_files(tmp_path, 2, "image", {image_id(X): "a"}), tmp_path)
    assert out == [("add", "a/0.png", "a"), ("add", "a/1.png", "a"),
                   ("copy", "b/0.png", "b", "a/2.png", "a", False), ("add", "b/1.png", "b")]


def test_an_example_in_one_other_folder_twice_is_moved_there_once(tmp_path):
    """Two copies of an example in one other class folder are one folder: the example moves
    there, from the first copy, and the second is left out silently."""
    _files(tmp_path, {"b": {"0.png": X, "1.png": X, "2.png": Y}})
    out = _sorted(import_files(tmp_path, 2, "image", {image_id(X): "z"}), tmp_path)
    assert out == [("add", "b/0.png", "b"), ("add", "b/2.png", "b")]


def test_copies_of_an_example_in_two_other_folders_take_no_shot(tmp_path):
    """An example in two other class folders (not its own) stays in its class; each copy is left
    out, naming the other, and doesn't use up a shot of its folder."""
    _files(tmp_path, {"a": {"0.png": X, "1.png": Y}, "b": {"0.png": X, "1.png": Z}})
    out = _sorted(import_files(tmp_path, 1, "image", {image_id(X): "z"}), tmp_path)
    assert out == [("copy", "a/0.png", "a", "b/0.png", "z", False), ("add", "a/1.png", "a"),
                   ("copy", "b/0.png", "b", "a/0.png", "z", False), ("add", "b/1.png", "b")]


def test_a_new_image_in_three_folders_goes_to_the_first(tmp_path):
    """A new image in three class folders goes to the first; the other two copies are each left
    out once (a repeat in one folder silently), naming the one taken."""
    _files(tmp_path, {"a": {"0.png": X}, "b": {"0.png": X, "1.png": X}, "c": {"0.png": X}})
    out = list(import_files(tmp_path, None, "image", {}))
    assert _sorted(out, tmp_path) == [("add", "a/0.png", "a"), ("copy", "b/0.png", "b", "a/0.png", "a", False),
                                      ("copy", "c/0.png", "c", "a/0.png", "a", False)]
    assert isinstance(out[1], Duplicate)
    assert out[1].reason == (f"the same image as {tmp_path / 'a' / '0.png'}; an image has one class, so this copy "
                             "was left out of b, and the image is in a")


def test_a_new_image_whose_first_folder_cuts_it_isnt_imported(tmp_path):
    """A new image goes to the first folder that has it even when its file there is past --shots;
    so it isn't imported, and the copy left out of the other folder says so."""
    _files(tmp_path, {"a": {"0.png": Y, "1.png": X}, "b": {"0.png": X, "1.png": Z}})
    out = list(import_files(tmp_path, 1, "image", {}))
    assert _sorted(out, tmp_path) == [("add", "a/0.png", "a"), ("copy", "b/0.png", "b", "a/1.png", "a", True),
                                      ("add", "b/1.png", "b")]
    assert isinstance(out[1], Duplicate)
    assert out[1].reason.endswith("left out of b, and it goes to a, where its file is past --shots, so it wasn't "
                                  "imported")


def test_copies_of_audio_are_called_audio_files(tmp_path):
    """The copies of an audio file left out are named as audio files, not images."""
    low = wav(LOW)
    _files(tmp_path, {"a": {"0.wav": low}, "b": {"0.wav": low, "1.wav": wav(HIGH)}})
    out = list(import_files(tmp_path, None, "audio", {}))
    assert [str(x) for x in out if isinstance(x, Duplicate)] == [
        f"{tmp_path / 'b' / '0.wav'}: the same audio file as {tmp_path / 'a' / '0.wav'}; an audio file has one "
        "class, so this copy was left out of b, and the audio file is in a"]


def test_a_file_that_changes_while_imported_is_left_out(ws, tmp_path, monkeypatch):
    """A file taken is read again to be added; if it isn't the image it was (or can be read now
    and couldn't be before), it is left out as changed: services.import_folder reports it as an
    error and Task.add_examples_from_dir raises, after adding the others."""
    _files(tmp_path, {"a": {"0.png": X, "1.png": b"", "2.png": Y}, "b": {"0.png": X}})
    real, reads = folders.read_or_empty, dict[tuple[str, str], int]()

    def read(path):
        reads[path.name, path.parent.name] = n = reads.get((path.name, path.parent.name), 0) + 1
        if n == 2 and path.parent.name == "a" and path.name in ("0.png", "1.png"):
            return Z  # a/0.png is now a copy of nothing; a/1.png can be read now
        return real(path)

    monkeypatch.setattr(folders, "read_or_empty", read)
    out = list(import_files(tmp_path, None, "image", {}))
    assert out[:2] == [Changed(tmp_path / "a" / "0.png"), Changed(tmp_path / "a" / "1.png")]
    assert str(out[0]) == (f"{tmp_path / 'a' / '0.png'}: the image changed while the folder was imported; import "
                           "the folder again to add it")
    assert _sorted(out[2:], tmp_path) == [("add", "a/2.png", "a"), ("copy", "b/0.png", "b", "a/0.png", "a", False)]
    t = ws.create("t", embedder="fake:color")
    reads.clear()
    r = services.import_folder(t, tmp_path)
    assert [f for f, _ in r.errors] == [str(tmp_path / "a" / "0.png"), str(tmp_path / "a" / "1.png")]
    assert [e.source for e in t.config.examples] == ["2.png"]
    reads.clear()
    u = ws.create("u", embedder="fake:color")
    with pytest.warns(UserWarning, match="out of b"), pytest.raises(ValueError, match=r"0\.png: the image changed"):
        u.add_examples_from_dir(tmp_path)
    assert [e.source for e in ws.get("u").config.examples] == ["2.png"]


def test_add_examples_from_dir_reads_the_task_again_first(ws, tmp_path):
    """Task.add_examples_from_dir sees examples another process added since the task was read:
    one of them in two other class folders stays in its class, as with `fewshot import`."""
    _files(tmp_path, {"a": {"0.png": X}, "b": {"0.png": X}})
    t = ws.create("t", embedder="fake:color")
    Workspace(ws.root).get("t").add_example(X, "z", "x.png")  # another process
    with pytest.warns(UserWarning, match="and the image is in z"):
        assert t.add_examples_from_dir(tmp_path) == 0
    assert [e.label for e in t.config.examples] == ["z"]
