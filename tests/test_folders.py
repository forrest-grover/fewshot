"""Walking image folders (fewshot.folders): hidden and system entries, unreadable files."""

import random
from collections import Counter

import pytest

from fewshot import folders, services
from fewshot.folders import LOOKING, Changed, Duplicate, class_folders, image_files, import_files, read_or_empty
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


def _reads(monkeypatch):
    """Record each file an import reads to find its image: (folder name, file name)."""
    real, seen = folders.file_id, []

    def file_id(path):
        seen.append((path.parent.name, path.name))
        return real(path)

    monkeypatch.setattr(folders, "file_id", file_id)
    return seen


def test_import_files_takes_an_image_once_per_folder_and_counts_progress(tmp_path, monkeypatch):
    """The same image twice in one class folder is taken once, without a warning, and the next
    file takes its shot; an empty file is passed on to be reported; with --shots, only the files
    needed are read: progress counts each read to find its image (the total growing as more of a
    folder is needed), then each taken read again."""
    (tmp_path / "a").mkdir()
    for name in ("0.png", "1.png"):
        (tmp_path / "a" / name).write_bytes(png(RED))
    (tmp_path / "a" / "2.png").write_bytes(b"")
    write_images(tmp_path / "a", BLUE, 1, start=3)
    seen, reads = [], _reads(monkeypatch)
    out = list(import_files(tmp_path, 2, "image", dict, lambda *a: seen.append(a)))
    assert [(x[0].name, bool(x[1]), x[2]) if isinstance(x, tuple) and len(x) == 3 else x
            for x in out] == [("0.png", True, "a"), ("2.png", False, "a")]
    assert seen == [(0, 2, LOOKING), (1, 2, LOOKING), (2, 3, LOOKING), (0, 2, None), (1, 2, None)]
    assert reads == [("a", "0.png"), ("a", "1.png"), ("a", "2.png")]  # never 3.png


def test_file_id_is_the_image_id_of_the_bytes(tmp_path):
    """A file's id, read in chunks, is ``image_id`` of its bytes; an empty or unreadable one has none."""
    (tmp_path / "x.png").write_bytes(X)
    (tmp_path / "empty.png").write_bytes(b"")
    assert folders.file_id(tmp_path / "x.png") == image_id(X)
    assert folders.file_id(tmp_path / "empty.png") is None
    assert folders.file_id(tmp_path / "missing.png") is None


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
    file taken, ("copy", file, class, other or None, kept) for each copy left out."""

    def rel(p):
        return p.relative_to(root).as_posix() if p else None

    return [("copy", rel(x.path), x.label, rel(x.other), x.kept) if isinstance(x, Duplicate)
            else ("add", rel(x[0]), x[2]) for x in out]


X, Y, Z, W = (png(c, noise=9, seed=i) for i, c in enumerate((RED, BLUE, GREEN, RED)))


def _labels(**by_class):
    """``import_files``'s ``labels``: the task's examples, as {image bytes: class} given by class."""
    return lambda: {image_id(data): label for label, data in by_class.items()}


def test_shots_never_move_an_example_out_of_its_own_folder(tmp_path, monkeypatch):
    """An example whose own class folder wasn't read in full (its copy there is past --shots)
    stays in its class: a copy of it in another folder is left out (and doesn't take a shot
    there), and it isn't moved; the files past --shots aren't read."""
    _files(tmp_path, {"a": {"0.png": Y, "1.png": Z, "2.png": X}, "b": {"0.png": X, "1.png": W}})
    reads = _reads(monkeypatch)
    out = list(import_files(tmp_path, 2, "image", _labels(a=X)))
    assert _sorted(out, tmp_path) == [("add", "a/0.png", "a"), ("add", "a/1.png", "a"),
                                      ("copy", "b/0.png", "b", None, "a"), ("add", "b/1.png", "b")]
    assert isinstance(out[2], Duplicate)
    assert out[2].reason == "an image has one class, and this one is an example of a already, so this copy was left " \
                            "out of b"
    assert ("a", "2.png") not in reads


def test_an_example_in_one_other_folder_twice_is_moved_there_once(tmp_path):
    """Two copies of an example in one other class folder are one folder: the example moves
    there, from the first copy, and the second is left out silently."""
    _files(tmp_path, {"b": {"0.png": X, "1.png": X, "2.png": Y}})
    out = _sorted(import_files(tmp_path, 2, "image", _labels(z=X)), tmp_path)
    assert out == [("add", "b/0.png", "b"), ("add", "b/2.png", "b")]


def test_an_example_moves_only_into_a_folder_with_a_shot_left(tmp_path):
    """An example found only in one other folder moves there only once every other folder was
    read in full, and only if that folder has a shot left for it; else it stays in its class, its
    copy left out."""
    _files(tmp_path / "one", {"a": {"0.png": Y}, "b": {"0.png": Z, "1.png": X}})
    out = _sorted(import_files(tmp_path / "one", 1, "image", _labels(z=X)), tmp_path / "one")
    assert out == [("add", "a/0.png", "a"), ("add", "b/0.png", "b")]  # b/1.png is never looked at
    out = _sorted(import_files(tmp_path / "one", 2, "image", _labels(z=X)), tmp_path / "one")
    assert out == [("add", "a/0.png", "a"), ("add", "b/0.png", "b"), ("add", "b/1.png", "b")]
    # a's first file is a copy of 0's, so a is read further; only then is X known to be in b alone,
    # whose shot went meanwhile to its next file
    _files(tmp_path / "two", {"0": {"0.png": Y}, "a": {"0.png": Y, "1.png": Z}, "b": {"0.png": X, "1.png": W}})
    out = _sorted(import_files(tmp_path / "two", 1, "image", _labels(z=X)), tmp_path / "two")
    assert out == [("add", "0/0.png", "0"), ("copy", "a/0.png", "a", "0/0.png", "0"), ("add", "a/1.png", "a"),
                   ("copy", "b/0.png", "b", None, "z"), ("add", "b/1.png", "b")]
    out = _sorted(import_files(tmp_path / "two", None, "image", _labels(z=X)), tmp_path / "two")
    assert ("add", "b/0.png", "b") in out


def test_copies_of_an_example_in_two_other_folders_take_no_shot(tmp_path):
    """An example in two other class folders (not its own) stays in its class; each copy is left
    out, naming the other, and doesn't use up a shot of its folder."""
    _files(tmp_path, {"a": {"0.png": X, "1.png": Y}, "b": {"0.png": X, "1.png": Z}})
    out = _sorted(import_files(tmp_path, 1, "image", _labels(z=X)), tmp_path)
    assert out == [("copy", "a/0.png", "a", "b/0.png", "z"), ("add", "a/1.png", "a"),
                   ("copy", "b/0.png", "b", "a/0.png", "z"), ("add", "b/1.png", "b")]


def test_a_new_image_in_three_folders_goes_to_the_first(tmp_path):
    """A new image in three class folders goes to the first; the other two copies are each left
    out once (a repeat in one folder silently), naming the one taken."""
    _files(tmp_path, {"a": {"0.png": X}, "b": {"0.png": X, "1.png": X}, "c": {"0.png": X}})
    out = list(import_files(tmp_path, None, "image", dict))
    assert _sorted(out, tmp_path) == [("add", "a/0.png", "a"), ("copy", "b/0.png", "b", "a/0.png", "a"),
                                      ("copy", "c/0.png", "c", "a/0.png", "a")]
    assert isinstance(out[1], Duplicate)
    assert out[1].reason == (f"the same image as {tmp_path / 'a' / '0.png'}; an image has one class, so this copy "
                             "was left out of b, and the image is in a")


def test_with_shots_a_new_image_goes_to_the_first_folder_it_is_found_in(tmp_path, monkeypatch):
    """With --shots, the files past a folder's shots aren't read, so a new image whose file in
    an earlier folder is past them goes to the later folder that reached it; a folder whose first
    file is a copy reads one more."""
    _files(tmp_path, {"a": {"0.png": Y, "1.png": X}, "b": {"0.png": X, "1.png": Z}})
    reads = _reads(monkeypatch)
    out = _sorted(import_files(tmp_path, 1, "image", dict), tmp_path)
    assert out == [("add", "a/0.png", "a"), ("add", "b/0.png", "b")]
    assert reads == [("a", "0.png"), ("b", "0.png")]
    _files(tmp_path, {"a": {"0.png": X, "1.png": Y}})
    reads.clear()
    out = _sorted(import_files(tmp_path, 1, "image", dict), tmp_path)
    assert out == [("add", "a/0.png", "a"), ("copy", "b/0.png", "b", "a/0.png", "a"), ("add", "b/1.png", "b")]
    assert reads == [("a", "0.png"), ("b", "0.png"), ("b", "1.png")]


def test_a_folder_whose_name_cant_be_a_class_is_left_out_of_planning(ws, tmp_path):
    """The files of a class folder whose name can't be a class aren't read, and are reported by
    the name; their images go to the other folders that have them, with no copy named."""
    _files(tmp_path, {"a\\x": {"0.png": X}, "berry": {"0.png": X, "1.png": Y}})
    out = list(import_files(tmp_path, None, "image", dict))
    assert out[0] == (tmp_path / "a\\x" / "0.png", b"", "a\\x")
    assert _sorted(out[1:], tmp_path) == [("add", "berry/0.png", "berry"), ("add", "berry/1.png", "berry")]
    r = services.import_folder(ws.create("t", embedder="fake:color"), tmp_path)
    assert [(f, why[:10]) for f, why in r.errors] == [(str(tmp_path / "a\\x" / "0.png"), "Class name")]
    assert not r.duplicates
    assert len(r.added) == 2


def test_copies_of_audio_are_called_audio_files(tmp_path):
    """The copies of an audio file left out are named as audio files, not images."""
    low = wav(LOW)
    _files(tmp_path, {"a": {"0.wav": low}, "b": {"0.wav": low, "1.wav": wav(HIGH)}})
    out = list(import_files(tmp_path, None, "audio", dict))
    copies = [x for x in out if isinstance(x, Duplicate)]
    assert [str(x) for x in copies] == [
        f"{tmp_path / 'b' / '0.wav'}: the same audio file as {tmp_path / 'a' / '0.wav'}; an audio file has one "
        "class, so this copy was left out of b, and the audio file is in a"]
    assert copies[0]._replace(lost=True).reason.endswith(
        f"and {tmp_path / 'a' / '0.wav'} wasn't imported (see above), so the audio file wasn't either")
    assert copies[0]._replace(other=None).reason == ("an audio file has one class, and this one is an example of a "
                                                     "already, so this copy was left out of b")


def test_a_file_that_changes_while_imported_is_left_out(ws, tmp_path, monkeypatch):
    """A file taken is read again to be added; if it isn't the image it was (or can be read now
    and couldn't be before), it is left out as changed: services.import_folder reports it as an
    error and Task.add_examples_from_dir raises, after adding the others. A copy of it left out
    says the image wasn't imported."""
    _files(tmp_path, {"a": {"0.png": X, "1.png": b"", "2.png": Y}, "b": {"0.png": X}})
    real = folders.read_or_empty

    def read(path):  # read again to be added (the first reads, to find the copies, are by file_id)
        if path.parent.name == "a" and path.name in ("0.png", "1.png"):
            return Z  # a/0.png is now a copy of nothing; a/1.png can be read now
        return real(path)

    monkeypatch.setattr(folders, "read_or_empty", read)
    out = list(import_files(tmp_path, None, "image", dict))
    assert out[:2] == [Changed(tmp_path / "a" / "0.png"), Changed(tmp_path / "a" / "1.png")]
    assert str(out[0]) == (f"{tmp_path / 'a' / '0.png'}: the image changed while the folder was imported; import "
                           "the folder again to add it")
    assert _sorted(out[2:], tmp_path) == [("add", "a/2.png", "a"), ("copy", "b/0.png", "b", "a/0.png", "a")]
    t = ws.create("t", embedder="fake:color")
    r = services.import_folder(t, tmp_path)
    assert [f for f, _ in r.errors] == [str(tmp_path / "a" / "0.png"), str(tmp_path / "a" / "1.png")]
    assert [why.endswith("wasn't imported (see above), so the image wasn't either")
            for _, why in r.duplicates] == [True]
    assert [e.source for e in t.config.examples] == ["2.png"]
    u = ws.create("u", embedder="fake:color")
    with pytest.warns(UserWarning, match="so the image wasn't either"), \
            pytest.raises(ValueError, match=r"0\.png: the image changed"):
        u.add_examples_from_dir(tmp_path)
    assert [e.source for e in ws.get("u").config.examples] == ["2.png"]


def test_a_copy_of_an_image_that_fails_to_be_added_says_it_went_nowhere(ws, tmp_path):
    """The same bad file in two class folders: the first is reported as unreadable, and the copy
    left out of the second says the image wasn't imported rather than that it is in the first."""
    _files(tmp_path, {"a": {"0.png": b"junk"}, "b": {"0.png": b"junk", "1.png": Y}})
    r = services.import_folder(ws.create("t", embedder="fake:color"), tmp_path)
    assert [f for f, _ in r.errors] == [str(tmp_path / "a" / "0.png")]
    assert [why.endswith("so the image wasn't either") for _, why in r.duplicates] == [True]
    u = ws.create("u", embedder="fake:color")
    with pytest.warns(UserWarning, match="so the image wasn't either"), pytest.raises(ValueError, match=r"0\.png"):
        u.add_examples_from_dir(tmp_path)


def test_an_import_reads_the_task_again_after_looking_for_copies(ws, tmp_path, monkeypatch):
    """A change another process makes while the folder's files are read (an example moved) is
    seen when the images are given their classes, and what the import reports moved is from that
    same read: the move is reported, not silently undone."""
    _files(tmp_path, {"apple": {"x.png": X, "y.png": Y}})
    t = ws.create("t", embedder="fake:color")
    services.import_folder(t, tmp_path)
    _files(tmp_path, {"apple": {"z.png": Z}})
    real = folders.file_id

    def file_id(path):
        if path.name == "z.png":  # meanwhile, another process moves x to zebra
            other = Workspace(ws.root).get("t")
            other.relabel(next(e.id for e in other.config.examples if e.source == "x.png"), "zebra")
        return real(path)

    monkeypatch.setattr(folders, "file_id", file_id)
    r = services.import_folder(t, tmp_path)
    assert [(e.source, was) for e, was in r.moved] == [("x.png", "zebra")]
    assert len(r.new) == 1


def _move_x_on_first_read(ws, monkeypatch):
    """While an import's files are read again to be added, another process moves x to zebra."""
    real = folders.read_or_empty

    def read(path):
        if path.name == "x.png":
            Workspace(ws.root).get("t").relabel(image_id(X), "zebra")
        return real(path)

    monkeypatch.setattr(folders, "read_or_empty", read)


def test_an_import_leaves_an_example_moved_while_its_files_are_added(ws, run, tmp_path, monkeypatch):
    """An example another process moves after the import chose its class (while the files are
    read again and added) stays where it was moved, and is reported as left there, with the file
    imported (not the name the example was stored under), not moved back nor counted as already
    in the task; the CLI and the library warn of it."""
    _files(tmp_path, {"apple": {"x.png": X, "y.png": Y, "z.png": Z}})
    t = ws.create("t", embedder="fake:color")
    t.add_examples([(X, "apple", "IMG_9.jpg"), (Y, "apple", "y.png")])
    _move_x_on_first_read(ws, monkeypatch)
    r = services.import_folder(t, tmp_path)
    assert {e.source: e.label for e in Workspace(ws.root).get("t").config.examples} == \
        {"IMG_9.jpg": "zebra", "y.png": "apple", "z.png": "apple"}
    x = str(tmp_path / "apple" / "x.png")
    assert [(e.source, e.label, wanted, f) for e, wanted, f in r.left] == [("IMG_9.jpg", "zebra", "apple", x)]
    assert not r.created  # zebra was made by the other process, not the import
    assert (r.moved, [e.source for e in r.unchanged], [e.source for e in r.new]) == ([], ["y.png"], ["z.png"])
    t.relabel(image_id(X), "apple")
    cli_run = run("import", "t", tmp_path)
    assert cli_run.exit_code == 0, cli_run.output
    assert f"{x}: left in zebra, where another process put it while the folder was imported" in cli_run.stderr
    assert "Nothing new: all 2 images are already in t; left 1 where another process put it (see above)" in \
        cli_run.stderr
    t.relabel(image_id(X), "apple")
    assert run("import", "t", tmp_path, "--strict").exit_code == 1
    t.relabel(image_id(X), "apple")
    with pytest.warns(UserWarning, match=r"x\.png: left in zebra.*would have put it in apple"):
        assert t.add_examples_from_dir(tmp_path) == 0
    assert {e.source: e.label for e in t.config.examples}["IMG_9.jpg"] == "zebra"


def _delete_x_on_first_read(ws, monkeypatch):
    """While an import's files are read again to be added, another process deletes example x."""
    real = folders.read_or_empty

    def read(path):
        if path.name == "x.png":
            Workspace(ws.root).get("t").delete_example(image_id(X))
        return real(path)

    monkeypatch.setattr(folders, "read_or_empty", read)


@pytest.mark.parametrize("move", [False, True])
def test_an_import_leaves_out_an_example_deleted_while_its_files_are_added(ws, run, tmp_path, monkeypatch, move):
    """An example another process deletes after the import chose its class (one the import kept
    in its class, or was moving to another) isn't added back: the import leaves it out and says
    so, rather than counting it as already in the task, or as moved; the CLI and the library
    warn of it. A copy of it left out says the image wasn't imported."""
    _files(tmp_path, {"apple": {"x.png": X, "y.png": Y, "z.png": Z}, "berry": {"x.png": X}})
    if move:  # x is in zebra, which has no folder, and in two folders: it would move to apple
        (tmp_path / "berry" / "x.png").unlink()
    t = ws.create("t", embedder="fake:color")
    t.add_examples([(X, "zebra" if move else "apple", "x.png"), (Y, "apple", "y.png")])
    _delete_x_on_first_read(ws, monkeypatch)
    r = services.import_folder(t, tmp_path)
    assert {e.source: e.label for e in Workspace(ws.root).get("t").config.examples} == {"y.png": "apple",
                                                                                        "z.png": "apple"}
    x = str(tmp_path / "apple" / "x.png")
    assert r.gone == [(x, "zebra" if move else "apple")]
    assert (r.moved, r.left, r.errors, r.copied) == ([], [], [], 0)
    assert ([e.source for e in r.unchanged], [e.source for e in r.new]) == (["y.png"], ["z.png"])
    assert [why.endswith("wasn't imported (see above), so the image wasn't either") for _, why in r.duplicates] == \
        [True] * (not move)
    t.add_examples([(X, "zebra" if move else "apple", "x.png")])
    cli_run = run("import", "t", tmp_path)
    assert cli_run.exit_code == 0, cli_run.output
    assert f"{x}: left out, as another process deleted it from {'zebra' if move else 'apple'} while the folder " \
        "was imported" in cli_run.stderr
    assert "Nothing new: all 2 images are already in t" in cli_run.stderr
    assert "left out 1 another process deleted meanwhile (see above)" in cli_run.stderr
    t.add_examples([(X, "zebra" if move else "apple", "x.png")])
    with pytest.warns(UserWarning, match=r"x\.png") as caught:
        assert t.add_examples_from_dir(tmp_path) == 0
    assert sorted(str(w.message).startswith(f"{x}: left out, as another process deleted it") for w in caught) == \
        [False] * (not move) + [True]  # (and the copy in berry)
    assert image_id(X) not in {e.id for e in t.config.examples}


def test_an_import_says_what_another_process_changed_beside_what_it_imported(ws, run, tmp_path, monkeypatch):
    """The summary of an import that imported something too says what another process moved or
    deleted meanwhile; an import that found nothing else says just that."""
    _files(tmp_path, {"apple": {"x.png": X, "y.png": Y, "z.png": Z}})
    t = ws.create("t", embedder="fake:color")
    t.add_examples([(X, "apple", "x.png")])
    _delete_x_on_first_read(ws, monkeypatch)
    out = run("import", "t", tmp_path).stderr
    assert "Imported 2 images into t, left out 1 another process deleted meanwhile (see above); t now has" in out
    t.delete_examples([image_id(Y), image_id(Z)])
    t.add_examples([(X, "apple", "x.png")])
    (tmp_path / "apple" / "y.png").unlink()
    (tmp_path / "apple" / "z.png").unlink()
    out = run("import", "t", tmp_path)
    assert (out.exit_code, "Nothing imported: left out 1 another process deleted meanwhile" in out.stderr) == (0, True)
    t.add_examples([(X, "apple", "x.png")])
    out = run("import", "t", tmp_path, "--strict")
    assert (out.exit_code, "Left 1 image as another process changed it meanwhile (--strict)" in out.stderr) == \
        (1, True)


def test_add_examples_leaves_out_an_example_deleted_since_was(ws):
    """Task.add_examples with ``was`` doesn't add back an image ``was`` has as an example but the
    task no longer does (another process deleted it): it gives a DeletedMeanwhile, naming the
    class it was in, also for an older task's 16-character id; without ``was`` it is added."""
    t = ws.create("t", embedder="fake:color")
    out = t.add_examples([(X, "apple", "x.png"), (Y, "apple", "y.png"), (Z, "apple", "z.png")],
                         was={image_id(X): "zebra", image_id(Y)[:16]: "berry"})
    assert [type(r).__name__ for r in out] == ["DeletedMeanwhile", "DeletedMeanwhile", "Example"]
    assert [r.label for r in out] == ["zebra", "berry", "apple"]
    assert str(out[0]) == "deleted from zebra by another process meanwhile, so it wasn't added back"
    assert [e.source for e in t.config.examples] == ["z.png"]
    assert t.add_examples([(X, "apple", "x.png")])[0].label == "apple"


def test_add_examples_keeps_an_example_changed_since_was(ws):
    """Task.add_examples with ``was`` leaves an example whose class isn't what ``was`` says (moved
    or added by another process) as it is, and adds the rest as ever."""
    t = ws.create("t", embedder="fake:color")
    old = t.add_example(X, "zebra", "x.png")
    out = t.add_examples([(X, "apple", "x.png"), (Y, "apple", "y.png"), (Z, "apple", "z.png"), (b"", "apple", "e")],
                         was={old.id: "apple"})
    assert [r.label if not isinstance(r, ValueError) else "error" for r in out] == ["zebra", "apple", "apple", "error"]
    assert t.add_examples([(Y, "berry", "y.png")], was={old.id: "zebra"})[0].label == "apple"  # y: apple, not None
    assert t.add_examples([(X, "berry", "x.png")], was={old.id: "zebra"})[0].label == "berry"


def test_an_import_plans_once_however_many_rounds_it_takes(ws, tmp_path, monkeypatch):
    """With --shots, each round of reading more files only counts what each folder takes: the
    plan (each file's place, the copies) is made once, at the end, so a chain of copies that
    takes a round per folder doesn't cost a plan per round."""
    images = [png(RED, noise=9, seed=i) for i in range(6)]
    _files(tmp_path, {f"c{i}": {"0.png": images[max(i - 1, 0)], "1.png": images[i]} for i in range(5)})
    plans, real = [], folders._ordered  # pylint: disable=protected-access

    def ordered(*a):
        plans.append(1)
        return real(*a)

    monkeypatch.setattr(folders, "_ordered", ordered)
    t = ws.create("t", embedder="fake:color")
    r = services.import_folder(t, tmp_path, shots=1)
    assert (len(r.added), len(r.duplicates), len(plans)) == (5, 4, 1)


def test_add_examples_from_dir_reads_the_task_again_first(ws, tmp_path):
    """Task.add_examples_from_dir sees examples another process added since the task was read:
    one of them in two other class folders stays in its class, as with `fewshot import`."""
    _files(tmp_path, {"a": {"0.png": X}, "b": {"0.png": X}})
    t = ws.create("t", embedder="fake:color")
    Workspace(ws.root).get("t").add_example(X, "z", "x.png")  # another process
    with pytest.warns(UserWarning, match="and the image is in z"):
        assert t.add_examples_from_dir(tmp_path) == 0
    assert [e.label for e in t.config.examples] == ["z"]


def _random_folder(root, rnd):
    """A random folder of 2 or 3 classes, each of 1 to 5 files drawn from 6 images (so many are
    copies, in one folder or several)."""
    images = [png(RED, noise=9, seed=i) for i in range(6)]
    for label in ("apple", "berry", "cherry")[:rnd.randint(2, 3)]:
        (root / label).mkdir(parents=True)
        for i in range(rnd.randint(1, 5)):
            (root / label / f"{rnd.randint(0, 9)}{i}.png").write_bytes(images[rnd.randint(0, 5)])


def _labels_of(t):
    return {e.id: e.label for e in t.config.examples}


@pytest.mark.parametrize("seed", range(40))
def test_imports_of_random_folders_are_idempotent(ws, tmp_path, seed):
    """Over random folders: importing twice (in full, or with the same --shots) changes nothing
    the second time, no class gets more than --shots, a full import then one with --shots changes
    nothing, and a full import over a task an older version imported the folder into (every file
    added in order, so each image ended in the last folder that has it) changes nothing."""
    rnd = random.Random(seed)
    _random_folder(tmp_path / "d", rnd)
    k = rnd.randint(1, 3)
    full = ws.create("full", embedder="fake:color")
    services.import_folder(full, tmp_path / "d")
    again = services.import_folder(full, tmp_path / "d")
    assert (again.new, again.moved) == ([], [])
    after = services.import_folder(full, tmp_path / "d", k)
    assert (after.new, after.moved) == ([], [])
    shots = ws.create("shots", embedder="fake:color")
    services.import_folder(shots, tmp_path / "d", k)
    assert max(Counter(_labels_of(shots).values()).values()) <= k
    again = services.import_folder(shots, tmp_path / "d", k)
    assert (again.new, again.moved) == ([], [])
    old = ws.create("old", embedder="fake:color")
    old.add_examples([(f.read_bytes(), label, f.name) for label, files in class_folders(tmp_path / "d").items()
                      for f in files])
    before = _labels_of(old)
    over = services.import_folder(old, tmp_path / "d")
    assert (over.new, over.moved, _labels_of(old)) == ([], [], before)


def test_a_class_folder_is_planned_under_the_class_name_it_gets(ws, tmp_path):
    """A class folder named with surrounding spaces is the class it makes, stripped: an example
    of that class in it stays there (rather than its file being left out as a copy of itself),
    importing again changes nothing, and "cat" beside "cat " is refused as one class twice."""
    _files(tmp_path, {" cat ": {"x.png": X, "y.png": Y}, "dog": {"x.png": X}})
    assert list(class_folders(tmp_path)) == ["cat", "dog"]
    t = ws.create("t", embedder="fake:color")
    t.add_examples([(X, "cat", "x.png")])
    r = services.import_folder(t, tmp_path)
    assert ([e.source for e in r.unchanged], [e.source for e in r.new]) == (["x.png"], ["y.png"])
    assert [f for f, _ in r.duplicates] == [str(tmp_path / "dog" / "x.png")]
    assert t.class_names() == ["cat"]
    again = services.import_folder(t, tmp_path)
    assert (again.new, again.moved, len(again.unchanged)) == ([], [], 2)
    _files(tmp_path, {"cat": {"z.png": Z}})
    with pytest.raises(ValueError, match=r"both read as class 'cat' \(class names are stripped of spaces\)"):
        class_folders(tmp_path)
