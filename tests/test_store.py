"""Workspace and Task: on-disk layout, validation and mutations, renaming, tags, notes and
descriptions."""

import io
import json
import logging
import os
import unicodedata
import warnings
from pathlib import Path

import pytest
from PIL import Image

from fewshot import embedders, fsutil, history, models, services, store
from fewshot.images import image_id, load_image
from fewshot.models import Example, TaskConfig
from fewshot.store import Workspace
from fewshot.text import (
    MAX_DESCRIPTION,
    MAX_PROMPTS,
    check_class_name,
    check_tag,
    check_template,
    closest,
    near_miss,
    prompts,
)
from tests.conftest import BLUE, GREEN, RED, png, red_green_task, two_each

pytestmark = pytest.mark.posix_fs  # also run on macOS: see .github/workflows/ci.yml


def jpeg(size=(4, 2), orientation=None, mode="RGB"):
    """JPEG bytes, optionally tagged with an EXIF orientation."""
    im = Image.new(mode, size, (10, 20, 30) if mode == "RGB" else 128)
    exif = im.getexif()
    if orientation:
        exif[0x0112] = orientation
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def saved(task):
    """The task's config as currently written on disk."""
    return json.loads((task.path / "task.json").read_text())


# ---- module helpers ---------------------------------------------------
def test_default_root_uses_env_or_local_folder(monkeypatch, tmp_path):
    """$FEWSHOT_HOME wins; otherwise ./fewshot_data, always absolute."""
    monkeypatch.setenv("FEWSHOT_HOME", str(tmp_path / "home"))
    assert store.default_root() == (tmp_path / "home").resolve()
    monkeypatch.delenv("FEWSHOT_HOME")
    monkeypatch.chdir(tmp_path)
    assert store.default_root() == (tmp_path / "fewshot_data").resolve()
    for empty in ("", " "):  # empty counts as unset, not as the current folder
        monkeypatch.setenv("FEWSHOT_HOME", empty)
        assert store.default_root() == (tmp_path / "fewshot_data").resolve()


def test_image_id_is_content_hash():
    """Same bytes give the same 32-hex (128-bit) id; different bytes differ."""
    a = image_id(b"abc")
    assert a == "ba7816bf8f01cfea414140de5dae2223"
    assert image_id(b"abc") == a
    assert image_id(b"abd") != a


def test_load_image_converts_to_upright_rgb():
    """Greyscale becomes RGB and EXIF rotation is applied."""
    grey = load_image(jpeg(mode="L"))
    assert grey.mode == "RGB"
    assert grey.size == (4, 2)
    rotated = load_image(jpeg(orientation=6))
    assert rotated.size == (2, 4)


@pytest.mark.parametrize("data", [b"", b"not an image", png(RED)[:30]])
def test_load_image_rejects_unreadable_bytes(data):
    """Garbage and truncated files raise ValueError, not a PIL error."""
    with pytest.raises(ValueError, match="Not a readable image"):
        load_image(data)


# ---- workspace --------------------------------------------------------
def test_workspace_default_root(monkeypatch, tmp_path):
    """Without a root the workspace lives in $FEWSHOT_HOME and creates tasks/."""
    monkeypatch.setenv("FEWSHOT_HOME", str(tmp_path / "home"))
    w = Workspace()
    assert w.root == (tmp_path / "home").resolve()
    assert (w.root / "tasks").is_dir()
    assert w.cache_path == w.root / "cache.sqlite"


def test_create_writes_task_folder(ws):
    """A new task has an images folder and a task.json at revision 1."""
    t = ws.create("pets", embedder="fake:color", classifier="knn", text_weight=0.5)
    assert t.name == "pets"
    assert t.path == ws.root / "tasks" / "pets"
    assert (t.path / "images").is_dir()
    assert not (t.path / "task.json.tmp").exists()
    on_disk = saved(t)
    assert on_disk["revision"] == 1
    assert on_disk["classifier"] == "knn"
    assert on_disk["text_weight"] == 0.5
    assert ws.get("pets") is t


@pytest.mark.parametrize("name", ["", "-x", "a b", "../x", "x" * 65, "é", "foo\n"])
def test_create_rejects_bad_names(ws, name):
    """Names must be safe folder names."""
    with pytest.raises(ValueError, match="Task names use"):
        ws.create(name)


def test_create_rejects_duplicates_and_unknown_classifier(ws):
    """Existing names and unknown classifiers fail without leaving a folder behind."""
    ws.create("a")
    with pytest.raises(ValueError, match="already exists"):
        ws.create("a")
    with pytest.raises(ValueError, match="Unknown classifier 'svm'"):
        ws.create("b", classifier="svm")
    assert not (ws.root / "tasks" / "b").exists()


def test_the_library_checks_a_chosen_embedder(ws, tmp_path):
    """A spec given to create, or a new one to update_settings, must load (whoever calls), so a
    typo fails there and not at the first prediction; the check is the workspace's to choose."""
    with pytest.raises(ValueError, match="Could not load embedder 'nobackend:typo'"):
        ws.create("x", embedder="nobackend:typo")
    assert not list((ws.root / "tasks").iterdir())
    t = ws.create("t", embedder="fake:color")
    with pytest.raises(ValueError, match="Could not load embedder 'bogus:zzz'"):
        t.update_settings(embedder="bogus:zzz")
    assert ws.get("t").config.embedder == "fake:color"
    ws.create("d")  # no embedder given: nothing to check (or load)
    checked: list[str] = []
    own = Workspace(tmp_path / "own", embedder_ok=checked.append)
    own.create("a", embedder="any:thing").update_settings(embedder="other:x", classifier="knn")
    Workspace(own.root, embedder_ok=checked.append).get("a").update_settings(embedder="other:y")
    assert checked == ["any:thing", "other:x", "other:y"]


def test_get_list_and_reload(ws):
    """get() caches, loads from disk in a fresh workspace, and rejects bad or missing names."""
    ws.create("b")
    ws.create("a")
    (ws.root / "tasks" / "not-a-task").mkdir()  # folder without task.json
    (ws.root / "tasks" / "stray.txt").write_text("x")
    assert [t.name for t in ws.list_tasks()] == ["a", "b"]
    fresh = Workspace(ws.root)
    loaded = fresh.get("a")
    assert loaded is not ws.get("a")
    assert loaded.config == ws.get("a").config
    assert fresh.get("a") is loaded
    for name in ["missing", "not-a-task", "../tasks/a"]:
        with pytest.raises(KeyError, match="No task"):
            fresh.get(name)


def test_delete_removes_folder(ws):
    """Deleting a task removes its folder; it can then no longer be loaded."""
    t = ws.create("gone")
    ws.delete("gone")
    assert not t.path.exists()
    assert ws.list_tasks() == []
    with pytest.raises(KeyError):
        ws.get("gone")


# ---- settings ---------------------------------------------------------
def test_update_settings(ws):
    """Allowed settings persist and bump the revision; others are rejected unchanged."""
    t = ws.create("t")
    t.update_settings(classifier="logreg", classifier_params={"C": 2.0}, reject_below=0.5)
    on_disk = saved(t)
    assert on_disk["classifier"] == "logreg"
    assert on_disk["classifier_params"] == {"C": 2.0}
    assert on_disk["reject_below"] == 0.5
    assert on_disk["revision"] == 2
    with pytest.raises(ValueError, match=r"Unknown settings: \['name'\]"):
        t.update_settings(name="other")
    with pytest.raises(ValueError, match="Unknown classifier 'svm'"):
        t.update_settings(classifier="svm")
    with pytest.raises(ValueError, match="text_weight: Input should be a valid number"):
        t.update_settings(text_weight="abc")
    with pytest.raises(ValueError, match="reject_below must be between -1 and 1"):
        t.update_settings(reject_below=-5)
    with pytest.raises(ValueError, match="Unknown parameter 'k' for logreg"):
        t.update_settings(classifier_params={"k": 3})
    assert t.config.classifier == "logreg"
    assert t.config.text_weight == 1.0
    assert t.config.revision == 2
    assert [x.name for x in ws.list_tasks()] == ["t"]  # still loadable


# ---- classes ----------------------------------------------------------
def test_upsert_class(ws):
    """Upsert strips names, creates once, and only overwrites an explicit description."""
    t = ws.create("t")
    c = t.upsert_class("  cat ", "a cat")
    assert c.name == "cat"
    assert c.description == "a cat"
    assert t.upsert_class("cat") == c
    assert t.upsert_class("cat", "").description == ""
    assert t.config.classes[0].description == ""
    assert t.class_names() == ["cat"]
    t.upsert_class("dog")
    assert [x["name"] for x in saved(t)["classes"]] == ["cat", "dog"]
    with pytest.raises(ValueError, match="Class name is empty"):
        t.upsert_class("   ")


def test_describe_classes(ws):
    """Templates fill empty descriptions (or all with overwrite) and report the count."""
    t = ws.create("t")
    t.upsert_class("golden_retriever")
    t.upsert_class("cat", "kept")
    with pytest.raises(ValueError, match="must contain"):
        t.describe_classes("a photo")
    assert t.describe_classes("a photo of a {}") == 1
    assert [c.description for c in t.config.classes] == ["a photo of a golden retriever", "kept"]
    assert t.describe_classes("{}!", overwrite=True) == 2
    assert [c["description"] for c in saved(t)["classes"]] == ["golden retriever!", "cat!"]
    # Only the literal {} is substituted; other braces are kept, and every {} is filled.
    t.describe_classes("{} {name} {}", overwrite=True)
    assert t.config.classes[1].description == "cat {name} cat"


def test_rename_class(ws):
    """Renaming relabels only that class's examples and rejects clashes or empty names."""
    t = ws.create("t")
    r = t.add_example(png(RED), "red")
    g = t.add_example(png(GREEN), "green")
    t.rename_class("red", " rouge ")
    assert t.class_names() == ["rouge", "green"]
    assert t.example(r.id).label == "rouge"
    assert t.example(g.id).label == "green"
    with pytest.raises(ValueError, match="already exists"):
        t.rename_class("rouge", "green")
    with pytest.raises(ValueError, match="Class name is empty"):
        t.rename_class("rouge", "  ")
    with pytest.raises(KeyError, match="No class 'red'"):
        t.rename_class("red", "x")
    assert [e["label"] for e in saved(t)["examples"]] == ["rouge", "green"]


def test_delete_class_removes_examples_and_files(ws, monkeypatch):
    """Deleting a class deletes its examples and (with no undo history kept) image files, and
    returns how many."""
    monkeypatch.setattr(history, "HISTORY_KEPT", 0)
    t = ws.create("t")
    r1 = t.add_example(png(RED), "red")
    t.add_example(png(RED, noise=5), "red")
    g = t.add_example(png(GREEN), "green")
    red_file = t.image_path(r1.id)
    (t.path / t.config.examples[1].file).unlink()  # an already-missing file is fine
    assert t.delete_class("red") == 2
    assert not red_file.exists()
    assert t.image_path(g.id).exists()
    assert t.class_names() == ["green"]
    assert [e.id for e in t.config.examples] == [g.id]
    with pytest.raises(KeyError, match="No class 'red'"):
        t.delete_class("red")


# ---- examples ---------------------------------------------------------
def test_add_example_stores_file_and_creates_class(ws):
    """Images are stored under their content id with the right extension."""
    t = ws.create("t")
    t.upsert_class("red")
    p = t.add_example(png(RED), "red", "r.png")
    j = t.add_example(jpeg(), " new ", "x.jpg")
    assert p.file == f"images/{image_id(png(RED))}.png"
    assert p.source == "r.png"
    assert j.file.endswith(".jpg")
    assert j.label == "new"
    assert (t.path / j.file).read_bytes() == jpeg()
    assert t.class_names() == ["red", "new"]
    assert [e["id"] for e in saved(t)["examples"]] == [p.id, j.id]
    again = t.add_example(png(RED), "new", "copy.png")
    assert again.id == p.id
    assert again.label == "new"
    assert again.source == "r.png"
    assert t.example(p.id) == again
    assert len(t.config.examples) == 2


def test_add_example_recreates_missing_images_folder(ws):
    """A task whose images/ folder vanished still accepts examples."""
    t = ws.create("t")
    (t.path / "images").rmdir()
    e = t.add_example(png(RED), "red")
    assert t.image_path(e.id).is_file()


def test_add_example_rejects_empty_label(ws):
    """A blank label is an error and nothing is written."""
    t = ws.create("t")
    with pytest.raises(ValueError, match="Class name is empty"):
        t.add_example(png(RED), "  ")
    assert t.config.examples == []
    assert not list((t.path / "images").iterdir())


def test_add_examples_from_dir(ws, tmp_path):
    """Only image files directly inside class folders are imported; the count returned is of the
    images added (or moved), not those already examples of their class."""
    src = tmp_path / "src"
    (src / "red" / "nested").mkdir(parents=True)
    (src / "green").mkdir()
    (src / "red" / "a.PNG").write_bytes(png(RED))
    (src / "red" / "notes.txt").write_text("skip")
    (src / "red" / "nested" / "b.png").write_bytes(png(RED, noise=9))
    (src / "green" / "c.png").write_bytes(png(GREEN))
    (src / "loose.png").write_bytes(png(GREEN, noise=9))
    t = ws.create("t")
    assert t.add_examples_from_dir(src) == 2
    assert t.class_names() == ["green", "red"]
    assert [(e.label, e.source) for e in t.config.examples] == [("green", "c.png"), ("red", "a.PNG")]
    (src / "red" / "a.PNG").rename(src / "green" / "a.png")  # moves it to green
    assert t.add_examples_from_dir(src) == 1
    assert t.add_examples_from_dir(src) == 0


def test_example_lookup_relabel_and_delete(ws, monkeypatch):
    """Examples can be found, moved between classes and deleted with their file."""
    monkeypatch.setattr(history, "HISTORY_KEPT", 0)
    t = ws.create("t")
    e = t.add_example(png(RED), "red")
    t.upsert_class("blue")
    with pytest.raises(KeyError, match="No example 'nope'"):
        t.example("nope")
    assert t.relabel(e.id, "blue").label == "blue"
    assert t.relabel(e.id, " green ").label == "green"
    assert t.class_names() == ["red", "blue", "green"]
    assert saved(t)["examples"][0]["label"] == "green"
    path = t.image_path(e.id)
    t.delete_example(e.id)
    assert not path.exists()
    assert t.config.examples == []
    assert saved(t)["examples"] == []
    with pytest.raises(KeyError):
        t.delete_example(e.id)


def test_summary_counts_every_class(ws):
    """Summary lists all classes, including empty ones."""
    t = ws.create("t", embedder="fake:color")
    t.add_example(png(RED), "red")
    t.add_example(png(RED, noise=5), "red")
    t.upsert_class("empty")
    s = t.summary()
    assert s["counts"] == {"red": 2, "empty": 0}
    assert (s["name"], s["embedder"], s["classifier"], s["n_classes"], s["n_examples"]) == (
        "t", "fake:color", "gda", 2, 2)
    assert s["created"] == t.config.created


def test_task_config_defaults():
    """A bare config uses the default embedder and the GDA classifier."""
    cfg = TaskConfig(name="x")
    assert cfg.embedder == embedders.DEFAULT_SPEC
    assert cfg.classifier == "gda"
    assert cfg.revision == 0


def test_create_race_is_a_clean_error(ws, monkeypatch):
    """If another create wins between the name check and mkdir, the loser gets ValueError saying
    so (the rival's folder is still empty: its task is being made)."""
    real_mkdir = Path.mkdir

    def mkdir_after_rival(self, *args, **kwargs):
        if self.name == "t" and not self.exists():
            real_mkdir(self)  # a concurrent create got there first
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir_after_rival)
    with pytest.raises(ValueError, match=r"^Task 't' is being made, or its empty folder tasks/t was left behind"):
        ws.create("t")


def test_a_file_in_the_way_of_a_task_is_named(ws):
    """A file where a task's folder would be is no task (not found), and a create says so."""
    (ws.root / "tasks").mkdir(parents=True, exist_ok=True)
    (ws.root / "tasks" / "f").write_text("")
    with pytest.raises(KeyError, match="No task"):
        ws.get("f")
    with pytest.raises(ValueError, match=r"^tasks/f is a file, not a task, but takes its name: move it away$"):
        ws.create("f")


def test_links_to_nothing_in_the_way_of_a_task_are_named(ws):
    """A link to nothing where a task's folder would be, or a folder whose task.json is one, is no
    task, and a create or rename says which, not that the task exists or has no task.json."""
    ws.create("a")
    tasks = ws.root / "tasks"
    (tasks / "d").symlink_to(tasks / "nowhere")
    (tasks / "j").mkdir()
    (tasks / "j" / "task.json").symlink_to(tasks / "nowhere.json")
    for make in (lambda: ws.create("d"), lambda: ws.rename("a", "d")):
        with pytest.raises(ValueError, match=r"^tasks/d is a link to something that isn't there, not a task"):
            make()
    for make in (lambda: ws.create("j"), lambda: ws.rename("a", "j")):
        with pytest.raises(ValueError, match=r"^tasks/j/task.json is a link to something that isn't there, so "
                                             r"tasks/j isn't a task"):
            make()


def test_a_folder_without_task_json_in_the_way_is_named(ws):
    """A name held by a folder with files but no task.json (not a task: not listed, not found)
    is refused saying so and what to do, not that the task exists."""
    ws.create("a")
    (ws.root / "tasks" / "b" / "images").mkdir(parents=True)
    assert [t.name for t in ws.list_tasks()] == ["a"]
    with pytest.raises(KeyError):
        ws.get("b")
    for make in (lambda: ws.create("b"), lambda: ws.rename("a", "b")):
        with pytest.raises(ValueError, match=r"^The folder tasks/b holds files but no task.json.*away$"):
            make()


def test_load_image_reports_decompression_bombs(monkeypatch):
    """Pillow's DecompressionBombError (not an OSError) becomes ValueError."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(ValueError, match="Not a readable image: Image size"):
        load_image(png(RED, size=8))


def test_load_image_reports_truncated_files():
    """Truncated data that Pillow recognises is reported with Pillow's message."""
    with pytest.raises(ValueError, match="Not a readable image: image file is truncated"):
        load_image(png(RED, size=64, noise=50)[:-40])


# ---- validation of names and task.json -------------------------------
@pytest.mark.parametrize("name", [".", "..", "a/b", "a\\b", "tab\there", "x" * 201])
def test_bad_class_names_are_refused(ws, name):
    """Names that can't be a URL path segment are refused when creating, renaming or relabelling."""
    t = ws.create("t")
    t.add_example(png(RED), "ok")
    with pytest.raises(ValueError, match="Class name"):
        t.upsert_class(name)
    with pytest.raises(ValueError, match="Class name"):
        t.rename_class("ok", name)
    with pytest.raises(ValueError, match="Class name"):
        t.relabel(t.config.examples[0].id, name)
    with pytest.raises(ValueError, match="Class name"):
        t.add_example(png(RED, noise=15), name)
    assert t.class_names() == ["ok"]
    assert check_class_name("  a.b c ") == "a.b c"


def test_text_weight_is_not_a_classifier_param(ws):
    """text_weight inside classifier_params would collide with the task setting at fit time."""
    t = ws.create("t")
    with pytest.raises(ValueError, match="text_weight is a task setting"):
        t.update_settings(classifier_params={"text_weight": 2.0})
    assert t.config.classifier_params == {}


def _write_task_json(ws, name, edit):
    path = ws.root / "tasks" / name / "task.json"
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


def test_a_task_saved_with_highlights_and_crop_search_loads_without_them(ws):
    """Highlighted regions and crop search are gone: a task.json that still has an example's
    ``region`` or the ``crop_search`` setting loads, and the next save drops them."""
    t = ws.create("t", embedder="fake:color")
    t.add_example(png(RED), "red")

    def old(data):
        data["crop_search"] = "combined"
        data["examples"][0]["region"] = [0.1, 0.1, 0.5, 0.5]

    _write_task_json(ws, "t", old)
    t = Workspace(ws.root).get("t")
    assert t.config.examples[0].label == "red"
    t.upsert_class("blue")
    data = json.loads((t.path / "task.json").read_text())
    assert "crop_search" not in data
    assert "region" not in data["examples"][0]


@pytest.mark.parametrize("file", ["../../victim.txt", "/etc/passwd", "images/../../x.png", "images/abc.png"])
def test_example_files_outside_images_are_refused(ws, file):
    """A task.json pointing an example outside images/ can't be loaded, so nothing follows it."""
    t = ws.create("t")
    t.add_example(png(RED), "red")

    def tamper(data):
        data["examples"][0]["file"] = file

    _write_task_json(ws, "t", tamper)
    with pytest.raises(KeyError, match=r"Task 't' can't be loaded: .*examples\.0\.file"):
        Workspace(ws.root).get("t")
    for _ in range(2):  # the cached copy is dropped on refresh, then re-reading fails the same way
        with pytest.raises(KeyError, match="can't be loaded"):
            ws.get("t")
    assert ws.list_tasks() == []


def test_corrupt_or_misnamed_tasks_are_skipped(ws, caplog):
    """One broken task.json doesn't break listing the others; a task.json naming another task
    (a folder renamed by hand, or an interrupted rename) is taken under its folder's name."""
    ws.create("good")
    ws.create("bad")
    ws.create("moved")
    (ws.root / "tasks" / "bad" / "task.json").write_text("{not json")
    _write_task_json(ws, "moved", lambda d: d.update(name="other"))
    fresh = Workspace(ws.root)
    assert [t.name for t in fresh.list_tasks()] == ["good", "moved"]
    assert "Skipping task folder" in caplog.text
    with pytest.raises(KeyError, match=r"Task 'bad' can't be loaded: .*task\.json is invalid"):
        fresh.get("bad")
    moved = fresh.get("moved")
    assert moved.name == "moved"
    assert "names task 'other'; using its folder name 'moved'" in caplog.text
    moved.upsert_class("x")  # the next save writes the folder's name
    assert json.loads((moved.path / "task.json").read_text())["name"] == "moved"


def test_a_rename_in_progress_is_no_warning(ws, caplog):
    """A task.json naming another task, read while a change holds the task (a rename between
    moving the folder and saving the new name), is logged only for debugging; with nothing
    holding it, it is a warning."""
    ws.create("moved")
    _write_task_json(ws, "moved", lambda d: d.update(name="other"))
    caplog.set_level(logging.DEBUG, logger="fewshot.models")
    with fsutil.file_lock(ws.root / "tasks" / "moved" / ".lock"):
        assert Workspace(ws.root).get("moved").name == "moved"
    assert Workspace(ws.root).get("moved").name == "moved"
    (ws.root / "tasks" / "moved" / ".lock").unlink()  # a folder renamed by hand from a copy without one
    assert Workspace(ws.root).get("moved").name == "moved"
    assert ([r.levelno for r in caplog.records if "names task 'other'" in r.message]
            == [logging.DEBUG, logging.WARNING, logging.WARNING])


def test_legacy_16_char_ids_still_match(ws):
    """Tasks saved with 16-char ids load, and re-adding the same image relabels it instead of duplicating."""
    t = ws.create("t")
    t.add_example(png(RED), "red")

    def shorten(data):
        e = data["examples"][0]
        e["id"] = e["id"][:16]
        e["file"] = f"images/{e['id']}.png"

    old = t.path / t.config.examples[0].file
    old.rename(t.path / f"images/{t.config.examples[0].id[:16]}.png")
    _write_task_json(ws, "t", shorten)
    fresh = Workspace(ws.root).get("t")
    assert len(fresh.config.examples[0].id) == 16
    again = fresh.add_example(png(RED), "blue")
    assert again.id == fresh.config.examples[0].id
    assert [e.label for e in fresh.config.examples] == ["blue"]
    assert fresh.image_path(again.id).exists()
    assert "Already an example of blue" in str(fresh.add_to_inbox([(png(RED), "")])[0])


def test_add_examples_in_chunks(ws, monkeypatch):
    """add_examples saves once per chunk and reports each item's example or error in order."""
    t = ws.create("t")
    saves = []
    real = type(t)._save  # pylint: disable=protected-access
    def counted(self, **kw):
        saves.append(kw.get("record", True))
        real(self, **kw)

    monkeypatch.setattr(type(t), "_save", counted)
    a, b = png(RED, noise=5, seed=1), png(GREEN, noise=5, seed=2)
    items = iter([(a, "red", "a"), (b"junk", "red", "j"), (a, "pink", "a again"), (b, " ", "b"), (b, "green", "b")])
    out = t.add_examples(items, chunk=2)
    assert [type(r).__name__ for r in out] == ["Example", "ValueError", "Example", "ValueError", "Example"]
    assert out[2].id == out[0].id  # the same image again was relabelled, not duplicated
    assert [(e.label, e.source) for e in t.config.examples] == [("pink", "a"), ("green", "b")]
    assert t.class_names() == ["red", "pink", "green"]
    assert saves == [True, False, False]  # one per chunk added to; only the first is an undo step
    assert isinstance(t.add_examples([(b"junk", "x", "")])[0], ValueError)
    assert len(saves) == 3  # nothing added: no save


def test_chunked_add_is_one_undo_step_when_the_first_chunk_adds_nothing(ws):
    """The first chunk that saves keeps the version before the call, even if earlier chunks failed:
    one undo takes back the add and nothing before it."""
    t = ws.create("t")
    t.upsert_class("keep")
    t.add_examples([(b"junk", "a", ""), (b"junk2", "a", ""), (png(RED), "a", ""), (png(GREEN), "a", "")], chunk=2)
    t.undo()
    assert (t.class_names(), t.config.examples) == (["keep"], [])


def test_add_examples_from_dir_raises_after_adding_the_rest(ws, tmp_path):
    """An unreadable image in an imported folder is raised once the readable ones are in."""
    src = tmp_path / "src"
    (src / "red").mkdir(parents=True)
    (src / "red" / "a.png").write_bytes(png(RED))
    (src / "red" / "b.png").write_bytes(b"junk")
    t = ws.create("t")
    with pytest.raises(ValueError, match="Not a readable image"):
        t.add_examples_from_dir(src)
    assert [e.source for e in t.config.examples] == ["a.png"]


def test_add_examples_from_dir_adds_an_image_in_two_class_folders_once(ws, tmp_path):
    """The library import follows the CLI's rule for an image in two class folders: a new one goes
    to the first folder, an example already stays in its class (16-char ids of older tasks too),
    each copy left out is warned of, naming both files, and the next file takes its shot."""
    src = tmp_path / "src"
    for label, names in {"a": ["0.png"], "b": ["0.png", "1.png", "2.png"]}.items():
        (src / label).mkdir(parents=True)
        for n in names:
            (src / label / n).write_bytes(png(RED, noise=9, seed=int(n[0])))  # b/0.png is a/0.png
    t = ws.create("t")
    with pytest.warns(UserWarning, match=rf"b{os.sep}0\.png: the same image as .*a{os.sep}0\.png; .*left out of b"):
        assert t.add_examples_from_dir(src, shots=2) == 3
    assert sorted((e.label, e.source) for e in t.config.examples) == [("a", "0.png"), ("b", "1.png"), ("b", "2.png")]
    t2 = ws.create("t2")
    t2.add_example((src / "b" / "0.png").read_bytes(), "b", "0.png")  # in b, where older versions put it

    def shorten(data):
        e = data["examples"][0]
        e["id"] = e["id"][:16]
        e["file"] = f"images/{e['id']}.png"

    (t2.path / t2.config.examples[0].file).rename(t2.path / f"images/{t2.config.examples[0].id[:16]}.png")
    _write_task_json(ws, "t2", shorten)
    t2 = Workspace(ws.root).get("t2")
    with pytest.warns(UserWarning, match=rf"a{os.sep}0\.png: the same image as .*b{os.sep}0\.png"):
        t2.add_examples_from_dir(src)
    assert [e.label for e in t2.config.examples if e.source == "0.png"] == ["b"]


# ---- rename --------------------------------------------------------------
def test_rename_task(ws):
    """Renaming moves the folder and keeps examples, history and links; the old name is gone."""
    t = red_green_task(ws)
    t.upsert_class("x")
    r = ws.rename("t", "u")
    assert r is t
    assert t.name == "u"
    assert t.path == ws.root / "tasks" / "u"
    assert len(t.config.examples) == 4
    assert t.image_path(t.config.examples[0].id).exists()
    with pytest.raises(KeyError):
        ws.get("t")
    assert Workspace(ws.root).get("u").name == "u"
    t.undo()  # history from before the rename still works, under the new name
    assert t.class_names() == ["red", "green"]
    assert t.name == "u"
    assert ws.rename("u", "u") is t


def test_concurrent_renames(ws, monkeypatch):
    """Of two renames of one task that both looked it up first, only the first succeeds; a cached
    task under a name it no longer has is never returned for that name."""
    t = red_green_task(ws)
    real_get = ws.get
    monkeypatch.setattr(ws, "get", lambda name: t if name == "t" else real_get(name))  # a stale lookup
    ws.rename("t", "u")
    with pytest.raises(KeyError, match="No task 't'"):
        ws.rename("t", "v")
    monkeypatch.setattr(ws, "get", real_get)
    assert not (ws.root / "tasks" / "v").exists()
    ws._tasks["v"] = t  # pylint: disable=protected-access  # as if cached under a name it has lost
    with pytest.raises(KeyError, match="No task 'v'"):
        ws.get("v")
    assert ws.get("u") is t


def test_rename_errors(ws, monkeypatch):
    """A bad or taken new name is a ValueError; a failed save puts the folder back."""
    red_green_task(ws)
    ws.create("other")
    with pytest.raises(ValueError, match="already exists"):
        ws.rename("t", "other")
    with pytest.raises(ValueError, match="Task names use"):
        ws.rename("t", "bad name")
    with pytest.raises(KeyError):
        ws.rename("nope", "x")
    real_replace = os.replace
    calls = []

    def failing_replace(src, dst):
        calls.append(dst)
        if str(dst).endswith("task.json"):
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        ws.rename("t", "u")
    monkeypatch.setattr(os, "replace", real_replace)
    assert ws.get("t").name == "t"
    assert not (ws.root / "tasks" / "u").exists()


# ---- tags, notes, descriptions and lookups -------------------------------
def test_tags_and_notes(ws):
    """Tags can be replaced, added and removed (kept unique, in order); notes set and cleared."""
    t = red_green_task(ws)
    a, b = (e.id for e in t.config.examples[:2])
    assert t.annotate([a, b], add_tags=["hard", " blurry ", "hard"]) == 2
    assert t.example(a).tags == ("hard", "blurry")
    t.annotate([a], remove_tags=["hard"], note="  check this  ")
    assert t.example(a).tags == ("blurry",)
    assert t.example(a).note == "check this"
    t.annotate([b], tags=["x"])
    assert t.example(b).tags == ("x",)
    assert [e.id for e in t.find_examples(tag="x")] == [b]
    assert [e.id for e in t.find_examples(label="green", tag="hard")] == []
    assert len(t.find_examples()) == 4
    with pytest.raises(KeyError):
        t.annotate(["nope"], tags=[])
    with pytest.raises(ValueError, match="Note is longer"):
        t.annotate([a], note="x" * (models.MAX_NOTE + 1))
    assert Workspace(ws.root).get("t").example(a).note == "check this"


def test_check_tag_and_example_validation():
    """Tags must be short, non-empty and free of commas; a file must be named by its example id."""
    assert check_tag(" ok ") == "ok"
    for bad, msg in (("", "empty"), ("x" * 51, "longer"), ("a,b", "can't contain"), ("a\nb", "can't contain")):
        with pytest.raises(ValueError, match=msg):
            check_tag(bad)
    eid = "ab" * 16
    with pytest.raises(ValueError, match="not named by the example id"):
        Example(id=eid, label="x", file=f"images/{'cd' * 16}.png")
    with pytest.raises(ValueError, match="note is longer"):
        Example(id=eid, label="x", file=f"images/{eid}.png", note="x" * 3000)
    assert Example(id=eid, label="x", file=f"images/{eid}.png", tags=("a", "a")).tags == ("a",)


def test_resolve_ids(ws):
    """Unique prefixes of 4+ characters resolve to full ids."""
    t = red_green_task(ws)
    eid = t.config.examples[0].id
    assert t.resolve_ids([eid[:6], eid]) == [eid, eid]
    with pytest.raises(KeyError, match="'abc' is too short: give at least 4 characters"):
        t.resolve_ids(["abc"])
    with pytest.raises(KeyError, match="No example"):
        t.resolve_ids(["zzzzzz"])
    twins = [Example(id=i, label="red", file=f"images/{i}.png") for i in ("abcd" + "0" * 28, "abcd" + "1" * 28)]
    t.config = t.config.model_copy(update={"examples": twins})  # in memory only
    with pytest.raises(KeyError, match="ambiguous"):
        t.resolve_ids(["abcd"])


def test_prompts_and_templates(ws):
    """Descriptions hold one prompt per line; multi-line templates fill each line."""
    assert prompts(" a \n\n b ") == ["a", "b"]
    check_template("a {}\nthe {}")
    for bad in ("", "no braces", "a {}\nno braces"):
        with pytest.raises(ValueError, match="must contain"):
            check_template(bad)
    t = red_green_task(ws)
    t.describe_classes("a photo of a {}\n\n  a {} thing ")
    assert t.config.classes[0].description == "a photo of a red\na red thing"


def test_descriptions_are_capped(ws):
    """A description can't be longer than MAX_DESCRIPTION or hold more than MAX_PROMPTS prompts."""
    t = two_each(ws)
    with pytest.raises(ValueError, match="longer than"):
        t.upsert_class("red", "x" * (MAX_DESCRIPTION + 1))
    with pytest.raises(ValueError, match="prompts"):
        t.edit_class("red", description="a\n" * (MAX_PROMPTS + 1))
    with pytest.raises(ValueError, match="prompts"):
        t.describe_classes("a {}\n" * (MAX_PROMPTS + 1))
    t.upsert_class("red", "a\n" * MAX_PROMPTS)  # at the limit is fine


# ---- Unicode normalisation of names ----------------------------------------------------------------
def _nfd(text):
    return unicodedata.normalize("NFD", text)


def _nfc(text):
    return unicodedata.normalize("NFC", text)


def _stored_as(t, name, new):
    """Give class ``name`` of ``t`` the name ``new`` in task.json, as a task saved before names were
    normalised holds a macOS folder's (decomposed) name; returns the task read again."""
    data = json.loads((t.path / "task.json").read_text())
    for c in data["classes"]:
        c["name"] = new if c["name"] == name else c["name"]
    for e in data["examples"]:
        e["label"] = new if e["label"] == name else e["label"]
    (t.path / "task.json").write_text(json.dumps(data))
    return Workspace(t.path.parent.parent).get(t.name)


def test_names_and_tags_are_normalised(ws):
    """A decomposed name (from a macOS folder or zip) and a composed one typed are one class."""
    assert check_class_name(_nfd(" café ")) == _nfc("café")
    assert check_tag(_nfd("crème")) == _nfc("crème")
    t = ws.create("t", embedder="fake:color")
    t.add_example(png(RED, noise=10, seed=1), _nfd("café"))
    t.add_example(png(GREEN, noise=10, seed=1), _nfc("café"))
    assert t.class_names() == [_nfc("café")]
    assert len(t.find_examples(label=_nfd("café"))) == 2


def test_a_folder_import_normalises_class_names(ws, tmp_path):
    """Classes imported from decomposed folder names are found by the composed names typed."""
    t = ws.create("t", embedder="fake:color")
    src = tmp_path / "imp"
    for name, rgb in [(_nfd("café"), RED), (_nfd("Zoë"), GREEN)]:
        (src / name).mkdir(parents=True)
        (src / name / "1.png").write_bytes(png(rgb, noise=10, seed=1))
    services.import_folder(t, src)
    assert sorted(t.class_names()) == sorted([_nfc("café"), _nfc("Zoë")])
    assert services.check_new_class(t, _nfc("Zoë")) is False
    t.add_example(png(BLUE, noise=10, seed=4), _nfc("Zoë"))
    assert len(t.class_names()) == 2


def test_a_class_stored_decomposed_is_found_by_its_composed_name(ws):
    """In a task saved before names were normalised, a composed name reaches the decomposed class
    in every lookup instead of making a second class that looks the same."""
    t = _stored_as(red_green_task(ws), "red", _nfd("café"))
    old = _nfd("café")
    t.add_example(png(RED, noise=10, seed=7), _nfc("café"))
    assert t.class_names() == [old, "green"]
    assert len(t.find_examples(label=_nfc("café"))) == 3
    assert t.upsert_class(_nfc("café"), "coffee").name == old
    t.set_class_thresholds({_nfc("café"): 0.5})
    assert t.config.classes[0].reject_below == 0.5
    eid = t.find_examples(label="green")[0].id
    t.relabel(eid, _nfc("café"))
    assert (t.example(eid).label, t.class_names()) == (old, [old, "green"])
    item = t.add_to_inbox([(png(RED, noise=10, seed=8), "x.png")])[0]
    t.accept({item.id: _nfc("café")})
    assert (t.example(item.id).label, t.class_names()) == (old, [old, "green"])
    assert services.check_new_class(t, _nfc("café")) is False
    assert t.delete_class(_nfc("café")) == 5
    assert t.class_names() == ["green"]


def test_renaming_a_decomposed_class(ws):
    """A decomposed class can be renamed to its composed name, but not to another class's."""
    t = _stored_as(red_green_task(ws), "red", _nfd("café"))
    t = _stored_as(t, "green", _nfd("thé"))
    with pytest.raises(ValueError, match="already exists"):
        t.edit_class(_nfd("café"), _nfc("thé"))
    t.rename_class(_nfd("café"), _nfc("café"))
    assert t.class_names() == [_nfc("café"), _nfd("thé")]
    rev = t.config.revision
    assert t.edit_class(_nfd("café"), _nfc("café"), description="coffee").name == _nfc("café")  # not a rename
    assert (t.config.revision, t.undo_label()) == (rev + 1, "edit class " + _nfc("café"))


def test_near_miss_and_closest_compare_normalised_and_case_folded():
    """near_miss sees through normalisation and case (even for short names), and doesn't call the
    same name a typo of itself."""
    names = [_nfd("café"), "Straße"]
    assert near_miss(_nfc("Café"), names) == _nfd("café")
    assert near_miss(_nfc("café"), names) is None  # the same class (see text.existing)
    assert near_miss("STRASSE", names) == "Straße"
    assert closest(_nfc("CAFÉ"), names) == [_nfd("café")]


def test_adding_to_a_decomposed_class_by_its_composed_name_isnt_a_move(ws, tmp_path):
    """Images added (or imported from a folder) by the composed name go into the decomposed class
    as new, not as left where another process put them."""
    t = _stored_as(red_green_task(ws), "red", _nfd("café"))
    out = services.add_examples(t, _nfc("café"), [services.Blob("a.png", png(RED, noise=10, seed=11))])
    assert (len(out.new), out.left) == (1, [])
    src = tmp_path / "imp" / _nfc("café")
    src.mkdir(parents=True)
    (src / "b.png").write_bytes(png(RED, noise=10, seed=12))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert t.add_examples_from_dir(src.parent) == 1
    assert t.class_names() == [_nfd("café"), "green"]


def test_the_cli_reaches_a_decomposed_class_by_its_composed_name(ws, run):
    """`class threshold`, `class rename`, `class add` and `class rm` find the class either way."""
    _stored_as(red_green_task(ws), "red", _nfd("café"))
    assert run("class", "threshold", "t", _nfc("café"), "0.5").exit_code == 0
    r = run("class", "add", "t", _nfc("café"))
    assert r.exit_code == 0
    assert "Added" not in r.output
    r = run("class", "rename", "t", _nfc("café"), "coffee")
    assert r.exit_code == 0, r.output
    assert "(2 examples)" in r.output
    assert run("class", "rm", "t", "coffee").exit_code == 0
