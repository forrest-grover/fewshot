"""The inbox: unlabelled images, the model's suggestions, accepting and dismissing them."""

import io
import json

import pytest
from typer.testing import CliRunner

import fewshot.services
from fewshot import cli, cli_common
from fewshot.archive import export_task, import_task
from fewshot.pipeline import Pipeline
from fewshot.store import Workspace
from tests.conftest import BLUE, RED, api_client, png, set_settings


def _task(ws):
    t = ws.create("t", embedder="fake:color")
    t.add_example(png(RED), "red")
    t.add_example(png(BLUE), "blue")
    return t


def test_add_accept_dismiss_and_undo(ws):
    """Images wait in the inbox, are labelled into examples or dismissed, each one undo step."""
    t = _task(ws)
    out = t.add_to_inbox([(png(RED, noise=10, seed=i), f"r{i}.png") for i in range(3)]
                         + [(b"junk", "x"), (png(RED), "dup.png")])
    assert [type(r).__name__ for r in out] == ["InboxItem"] * 3 + ["ValueError", "ValueError"]
    assert "Already an example of red" in str(out[4])
    assert t.undo_label() == "add 3 images to the inbox"
    again = t.add_to_inbox([(png(RED, noise=10, seed=0), "again.png")])
    assert again[0].id == out[0].id  # already waiting: no duplicate
    assert len(t.config.inbox) == 3
    assert t.image_path(out[0].id).exists()
    ids = [x.id for x in t.config.inbox]
    assert t.accept({ids[0]: "red", ids[1]: "pink"}) == 2
    assert t.undo_label() == "label 2 images from the inbox as pink, red"
    assert {e.label for e in t.config.examples if e.id in ids} == {"red", "pink"}
    assert "pink" in t.class_names()
    assert [x.id for x in t.config.inbox] == [ids[2]]
    t.undo()
    assert len(t.config.inbox) == 3
    assert t.dismiss([ids[2]]) == 1
    assert (t.path / out[2].file).exists()  # kept for undo
    t.undo()
    assert len(t.config.inbox) == 3
    with pytest.raises(KeyError, match="No inbox image 'nope'"):
        t.accept({"nope": "red"})
    with pytest.raises(ValueError, match="Class name is empty"):
        t.accept({ids[0]: " "})
    with pytest.raises(KeyError):
        t.dismiss(["nope"])
    assert len(t.config.inbox) == 3  # nothing changed by the failures


def test_adding_an_example_takes_it_out_of_the_inbox(ws):
    """An image added as an example directly is no longer waiting."""
    t = _task(ws)
    t.add_to_inbox([(png(RED, noise=10, seed=5), "a.png")])
    t.add_example(png(RED, noise=10, seed=5), "red")
    assert t.config.inbox == []
    assert t.summary()["n_inbox"] == 0


def test_inbox_survives_export_import_and_gc(ws, tmp_path):
    """Inbox images are exported and imported, and gc keeps their files."""
    t = _task(ws)
    t.add_to_inbox([(png(RED, noise=10, seed=7), "a.png")])
    assert ws.gc()["images"] == 0
    assert t.image_path(t.config.inbox[0].id).exists()
    buf = io.BytesIO()
    export_task(ws, "t", buf)
    buf.seek(0)
    u = import_task(Workspace(tmp_path / "other"), buf)
    assert [x.source for x in u.config.inbox] == ["a.png"]
    assert u.image_path(u.config.inbox[0].id).read_bytes() == png(RED, noise=10, seed=7)


def test_suggestions_and_their_order(ws):
    """Each inbox image gets a suggestion; the sorts put unsure, confident, novel or old first."""
    t = _task(ws)
    pipe = Pipeline(ws)
    assert pipe.inbox_suggestions(t) == []
    t.add_to_inbox([(png(RED, noise=5), "red.png"), (png((128, 30, 128)), "purple.png"),
                    (png((128, 128, 128)), "grey.png")])
    added = [i["source"] for i in pipe.inbox_suggestions(t, "added")]
    assert added == ["red.png", "purple.png", "grey.png"]
    confident = pipe.inbox_suggestions(t, "confident")
    assert confident[0]["source"] == "red.png"
    assert confident[0]["prediction"]["label"] == "red"
    assert len(confident[0]["prediction"]["scores"]) == 2
    assert pipe.inbox_suggestions(t, "uncertain")[0]["source"] == "purple.png"
    assert pipe.inbox_suggestions(t, "novel")[0]["source"] != "red.png"
    with pytest.raises(ValueError, match="sort must be one of"):
        pipe.inbox_suggestions(t, "random")
    bare = ws.create("bare", embedder="fake:color")
    bare.add_to_inbox([(png(RED), "a.png")])
    assert "prediction" not in pipe.inbox_suggestions(bare)[0]  # no classes yet


def test_an_unreadable_inbox_image_goes_last_and_is_never_accepted(ws):
    """An inbox image that can't be read has no confidence or similarity: the confident and novel
    orders put it last, and accepting the confident ones leaves it alone."""
    t = _task(ws)
    t.add_to_inbox([(png(RED, noise=5), "red.png"), (png(BLUE, noise=5), "gone.png")])
    (t.path / t.config.inbox[1].file).unlink()
    pipe = Pipeline(ws)
    for sort in ("confident", "novel"):
        assert [i["source"] for i in pipe.inbox_suggestions(t, sort)] == ["red.png", "gone.png"]
    assert list(fewshot.services.confident_suggestions(pipe, t, 0.0).values()) == ["red"]


def test_inbox_ls_shows_an_unreadable_image_as_an_error(ws):
    """`fewshot inbox ls` lists an inbox image that can't be read with its error (it has no
    label, confidence or similarity to show) instead of failing."""
    t = _task(ws)
    t.add_to_inbox([(png(RED, noise=5), "red.png"), (png(BLUE, noise=5), "gone.png")])
    gone = t.config.inbox[1]
    (t.path / gone.file).unlink()
    r = CliRunner().invoke(cli.app, ["inbox", "ls", "t", "--root", str(ws.root)])
    assert r.exit_code == 0, r.output
    lines = r.output.splitlines()
    assert lines[0].startswith(t.config.inbox[0].id[:cli_common.ID_LEN])
    assert "red.png" in lines[0]
    assert lines[1].startswith(f"{gone.id[:cli_common.ID_LEN]}  error: ")
    assert lines[1].endswith("gone.png")


# ---- API ------------------------------------------------------------------
@pytest.fixture(name="client")
def client_fixture(tmp_path):
    """A TestClient on a fresh API with task 't' (one red, one blue example)."""
    c = api_client(tmp_path)
    c.post("/api/tasks", json={"name": "t", "embedder": "fake:color"})
    for label, rgb in (("red", RED), ("blue", BLUE)):
        c.post("/api/tasks/t/examples", data={"label": label}, files=[("files", ("x.png", png(rgb), "image/png"))])
    return c


def test_api(client, monkeypatch):
    """Upload, list with suggestions, accept and dismiss over the API."""
    files = [("files", (f"{i}.png", png(RED, noise=10, seed=i), "image/png")) for i in range(3)]
    r = client.post("/api/tasks/t/inbox", files=[*files, ("files", ("bad.png", b"junk", "image/png"))])
    assert r.status_code == 201
    assert (len(r.json()["added"]), len(r.json()["errors"]), r.json()["task"]["inbox_count"]) == (3, 1, 3)
    r = client.post("/api/tasks/t/inbox", files=[("files", ("bad.png", b"junk", "image/png"))])
    assert r.status_code == 400
    page = client.get("/api/tasks/t/inbox", params={"sort": "confident", "limit": 2}).json()
    assert (page["total"], len(page["items"])) == (3, 2)
    assert page["items"][0]["prediction"]["label"] == "red"
    assert client.get("/api/tasks/t/inbox", params={"sort": "nope"}).status_code == 422
    ids = [i["id"] for i in client.get("/api/tasks/t/inbox").json()["items"]]
    assert client.get(f"/api/tasks/t/examples/{ids[0]}/image").status_code == 200
    t = client.post("/api/tasks/t/inbox/accept", json={"labels": {ids[0]: "red"}}).json()
    assert (t["inbox_count"], len(t["examples"])) == (2, 3)
    assert client.post("/api/tasks/t/inbox/accept", json={"labels": {"nope": "red"}}).status_code == 404
    assert client.post("/api/tasks/t/inbox/accept", json={"labels": {ids[1]: "a/b"}}).status_code == 400
    assert client.post("/api/tasks/t/inbox/dismiss", json={"ids": [ids[1]]}).json()["inbox_count"] == 1
    assert client.post("/api/tasks/t/inbox/dismiss", json={"ids": ["nope"]}).status_code == 404

    set_settings(monkeypatch, client, allow_urls=True)
    monkeypatch.setattr(fewshot.services, "fetch_url", lambda url, *a, **k: png(BLUE, noise=10, seed=9))
    r = client.post("/api/tasks/t/inbox/urls", json={"urls": ["http://h/b.png"]})
    assert r.json()["added"][0]["source"] == "http://h/b.png"

    def broken(*_args):
        raise ValueError("Could not load embedder")

    monkeypatch.setattr(client.srv.pipe, "inbox_suggestions", broken)
    assert client.get("/api/tasks/t/inbox").status_code == 400


# ---- CLI ------------------------------------------------------------------
def test_cli(tmp_path):
    """inbox add/ls/accept/dismiss from the command line."""
    root = tmp_path / "ws"
    _task(Workspace(root))
    runner = CliRunner()

    def run(*args):
        return runner.invoke(cli.app, [str(a) for a in args] + ["--root", str(root)])

    d = tmp_path / "new"
    d.mkdir()
    for i in range(3):
        (d / f"{i}.png").write_bytes(png(RED, noise=10, seed=i))
    (d / "bad.png").write_bytes(b"junk")
    r = run("inbox", "add", "t", d)
    assert "Added 3 images to the inbox of t; 3 waiting" in r.output
    assert "skip" in r.output
    assert (r.exit_code, "Error: Not added: 1 of 4 images" in r.output) == (1, True)
    assert run("inbox", "add", "t", d / "bad.png").exit_code == 1
    r = run("inbox", "add", "t", d / "0.png")  # waiting already: skipped, which is no failure
    assert (r.exit_code, "Nothing new: the image is labelled or in the inbox already" in r.output) == (0, True)
    assert run("inbox", "add", "t", d / "0.png", "--strict").exit_code == 1
    lines = run("inbox", "ls", "t", "--sort", "confident").stdout.splitlines()
    assert len(lines) == 3
    assert "red" in lines[0]
    items = json.loads(run("inbox", "ls", "t", "--json").output)
    first = items[0]["id"][:8]
    assert run("inbox", "accept", "t", first, "--label", "blue").output.strip() == "Labelled 1 image; 2 left"
    assert run("inbox", "accept", "t").exit_code == 2  # neither --label nor --min-confidence
    assert run("inbox", "accept", "t", "zzzz", "--label", "x").exit_code == 1
    assert run("inbox", "accept", "t", "--min-confidence", "1.0").output.strip() == "Nothing to accept"
    second = items[1]["id"][:8]  # with ids, only those are accepted
    assert "Labelled 1 image; 1 left" in run("inbox", "accept", "t", second, "--min-confidence", "0.5").output
    assert second not in {x.id[:8] for x in Workspace(root).get("t").config.inbox}
    assert "Labelled 1 image; 0 left" in run("inbox", "accept", "t", "--min-confidence", "0.5").output
    run("inbox", "add", "t", tmp_path / "new" / "0.png")  # labelled already: refused
    run("inbox", "add", "t", tmp_path / "x.png")
    (tmp_path / "y.png").write_bytes(png(BLUE, noise=10, seed=3))
    run("inbox", "add", "t", tmp_path / "y.png")
    item = Workspace(root).get("t").config.inbox[0].id
    assert run("inbox", "dismiss", "t", item[:6]).output.strip() == "Dismissed 1 image; 0 left"
    r = run("inbox", "ls", "t", "--sort", "nope")
    assert r.exit_code == 2  # a usage error, like any other bad option value
    assert "'nope' is not one of 'uncertain', 'confident', 'novel', 'added'" in r.output


def test_chunked_inbox_add_is_one_undo_step_when_the_first_chunk_adds_nothing(ws):
    """A first chunk of images already labelled saves nothing, so the next chunk keeps the version
    before the call for undo: one undo takes back the add and not the change before it."""
    t = _task(ws)
    t.upsert_class("green", "a green thing")
    t.add_to_inbox([(png(RED), ""), (png(BLUE), ""), (png(RED, noise=10), ""), (png(BLUE, noise=10), "")], chunk=2)
    assert len(t.config.inbox) == 2
    t.undo()
    assert (t.config.inbox, t.class_names()) == ([], ["red", "blue", "green"])


def test_inbox_edges(ws, monkeypatch):
    """Chunked adds are one undo step; a dismissed image added again reuses its kept file; example
    lookups still work with images waiting; CLI errors for URLs and bad labels."""
    t = _task(ws)
    t.add_to_inbox([(png(RED, noise=10, seed=i), f"{i}.png") for i in range(3)], chunk=2)
    assert len(t.config.inbox) == 3
    t.undo()
    assert t.config.inbox == []
    t.redo()
    first = t.config.inbox[0]
    t.dismiss([first.id])
    t.add_to_inbox([(png(RED, noise=10, seed=0), "back.png")])  # its file was kept for undo
    assert t.image_path(first.id).exists()
    assert t.image_path(t.config.examples[0].id).exists()  # an example, with images waiting

    def no_fetch(url, *_a, **_k):
        raise ValueError(f"Could not fetch {url}")

    monkeypatch.setattr(cli_common, "fetch_url", no_fetch)
    runner = CliRunner()
    r = runner.invoke(cli.app, ["inbox", "add", "t", "http://h/x.png", "--root", str(ws.root)])
    assert "skip http://h/x.png: Could not fetch" in r.output
    r = runner.invoke(cli.app, ["inbox", "accept", "t", first.id, "--label", "a/b", "--root", str(ws.root)])
    assert r.exit_code == 1, r.output
    assert "can't be" in r.output


def test_inbox_lists_without_a_predictable_class(ws):
    """With classes but no examples or descriptions, the inbox lists its images unpredicted."""
    t = ws.create("t", embedder="fake:color")
    t.upsert_class("red")
    t.add_to_inbox([(png(RED), "a.png")])
    items = Pipeline(ws).inbox_suggestions(t)
    assert len(items) == 1
    assert "prediction" not in items[0]
    t.add_example(png(RED, noise=5), "red")
    assert "prediction" in Pipeline(ws).inbox_suggestions(t)[0]
