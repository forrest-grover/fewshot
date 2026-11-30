"""Examples left out as unreadable: fits that left some out are kept while their files stay as they
were, waits behind another request's fit give up in time, and passing read errors aren't skips."""

import errno
import logging
import threading
import time
from pathlib import Path

import pytest

import fewshot.evaluate as ev
from fewshot import embedders, pipeline
from fewshot.exceptions import ModelLoading
from fewshot.pipeline import Pipeline
from tests.conftest import BLUE, RED, ColorEmbedder, png, red_blue_task, wav


def _counting(pipe, monkeypatch):
    """Count ``pipe``'s fits (calls of ``readable_data``)."""
    calls = []
    real = pipe.readable_data

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(pipe, "readable_data", counted)
    return calls


def test_a_fit_that_left_examples_out_is_kept_while_their_files_stay_as_they_were(ws, monkeypatch):
    """Predicting again doesn't fit the whole task again because an example's file is gone; putting
    the file back, or changing a damaged one, fits again at once; and the fit goes after
    PARTIAL_FIT_KEPT seconds anyway."""
    t = red_blue_task(ws)
    gone, damaged = t.config.examples[0], t.config.examples[1]
    good = (t.path / gone.file).read_bytes()
    (t.path / gone.file).unlink()
    (t.path / damaged.file).write_bytes(b"junk")
    pipe = Pipeline(ws)
    fits = _counting(pipe, monkeypatch)
    for _ in range(3):
        assert pipe.fitted(t).n_images == 2
        assert pipe.predict(t, [png(RED, seed=9)])[0].label == "red"
    assert len(fits) == 1
    clf, kept = pipe.fit(t)
    assert [e.id for e in kept.examples] == [e.id for e in t.config.examples[2:]]  # the config fitted on
    (t.path / damaged.file).write_bytes(b"still junk")  # changed: tried again
    assert pipe.fitted(t) is not clf
    assert len(fits) == 2
    (t.path / gone.file).write_bytes(good)  # back: used at once
    assert pipe.fitted(t).n_images == 3
    assert len(fits) == 3
    monkeypatch.setattr(pipeline, "PARTIAL_FIT_KEPT", 0.0)
    pipe.fitted(t)
    assert len(fits) == 4
    (t.path / damaged.file).write_bytes(png(RED, seed=3))
    assert pipe.fitted(t).n_images == 4
    pipe.fitted(t)
    assert len(fits) == 5  # a whole fit is kept however old


def test_a_file_put_right_while_the_fit_is_made_is_seen(ws, monkeypatch):
    """An example's file is looked at as it is read, not after the fit: one deleted or damaged
    when read and put right before the fit ends is used by the next call, not left out for
    PARTIAL_FIT_KEPT seconds."""
    t = red_blue_task(ws)
    gone, damaged = t.config.examples[0], t.config.examples[1]
    good = {e.file: (t.path / e.file).read_bytes() for e in (gone, damaged)}
    (t.path / gone.file).unlink()
    (t.path / damaged.file).write_bytes(b"junk")
    pipe = Pipeline(ws)
    real = pipe.readable_data

    def repaired_meanwhile(*a, **k):
        out = real(*a, **k)
        for name, data in good.items():
            (t.path / name).write_bytes(data)
        return out

    monkeypatch.setattr(pipe, "readable_data", repaired_meanwhile)
    assert pipe.fitted(t).n_images == 2
    monkeypatch.setattr(pipe, "readable_data", real)
    assert pipe.fitted(t).n_images == 4


def test_requests_waiting_for_a_partial_fit_use_it(ws, monkeypatch):
    """Requests queued behind the fit of a task with an unreadable example use that fit instead
    of each fitting the task again."""
    t = red_blue_task(ws)
    (t.path / t.config.examples[0].file).unlink()
    pipe = Pipeline(ws)
    fits = _counting(pipe, monkeypatch)
    real = pipe.readable_data
    release = threading.Event()

    def slow(*a, **k):
        assert release.wait(5)
        return real(*a, **k)

    monkeypatch.setattr(pipe, "readable_data", slow)
    threads = [threading.Thread(target=pipe.fitted, args=(t,)) for _ in range(4)]
    for th in threads:
        th.start()
    time.sleep(0.1)
    release.set()
    for th in threads:
        th.join(5)
    pipe.fitted(t)
    assert len(fits) == 1  # one fit, kept, and used by all


def test_waiting_for_another_requests_fit_gives_up_after_load_wait(ws, monkeypatch):
    """A server request (``bounded_waits``) waiting for a fit another request is making raises
    ModelLoading after LOAD_WAIT, not when the fit ends; a job (``cancellable``) waits on, until it
    is cancelled; a library call (neither) waits until the fit is made, and uses it."""
    monkeypatch.setattr(embedders, "LOAD_WAIT", 0.1)
    t = red_blue_task(ws)
    pipe = Pipeline(ws)
    real, entered, release = pipe.readable_data, threading.Event(), threading.Event()

    def slow(*a, **k):
        entered.set()
        assert release.wait(5)
        return real(*a, **k)

    monkeypatch.setattr(pipe, "readable_data", slow)
    holder = threading.Thread(target=pipe.fitted, args=(t,))
    holder.start()
    assert entered.wait(5)
    start = time.monotonic()
    with embedders.bounded_waits(), pytest.raises(ModelLoading, match="'t' is being fitted for another request"):
        pipe.fitted(t)
    assert time.monotonic() - start < 2
    checks = []

    def check():
        checks.append(1)
        if len(checks) == 3:
            raise InterruptedError("cancelled")

    with embedders.cancellable(check), pytest.raises(InterruptedError):
        pipe.fitted(t)
    library: list[object] = []
    waiter = threading.Thread(target=lambda: library.append(pipe.fitted(t)))
    waiter.start()
    time.sleep(0.4)  # several LOAD_WAITs
    assert waiter.is_alive()
    release.set()
    holder.join(5)
    waiter.join(5)
    assert library == [pipe.fitted(t)]  # the holder's fit
    assert pipe.fitted(t).n_images == 4


def test_requests_queued_behind_a_model_load_wait_load_wait_in_all(ws, monkeypatch):
    """Requests queued at a task's fit while its holder waits for a model another thread is loading
    all give up after about LOAD_WAIT, not the k-th after k times that."""
    monkeypatch.setattr(embedders, "LOAD_WAIT", 0.2)
    loaded = threading.Event()
    monkeypatch.setattr(embedders, "_build", lambda spec: (loaded.wait(5), ColorEmbedder())[1])
    monkeypatch.setattr(embedders, "_device", lambda: "cpu")
    monkeypatch.setattr(embedders, "_loaded", dict(embedders._loaded))  # pylint: disable=protected-access
    t = red_blue_task(ws)
    cfg = t.config.model_copy(update={"embedder": "slowpoke:x"})
    loader = threading.Thread(target=embedders.get_embedder, args=("slowpoke:x",))
    loader.start()
    time.sleep(0.05)
    pipe = Pipeline(ws)
    took = []

    def one():
        start = time.monotonic()
        with embedders.bounded_waits(), pytest.raises(ModelLoading):
            pipe.fitted(t, cfg)
        took.append(time.monotonic() - start)

    threads = [threading.Thread(target=one) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(5)
    loaded.set()
    loader.join(5)
    assert len(took) == 4
    assert max(took) < 0.6, took


def _never(timeout):
    """A wait that never ends in time."""
    time.sleep(timeout)
    return False


def test_a_wait_budget_is_shared_by_blocks_inside_it(monkeypatch):
    """An inner bounded_waits block shares the outer one's seconds."""
    monkeypatch.setattr(embedders, "LOAD_WAIT", 0.1)
    with embedders.bounded_waits():
        with pytest.raises(ModelLoading, match="busy"):
            embedders.wait_for_other(_never, "busy")
        with embedders.bounded_waits():
            start = time.monotonic()
            with pytest.raises(ModelLoading):
                embedders.wait_for_other(_never, "busy")
            assert time.monotonic() - start < 1  # nothing left of the budget
    assert getattr(embedders._waiting, "left", None) is None  # pylint: disable=protected-access


def test_a_passing_read_error_fails_the_fit_instead_of_leaving_the_example_out(ws, monkeypatch):
    """EIO or EACCES on a stored example's file raises, so predictions don't quietly change; a file
    to predict that can't be read still gets its own error."""
    t = red_blue_task(ws)
    bad = t.path / t.config.examples[0].file
    real = Path.read_bytes

    def flaky(self):
        if self == bad:
            raise OSError(errno.EIO, "Input/output error")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", flaky)
    pipe = Pipeline(ws)
    with pytest.raises(OSError, match="Input/output error"):
        pipe.fitted(t)
    with pytest.raises(OSError, match="Input/output error"):
        pipe.near_duplicates(t)
    monkeypatch.setattr(Path, "read_bytes", real)
    assert pipe.fitted(t).n_images == 4
    monkeypatch.setattr(Path, "read_bytes", flaky)
    assert pipe.predict(t, [bad])[0].error == f"Could not read {bad}: Input/output error"


def test_a_passing_read_error_of_a_stored_clip_fails_too(ws, monkeypatch):
    """The same for audio: a clip that can't be opened now raises; a deleted one is left out."""
    t = ws.create("s", embedder="fake:tone")
    t.add_examples([(wav(400, seed=i), "low", f"l{i}.wav") for i in range(2)]
                   + [(wav(3000, seed=i), "high", f"h{i}.wav") for i in range(2)])
    gone, locked = (t.path / e.file for e in t.config.examples[:2])
    gone.unlink()
    real = Path.open

    def denied(self, *a, **k):
        if self == locked:
            raise PermissionError(errno.EACCES, "Permission denied")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "open", denied)
    pipe = Pipeline(ws)
    with pytest.raises(PermissionError):
        pipe.fitted(t)
    monkeypatch.setattr(Path, "open", real)
    assert pipe.fitted(t).n_images == 3


def test_an_example_needed_whole_whose_file_is_gone_is_left_out(ws, caplog):
    """With a highlighted example, the examples are predicted whole in the fit (``ClassData.Q``):
    one whose region's vector is cached but whose file is gone is left out, not failing the fit."""
    t = red_blue_task(ws)
    ex = t.config.examples[0]
    t.set_region(ex.id, (0.0, 0.0, 0.5, 0.5))
    pipe = Pipeline(ws)
    pipe.example_embeddings(t)  # the region's vector is cached, but not the whole image's views
    (t.path / ex.file).unlink()
    caplog.set_level(logging.WARNING, "fewshot.pipeline")
    kept, data, skipped = pipe.readable_data(t)
    assert ex.id not in {e.id for e in kept.examples}
    assert data.Q is not None
    assert len(data.y) == len(data.Q) == 3
    assert kept.crop_search == "combined"  # still as the task resolves it
    assert skipped == [f"Example {ex.id} of class {ex.label!r} ({ex.file}) is left out: Not a readable image: "
                       "No such file or directory"]
    assert pipe.fitted(t).n_images == 3


def test_warnings_of_many_examples_left_out_are_capped(ws, caplog, monkeypatch):
    """The log and an evaluation's warnings name the first WARNINGS_SHOWN examples left out, then
    count the rest; the last warnings are remembered for at most SKIPPED_KEPT tasks, and forgotten
    when nothing is left out."""
    monkeypatch.setattr(pipeline, "WARNINGS_SHOWN", 2)
    t = ws.create("t", embedder="fake:color")
    t.add_examples([(png(RED, noise=10, seed=i), "red", f"r{i}.png") for i in range(6)]
                   + [(png(BLUE, noise=10, seed=i), "blue", f"b{i}.png") for i in range(6)])
    for e in t.config.examples[:5]:
        (t.path / e.file).unlink()
    caplog.set_level(logging.WARNING, "fewshot.pipeline")
    pipe = Pipeline(ws)
    pipe.fitted(t)
    logged = [r.getMessage() for r in caplog.records]
    assert len(logged) == 3
    assert logged[-1] == "Task 't': ... and 3 more left out"
    warnings = ev.evaluate_task(pipe, t)["warnings"]
    assert len(warnings) == 3
    assert warnings[-1] == "... and 3 more left out"
    assert pipeline.capped(["a", "b"]) == ["a", "b"]
    monkeypatch.setattr(pipeline, "SKIPPED_KEPT", 1)
    other = red_blue_task(ws, "u")
    (other.path / other.config.examples[0].file).unlink()
    pipe.fitted(other)
    assert list(pipe._skipped) == [("u", "fit")]  # pylint: disable=protected-access
    pipe._report("u", "fit", [])  # pylint: disable=protected-access
    assert not pipe._skipped  # pylint: disable=protected-access


def test_inbox_listings_from_a_partial_fit_are_kept_only_while_it_holds(client, monkeypatch):
    """A listing whose fit left an example out is made again once the example's file is back; one
    made without a fit (no example readable) isn't kept."""
    srv = client.srv
    t = red_blue_task(srv.ws)
    t.add_to_inbox([(png(RED, seed=20), "q.png")])
    ex = t.config.examples[0]
    good = (t.path / ex.file).read_bytes()
    (t.path / ex.file).unlink()
    calls = []
    real = srv.pipe.inbox_listing

    def spy(task, sort="uncertain"):
        calls.append(sort)
        return real(task, sort)

    monkeypatch.setattr(srv.pipe, "inbox_listing", spy)
    srv.inbox_suggestions(t, "uncertain")
    srv.inbox_suggestions(t, "uncertain")
    assert len(calls) == 1  # kept while the file stays gone
    (t.path / ex.file).write_bytes(good)
    srv.inbox_suggestions(t, "uncertain")
    assert len(calls) == 2
    srv.inbox_suggestions(t, "uncertain")
    assert len(calls) == 2  # a whole fit's listing is kept
    v = srv.ws.create("v", embedder="fake:color")
    v.add_examples([(png(RED, noise=10, seed=50 + i), "red", f"r{i}.png") for i in range(2)])
    v.add_to_inbox([(png(RED, seed=20), "q.png")])
    for e in v.config.examples:
        (v.path / e.file).unlink()
    assert "prediction" not in srv.inbox_suggestions(v, "added")[0]
    srv.inbox_suggestions(v, "added")
    assert len(calls) == 4  # not kept


def test_an_inbox_listing_is_kept_by_the_fit_it_was_made_with(client, monkeypatch):
    """A listing predicted with a partial fit that a whole fit replaces before the listing is done
    is kept only while the partial fit holds (here: not at all, its example is back), not while
    the whole fit does."""
    srv = client.srv
    t = red_blue_task(srv.ws)
    t.add_to_inbox([(png(RED, seed=20), "q.png")])
    ex = t.config.examples[0]
    good = (t.path / ex.file).read_bytes()
    (t.path / ex.file).unlink()
    real_queries = srv.pipe._embed_queries  # pylint: disable=protected-access
    fitted, go_on = threading.Event(), threading.Event()

    def slow_queries(*a, **k):  # after the listing's (partial) fit
        if threading.current_thread().name == "listing":
            fitted.set()
            assert go_on.wait(5)
        return real_queries(*a, **k)

    monkeypatch.setattr(srv.pipe, "_embed_queries", slow_queries)
    lister = threading.Thread(target=srv.inbox_suggestions, args=(t, "uncertain"), name="listing")
    lister.start()
    assert fitted.wait(5)
    (t.path / ex.file).write_bytes(good)
    assert len(srv.pipe.fit(t)[1].examples) == 4  # another request's whole fit, now the one kept
    go_on.set()
    lister.join(5)
    calls = []
    real = srv.pipe.inbox_listing

    def spy(task, sort="uncertain"):
        calls.append(sort)
        return real(task, sort)

    monkeypatch.setattr(srv.pipe, "inbox_listing", spy)
    srv.inbox_suggestions(t, "uncertain")
    assert calls == ["uncertain"]  # made again, with the whole fit
    srv.inbox_suggestions(t, "uncertain")
    assert calls == ["uncertain"]  # and that one is kept


def test_a_request_waiting_for_an_inbox_listing_gives_up_after_load_wait(client, monkeypatch):
    """A request (``bounded_waits``) for a listing another request is computing waits LOAD_WAIT,
    then ModelLoading."""
    monkeypatch.setattr(embedders, "LOAD_WAIT", 0.1)
    srv = client.srv
    t = red_blue_task(srv.ws)
    entered, release = threading.Event(), threading.Event()

    def slow(_task, _sort="uncertain"):
        entered.set()
        assert release.wait(5)
        return [], None

    monkeypatch.setattr(srv.pipe, "inbox_listing", slow)
    first = threading.Thread(target=srv.inbox_suggestions, args=(t, "added"))
    first.start()
    assert entered.wait(5)
    with embedders.bounded_waits(), pytest.raises(ModelLoading, match="being computed for another request"):
        srv.inbox_suggestions(t, "added")
    release.set()
    first.join(5)
