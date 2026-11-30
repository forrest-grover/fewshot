"""Background jobs: evaluation jobs over the API, cancelling, limits, sharing and forgetting."""

import shutil
import threading
import time
import uuid
from types import SimpleNamespace

import pytest

import fewshot.api
import fewshot.evaluate
from fewshot import Workspace
from fewshot.embedders import register_embedder, unregister_embedder
from fewshot.evaluations import FOLLOW_RENAMES, following
from fewshot.exceptions import TaskNotFound
from fewshot.jobs import Job, Jobs, TooManyJobs
from tests.conftest import HIGH, LOW, ColorEmbedder, api_task, set_settings, wait_for_job, wav


# ---- over the API --------------------------------------------------------
def test_evaluation_job(client):
    """An evaluation job reports progress and ends with the same report as the direct endpoint."""
    task = api_task(client)
    r = client.post(f"/api/tasks/{task}/evaluate/jobs")
    assert r.status_code == 202
    job = wait_for_job(client, r.json()["id"])
    assert job["status"] == "done"
    assert (job["task"], job["kind"], job["stage"]) == (task, "evaluate", "evaluating")
    assert job["done"] == job["total"] == 6  # leave-one-out: one fold per example
    direct = client.post(f"/api/tasks/{task}/evaluate").json()
    assert {**job["result"], "finished_at": None} == {**direct, "finished_at": None}  # a second may tick between
    assert client.get("/api/health").json()["jobs_running"] == 0


def test_evaluation_job_errors(client):
    """Bad arguments and a task that can't be evaluated fail at once, as without a job."""
    assert client.post("/api/tasks/nope/evaluate/jobs").status_code == 404
    client.post("/api/tasks", json={"name": "empty", "embedder": "fake:color"})
    assert client.post("/api/tasks/empty/evaluate/jobs", params={"folds": 1}).status_code == 422
    r = client.post("/api/tasks/empty/evaluate/jobs")
    assert (r.status_code, r.json()["code"]) == (400, "NO_EXAMPLES")
    assert r.json()["detail"] == "Task has no examples to evaluate"
    r = client.get("/api/jobs/nope")
    assert (r.status_code, r.json()["code"], r.json()["job_id"]) == (404, "JOB_NOT_FOUND", "nope")
    assert client.delete("/api/jobs/nope").status_code == 404


def test_job_internal_error_and_cancel(client, monkeypatch):
    """An unexpected exception fails the job; cancelling stops it at its next progress step."""
    task = api_task(client, n=1)

    def broken(*_args, **_kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(fewshot.evaluate, "evaluate_task", broken)
    job = wait_for_job(client, client.post(f"/api/tasks/{task}/evaluate/jobs").json()["id"])
    assert (job["status"], job["error"]) == ("failed", "Internal error; see the server log")

    started = threading.Event()

    def slow(_pipe, _task, _folds, progress):
        for i in range(1000):
            progress("evaluating", i, 1000)
            started.set()
            time.sleep(0.01)

    monkeypatch.setattr(fewshot.evaluate, "evaluate_task", slow)
    jid = client.post(f"/api/tasks/{task}/evaluate/jobs").json()["id"]
    assert started.wait(5)
    assert client.get("/api/health").json()["jobs_running"] == 1
    assert client.delete(f"/api/jobs/{jid}").status_code == 200
    job = wait_for_job(client, jid)
    assert job["status"] == "cancelled"
    assert job["done"] < 999  # stopped long before the end


def test_old_jobs_are_forgotten(client, monkeypatch):
    """Only the most recent `kept` finished jobs are remembered."""
    task = api_task(client, n=1)
    monkeypatch.setattr(client.srv.jobs, "kept", 2)
    ids = []
    for _ in range(3):
        ids.append(client.post(f"/api/tasks/{task}/evaluate/jobs").json()["id"])
        wait_for_job(client, ids[-1])
    assert client.get(f"/api/jobs/{ids[0]}").status_code == 404
    assert all(client.get(f"/api/jobs/{j}").status_code == 200 for j in ids[1:])


def test_jobs_are_capped_and_shared(client, monkeypatch):
    """The same evaluation already running is shared; past MAX_JOBS running jobs, 429."""
    task = api_task(client, n=1)
    release = threading.Event()

    def slow(_pipe, _task, _folds, progress):
        progress("evaluating", 0, 1)
        release.wait(5)

    monkeypatch.setattr(fewshot.evaluate, "evaluate_task", slow)
    monkeypatch.setattr(fewshot.api, "MAX_JOBS", 1)
    first = client.post(f"/api/tasks/{task}/evaluate/jobs").json()
    assert client.post(f"/api/tasks/{task}/evaluate/jobs").json()["id"] == first["id"]  # shared
    r = client.post(f"/api/tasks/{task}/evaluate/jobs", params={"folds": 2})
    assert r.status_code == 429
    release.set()
    wait_for_job(client, first["id"])


def test_a_recreated_task_doesnt_get_the_old_tasks_job(client, monkeypatch):
    """Jobs are shared by the task's uid, not its name: a task deleted and made again under the
    same name, at the same revision, gets its own evaluation."""
    task = api_task(client, n=1)
    release = threading.Event()
    seen = []
    real = fewshot.evaluate.evaluate_task

    def slow(pipe, t, folds, progress):
        seen.append(t.config.uid)
        release.wait(5)
        return real(pipe, t, folds, progress=progress)

    monkeypatch.setattr(fewshot.evaluate, "evaluate_task", slow)
    first = client.post(f"/api/tasks/{task}/evaluate/jobs").json()
    revision = client.get(f"/api/tasks/{task}").json()["revision"]
    assert client.delete(f"/api/tasks/{task}").status_code == 204
    assert api_task(client, n=1) == task
    assert client.get(f"/api/tasks/{task}").json()["revision"] == revision
    second = client.post(f"/api/tasks/{task}/evaluate/jobs").json()
    assert second["id"] != first["id"]
    release.set()
    assert [wait_for_job(client, j["id"])["status"] for j in (first, second)] == ["done", "done"]
    assert len(set(seen)) == 2


def test_a_task_copied_by_hand_doesnt_get_the_originals_job():
    """A task folder copied by hand keeps its uid (one saved before tasks had uids too: it is
    derived from what the copy holds), and maybe its revision: jobs are shared by name as well."""
    jobs, release = Jobs(), threading.Event()
    first = jobs.start(Job(task="foo", kind="evaluate", revision=3, uid="u"), lambda _p: release.wait(5))
    again = jobs.start(Job(task="foo", kind="evaluate", revision=3, uid="u"), lambda _p: None)
    copy = jobs.start(Job(task="foo-copy", kind="evaluate", revision=3, uid="u"), lambda _p: None)
    assert again is first
    assert copy is not first
    assert copy.task == "foo-copy"
    release.set()


def test_a_cancelled_evaluation_is_not_shared(client, monkeypatch):
    """An evaluation asked to stop, though still running, isn't handed to the next request."""
    task = api_task(client, n=1)
    release = threading.Event()

    def slow(_pipe, _task, _folds, progress):
        release.wait(5)
        progress("evaluating", 0, 1)  # raises Cancelled

    monkeypatch.setattr(fewshot.evaluate, "evaluate_task", slow)
    first = client.post(f"/api/tasks/{task}/evaluate/jobs").json()["id"]
    assert client.delete(f"/api/jobs/{first}").status_code == 200
    second = client.post(f"/api/tasks/{task}/evaluate/jobs").json()["id"]
    assert second != first
    client.delete(f"/api/jobs/{second}")
    release.set()
    assert [wait_for_job(client, j)["status"] for j in (first, second)] == ["cancelled", "cancelled"]


@pytest.mark.usefixtures("task_t")
def test_a_task_copied_by_hand_doesnt_list_the_originals_jobs(client):
    """A task's jobs are those of its name and uid, as jobs are shared: a copy made by hand (same
    uid) doesn't list its original's."""
    task = api_task(client, n=1)
    jid = client.post(f"/api/tasks/{task}/evaluate/jobs").json()["id"]
    assert wait_for_job(client, jid)["status"] == "done"
    tasks = client.srv.ws.root / "tasks"
    shutil.copytree(tasks / task, tasks / "copy")
    assert client.get("/api/tasks/copy").json()["uid"] == client.get(f"/api/tasks/{task}").json()["uid"]
    assert client.get("/api/tasks/copy/jobs").json() == []
    assert [j["id"] for j in client.get(f"/api/tasks/{task}/jobs").json()] == [jid]


def test_unknown_jobs_say_why(client):
    """A job id the server doesn't know may be from before a restart; the message says so."""
    r = client.get("/api/jobs/abc")
    assert r.status_code == 404
    assert "server was restarted" in r.json()["detail"]


# ---- Jobs ----------------------------------------------------------------
def test_job_limit_is_checked_with_the_start():
    """Jobs.start refuses past ``limit``, even when many starts race."""
    jobs = Jobs()
    gate = threading.Event()
    started, refused = [], []

    def start():
        try:
            job = Job(task="t", kind="k", key=uuid.uuid4().hex)  # different work, not shared
            started.append(jobs.start(job, lambda _p: gate.wait(5), limit=3))
        except TooManyJobs:
            refused.append(1)

    threads = [threading.Thread(target=start) for _ in range(20)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert (len(started), len(refused)) == (3, 17)
    gate.set()
    deadline = time.time() + 5
    while jobs.running() and time.time() < deadline:
        time.sleep(0.01)
    assert jobs.start(Job(task="t", kind="k"), lambda _p: None, limit=3).status in {"running", "done"}


def test_the_same_job_is_shared_under_the_lock():
    """Jobs.start itself returns the running job doing the same work, so racing starts share it."""
    jobs, gate = Jobs(), threading.Event()
    got = []

    def start():
        got.append(jobs.start(Job(task="t", kind="evaluate", revision=3), lambda _p: gate.wait(5), limit=4).id)

    threads = [threading.Thread(target=start) for _ in range(10)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(set(got)) == 1
    other = jobs.start(Job(task="t", kind="evaluate", revision=4), lambda _p: gate.wait(5))
    assert other.id != got[0]  # another version is other work
    gate.set()


def test_a_cancelled_job_keeps_its_place_until_it_stops():
    """A job asked to stop is "cancelling", and still counts towards the limit until its thread
    ends: else starting and cancelling jobs whose work has no progress step for a while (a model
    loading) would pile up threads without bound."""
    jobs, gate = Jobs(), threading.Event()
    first = jobs.start(Job(task="t", kind="a"), lambda _p: gate.wait(5), limit=1)
    first.request_cancel()
    assert first.to_dict()["status"] == "cancelling"
    with pytest.raises(TooManyJobs):
        jobs.start(Job(task="t", kind="b"), lambda _p: None, limit=1)
    assert (jobs.running(), jobs.stopping()) == ([], [first])
    gate.set()
    deadline = time.time() + 5
    while first.finished is None and time.time() < deadline:
        time.sleep(0.01)
    assert first.status == "done"  # it finished without another progress step: its result stands
    first.request_cancel()  # too late: nothing changes
    assert first.status == "done"
    assert jobs.start(Job(task="t", kind="b"), lambda _p: None, limit=1).kind == "b"  # its place is free


def test_cancelled_jobs_are_capped_and_reported(client, monkeypatch):
    """Over the API: cancelled jobs whose work hasn't reached a progress step still count towards
    MAX_JOBS (429), and health reports them."""
    task = api_task(client, n=1)
    release = threading.Event()

    def stuck(*_args, **_kw):
        release.wait(5)  # no progress step, like a model loading

    monkeypatch.setattr(fewshot.evaluate, "evaluate_task", stuck)
    monkeypatch.setattr(fewshot.api, "MAX_JOBS", 2)
    ids = []
    for folds in (2, 3):
        ids.append(client.post(f"/api/tasks/{task}/evaluate/jobs", params={"folds": folds}).json()["id"])
        assert client.delete(f"/api/jobs/{ids[-1]}").json()["status"] == "cancelling"
    r = client.post(f"/api/tasks/{task}/evaluate/jobs", params={"folds": 4})
    assert r.status_code == 429
    assert "being cancelled" in r.json()["detail"]
    health = client.get("/api/health").json()
    assert (health["jobs_running"], health["jobs_cancelling"]) == (0, 2)
    with pytest.raises(pytest.fail.Exception, match=r"still cancelling after 0.05s: .*'status': 'cancelling'"):
        wait_for_job(client, ids[0], timeout=0.05)  # the helper fails a test whose job never ends
    release.set()
    for jid in ids:
        wait_for_job(client, jid)
    assert client.get("/api/health").json()["jobs_cancelling"] == 0


def test_only_recent_results_are_kept():
    """Finished jobs past kept_results keep their status but not their (possibly large) result."""
    jobs = Jobs(kept=5, kept_results=2)
    def work(i):
        return lambda _p: {"n": i}

    done = [jobs.start(Job(task="t", kind=str(i)), work(i)) for i in range(4)]
    deadline = time.time() + 5
    while any(j.finished is None for j in done) and time.time() < deadline:
        time.sleep(0.01)
    gate = threading.Event()
    jobs.start(Job(task="t", kind="last"), lambda _p: gate.wait(5))  # starting a job forgets old results too
    kept = [jobs.get(j.id) for j in done]
    gate.set()
    assert [j.expired for j in kept if j] == [True, True, False, False]
    assert kept[0] is not None
    assert kept[0].result is None
    assert kept[0].to_dict()["expired"] is True


# ---- a task renamed or deleted under its job ------------------------------
def stall_embedding(client, monkeypatch):
    """Make the server's next embedding of images wait, its files already named, until the
    returned ``release`` is set; ``started`` is set once it waits."""
    started, release = threading.Event(), threading.Event()
    real = client.srv.pipe.embed_images

    def stalled(*args, **kw):
        if not started.is_set():
            started.set()
            release.wait(5)
        return real(*args, **kw)

    monkeypatch.setattr(client.srv.pipe, "embed_images", stalled)
    return started, release


def start_job(client, task, kind, media="image"):
    """Start an evaluation or a comparison (of the task's embedder alone) of ``task``; its id."""
    if kind == "evaluate":
        return client.post(f"/api/tasks/{task}/evaluate/jobs").json()["id"]
    spec = "fake:color" if media == "image" else "fake:tone"
    return client.post(f"/api/tasks/{task}/compare/jobs", json={"embedders": [spec]}).json()["id"]


def media_task(client, media):
    """``api_task``, or for ``media`` "audio" its like of low and high tones (embedded by fake:tone,
    whose decoding tells a file gone missing as unreadable, a ValueError)."""
    if media == "image":
        return api_task(client, n=2)
    assert client.post("/api/tasks", json={"name": "c", "embedder": "fake:tone"}).status_code == 201
    for label, freq in (("low", LOW), ("high", HIGH)):
        files = [("files", (f"{label}{i}.wav", wav(freq, seed=i), "audio/wav")) for i in range(2)]
        assert client.post("/api/tasks/c/examples", data={"label": label}, files=files).status_code == 201
    return "c"


@pytest.mark.parametrize("media", ["image", "audio"])
@pytest.mark.parametrize("kind", ["evaluate", "compare"])
def test_a_job_follows_its_task_renamed_by_the_server(client, monkeypatch, kind, media):
    """A task renamed over the API while its evaluation reads it is evaluated at its new place,
    and the report is kept there."""
    task = media_task(client, media)
    started, release = stall_embedding(client, monkeypatch)
    jid = start_job(client, task, kind, media)
    assert started.wait(5)
    assert client.post(f"/api/tasks/{task}/rename", json={"name": "moved"}).status_code == 200
    release.set()
    job = wait_for_job(client, jid)
    assert job["status"] == "done", job
    kept = client.get("/api/tasks/moved/evaluation").json()
    if kind == "evaluate":
        assert kept["report"]["accuracy"] == job["result"]["accuracy"] == 1.0
    else:
        assert [r.get("error") for r in job["result"]["results"]] == [None]
        assert kept["comparison"] == job["result"]


def test_a_rename_moves_only_its_tasks_jobs():
    """A rename takes the jobs of that task (by uid and old name) to its new name; only those of the
    version just before the rename become jobs of the renamed version."""
    jobs = Jobs()
    gate = threading.Event()
    made = [Job(task="a", kind="k", uid="u", revision=4), Job(task="a", kind="k", uid="u", revision=3),
            Job(task="a", kind="k", uid="other", revision=4), Job(task="copy", kind="k", uid="u", revision=4)]
    for j in made:
        jobs.start(j, lambda _progress: gate.wait(5))
    renamed = SimpleNamespace(name="b", config=SimpleNamespace(uid="u", revision=5))
    assert jobs.renamed("a", renamed) is renamed  # type: ignore[arg-type,comparison-overlap]
    gate.set()
    assert [(j.task, j.revision) for j in made] == [("b", 5), ("b", 3), ("a", 4), ("copy", 4)]


def test_a_job_is_listed_and_shared_under_its_tasks_new_name(client, monkeypatch):
    """Once the server renames a task, its jobs carry the new name: the same evaluation asked for
    under it is the job already running, not a second one."""
    task = api_task(client, n=2)
    started, release = stall_embedding(client, monkeypatch)
    jid = start_job(client, task, "evaluate")
    assert started.wait(5)
    assert client.post(f"/api/tasks/{task}/rename", json={"name": task}).status_code == 200  # saves nothing
    assert client.post(f"/api/tasks/{task}/rename", json={"name": "moved"}).status_code == 200
    assert start_job(client, "moved", "evaluate") == jid
    assert [(j["id"], j["task"]) for j in client.get("/api/tasks/moved/jobs").json()] == [(jid, "moved")]
    release.set()
    assert wait_for_job(client, jid)["status"] == "done"


@pytest.mark.parametrize("media", ["image", "audio"])
@pytest.mark.parametrize("change", ["delete", "rename elsewhere"])
@pytest.mark.parametrize("kind", ["evaluate", "compare"])
def test_a_job_whose_task_went_away_says_so(client, monkeypatch, kind, change, media):
    """A task deleted, or renamed by another process, while its evaluation reads it fails the job
    with TASK_NOT_FOUND, not as an internal error or a refusal, nor (for a comparison) as done."""
    task = media_task(client, media)
    started, release = stall_embedding(client, monkeypatch)
    jid = start_job(client, task, kind, media)
    assert started.wait(5)
    if change == "delete":
        assert client.delete(f"/api/tasks/{task}").status_code == 204
    else:
        Workspace(client.srv.ws.root).rename(task, "moved")
    release.set()
    job = wait_for_job(client, jid)
    assert (job["status"], job["problem"]["code"], job["problem"]["status"]) == ("failed", "TASK_NOT_FOUND", 404)
    assert job["error"] == f"Task {task!r} was renamed or deleted while it was being evaluated"


def test_an_error_not_from_the_move_is_not_run_again(ws):
    """An evaluation failing in a way a moved file doesn't (out of memory, a bug) fails as it is,
    though the server renamed its task meanwhile: it isn't run again."""
    t = ws.create("a")
    runs = []

    def work(_again):
        runs.append(t.name)
        ws.rename(t.name, f"b{len(runs)}")
        raise MemoryError("out of memory")

    with pytest.raises(MemoryError):
        following(t, work)
    assert runs == ["a"]


def test_an_evaluation_follows_only_so_many_renames(ws):
    """An evaluation whose task the server renames under it on every run is run again only
    ``FOLLOW_RENAMES`` times, then fails with TaskNotFound."""
    t = ws.create("a")
    runs = []

    def work(_again):
        runs.append(t.name)
        ws.rename(t.name, f"b{len(runs)}")
        raise FileNotFoundError(2, "No such file or directory")

    with pytest.raises(TaskNotFound, match="'a' was renamed or deleted"):
        following(t, work)
    assert runs == ["a", "b1", "b2", "b3"][:FOLLOW_RENAMES + 1]


@pytest.mark.parametrize("changed", [False, True])
def test_a_run_again_after_a_rename_keeps_what_was_done_unless_the_task_changed(ws, changed):
    """A result with errors met as the server renamed the task is handed to the next run, to
    redo only what failed; not if the task changed meanwhile."""
    t = ws.create("a")
    given = []

    def work(again):
        given.append(again)
        if len(given) > 1:
            return "ok"
        ws.rename("a", "b")
        if changed:
            t.upsert_class("x")
        return "partly"

    assert following(t, work, failed=lambda r: r == "partly") == "ok"
    assert given == [None, None if changed else "partly"]


def test_a_comparison_after_a_rename_runs_again_only_what_failed(client, monkeypatch):
    """A comparison that met errors while the server renamed its task runs again at the new place
    only the embedders that failed, keeping the others' results."""
    started, release = threading.Event(), threading.Event()

    class Broken(ColorEmbedder):
        """Waits for ``release``, then fails to embed."""

        spec = "fake:broken"

        def _embed_image_batch(self, images):
            started.set()
            release.wait(5)
            raise RuntimeError("model broke")

    register_embedder("fake:broken", Broken())
    set_settings(monkeypatch, client, allow_any_model=True)
    runs: list[str] = []
    real = fewshot.evaluate._evaluate_as  # pylint: disable=protected-access

    def counted(*args):
        runs.append(args[-1].embedder)
        return real(*args)

    monkeypatch.setattr(fewshot.evaluate, "_evaluate_as", counted)
    task = api_task(client, n=2)
    try:
        r = client.post(f"/api/tasks/{task}/compare/jobs", json={"embedders": ["fake:color", "fake:broken"]})
        jid = r.json()["id"]
        assert started.wait(5)
        assert client.post(f"/api/tasks/{task}/rename", json={"name": "moved"}).status_code == 200
        release.set()
        job = wait_for_job(client, jid)
    finally:
        unregister_embedder("fake:broken")
    assert runs == ["fake:color", "fake:broken", "fake:broken"]
    assert job["status"] == "done"
    assert [r.get("error") for r in job["result"]["results"]] == [None, "RuntimeError (see the server log)"]
    assert job["result"]["revision"] == client.get("/api/tasks/moved").json()["revision"]
    assert client.get("/api/tasks/moved/evaluation").json()["comparison"] == job["result"]


@pytest.mark.parametrize("kind", ["evaluate", "compare"])
def test_a_damaged_task_still_fails_as_internal(client, monkeypatch, kind):
    """Image files missing from a task that is still there are not a task gone away: with none of
    its examples readable, it has none to evaluate, and the error names one of them."""
    task = api_task(client, n=2)
    started, release = stall_embedding(client, monkeypatch)
    jid = start_job(client, task, kind)
    assert started.wait(5)
    for f in (client.srv.ws.root / "tasks" / task / "images").iterdir():
        f.unlink()
    release.set()
    job = wait_for_job(client, jid)
    said = "None of the task's examples can be read: Example "
    if kind == "evaluate":
        assert (job["status"], job["problem"]["code"]) == ("failed", "NO_EXAMPLES")
        assert job["problem"]["detail"].startswith(said)
    else:  # each embedder's error is in the result
        assert job["status"] == "done"
        assert job["result"]["results"][0]["error"].startswith(said)


def test_the_synchronous_evaluation_of_a_task_deleted_meanwhile(client, monkeypatch):
    """POST .../evaluate answers 404 TASK_NOT_FOUND for a task deleted while it evaluates."""
    task = api_task(client, n=2)
    real = client.srv.pipe.embed_images

    def deleting(*args, **kw):
        Workspace(client.srv.ws.root).delete(task)
        return real(*args, **kw)

    monkeypatch.setattr(client.srv.pipe, "embed_images", deleting)
    r = client.post(f"/api/tasks/{task}/evaluate")
    assert (r.status_code, r.json()["code"]) == (404, "TASK_NOT_FOUND")


def test_a_job_waiting_for_a_model_load_stops_when_cancelled(monkeypatch):
    """A job waiting for a model another thread is loading (which may take minutes) stops when
    cancelled, so it no longer counts towards the job limit; the load goes on."""
    from fewshot import embedders  # pylint: disable=import-outside-toplevel

    release, started = threading.Event(), threading.Event()

    def build(_spec):
        started.set()
        assert release.wait(5)
        return ColorEmbedder()

    monkeypatch.setattr(embedders, "_build", build)
    loader = threading.Thread(target=embedders.get_embedder, args=("slow:jobwait",))
    loader.start()
    try:
        assert started.wait(5)
        jobs = Jobs()
        job = jobs.start(Job(task="t", kind="evaluate"), lambda progress: embedders.get_embedder("slow:jobwait"),
                         limit=1)
        deadline = time.monotonic() + 5
        while embedders._spec_locks["slow:jobwait"].users < 2:  # pylint: disable=protected-access
            assert time.monotonic() < deadline
            time.sleep(0.01)
        job.request_cancel()
        while job.finished is None:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert job.status == "cancelled"
        jobs.start(Job(task="t", kind="other"), lambda progress: None, limit=1)  # room for another
    finally:
        release.set()
        loader.join(5)
        embedders.unregister_embedder("slow:jobwait")
