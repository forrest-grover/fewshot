"""Operations the command line and the REST API share, so both follow the same rules and report
problems the same way: creating tasks, changing settings, fetching and adding images, importing folders, predicting,
evaluating and labelling from the inbox.

Errors are raised as ``ValueError`` (bad input) and ``KeyError`` (unknown task, class or id), for
each interface to report in its own way; most are the typed ones of ``exceptions``, which carry a
stable code. Nothing here imports torch until it is used, so the
command line stays quick to start.
"""

from __future__ import annotations

import contextlib
import logging
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from .classifiers import SETTING_MAX
from .embedders import check_embedder
from .exceptions import ClassNameNearMiss
from .fetch import fetch_url, url_name
from .folders import (
    Changed,
    DeletedMeanwhile,
    Duplicate,
    Update,
    import_files,
    read_or_empty,
    readable_name,
    with_failed,
)
from .fsutil import abandoned, name_taken, os_reason
from .store import NAME_RE, STALE_SECONDS
from .text import check_class_name, existing, near_miss, nfc

if TYPE_CHECKING:
    from .models import Example
    from .pipeline import Pipeline, Prediction
    from .store import Task, Workspace

log = logging.getLogger(__name__)

SpecCheck = Callable[[str], None]  # raises to refuse an embedder spec
Progress = Callable[[str, int, int], None]  # (stage, done, total)

BATCH_BYTES = 64 * 2**20  # image bytes read ahead of storing or classifying them, at most (plus one image)
ADD_BATCH = 256  # images read ahead of storing them, at most


class Blob(NamedTuple):
    """An image to use: its name (file name or URL), its bytes or file, or why it couldn't be read."""

    name: str
    data: bytes | Path | None  # None if it couldn't be read: then ``error`` says why
    error: str | None = None
    source: str | None = None  # what to store as an added image's source, if not ``name``


# ---- tasks and settings ---------------------------------------------------
def check_new_name(ws: Workspace, name: str) -> None:
    """Raise ``ValueError`` unless ``name`` may be a new task's in ``ws``, as ``Workspace.create``
    would: it is a bad name, or taken (by a task, or by something in the way that isn't a crash's
    leftover, which a create takes back). For a check before slow work, such as loading an
    embedder: the create checks again."""
    if not NAME_RE.fullmatch(name):
        raise ValueError("Task names use letters, digits, '_', '-', '.' (max 64 chars)")
    p = ws.root / "tasks" / name
    if (p.exists() or p.is_symlink()) and not abandoned(p, STALE_SECONDS):
        raise name_taken(p)


def create_task(ws: Workspace, name: str, embedder: str | None = None, classifier: str = "gda",
                embedder_ok: SpecCheck | None = None) -> Task:
    """Create task ``name``, checking ``embedder`` (if given) with ``embedder_ok`` (default
    ``check_embedder``, which loads it, maybe downloading it) first, once the name is known to be
    good and free.

    Raises ``ValueError`` for a bad or taken name, an unknown classifier or an embedder refused."""
    check_new_name(ws, name)
    kw = {"classifier": classifier}
    if embedder is not None:
        (embedder_ok or check_embedder)(embedder)
        kw["embedder"] = embedder
    return ws.create(name, **kw)


@dataclass(frozen=True)
class SettingsChange:
    """A change to a task's settings, named by setting (see ``settings.SETTINGS``), whatever
    interface asked for it: ``values`` to set, settings to ``clear`` (unset), and ``merge_params``
    to set on top of the classifier's params (see ``Task.update_settings`` for the rules)."""

    values: Mapping[str, Any] = field(default_factory=dict)
    clear: frozenset[str] = frozenset()
    merge_params: Mapping[str, Any] = field(default_factory=dict)


class SettingConflict(ValueError):
    """A setting a change both sets and clears; ``setting`` names it, for an interface to say
    which of its own options or fields clash."""

    def __init__(self, setting: str) -> None:
        super().__init__(f"{setting} can't be both set and cleared")
        self.setting = setting


def apply_settings(task: Task, change: SettingsChange, *, embedder_ok: SpecCheck | None = None) -> list[str]:
    """Make ``change`` to ``task``'s settings; a new embedder is checked with ``embedder_ok``
    (default ``check_embedder``) first. Returns the fitted settings the change cleared.

    Raises ``SettingConflict`` for a setting both set and cleared, and ``ValueError`` naming the
    setting for a bad value."""
    kw = dict(change.values)
    for key in sorted(change.clear):
        if kw.get(key) is not None:
            raise SettingConflict(key)
        kw[key] = None
    if (w := kw.get("text_weight")) is not None and not 0 <= w <= SETTING_MAX["text_weight"]:
        # checked here too so the message names the setting, not a classifier parameter
        raise ValueError(f"text_weight must be between 0 and {SETTING_MAX['text_weight']:g}, got {w}")
    if "embedder" in kw:
        if kw["embedder"] == task.config.embedder:
            del kw["embedder"]
        else:
            (embedder_ok or check_embedder)(kw["embedder"])
    return task.update_settings(merge_params=dict(change.merge_params) or None, **kw)


def change_settings(task: Task, values: dict[str, Any], clear: dict[str, str] | None = None,
                    *, embedder_ok: SpecCheck | None = None) -> list[str]:
    """``apply_settings`` for the REST API until it builds a ``SettingsChange`` itself: ``clear``
    maps each setting to clear to the request field that clears it, for the error message."""
    try:
        return apply_settings(task, SettingsChange(values, frozenset(clear or {})), embedder_ok=embedder_ok)
    except SettingConflict as e:
        raise ValueError(f"Give either {e.setting} or {(clear or {})[e.setting]}, not both") from None


def check_specs(specs: Iterable[str], limit: int | None = None) -> list[str]:
    """The distinct non-blank embedder specs among ``specs``, in order; ``ValueError`` unless there
    is at least one (and at most ``limit``)."""
    out = list(dict.fromkeys(s.strip() for s in specs if s.strip()))
    if not out or (limit is not None and len(out) > limit):
        raise ValueError(f"Give between 1 and {limit} embedders" if limit else "Give at least one embedder")
    return out


# ---- class names -------------------------------------------------------------
def check_new_class(task: Task, label: str, new_class: bool = False) -> bool:
    """Before labelling images as ``label`` (stripped): whether it is a new class. Unless
    ``new_class``, a new name close to an existing class's (the same but for case, or 1-2 edits
    away) is refused with ``ClassNameNearMiss`` as a likely typo: every interface that labels
    images applies this one rule."""
    names = task.class_names()
    if existing(label, names) in names:  # also a class stored with another Unicode normalisation
        return False
    if not new_class and (close := near_miss(label, names)):
        raise ClassNameNearMiss(f"No class {label!r} in {task.name}; did you mean {close!r}?", task=task.name,
                                label=label, similar_to=[close])
    return True


# ---- images in --------------------------------------------------------------
def fetch_urls(urls: Sequence[str], max_bytes: int, *, public_only: bool = False,  # pylint: disable=too-many-arguments
               seconds: float | None = None, max_total: int | None = None, workers: int = 4,
               spool: Path | None = None) -> list[Blob]:
    """Download ``urls``, ``workers`` at a time; each is at most ``max_bytes``, and with
    ``public_only`` only from public addresses (as the server does). ``seconds`` and ``max_total``
    bound the whole batch's time and size: a URL left when either runs out isn't fetched (or, if
    it was being fetched then, isn't used), and says so. A URL that can't be fetched gets its error
    instead of data. With ``spool`` (a folder), each body is written to a file there and its blob
    holds the file, so only the downloads in progress are held in memory; one that can't be
    written there (a full or unwritable folder) is held in memory instead, which ``max_total``
    still bounds. A blob's ``source`` is the URL's file name (see ``fetch.url_name``)."""
    deadline = None if seconds is None else time.monotonic() + seconds
    total = 0
    lock = threading.Lock()
    limit = f"the {(max_total or 0) / 2**20:.3g} MB request limit"

    def one(i: int, url: str) -> Blob:
        nonlocal total
        left = 20.0 if deadline is None else min(20.0, deadline - time.monotonic())
        if left <= 0:
            return Blob(url, None, f"Not fetched: the request's {seconds:g} s budget for URLs ran out")
        if max_total is not None and total >= max_total:
            return Blob(url, None, f"Not fetched: the images before it already fill {limit}")
        try:
            data = fetch_url(url, max_bytes, timeout=left, public_only=public_only)
        except ValueError as e:
            return Blob(url, None, str(e))
        with lock:
            total += len(data)
            over = max_total is not None and total > max_total
        if over:
            return Blob(url, None, f"Not used: the images together exceed {limit}")
        return Blob(url, data if spool is None else _spooled(data, spool / f"{i}.download"),
                    source=readable_name(url_name(url)))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, range(len(urls)), urls))


def spool_folder() -> contextlib.AbstractContextManager[str | None]:
    """A new temporary folder for ``fetch_urls`` to spool to, removed on leaving; None (logged)
    if none can be made (a full or unwritable temporary folder), to hold downloads in memory."""
    try:
        return tempfile.TemporaryDirectory(prefix="fewshot-urls-", ignore_cleanup_errors=True)
    except OSError as e:
        log.warning("Downloads are held in memory, as no temporary folder could be made: %s", os_reason(e))
        return contextlib.nullcontext()


def _spooled(data: bytes, path: Path) -> bytes | Path:
    """``path``, once ``data`` is written there; ``data`` itself if it can't be (a full or
    unwritable folder: a partial file goes with the folder)."""
    try:
        path.write_bytes(data)
    except OSError as e:
        log.warning("A download is held in memory, as it couldn't be spooled: %s", os_reason(e))
        return data
    return path


def blob_size(b: Blob) -> int:
    """How many bytes reading ``b`` holds in memory (0 if it can't be read)."""
    if isinstance(b.data, Path):
        try:
            return b.data.stat().st_size
        except OSError:
            return 0
    return len(b.data or b"")


def batches[T](items: Iterable[T], size: int, weight: Callable[[T], int]) -> Iterator[list[T]]:
    """``items`` in lists of at most ``size``, each cut short once its items' ``weight`` (bytes)
    reaches ``BATCH_BYTES``, so one list holds at most that plus one item; one list at a time."""
    batch: list[T] = []
    held = 0
    for item in items:
        batch.append(item)
        held += weight(item)
        if len(batch) >= size or held >= BATCH_BYTES:
            yield batch
            batch, held = [], 0
    if batch:
        yield batch


@dataclass
class Added:  # pylint: disable=too-many-instance-attributes  # one list per kind of outcome
    """What adding images did: the examples (or inbox images) stored, each image left out, and
    which of the stored examples were already examples of another class, so adding them moved
    them, or of the same class (or waiting in the inbox already), so adding them changed nothing
    (``added`` includes both; ``new`` is the rest). ``created`` names the classes made for them,
    and ``duplicates`` the copies of an image an import left out (see ``import_folder``);
    ``copied`` counts the images, examples already, of which an import had only such copies,
    ``left`` the examples an import left where another process put them while it ran (see
    ``import_folder``; they are in ``added`` but not ``unchanged``), and ``gone`` the files it left
    out as another process deleted their examples meanwhile."""

    added: list[Any] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)  # (name, reason)
    moved: list[tuple[Any, str]] = field(default_factory=list)  # (example, the class it was in)
    unchanged: list[Any] = field(default_factory=list)  # examples that were there already, in the same class
    new: list[Any] = field(default_factory=list)  # the items stored that weren't there before, in any class
    created: list[str] = field(default_factory=list)  # classes created
    duplicates: list[tuple[str, str]] = field(default_factory=list)  # (name, why): copies of an image left out
    copied: int = 0  # images already in the task (none of them added again) whose copies were left out
    left: list[tuple[Any, str, str]] = field(default_factory=list)  # (example, the class the import would have
    # given it, the file imported)
    gone: list[tuple[str, str]] = field(default_factory=list)  # (the file imported, the class its example was in)


def _added(task_call: Callable[[list[tuple[str, Any]], str], Sequence[Any]], blobs: Iterable[tuple[Blob, str | None]],
           item: Callable[[Blob, str | None], Any], undo_group: str | None) -> Added:
    """Run ``task_call(items, undo group)`` on the readable ``blobs`` (each with its label, if any,
    as ``(name, item(blob, label))``, whose item's first field is the image bytes), lazily and in
    batches (see ``batches``), so only the batch being stored is held in memory; every batch is in
    ``undo_group`` (a new one if None), one undo step. Unreadable blobs and refused images become
    ``errors``; a ``DeletedMeanwhile`` is left to the caller to report."""
    out = Added()
    group = undo_group or f"call:{uuid.uuid4().hex}"

    def readable() -> Iterator[tuple[str, Any]]:
        for b, label in blobs:
            if b.data is None:
                out.errors.append((b.name, b.error or "unreadable"))
            else:
                yield b.name, item(b, label)

    for batch in batches(readable(), ADD_BATCH, lambda x: len(x[1][0])):
        for (name, _), r in zip(batch, task_call(batch, group), strict=True):
            if isinstance(r, DeletedMeanwhile):
                continue
            if isinstance(r, ValueError):
                out.errors.append((name, str(r)))
            else:
                out.added.append(r)
    return out


def _bytes(data: bytes | Path | None) -> bytes:
    """``data`` as bytes (a file is read; one that can't be read gives b"", an unreadable image)."""
    return read_or_empty(data) if isinstance(data, Path) else data or b""


class _Before(NamedTuple):
    """What a task held before images were added to it: each example's class, by id, and the classes."""

    labels: dict[str, str]
    classes: set[str]


def _before(task: Task, into: _Before | None = None) -> _Before:
    """Read ``task`` again (it may have changed in another process) and note what it holds (in
    ``into``, if given, replacing what it held)."""
    with contextlib.suppress(FileNotFoundError):  # deleted: adding raises KeyError
        task.refresh()
    out = into or _Before({}, set())
    out.labels.clear()
    out.labels.update((e.id, e.label) for e in task.config.examples)
    out.classes.clear()
    out.classes.update(task.class_names())
    return out


def _add_labelled(task: Task, blobs: Iterable[tuple[Blob, str | None]], undo_group: str | None,
                  prior: _Before | None = None) -> Added:
    """Add each readable blob as an example of its label, in one undo step, noting the examples
    that were in another class before (re-adding an image moves it): as the task is read now, or
    with ``prior`` (filled in as ``blobs`` are read, as an import chooses the labels) as it says,
    and an example whose class isn't what ``prior`` says once the task is locked to store it is
    left there (see ``Task.add_examples``) and listed in ``left``; one deleted meanwhile is left
    out, and listed in ``gone``."""
    was, classes = prior or _before(task)
    left: list[tuple[Example, str, str]] = []
    gone: list[tuple[str, str]] = []

    def add(batch: list[tuple[str, Any]], group: str) -> Sequence[Example | ValueError]:  # (name, (bytes, label, ...))
        results = task.add_examples([x for _, x in batch], undo_group=group,
                                    was=None if prior is None else prior.labels)
        for (name, (_, label, _)), r in zip(batch, results, strict=True):
            if isinstance(r, DeletedMeanwhile):
                gone.append((name, r.label))
            elif not isinstance(r, ValueError) and nfc(r.label) != nfc(label):
                left.append((r, label, name))
        return results

    out = _added(add, blobs, lambda b, label: (_bytes(b.data), label, b.source or b.name), undo_group)
    out.left, out.gone, kept = left, gone, {id(ex) for ex, _, _ in left}
    was = dict(was)  # (``prior`` stays as the import read it: ``Task.add_examples`` compares with it)
    for ex in out.added:  # in order, so an image given twice under two labels counts as moved once
        before, was[ex.id] = was.get(ex.id), ex.label
        if id(ex) in kept:  # (given its class elsewhere: ``left``)
            continue
        if before == ex.label:
            out.unchanged.append(ex)
        elif before is not None:
            out.moved.append((ex, before))
        else:
            out.new.append(ex)
        if ex.label not in classes:
            classes.add(ex.label)
            out.created.append(ex.label)
    return out


def add_examples(task: Task, label: str, blobs: Iterable[Blob], undo_group: str | None = None,
                 new_class: bool = False) -> Added:
    """Add the readable ``blobs`` as examples of ``label``, one undo step for all of them (and for
    the calls just before with the same ``undo_group``: see ``Task.add_examples``); ``ValueError``
    for a bad label, and ``ClassNameNearMiss`` for a new one close to an existing class's unless
    ``new_class`` (see ``check_new_class``). Images that can't be added are reported, not raised;
    images that were examples of another class are moved to ``label`` and listed in ``moved``."""
    label = check_class_name(label)
    check_new_class(task, label, new_class)
    return _add_labelled(task, ((b, label) for b in blobs), undo_group)


def import_folder(task: Task, folder: Path, shots: int | None = None,
                  update: Update | None = None, undo_group: str | None = None) -> Added:
    """Add the images of a folder laid out as ``folder/<class>/<image>`` (at most ``shots`` per
    class; hidden and system folders and files are skipped, see ``folders``) as examples of their
    folder's class, all in one undo step, however many classes there are. Images that can't be
    added (unreadable, or in a folder whose name can't be a class name) are reported by path, not
    raised. ``update(done, total, stage)`` is called as images are read (see
    ``folders.import_files``). An image in several class folders (the same bytes) is added to one
    class only, as ``folders.import_files`` says, and the other copies are listed in
    ``duplicates``, not as errors; a file that changed while it was imported is an error. The
    task is read again once the folder's files have been read to find the copies, just before
    the images are given their classes, so a change made meanwhile in another process (an
    example moved) is seen, and what ``moved`` reports is from that same read. An example that
    another process moves (or adds) after that read, while the files are imported, is left where
    it put it, and listed in ``left``: the import chose its class by what the task held before;
    one it deletes meanwhile isn't added back, and its file is listed in ``gone``."""
    prior = _Before({}, set())
    duplicates: list[Duplicate] = []
    changed: list[Changed] = []

    def blobs() -> Iterator[tuple[Blob, str | None]]:
        for x in import_files(folder, shots, task.media, lambda: _before(task, prior).labels, update):
            if isinstance(x, Duplicate):
                duplicates.append(x)
            elif isinstance(x, Changed):
                changed.append(x)
            else:
                f, data, label = x
                yield Blob(str(f), data, source=readable_name(f.name)), label

    out = _add_labelled(task, blobs(), undo_group, prior)
    failed = {name for name, _ in out.errors} | {str(c.path) for c in changed}
    copies = with_failed(duplicates, failed, {f for f, _ in out.gone})
    out.duplicates = [(str(d.path), d.reason) for d in copies]
    out.errors += [(str(c.path), c.reason) for c in changed]
    ids = {e.id for e in out.added}
    out.copied = len({d.image for d in copies
                      if not (d.new or d.lost) and d.image not in ids and d.image[:16] not in ids})
    return out


def add_to_inbox(task: Task, blobs: Iterable[Blob], undo_group: str | None = None) -> Added:
    """Put the readable ``blobs`` in the task's inbox, one undo step for all of them (and for the
    calls just before with the same ``undo_group``). Images that can't be added (unreadable, or
    labelled already) are reported, not raised; those waiting there already are ``unchanged``."""
    with contextlib.suppress(FileNotFoundError):  # deleted: adding raises KeyError
        task.refresh()
    waiting = {x.id for x in task.config.inbox}
    out = _added(lambda batch, group: task.add_to_inbox([x for _, x in batch], undo_group=group),
                 ((b, None) for b in blobs),
                 lambda b, _: (_bytes(b.data), b.source or b.name), undo_group)
    for item in out.added:
        (out.unchanged if item.id in waiting else out.new).append(item)
        waiting.add(item.id)
    return out


# ---- predictions and evaluation ---------------------------------------------
def predict(pipe: Pipeline, task: Task, blobs: Sequence[Blob], **kw: Any) -> list[Prediction]:
    """Classify ``blobs`` (see ``Pipeline.predict`` for ``kw``); one that couldn't be read gets a
    failed prediction carrying its error. Raises ``ValueError`` if the task can't predict."""
    from .pipeline import Prediction  # pylint: disable=import-outside-toplevel,redefined-outer-name  # torch-backed

    preds = pipe.predict(task, [b.data if b.data is not None else b"" for b in blobs], **kw)
    return [Prediction.failed(b.error or "unreadable") if b.data is None else p
            for b, p in zip(blobs, preds, strict=True)]


def evaluate(pipe: Pipeline, task: Task, folds: int | None = None, progress: Progress | None = None,
             apply_class_thresholds: bool = False) -> dict[str, Any]:
    """Cross-validate ``task`` and record the result for the dashboard. With
    ``apply_class_thresholds``, each class then gets its suggested reject threshold (thresholds
    don't change what evaluation measures, so the report stays current). Raises ``ValueError`` if
    the task can't be evaluated (see ``models.check_evaluable``), and ``KeyError`` if a class (or the
    task: deleted, or deleted and made again) went away before its threshold was set."""
    from .evaluate import evaluate_task  # pylint: disable=import-outside-toplevel  # torch-backed

    uid = task.config.uid  # before the snapshot it evaluates: ``task`` may hold another by the end
    report = evaluate_task(pipe, task, folds, progress=progress)
    suggested = report["suggested_class_thresholds"]
    if apply_class_thresholds and suggested:
        current = report["revision"] == task.config.revision
        task.set_class_thresholds(suggested, uid=uid)
        if current:
            report = {**report, "revision": task.config.revision}
    task.record_evaluation(report, uid)
    return report


def compare(pipe: Pipeline, task: Task, specs: Sequence[str], folds: int | None = None,  # pylint: disable=too-many-arguments,too-many-positional-arguments
            progress: Progress | None = None, again: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compare embedders ``specs`` on ``task`` (see ``evaluate.compare_embedders``, also for
    ``again``) and record the result, so it can be shown again later."""
    from .evaluate import compare_embedders  # pylint: disable=import-outside-toplevel  # torch-backed

    uid = task.config.uid  # as ``evaluate``
    report = compare_embedders(pipe, task, specs, folds, progress=progress, again=again)
    task.record_comparison(report, uid)
    return report


# ---- inbox ------------------------------------------------------------------
def confident_suggestions(pipe: Pipeline, task: Task, min_confidence: float,
                          ids: Iterable[str] | None = None) -> dict[str, str]:
    """``{inbox id: suggested class}`` for every inbox image (of ``ids``, if given) the model
    suggests a class for at least ``min_confidence`` sure, and doesn't reject."""
    wanted = None if ids is None else set(ids)
    return {i["id"]: i["prediction"]["label"] for i in pipe.inbox_suggestions(task, "confident")
            if i.get("prediction") and (wanted is None or i["id"] in wanted)
            and not i["prediction"]["rejected"] and i["prediction"]["confidence"] is not None
            and i["prediction"]["confidence"] >= min_confidence}


def accept_confident(pipe: Pipeline, task: Task, min_confidence: float, ids: Iterable[str] | None = None) -> int:
    """Label as the model suggests every inbox image (of ``ids``, if given) it is at least
    ``min_confidence`` sure of, in one undo step; returns how many were labelled."""
    labels = confident_suggestions(pipe, task, min_confidence, ids)
    return task.accept(labels) if labels else 0
