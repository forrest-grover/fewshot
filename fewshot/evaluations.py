"""A task's kept evaluations and comparisons: what the dashboard, ``GET .../evaluation`` and
``fewshot list`` show of them after the evaluation itself has finished.

They are kept beside ``task.json``, outside undo history (undoing a change doesn't undo having
measured it): the last evaluation's headline (``eval.json``) and whole report
(``eval-report.json``), the headlines of the last ``EVAL_HISTORY`` evaluations with how each was
made (``eval-history.json``) and the last comparison of embedders (``compare.json``). Each records
the revision it was made at, so a reader can tell whether the task has changed since.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import exceptions as exc
from .fsutil import os_reason
from .fsutil import write_atomic as _write_atomic
from .models import _now, _read_config

if TYPE_CHECKING:
    from .models import TaskConfig
    from .store import Task

log = logging.getLogger(__name__)

HEADLINE = ("revision", "method", "accuracy", "macro_f1", "n_scored", "n_examples")  # an evaluation's, in eval.json
PROVENANCE = ("embedder", "embedder_label", "classifier", "classifier_params", "folds")  # how it was made
EVAL_HISTORY = 20  # evaluation headlines kept per task


def _read_json(path: Path) -> Any:
    """The JSON in ``path``, or None if it is missing or unreadable."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _revision(report: Any) -> int:
    """The revision a kept report was made at (-1 if it names none)."""
    rev = report.get("revision") if isinstance(report, dict) else None
    return rev if isinstance(rev, int) and not isinstance(rev, bool) else -1


def holds_task(path: Path, uid: str) -> bool:
    """Whether the folder ``path`` holds the task with ``uid`` (a readable one)."""
    try:
        return _read_config(path)[0].uid == uid
    except (OSError, ValueError):
        return False


FOLLOW_RENAMES = 3  # how many times ``following`` runs an evaluation again after the server renamed its task
# What reading a task's files can raise when its folder moves away underneath: the file missing
# (OSError), unreadable in its way (ValueError: audio decoding reports a missing file so), or the
# task gone (KeyError).
_MOVED_ERRORS = (OSError, ValueError, KeyError)


def following[R](t: Task, work: Callable[[R | None], R], failed: Callable[[R], bool] = lambda _: False) -> R:
    """``work(again)``, an evaluation of ``t``, which reads the task's files as it goes; ``failed``
    tells a result of work that met an error on the way (a comparison keeps each embedder's), and
    ``work`` is given that result as ``again`` if it runs again with the task unchanged but for
    its name (so a comparison runs again only what failed; otherwise ``again`` is None).
    If work fails with an error that reading a moved file makes (``_MOVED_ERRORS``), or with
    such errors in its result, and the task's folder no longer holds the task afterwards, the
    folder moved away under it: it is run again if this server renamed the task (which moved ``t``
    along; what it embedded is cached by then), up to ``FOLLOW_RENAMES`` times, and otherwise
    (the task renamed by another process, deleted, or renamed again and again) fails with
    ``TaskNotFound`` (404 TASK_NOT_FOUND) rather than as an internal error or a refusal. Any other
    error is raised as it is; a cancelled job stays cancelled."""
    name, uid = t.name, t.config.uid
    again: R | None = None
    error: Exception | None = None
    for _ in range(FOLLOW_RENAMES + 1):
        path, before = t.path, t.config.model_copy(deep=True)
        try:
            result = work(again)
        except _MOVED_ERRORS as e:  # a cancelled job (``Cancelled``) is none of these: it stays cancelled
            if holds_task(path, uid):  # an error of its own (or a file missing from a task still there)
                raise
            error, again = e, None
        else:
            if not failed(result) or holds_task(path, uid):
                return result
            error, again = None, result
        if t.path == path or not holds_task(t.path, uid):  # not moved along by this server
            break
        if t.config.model_copy(update={"name": before.name, "revision": before.revision}) != before:
            again = None  # changed meanwhile: run all of it again
    raise exc.TaskNotFound(f"Task {name!r} was renamed or deleted while it was being evaluated",
                           task=name) from error


class TaskEvaluations:
    """The kept-evaluations part of ``store.Task``, which provides the attributes and methods declared here."""

    path: Path
    config: TaskConfig

    def _writing(self) -> contextlib.AbstractContextManager[None]:  # pragma: no cover  # Task's
        raise NotImplementedError

    def record_evaluation(self, report: dict[str, Any], uid: str | None = None) -> None:
        """Remember an evaluation: its headline (``eval.json``, for the dashboard: when, at which
        revision, and how well), the whole report (``eval-report.json``) and its headline with how
        it was made at the end of a short history (``eval-history.json``, the last ``EVAL_HISTORY``).

        ``uid`` is that of the task as it was evaluated (by default, as this object holds it now:
        give it, since this object follows the task's name and may hold a task made again under
        it by the time the evaluation ends). Does nothing if the task was deleted, or deleted and
        made again, since: an evaluation that finishes late must not land on a different task of
        the same name. Nor does one that finishes after an evaluation of a later revision (started
        later, but quicker) replace it: it only joins the history, in revision order. If the task
        can't be written to (a workspace this process may only read), it is logged and nothing is
        kept: the evaluation itself still stands."""
        uid = uid or self.config.uid
        at = report.get("finished_at") or _now()
        try:
            with self._writing():
                if self.config.uid == uid:
                    latest = _revision(report) >= _revision(self.last_evaluation())
                    # Read before eval.json, which it falls back on. Sorted stably: a revision's
                    # evaluations stay in the order they finished.
                    entry = {"at": at, **{k: report.get(k) for k in (*HEADLINE, *PROVENANCE)}}
                    history = sorted([*self.evaluation_history(), entry], key=_revision)
                    if latest:
                        _write_atomic(self.path / "eval-report.json", json.dumps(report).encode())
                    _write_atomic(self.path / "eval-history.json", json.dumps(history[-EVAL_HISTORY:]).encode())
                    # eval.json, which readers (``fewshot list``, undo's notes) take as the last
                    # evaluation, goes last: written only once the report and history it heads are.
                    if latest:
                        _write_atomic(self.path / "eval.json",
                                      json.dumps({"at": at, **{k: report.get(k) for k in HEADLINE}}).encode())
        except KeyError:  # deleted
            pass
        except OSError as e:  # a task this process can't write to: the report is still returned
            log.warning("%s: the evaluation couldn't be kept: %s", self.path, os_reason(e))

    def record_comparison(self, report: dict[str, Any], uid: str | None = None) -> None:
        """Remember a comparison of embedders (``compare.json``) of the task with ``uid``, as
        ``record_evaluation`` does: not in place of one of a later revision."""
        uid = uid or self.config.uid
        try:
            with self._writing():
                if self.config.uid == uid and _revision(report) >= _revision(self.last_comparison()):
                    _write_atomic(self.path / "compare.json", json.dumps(report).encode())
        except KeyError:  # deleted
            pass
        except OSError as e:  # a task this process can't write to: the report is still returned
            log.warning("%s: the comparison couldn't be kept: %s", self.path, os_reason(e))

    def _carry_evaluation(self, before: int) -> None:
        """After a change that evaluation doesn't measure (reject thresholds), an evaluation or
        comparison of revision ``before`` still describes the task: move it (headline, report, the
        newest history entry and the comparison) to the new revision, so it doesn't show as out of
        date. Call inside ``_writing``, after ``_save``."""
        now = self.config.revision
        for name in ("eval.json", "eval-report.json", "compare.json"):
            ev = _read_json(self.path / name)
            if isinstance(ev, dict) and ev.get("revision") == before:
                _write_atomic(self.path / name, json.dumps({**ev, "revision": now}).encode())
        history = _read_json(self.path / "eval-history.json")
        if (isinstance(history, list) and history and isinstance(history[-1], dict)
                and history[-1].get("revision") == before):
            _write_atomic(self.path / "eval-history.json",
                          json.dumps([*history[:-1], {**history[-1], "revision": now}]).encode())

    def last_evaluation(self) -> dict[str, Any] | None:
        """The headline ``record_evaluation`` last stored, or None."""
        data = _read_json(self.path / "eval.json")
        return data if isinstance(data, dict) else None

    def evaluation_report(self) -> dict[str, Any] | None:
        """The whole report ``record_evaluation`` last stored, or None (also for a task last
        evaluated by a version that kept only the headline)."""
        data = _read_json(self.path / "eval-report.json")
        return data if isinstance(data, dict) else None

    def evaluation_history(self) -> list[dict[str, Any]]:
        """The headlines of the last ``EVAL_HISTORY`` evaluations, oldest first, with how each was
        made (embedder, classifier, folds...). A task evaluated only by a version that kept no
        history has its last headline."""
        data = _read_json(self.path / "eval-history.json")
        if isinstance(data, list):
            return [h for h in data if isinstance(h, dict)]
        last = self.last_evaluation()
        return [last] if last else []

    def last_comparison(self) -> dict[str, Any] | None:
        """The report ``record_comparison`` last stored, or None."""
        data = _read_json(self.path / "compare.json")
        return data if isinstance(data, dict) else None
