"""Changes made only if a task is still at a given revision (the REST API's If-Match), checked
atomically with the change.

``expect(name, uid, if_match)`` holds for the current context: a request, and the threads it runs
its work in (``contextvars`` are copied into them). Each change to the task made in that context
checks, under the task's write lock, that the task is at a revision ``if_match`` names (or ``*``),
and raises ``RevisionChanged`` if not, before changing anything; once one of them has saved
(``settle``), later ones aren't checked, since that save moved the revision on. Until then every
change is checked: a request made of several changes (a large upload, stored in chunks) whose
first ones change nothing must still be refused if the task changed meanwhile. Outside such a
context (the command line, the library) nothing is checked.

The expectation follows the task by its ``uid``, so a rename racing the change doesn't let it
through; a change to another task now called ``name`` (the one seen deleted and another made in
its place) is refused.
"""

from __future__ import annotations

from contextvars import ContextVar

from .exceptions import RevisionChanged

# task uid -> (the task's name then, the If-Match header sent), until a change to that task is saved
_EXPECTED: ContextVar[dict[str, tuple[str, str]] | None] = ContextVar("fewshot_if_match", default=None)


def tags(if_match: str) -> list[str]:
    """The revisions an If-Match header names, ``*`` for any. A weak tag counts as its strong one,
    against RFC 9110's strong comparison, on purpose: compressing proxies weaken the ETags they pass
    on, and the revision names the task's content whatever the encoding (see docs/api.md#concurrent-edits)."""
    return [g.strip().removeprefix("W/").strip('"') for g in if_match.split(",")]


def require(name: str, if_match: str, revision: int) -> None:
    """Raise ``RevisionChanged`` unless ``if_match`` names ``revision`` (or is ``*``)."""
    named = tags(if_match)
    if "*" not in named and str(revision) not in named:
        raise RevisionChanged(f"Task {name!r} is at revision {revision}, not {if_match}: it changed since; get it "
                              f"again (GET /api/tasks/{name}) and redo the change if it still applies",
                              task=name, revision=revision)


def expect(name: str, uid: str, if_match: str) -> None:
    """Have the changes to task ``name`` (``uid``) in this context check ``if_match`` until one saves
    (see the module)."""
    _EXPECTED.set({**(_EXPECTED.get() or {}), uid: (name, if_match)})


def check(name: str, uid: str, revision: int) -> None:
    """Called as a change to task ``name`` (``uid``), now at ``revision``, starts (holding its write
    lock): ``require`` what ``expect`` asked for this task in this context, if no change has settled
    it. A task under a name ``expect`` was given for another task is refused whatever its revision:
    it isn't the task the client saw."""
    pending = _EXPECTED.get()
    if not pending:
        return
    if uid in pending:
        require(name, pending[uid][1], revision)
    elif any(n == name for n, _ in pending.values()):
        raise RevisionChanged(f"Task {name!r} was replaced by another task of that name since; get it again "
                              f"(GET /api/tasks/{name}) and redo the change if it still applies",
                              task=name, revision=revision)


def settle(uid: str) -> None:
    """Called once a change to task ``uid`` has saved: its expectation is met, and later changes in
    this context aren't checked."""
    pending = _EXPECTED.get()
    if pending:
        pending.pop(uid, None)
