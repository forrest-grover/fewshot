"""Highlighted regions of a task's examples: the part of each image (or stretch of each clip) that
tells its class, which ``Pipeline.example_embeddings`` embeds instead of the whole."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from typing import TYPE_CHECKING

from .models import Example, Region, check_region

if TYPE_CHECKING:
    from .models import TaskConfig


class TaskRegions:
    """The regions part of ``store.Task``, which provides the attributes and methods declared here."""

    config: TaskConfig

    @property
    def media(self) -> str:  # pragma: no cover  # TaskInbox's
        """What the task holds, "image" or "audio"."""
        raise NotImplementedError

    def _writing(self) -> contextlib.AbstractContextManager[None]:  # pragma: no cover  # Task's
        raise NotImplementedError

    def _save(self, gone: Iterable[str] = (), record: bool = True, label: str = "",
              keep_redo: bool = False) -> None:  # pragma: no cover  # Task's
        raise NotImplementedError

    def _examples(self, eids: Iterable[str]) -> list[Example]:  # pragma: no cover  # Task's
        raise NotImplementedError

    def set_region(self, eid: str, region: Region | None) -> None:
        """Highlight the part of example ``eid`` that tells its class, as ``(left, top, right,
        bottom)`` shares of the image's size, or with None, clear it: the example is then embedded
        whole. In an audio task the region is a stretch of the clip, from ``left`` to ``right`` (shares
        of its length); its top and bottom are stored as 0 and 1. One undo step. Raises ``KeyError``
        for an unknown id (``ValueError`` for a bad box)."""
        if region is not None and self.media == "audio":
            region = (region[0], 0.0, region[2], 1.0)
        box = None if region is None else check_region(region)
        with self._writing():
            (ex,) = self._examples([eid])
            self.config.examples = [e.model_copy(update={"region": box}) if e.id == ex.id else e
                                    for e in self.config.examples]
            self._save(label="highlight 1 example" if box else "clear 1 highlight")
