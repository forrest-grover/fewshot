"""Ties a task's stored examples to an embedder, the cache and a classifier."""

from __future__ import annotations

import contextlib
import heapq
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .audio import AudioEmbedder, decode_audio
from .cache import FLIP_KEY, EmbeddingCache, region_key
from .classifiers import ClassData, Classifier, NotReady, make_classifier
from .embedders import (
    Embedder,
    Vectors,
    cache_namespace,
    get_embedder,
    hold,
    spec_media,
    spec_supports_text,
    wait_for_other,
)
from .images import conversion_key, image_id, load_image, to_rgb, white_level
from .models import Example, Region, TaskConfig
from .spectrogram import band_pass
from .store import Task, Workspace
from .text import fill_template, prompts
from .views import WHOLE, crop_search, predict_views, views

log = logging.getLogger(__name__)

ImageInput = bytes | str | Path | Image.Image  # an image (or audio clip): its bytes, file or decoded image


@dataclass(frozen=True)
class Crop:
    """The part ``box`` (left, top, right, bottom, as shares of its size) of ``source``; of a clip,
    the stretch from ``left`` to ``right`` (shares of its length). Crops of one source object in a
    batch decode it once."""

    source: ImageInput
    box: Region


Embeddable = ImageInput | Crop  # what ``embed_images`` takes
Progress = Callable[[int, int], None]  # (done, total); may raise to cancel the work


@dataclass
class Prediction:  # pylint: disable=too-many-instance-attributes  # one field per result value
    """Classification result for one image."""

    label: str | None  # None when rejected as unknown
    top_label: str
    confidence: float
    similarity: float
    rejected: bool
    scores: dict[str, float]  # probability per class, highest first
    # Every class the image matches (multi-label): with a reject threshold, each class whose own
    # similarity reaches it, ``label`` first (when not rejected); without one, just ``label``.
    labels: list[str] = field(default_factory=list)
    # The labelled examples most like the image ({id, label, similarity}), when asked for.
    evidence: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None  # set (with every other field empty) when the image could not be read
    revision: int | None = None  # of the task version that made the prediction

    @classmethod
    def failed(cls, error: str) -> Prediction:
        """Result for an image that could not be decoded."""
        return cls(label=None, top_label="", confidence=0.0, similarity=0.0, rejected=False, scores={}, error=error)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict of the fields; for an image that couldn't be read, ``top_label``,
        ``confidence`` and ``similarity`` are None, so they can't pass for real scores."""
        out = asdict(self)
        if self.error is not None:
            out.update(top_label=None, confidence=None, similarity=None)
        return out


class Pipeline:
    """Embeds and classifies images for tasks in one workspace.

    Fitted classifiers are cached per task revision, so repeated predictions
    only re-fit after the task changes.
    """

    def __init__(self, workspace: Workspace) -> None:
        self.ws = workspace
        self.cache = EmbeddingCache(workspace.cache_path)
        # task name -> its last fit, stamped (task uid, revision, cache namespace). The uid stops a
        # deleted-and-recreated task that reaches the same revision from reusing a stale fit.
        self._fitted: dict[str, _Fit] = {}
        self._lock = threading.Lock()
        # (task name, stamp) -> lock held while that version is fitted, with the requests using it,
        # so concurrent requests for a task that isn't fitted yet wait for one fit instead of each
        # fitting it themselves. The entry stays while any request waits on it, so after a failed
        # fit a newcomer queues behind the waiters (which try again one at a time) instead of
        # fitting alongside them.
        self._fitting: dict[tuple[str, tuple[str, int, str]], _Gate] = {}
        # (task name, what) -> the warnings last logged by ``_report``, the most recent last
        self._skipped: OrderedDict[tuple[str, str], list[str]] = OrderedDict()

    # ---- embeddings --------------------------------------------------
    def embed_images(self, spec: str, items: Sequence[tuple[str | None, Embeddable]],
                     errors: dict[int, str] | None = None, progress: Progress | None = None,
                     flip: bool = False) -> Vectors:
        """Embed ``(cache_key or None, image)`` pairs, using and filling the cache.

        With ``flip``, each vector is the normalised mean of the image's and its mirror image's
        embeddings (test-time augmentation), cached under the key plus ``FLIP_KEY``. An image whose
        conversion to RGB has changed is cached under its key plus one of ``CONVERSION_KEYS`` (before any
        ``FLIP_KEY``), so vectors of the old conversion aren't reused (see ``conversion_key``).

        Uncached images are decoded, embedded and cached one batch at a time, so memory stays
        bounded however many there are, and an interrupted run keeps what it finished. An
        undecodable image raises ``ValueError``, unless ``errors`` is given: then the message is
        stored there under the item's index and that row is all zeros (a file that is there but
        can't be read now, as with EIO or EACCES, raises ``OSError`` even then; see ``_decode``).
        ``progress(done, total)`` is called after each batch with counts of images needing the
        model; it may raise to cancel.
        """
        if not items:
            return np.zeros((0, 0), np.float32)
        with hold(spec):
            return self._embed_images(spec, items, errors, progress, flip)

    def _embed_images(self, spec: str, items: Sequence[tuple[str | None, Embeddable]],  # pylint: disable=too-many-arguments,too-many-positional-arguments
                      errors: dict[int, str] | None, progress: Progress | None, flip: bool) -> Vectors:
        """``embed_images`` with the model held."""
        ns = cache_namespace(spec)
        # How the image is converted to RGB is part of the key, so a change to it re-embeds it.
        if spec_media(spec) == "image":
            items = [(k + conversion_key(im.source if isinstance(im, Crop) else im) + (FLIP_KEY if flip else "")
                      if k else None, im) for k, im in items]
        emb, hit = self._cached(spec, ns, [k for k, _ in items])
        out = {i: hit[k] for i, (k, _) in enumerate(items) if k and k in hit}  # row index -> vector
        if emb is not None:
            first: dict[str, int] = {}  # key -> first row with it: the same image is embedded once
            todo = []
            for i, (k, im) in enumerate(items):
                if i in out or (k and k in first):
                    continue
                if k:
                    first[k] = i
                todo.append((i, k, im))
            out.update(self._embed_uncached(emb, ns, todo, errors, progress, flip))
            for i, (k, _) in enumerate(items):
                if i not in out and k:  # a repeat of an image embedded (or failed) above
                    out[i] = out[first[k]]
                    if errors is not None and first[k] in errors:
                        errors[i] = errors[first[k]]
        return np.stack([out[i] for i in range(len(items))]).astype(np.float32)

    def _cached(self, spec: str, ns: str, keys: list[str | None]) -> tuple[Embedder | None, dict[str, Vectors]]:
        """Cached vectors for ``keys``, plus the loaded embedder if any key misses the cache."""
        hit = self.cache.get_many(ns, [k for k in keys if k])
        emb = None
        if any(not (k and k in hit) for k in keys) or len({len(v) for v in hit.values()}) > 1:
            # Some images need the model, or the cache holds vectors of different lengths (written
            # by another model under this name): load it and re-embed any that don't fit.
            emb = get_embedder(spec)
            hit = {k: v for k, v in hit.items() if len(v) == emb.dim}
        return emb, hit

    def _embed_uncached(  # pylint: disable=too-many-arguments,too-many-positional-arguments  # internal helper
            self, emb: Embedder, ns: str, todo: list[tuple[int, str | None, Embeddable]],
            errors: dict[int, str] | None, progress: Progress | None, flip: bool = False) -> dict[int, Vectors]:
        """Decode, embed and cache ``todo`` one batch at a time; returns row index -> vector."""
        out: dict[int, Vectors] = {}
        step = emb.batch_size if emb.media == "image" else AUDIO_CHUNK
        for start in range(0, len(todo), step):
            chunk = todo[start : start + step]
            decoded = _decode(chunk, errors, emb)
            if errors:  # unreadable rows are zeros
                out.update({i: np.zeros(emb.dim, np.float32) for i, _, _ in chunk if i in errors})
            vecs = _embed_decoded(emb, [im for _, _, im in decoded], flip)
            out.update({i: v for (i, _, _), v in zip(decoded, vecs, strict=True)})
            self.cache.put_many(ns, {k: v for (_, k, _), v in zip(decoded, vecs, strict=True) if k})
            if progress:
                progress(min(start + step, len(todo)), len(todo))
        return out

    def embed_views(self, spec: str, items: Sequence[tuple[str | None, ImageInput]],  # pylint: disable=too-many-arguments,too-many-positional-arguments
                    errors: dict[int, str] | None = None, progress: Progress | None = None,
                    flip: bool = False) -> Vectors:
        """``embed_images`` of each item's ``views``: an (items, views, dim) array. The first view
        is the whole image, cached under the item's own key; the others under it plus their
        ``region_key``. An item that can't be read gets its message in ``errors`` (by item index)."""
        vs = views(spec)
        if not items:
            return np.zeros((0, len(vs), 0), np.float32)
        expanded: list[tuple[str | None, Embeddable]] = [
            (None if k is None else k + ("" if v == WHOLE else region_key(v)), Crop(im, v))
            for k, im in items for v in vs]
        errs: dict[int, str] | None = None if errors is None else {}
        X = self.embed_images(spec, expanded, errs, progress, flip)
        if errors is not None and errs:
            for j, msg in errs.items():
                errors.setdefault(j // len(vs), msg)
        return X.reshape(len(items), len(vs), -1)

    def embed_files(self, spec: str, paths: Sequence[Path], progress: Progress | None = None,
                    chunk: int = 256, flip: bool = False) -> Vectors:
        """Embed image files, reading each once (for both its cache key and decoding) and holding
        only ``chunk`` files' bytes at a time, and no more than ``READ_BYTES`` of them unless one
        file is bigger (see ``_chunks``). ``progress(done, total)`` counts files."""
        parts = []
        with hold(spec):  # also while reading the next chunk's files
            for start, end in _chunks(paths, chunk):
                blobs = [p.read_bytes() for p in paths[start:end]]
                parts.append(self.embed_images(spec, [(image_id(b), b) for b in blobs], flip=flip))
                if progress:
                    progress(end, len(paths))
        return np.concatenate(parts) if parts else np.zeros((0, 0), np.float32)

    def embed_texts(self, spec: str, texts: Sequence[str]) -> Vectors:
        """Embed strings (rows in input order), using and filling the cache. The model is held
        (see ``hold``) throughout, so it can't be unloaded between checking the cache's vector
        lengths against it and embedding the texts it misses."""
        with hold(spec):
            return self._embed_texts(spec, texts)

    def _embed_texts(self, spec: str, texts: Sequence[str]) -> Vectors:
        """``embed_texts`` with the model held."""
        ns = cache_namespace(spec)
        keys = ["text:" + t for t in texts]
        hit = self.cache.get_many(ns, keys)
        if len({len(v) for v in hit.values()}) > 1:  # mixed lengths: keep only the model's own
            dim = get_embedder(spec).dim
            hit = {k: v for k, v in hit.items() if len(v) == dim}
        missing = [t for t in dict.fromkeys(texts) if "text:" + t not in hit]
        if missing:
            vecs = get_embedder(spec).embed_texts(missing)
            new = {"text:" + t: v for t, v in zip(missing, vecs, strict=True)}
            self.cache.put_many(ns, new)
            hit.update(new)
        return np.stack([hit[k] for k in keys]) if texts else np.zeros((0, 0), np.float32)

    def embed_descriptions(self, spec: str, descriptions: Sequence[str]) -> Vectors:
        """One text vector per description: the normalised mean of its prompts (one per line)."""
        groups = [prompts(d) or [d] for d in descriptions]
        flat = self.embed_texts(spec, [t for g in groups for t in g])
        out, at = [], 0
        for g in groups:
            v = flat[at : at + len(g)].mean(0)
            out.append(v / max(float(np.linalg.norm(v)), 1e-12))
            at += len(g)
        return np.stack(out).astype(np.float32) if out else np.zeros((0, 0), np.float32)

    def example_embeddings(self, task: Task, cfg: TaskConfig | None = None, progress: Progress | None = None,
                           whole: bool = False, errors: dict[int, str] | None = None) -> Vectors:
        """Embeddings of the task's examples, in ``task.config.examples`` order (or ``cfg``'s).

        An example with a ``region`` is embedded as that part of its image (unless ``whole``), so
        its class is learnt from what the region shows. Images to predict are still embedded whole:
        on Oxford Pets with the pets' outlines as regions, this beat embedding them whole by
        1.7 points at 1 example per class (37 classes), 1.8 at 2 and 0.4 at 8, and searching
        crops of each image to predict for the best match added nothing.

        An example whose file can't be read or decoded raises ``ValueError``, unless ``errors`` is
        given (see ``embed_images``; ``readable`` leaves such examples out)."""
        cfg = cfg or task.config
        return self.embed_images(cfg.embedder, [_example_item(task, e, whole) for e in cfg.examples],
                                 errors, progress, cfg.flip)

    def readable(self, task: Task, cfg: TaskConfig | None = None, progress: Progress | None = None,
                 whole: bool = False) -> tuple[TaskConfig, Vectors, list[str]]:
        """``cfg`` (default the task's config) without the examples whose file can't be read or
        decoded (deleted, damaged, or audio with NaN samples stored before those were refused; one
        that is there but can't be read now, as with EIO or EACCES, raises ``OSError``),
        the embeddings of those kept (see ``example_embeddings``), and a warning naming each one
        left out. Fitting, evaluation and the duplicate check use the rest, so one bad file doesn't
        stop the task. An example whose vector is cached is kept, as its file isn't needed; a
        failure is never cached, so a file put right is used again.

        The config returned keeps how ``cfg`` resolves ``crop_search``, so leaving out the
        examples with regions doesn't change how images are predicted."""
        cfg = cfg or task.config
        errors: dict[int, str] = {}
        X = self.example_embeddings(task, cfg, progress, whole, errors)
        if not errors:
            return cfg, X, []
        exs = cfg.examples
        kept = cfg.model_copy(update={"examples": [e for i, e in enumerate(exs) if i not in errors],
                                      "crop_search": crop_search(cfg)})
        return (kept, X[[i not in errors for i in range(len(exs))]],
                [_left_out(exs[i], m) for i, m in sorted(errors.items())])

    # ---- training data -----------------------------------------------
    def class_data(self, task: Task, exclude: set[int] | None = None, cfg: TaskConfig | None = None,
                   progress: Progress | None = None) -> ClassData:
        """Training data for ``task`` (as of ``cfg``, default its current config), leaving out
        example indices in ``exclude``. ``progress`` reports images embedded (see ``embed_images``)."""
        cfg = cfg or task.config  # one snapshot: another thread may swap in a reloaded config
        with hold(cfg.embedder):
            X = self.example_embeddings(task, cfg, progress)
            return self._class_data(exclude, cfg, X, self._as_queries(task, cfg, exclude))

    def readable_data(self, task: Task, cfg: TaskConfig | None = None, progress: Progress | None = None
                      ) -> tuple[TaskConfig, ClassData, list[str]]:
        """``class_data`` of the examples whose files can be read: the config it is of (``cfg``,
        default the task's, less the others), the data, and a warning per example left out (see
        ``readable``). A class whose examples are all left out is then one without examples. An
        example whose vector is cached but whose file is needed again, to predict it as an image
        (see ``ClassData.Q``), and can't be read, is left out too."""
        cfg = cfg or task.config
        with hold(cfg.embedder):
            kept, X, skipped = self.readable(task, cfg, progress)
            errors: dict[int, str] = {}
            Q = self._as_queries(task, kept, None, errors)
            if errors:
                keep = [i not in errors for i in range(len(kept.examples))]
                skipped = skipped + [_left_out(kept.examples[i], m) for i, m in sorted(errors.items())]
                kept = kept.model_copy(update={"examples": [e for e, k in zip(kept.examples, keep, strict=True) if k],
                                               "crop_search": crop_search(kept)})
                X, Q = X[keep], None if Q is None else Q[keep]
            return kept, self._class_data(None, kept, X, Q), skipped

    def _class_data(self, exclude: set[int] | None, cfg: TaskConfig, X: Vectors, Q: Vectors | None) -> ClassData:
        """``class_data`` with the model held, from ``X``, the embeddings of ``cfg.examples``, and
        ``Q``, those of the examples (but ``exclude``) as images to predict (see ``_as_queries``)."""
        classes = [c.name for c in cfg.classes]
        idx = {c: i for i, c in enumerate(classes)}
        y = np.array([idx[e.label] for e in cfg.examples], int)
        if exclude:
            keep = np.array([i not in exclude for i in range(len(y))], bool)
            X, y = X[keep], y[keep]
        labelled = set(y.tolist())
        text, names = self._texts(cfg, labelled)
        # A class with neither examples nor text (e.g. just created) has nothing to fit; leave it out.
        used = [i for i in range(len(classes)) if i in text or i in labelled]
        if len(used) < len(classes):
            remap = {old: new for new, old in enumerate(used)}
            classes = [classes[i] for i in used]
            y = np.array([remap[i] for i in y], int)
            text = {remap[i]: v for i, v in text.items()}
            names = {remap[i]: v for i, v in names.items()}
        return ClassData(classes, X, y, text, names, cfg.names_as_text and spec_supports_text(cfg.embedder), Q)

    def _as_queries(self, task: Task, cfg: TaskConfig, exclude: set[int] | None,
                    errors: dict[int, str] | None = None) -> Vectors | None:
        """The examples (but those in ``exclude``) as images to predict, where that differs from how
        they are learnt (see ``ClassData.Q``): their views with crop search; whole, with regions;
        else None. One that can't be read raises, or with ``errors``, gets its message there (by
        index among those embedded)."""
        kept = [e for i, e in enumerate(cfg.examples) if not exclude or i not in exclude]
        if crop_search(cfg) != "off":
            return self.embed_views(cfg.embedder, [(e.id, task.path / e.file) for e in kept], errors, flip=cfg.flip)
        if any(e.region for e in cfg.examples):
            return self.embed_images(cfg.embedder, [(e.id, task.path / e.file) for e in kept], errors, flip=cfg.flip)
        return None

    def _texts(self, cfg: TaskConfig, labelled: set[int]) -> tuple[dict[int, Vectors], dict[int, Vectors]]:
        """Embedded descriptions, and names of the classes in ``labelled`` (those with examples)
        without one, by class index; none for an image-only embedder. The names are the classes'
        text if they match the examples (decided in the classifier's fit, see ``with_names``), and
        with some descriptions they help estimate the modality gap, so they are embedded only for
        either use."""
        if not spec_supports_text(cfg.embedder):
            return {}, {}
        text = self._indexed_texts(cfg.embedder, {i: c.description for i, c in enumerate(cfg.classes)
                                                  if prompts(c.description)})
        if not (text or cfg.names_as_text):
            return text, {}
        template = name_template(cfg.embedder)
        return text, self._indexed_texts(cfg.embedder, {i: fill_template(template, cfg.classes[i].name)
                                                        for i in sorted(labelled - set(text))})

    def _indexed_texts(self, spec: str, texts: dict[int, str]) -> dict[int, Vectors]:
        """Embed ``{class index: text}``, keeping the indices."""
        if not texts:
            return {}
        return dict(zip(texts, self.embed_descriptions(spec, list(texts.values())), strict=True))


    def fitted(self, task: Task, cfg: TaskConfig | None = None) -> Classifier:
        """The task's classifier (as of ``cfg``, default its current config), re-fitted only when
        the task has changed (see ``fit``)."""
        return self.fit(task, cfg)[0]

    def fit(self, task: Task, cfg: TaskConfig | None = None) -> tuple[Classifier, TaskConfig]:
        """``fitted``'s classifier and the config it was fitted on: ``cfg`` (default the task's)
        less any example whose file can't be read, which is logged as a warning (see ``readable``).

        A fit is kept until the task changes. One that left examples out is kept only while their
        files stay as they were (each is looked at again on every call, so a repaired file is used
        at once) and for ``PARTIAL_FIT_KEPT`` seconds at most. Requests for a fit another request is
        making wait for it (as ``wait_for_other`` does: until it is made, but in a server request
        for ``LOAD_WAIT`` seconds in all, counting a wait for the model, then ``ModelLoading``)."""
        cfg = cfg or task.config  # one snapshot: another thread may swap in a reloaded config
        fit = self._fitting_of(task, cfg)
        return fit.clf, fit.kept or cfg

    def _fitting_of(self, task: Task, cfg: TaskConfig) -> _Fit:
        """``fit``'s fit of ``cfg``: the one kept, or a new one."""
        # The model's namespace is part of the key, so re-registering a spec's embedder refits.
        stamp = _stamp(cfg)
        if hit := self._kept_fit(cfg.name, stamp):
            return hit
        key = (cfg.name, stamp)
        with self._lock:
            gate = self._fitting.setdefault(key, _Gate())
            gate.users += 1
        try:
            wait_for_other(lambda timeout: gate.lock.acquire(timeout=timeout),
                           f"Task {cfg.name!r} is being fitted for another request; try again shortly")
            try:
                if hit := self._kept_fit(cfg.name, stamp):  # fitted by another request while this one waited
                    return hit
                return self._fit(task, cfg, stamp)
            finally:
                gate.lock.release()
        finally:
            with self._lock:
                gate.users -= 1
                if not gate.users:
                    del self._fitting[key]

    def _fit(self, task: Task, cfg: TaskConfig, stamp: tuple[str, int, str]) -> _Fit:
        """``fit`` itself, holding its gate: fit ``cfg`` and keep the fit. The files of the
        examples left out are looked at as they are read (see ``_decode``), so a change to one
        while the fit is made is seen afterwards."""
        with _failed_reads() as seen:
            kept, data, skipped = self.readable_data(task, cfg)
        self._report(cfg.name, "fit", skipped)
        clf = new_classifier(cfg).fit(data)
        ids = {e.id for e in kept.examples}
        probe = {p: seen.get(p, _signature(p)) for p in (task.path / e.file for e in cfg.examples if e.id not in ids)}
        fit = _Fit(stamp, clf, kept if skipped else None, probe, time.monotonic())
        with self._lock:
            # A slow fit of an older revision mustn't replace a newer one fitted meanwhile.
            cur = self._fitted.get(cfg.name)
            if cur is None or cur.stamp[0] != stamp[0] or cur.stamp[1] <= stamp[1]:
                self._fitted[cfg.name] = fit
        return fit

    def _kept_fit(self, name: str, stamp: tuple[str, int, str]) -> _Fit | None:
        """The fit kept for task ``name`` at ``stamp``, if it still holds (see ``fit``)."""
        with self._lock:
            hit = self._fitted.get(name)
        return hit if hit is not None and hit.stamp == stamp and hit.current() else None

    def _report(self, name: str, what: str, skipped: list[str]) -> None:
        """Log ``skipped``, the warnings of examples task ``name``'s ``what`` (a fit, or the
        duplicate check) left out, unless they are the ones logged last for it; at most
        ``WARNINGS_SHOWN`` of them (see ``capped``). The last warnings of ``SKIPPED_KEPT`` tasks
        are remembered."""
        key = name, what
        with self._lock:
            if not skipped:
                self._skipped.pop(key, None)
                return
            if self._skipped.get(key) == skipped:
                self._skipped.move_to_end(key)
                return
            self._skipped[key] = skipped
            self._skipped.move_to_end(key)
            while len(self._skipped) > SKIPPED_KEPT:
                self._skipped.popitem(last=False)
        for w in capped(skipped):
            log.warning("Task %r: %s", name, w)

    # ---- prediction --------------------------------------------------
    def predict(self, task: Task | str, images: Sequence[ImageInput], top_k: int | None = None,  # pylint: disable=too-many-arguments,too-many-positional-arguments
                progress: Progress | None = None, evidence: int = 0, cfg: TaskConfig | None = None) -> list[Prediction]:
        """Classify images given as bytes, file paths or PIL images.

        An image that cannot be read or decoded (including a missing file) gets a ``Prediction``
        with ``error`` set; the others are still classified. Classes with neither examples nor a
        description are left out. ``top_k`` keeps only that many of the highest ``scores``;
        ``progress`` counts images embedded (see ``embed_images``); ``evidence`` adds that many of
        the most similar labelled examples to each prediction. ``cfg`` predicts with that version of
        the task (see ``Task.version``) instead of the current one.
        """
        if top_k is not None and top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")
        task = self.ws.get(task) if isinstance(task, str) else task
        return self._predict(task, images, top_k, progress, evidence, cfg or task.config)[0]

    def _predict(self, task: Task, images: Sequence[ImageInput], top_k: int | None,  # pylint: disable=too-many-arguments,too-many-positional-arguments
                 progress: Progress | None, evidence: int, cfg: TaskConfig) -> tuple[list[Prediction], _Fit]:
        """``predict``, and the fit it predicted with."""
        errors: dict[int, str] = {}
        with hold(cfg.embedder):  # one model for the fit and every chunk of images
            fit = self._fitting_of(task, cfg)
            clf, fitted_on = fit.clf, fit.kept or cfg
            if not images:
                return [], fit
            Q = self._embed_queries(cfg, images, errors, progress)
        scored = predict_views(clf, Q, crop_search(cfg) == "best") if Q.ndim == 3 else clf.predict_full(Q)
        thr = threshold_for(cfg, clf)
        preds = [Prediction.failed(errors[i]) if i in errors else _to_pred(clf, thr, row, top_k)
                 for i, row in enumerate(zip(*scored, strict=True))]
        if evidence > 0:
            _attach_evidence(clf, fitted_on, Q[:, 0] if Q.ndim == 3 else Q, preds, evidence)
        return [replace(p, revision=cfg.revision) for p in preds], fit

    def _embed_queries(self, cfg: TaskConfig, images: Sequence[ImageInput], errors: dict[int, str],
                       progress: Progress | None) -> Vectors:
        """Embed images to predict, reading files ``READ_CHUNK`` at a time, and no more than
        ``READ_BYTES`` of them unless one file is bigger (see ``_chunks``), so only that much is
        held in memory; unreadable ones get a message in ``errors`` (by index) and a zero row. With
        crop search, each image's views (see ``embed_views``): an (images, views, dim) array."""
        search = crop_search(cfg) != "off"
        parts = []
        report = None if progress is None else _deduplicated(progress)
        for start, end in _chunks(images, READ_CHUNK):
            part = images[start:end]
            errs: dict[int, str] = {}
            step = None if report is None else _scaled(report, start, len(part), len(images))
            embed = self.embed_views if search else self.embed_images
            parts.append(embed(cfg.embedder, _keyed(part, errs), errs, step, cfg.flip))
            errors.update({start + i: m for i, m in errs.items()})
            if report:  # also when the whole chunk was cached
                report(start + len(part), len(images))
        return np.concatenate(parts)

    # ---- inbox ---------------------------------------------------------
    def inbox_suggestions(self, task: Task, sort: str = "uncertain") -> list[dict[str, Any]]:
        """The task's inbox images with the model's suggestion for each, sorted for labelling:

        ``uncertain`` (default): smallest margin between the two most probable classes first; the
        images whose labels teach the model most (active learning). ``confident``: most confident
        first, for accepting suggestions in bulk. ``novel``: least like any labelled example first,
        which finds new kinds of image. ``added``: oldest first.

        Each entry is the inbox item plus ``prediction`` (as from ``predict``, top 3 scores) and
        ``margin``; with no class to predict yet (none with examples or a usable description),
        there is no prediction.
        """
        return self.inbox_listing(task, sort)[0]

    def inbox_listing(self, task: Task, sort: str = "uncertain"
                      ) -> tuple[list[dict[str, Any]], Callable[[], bool] | None]:
        """``inbox_suggestions``, and how to tell whether they still hold: while the fit they were
        predicted with does (see ``fit``; a newer fit kept meanwhile doesn't make them right), or
        None if no fit was used (no class to predict yet, or no example could be read)."""
        orders = {"uncertain", "confident", "novel", "added"}
        if sort not in orders:
            raise ValueError(f"sort must be one of {sorted(orders)}, got {sort!r}")
        cfg = task.config
        items = [x.model_dump() for x in cfg.inbox]
        if not items or not _predictable(cfg):
            return items, None
        try:
            preds, fit = self._predict(task, [task.path / x.file for x in cfg.inbox], 3, None, 0, cfg)
        except NotReady:  # the only examples' files can't be read (see ``readable``)
            return items, None
        for item, p in zip(items, preds, strict=True):
            top = list(p.scores.values())
            item["prediction"] = p.to_dict()
            item["margin"] = round(top[0] - (top[1] if len(top) > 1 else 0.0), 4) if top else 0.0
        # An image that couldn't be read has no margin, confidence or similarity: it goes last in those orders.
        keys = {"uncertain": lambda i: (i["prediction"]["confidence"] is None, i["margin"]),
                "confident": lambda i: (i["prediction"]["confidence"] is None, -(i["prediction"]["confidence"] or 0)),
                "novel": lambda i: (i["prediction"]["similarity"] is None, i["prediction"]["similarity"] or 0),
                "added": lambda i: ()}
        return sorted(items, key=keys[sort]), fit.current

    # ---- data checks -------------------------------------------------
    def near_duplicates(self, task: Task, threshold: float = 0.95, limit: int = 500) -> list[dict[str, Any]]:
        """Pairs of the task's examples whose embeddings have cosine similarity >= ``threshold``,
        most similar first (at most ``limit``). Pairs with different labels are often labelling
        mistakes; identical files are already stored once, so these are re-encodes, crops and the like.
        """
        cfg, X, skipped = self.readable(task, whole=True)  # those that can't be read are left out
        self._report(cfg.name, "duplicates", skipped)
        exs = cfg.examples
        pairs: list[tuple[float, int, int]] = []
        floor = threshold - 1e-5  # float32 rounding: identical images can score 0.99999976
        for start in range(0, len(X), 512):
            S = X[start : start + 512] @ X.T
            S[np.arange(len(S))[:, None] >= np.arange(len(X))[None, :] - start] = -np.inf  # each pair once
            flat = S.ravel()
            hits = np.flatnonzero(flat >= floor)
            if len(hits) > limit:  # keep only this chunk's best few, so memory stays bounded
                hits = hits[np.argpartition(-flat[hits], limit - 1)[:limit]]
            pairs += [(float(flat[h]), start + h // len(X), h % len(X)) for h in hits.tolist()]
            pairs = heapq.nlargest(limit, pairs)
        return [{"a": exs[i].id, "b": exs[j].id, "similarity": round(sim, 4),
                 "labels": [exs[i].label, exs[j].label], "sources": [exs[i].source, exs[j].source],
                 "same_label": exs[i].label == exs[j].label}
                for sim, i, j in pairs[:limit]]


@dataclass(frozen=True)
class _Fit:
    """A task's fitted classifier, kept (see ``Pipeline.fit``)."""

    stamp: tuple[str, int, str]  # of the config fitted: (task uid, revision, cache namespace)
    clf: Classifier
    kept: TaskConfig | None  # the config fitted on, if examples were left out of it
    probe: dict[Path, tuple[int, int] | None]  # the file of each example left out: its ``_signature``
    at: float  # when it was fitted (time.monotonic)

    def current(self) -> bool:
        """Whether the fit still holds: it left nothing out, or it is recent and the files of the
        examples it left out are as they were."""
        return self.kept is None or (time.monotonic() - self.at < PARTIAL_FIT_KEPT
                                     and all(_signature(p) == sig for p, sig in self.probe.items()))


PARTIAL_FIT_KEPT = 60.0  # seconds a fit that left examples out is kept at most (see ``Pipeline.fit``)
SKIPPED_KEPT = 256  # tasks whose last warnings ``Pipeline._report`` remembers
WARNINGS_SHOWN = 20  # warnings about examples left out given in full (see ``capped``)


def capped(warnings: list[str], limit: int | None = None) -> list[str]:
    """The first ``limit`` (default ``WARNINGS_SHOWN``) of ``warnings``, then one saying how many more there are."""
    limit = WARNINGS_SHOWN if limit is None else limit
    more = len(warnings) - limit
    return warnings if more <= 0 else [*warnings[:limit], f"... and {more} more left out"]


def _stamp(cfg: TaskConfig) -> tuple[str, int, str]:
    """What a fit of ``cfg`` is kept by: the task's uid, revision and model's cache namespace."""
    return cfg.uid, cfg.revision, cache_namespace(cfg.embedder)


def _signature(path: Path) -> tuple[int, int] | None:
    """``path``'s modification time (ns) and size, or None if it can't be looked at (gone)."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


_reads = threading.local()  # .failed: see ``_failed_reads``


@contextlib.contextmanager
def _failed_reads() -> Iterator[dict[Path, tuple[int, int] | None]]:
    """Within the block, ``_decode`` notes in the dict yielded each file this thread couldn't read
    or decode, with its ``_signature`` from just before it was read: a change to the file after
    that read then always shows (see ``_Fit.current``)."""
    before = getattr(_reads, "failed", None)
    seen: dict[Path, tuple[int, int] | None] = {}
    _reads.failed = seen
    try:
        yield seen
    finally:
        _reads.failed = before


def _left_out(e: Example, why: str) -> str:
    """The warning for example ``e``, left out as its file can't be read (``why``)."""
    return f"Example {e.id} of class {e.label!r} ({e.file}) is left out: {why}"


class _Gate:  # pylint: disable=too-few-public-methods
    """A lock held while one version of a task is fitted, and how many requests are using it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.users = 0


def _example_item(task: Task, e: Example, whole: bool) -> tuple[str, Embeddable]:
    """The cache key and image to embed for example ``e``: its region, if it has one and not ``whole``."""
    path = task.path / e.file
    return (e.id, path) if whole or e.region is None else (e.id + region_key(e.region), Crop(path, e.region))


def _attach_evidence(clf: Classifier, cfg: TaskConfig, Q: Vectors, preds: list[Prediction], k: int) -> None:
    """Give each readable prediction the ``k`` labelled examples most like its image. The fit's
    example rows are ``cfg.examples`` in order (the snapshot it was fitted from)."""
    idx, near = clf.nearest(Q, k)
    for i, p in enumerate(preds):
        if p.error is None:
            p.evidence = [{"id": cfg.examples[j].id, "label": cfg.examples[j].label, "similarity": round(float(sv), 4)}
                          for j, sv in zip(idx[i], near[i], strict=True)]


def new_classifier(cfg: TaskConfig) -> Classifier:
    """An unfitted classifier with ``cfg``'s settings, including its calibration temperature."""
    clf = make_classifier(cfg.classifier, text_weight=cfg.text_weight, **cfg.classifier_params)
    clf.temperature = cfg.temperature or 1.0
    return clf


def threshold_for(cfg: TaskConfig, clf: Classifier) -> np.ndarray | None:
    """The reject threshold for each of ``clf``'s classes (NaN: none), or None if no class has one:
    the zero-shot one for a task without images; otherwise the class's own ``reject_below``, else
    the task's."""
    if clf.zero_shot:
        thr = {c: cfg.reject_below_zero_shot for c in clf.classes}
    else:
        own = {c.name: c.reject_below for c in cfg.classes}
        thr = {c: own.get(c) if own.get(c) is not None else cfg.reject_below for c in clf.classes}
    out = np.array([np.nan if v is None else v for v in thr.values()], float)
    return None if np.isnan(out).all() else out


READ_CHUNK = 256  # image files read into memory at once by predict
READ_BYTES = 256 << 20  # and at most this many bytes of them, unless a single file is bigger


def _chunks(items: Sequence[Any], count: int) -> Iterator[tuple[int, int]]:
    """``(start, end)`` of consecutive runs of ``items`` to read at once, in order: each at most
    ``count`` items, and files (paths) adding up to at most ``READ_BYTES`` by their size on disk,
    but always at least one item, however big. Other items (bytes already in memory, PIL images)
    count as nothing, as does a file that can't be found (reading it will fail)."""
    start = 0
    while start < len(items):
        end, total = start, 0
        while end < len(items) and end - start < count:
            total += _file_size(items[end])
            if end > start and total > READ_BYTES:
                break
            end += 1
        yield start, end
        start = end


def _file_size(item: Any) -> int:
    """Bytes ``item`` takes when read, if it is a file's path, else 0 (see ``_chunks``)."""
    if not isinstance(item, (str, Path)):
        return 0
    try:
        return Path(item).stat().st_size
    except OSError:
        return 0
NAME_TEMPLATE = "a photo of a {}."  # text for a class described only by its name
AUDIO_NAME_TEMPLATE = "the sound of {}."  # the same for an audio embedder


def name_template(spec: str) -> str:
    """The text a class described only by its name is embedded as, for embedder ``spec``."""
    return AUDIO_NAME_TEMPLATE if spec_media(spec) == "audio" else NAME_TEMPLATE


def _deduplicated(progress: Progress) -> Progress:
    """``progress``, skipping a call that repeats the last count."""
    last = [-1]

    def report(done: int, total: int) -> None:
        if done != last[0]:
            last[0] = done
            progress(done, total)

    return report


def _scaled(progress: Progress, start: int, n: int, total: int) -> Progress:
    """A progress callback for ``n`` images from ``start`` of ``total``, reporting to ``progress``
    in images of the whole (a chunk's own counts cover only the images that needed the model)."""
    return lambda done, of: progress(start + (n * done) // max(of, 1), total)


def _keyed(images: Sequence[ImageInput], errors: dict[int, str]) -> list[tuple[str | None, ImageInput]]:
    """``(cache key, image)`` per image. Files are read here, once, for both the key and decoding;
    one that can't be read gets a message in ``errors``. PIL images aren't cached."""
    items: list[tuple[str | None, ImageInput]] = []
    for i, im in enumerate(images):
        if isinstance(im, (str, Path)):
            try:
                data = Path(im).read_bytes()
            except OSError as e:
                errors[i] = f"Could not read {im}: {e.strerror or e}"
                items.append((None, b""))
                continue
            items.append((image_id(data), data))
        else:
            items.append((image_id(im) if isinstance(im, bytes) else None, im))
    return items


def _predictable(cfg: TaskConfig) -> bool:
    """Whether ``cfg`` has a class a classifier can be fitted on: one with examples, or with a
    description that the embedder can read as text."""
    return bool(cfg.examples) or (spec_supports_text(cfg.embedder) and any(prompts(c.description) for c in cfg.classes))


def _to_pred(clf: Classifier, thr: np.ndarray | None, row: tuple[np.ndarray, float, np.ndarray],
             top_k: int | None) -> Prediction:
    """The prediction from one image's (probabilities, similarity to the predicted class,
    similarity per class), given each class's reject threshold (see ``threshold_for``). Other
    classes the image is at least as similar to as their threshold are listed in ``labels`` too."""
    p, s, per_class = row
    j = int(p.argmax())
    rejected = thr is not None and bool(float(s) < thr[j])  # NaN (no threshold) never rejects
    label = None if rejected else clf.classes[j]
    labels = [] if label is None else [label]
    if thr is not None:  # with per-class thresholds, others can match though the top class is rejected
        order = np.argsort(-per_class, kind="stable")
        labels += [clf.classes[i] for i in order if i != j and per_class[i] >= thr[i]]
    ranked = sorted(zip(clf.classes, p.tolist(), strict=True), key=lambda cv: -cv[1])
    return Prediction(
        label=label,
        top_label=clf.classes[j],
        confidence=float(p[j]),
        similarity=float(s),
        rejected=rejected,
        scores=dict(ranked[:top_k] if top_k else ranked),
        labels=labels,
    )


def _embed_decoded(emb: Embedder, images: list[Any], flip: bool) -> Vectors:
    """Embed decoded images (or audio clips); with ``flip``, average each image with its mirror image."""
    if isinstance(emb, AudioEmbedder):
        return emb.embed_audio(images)
    if not flip:
        return emb.embed_images(images)
    v = emb.embed_images(images + [ImageOps.mirror(im) for im in images])
    v = v[: len(images)] + v[len(images) :]
    out: Vectors = (v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)).astype(np.float32)
    return out


def _decode(todo: list[tuple[int, str | None, Embeddable]], errors: dict[int, str] | None, emb: Embedder
            ) -> list[tuple[int, str | None, Any]]:
    """Decode each ``(index, key, image)`` for ``emb``: to an RGB image, or for an audio embedder
    to samples at its rate; a ``Crop`` to its part of that, its source decoded once however many
    crops of it there are. Failures raise, or go to ``errors`` when it is given; but a file (a
    stored example's: files to predict come as their bytes) that is there and can't be read now
    (EIO, EACCES, too many open files...) always raises, as it may well be read later: it isn't
    taken for a damaged or deleted file.

    Items already in ``errors`` are skipped. Files are decoded on ``DECODE_THREADS`` threads
    (Pillow and FFmpeg release the GIL while decoding), so the model isn't left waiting on one CPU core.
    """
    todo = [t for t in todo if errors is None or t[0] not in errors]
    what = "image" if emb.media == "image" else "audio file"

    def one(im: ImageInput) -> Any:
        if isinstance(im, (str, Path)):
            try:
                if emb.media == "audio":  # PyAV reads it (and reports failures as damage); only open it here
                    with Path(im).open("rb"):
                        pass
                else:
                    im = Path(im).read_bytes()
            except FileNotFoundError as e:
                return e
        try:
            if emb.media == "audio":
                if isinstance(im, Image.Image):
                    raise ValueError("Not a readable audio file: an image")
                return decode_audio(im if isinstance(im, bytes) else Path(im), emb.sample_rate)  # type: ignore[attr-defined]
            assert not isinstance(im, (str, Path))  # read above
            return _to_pil(im)
        except (ValueError, OSError) as e:
            return e

    sources: dict[int, ImageInput] = {}  # id -> each source object, once
    for _, _, im in todo:
        src = im.source if isinstance(im, Crop) else im
        sources.setdefault(id(src), src)
    done = _decode_sources(sources, one)
    decoded = []
    for i, k, im in todo:
        r = done[id(im.source if isinstance(im, Crop) else im)]
        if not isinstance(r, Exception):
            decoded.append((i, k, _cut(r, im.box, emb) if isinstance(im, Crop) else r))
            continue
        if errors is None:
            raise r
        # An OSError by its description, not its path on the server (an example's warning names its file).
        errors[i] = f"Not a readable {what}: {r.strerror or r}" if isinstance(r, OSError) else str(r)
    return decoded


def _decode_sources(sources: dict[int, ImageInput], one: Callable[[ImageInput], Any]) -> dict[int, Any]:
    """``one(source)`` (a decoded image or clip, or the exception) of each of ``sources``, by id,
    for ``_decode``. In a ``_failed_reads`` block, each file that fails is noted there with its
    signature from before it was read."""
    failed = getattr(_reads, "failed", None)
    sigs = {} if failed is None else {j: (Path(src), _signature(Path(src)))
                                      for j, src in sources.items() if isinstance(src, (str, Path))}
    # PIL images are converted here, one at a time: the same lazily loaded image can come more
    # than once, and Pillow reads its file without a lock, so threads would garble its pixels.
    done = {j: one(src) for j, src in sources.items() if isinstance(src, Image.Image)}
    rest = [j for j in sources if j not in done]
    with ThreadPoolExecutor(max_workers=max(1, min(DECODE_THREADS, len(rest)))) as pool:
        done.update(zip(rest, pool.map(one, [sources[j] for j in rest]), strict=True))
    if failed is not None:
        for j, (path, sig) in sigs.items():
            if isinstance(done[j], Exception):
                failed.setdefault(path, sig)
    return done


def _cut(decoded: Any, box: Region, emb: Embedder) -> Any:
    """The part ``box`` of a decoded image; at least a pixel of it. Of a decoded clip (samples at
    ``emb``'s rate), the stretch from its left to its right edge (at least a sample), keeping only the
    frequencies between its top and bottom edge as its spectrogram draws them (``band_pass``)."""
    if box == WHOLE:
        return decoded
    x0, y0, x1, y1 = box
    if isinstance(decoded, Image.Image):
        w, h = decoded.size
        left, top = round(x0 * w), round(y0 * h)
        return decoded.crop((left, top, max(round(x1 * w), left + 1), max(round(y1 * h), top + 1)))
    n = len(decoded)
    start = min(round(x0 * n), n - 1)
    return band_pass(decoded[start : max(round(x1 * n), start + 1)], emb.sample_rate, y0, y1)  # type: ignore[attr-defined]


DECODE_THREADS = min(8, os.cpu_count() or 1)
AUDIO_CHUNK = 8  # audio clips decoded at a time: up to MAX_SECONDS each, so a batch stays small in memory


EMBED_MAX_SIDE = 2048  # images are shrunk to this before embedding, so a batch stays small in memory


def _to_pil(im: bytes | Image.Image) -> Image.Image:
    if isinstance(im, Image.Image):
        im = to_rgb(ImageOps.exif_transpose(im), white_level(im))
        if max(im.size) > EMBED_MAX_SIDE:
            im.thumbnail((EMBED_MAX_SIDE, EMBED_MAX_SIDE), Image.Resampling.LANCZOS)
        return im
    return load_image(im, draft=EMBED_MAX_SIDE, max_side=EMBED_MAX_SIDE)
