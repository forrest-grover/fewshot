"""Evaluation: cross-validation on a task, and episodic N-way K-shot benchmarks."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from .classifiers import (
    ClassData,
    KNNClassifier,
    PrototypeClassifier,
    knn_similarity,
    log_clamped,
    make_classifier,
    nll_grid,
    temper,
    top_k,
)
from .embedders import preset_label, spec_media, spec_supports_text
from .exceptions import NoExamples, http_status, message
from .folders import class_folders
from .models import TaskConfig, _now, check_evaluable
from .pipeline import Pipeline, name_template, new_classifier
from .store import Task
from .text import fill_template
from .views import crop_search, predict_views

EvalProgress = Callable[[str, int, int], None]  # (stage, done, total); may raise to cancel
TOP_K = (2, 3, 5)  # top-k accuracies reported, for k below the number of classes
KEEP_CORRECT = 0.95  # the suggested reject threshold keeps this share of correct predictions


@dataclass
class HeldOut:
    """Cross-validated results per example: predicted class index (-1 if a fold had too few
    classes to train on), its probability, the similarity to the best match, and the rank of the
    true class among the predictions (0 = top; the number of classes if it couldn't be predicted)."""

    pred: np.ndarray
    conf: np.ndarray
    sim: np.ndarray
    rank: np.ndarray
    probs: np.ndarray  # (n, C) probabilities over all classes (0 for classes a fold left out)

    @classmethod
    def empty(cls, n: int, n_classes: int) -> HeldOut:
        """Results with nothing scored yet."""
        return cls(np.full(n, -1), np.zeros(n), np.zeros(n), np.full(n, n_classes), np.zeros((n, n_classes)))

    def record(self, rows: np.ndarray, probs: np.ndarray, sim: np.ndarray, truth: np.ndarray,
               known: np.ndarray) -> None:
        """Store results for examples ``rows`` from their probabilities over all classes; ``known``
        says whether each one's true class was among those trained on."""
        self.pred[rows] = probs.argmax(1)
        self.conf[rows] = probs.max(1)
        self.probs[rows] = probs
        self.sim[rows] = sim
        self.rank[rows] = _ranks(probs, truth, known)


def _subset(data: ClassData, train: np.ndarray) -> tuple[ClassData, np.ndarray]:
    """Training ClassData restricted to rows ``train``, dropping classes left with
    neither images nor text. Returns it plus a map from subset class index to
    original class index. Whether names are used as text is left to the fit, which
    decides it from these rows only."""
    X, y = data.X[train], data.y[train]
    present = sorted(set(y.tolist()) | set(data.text))
    remap = {c: i for i, c in enumerate(present)}
    sub = ClassData(
        [data.classes[c] for c in present],
        X,
        np.array([remap[c] for c in y], int),
        {remap[c]: v for c, v in data.text.items()},
        {remap[c]: v for c, v in data.names.items() if c in remap},
        data.use_names,
    )
    return sub, np.array(present)


def _folds(y: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    """Stratified fold assignment; k >= len(y) means leave-one-out."""
    n = len(y)
    if k >= n:
        return [np.array([i]) for i in range(n)]
    rng = np.random.default_rng(seed)
    fold_of = np.empty(n, int)
    offset = 0
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold_of[idx] = (np.arange(len(idx)) + offset) % k
        offset += len(idx)
    return [np.flatnonzero(fold_of == f) for f in range(k)]


def _cross_val_predict(data: ClassData, cfg: TaskConfig, k: int, seed: int,
                       progress: Callable[[int, int], None] | None = None) -> HeldOut:
    """Held-out predictions per example. A fold whose training part has fewer than 2 classes (or,
    for a one-class task, none) leaves its examples unscored."""
    n, C = len(data.y), len(data.classes)
    # The closed form scores each example as it was learnt, so not with regions (see ``ClassData.Q``).
    if k >= n and cfg.classifier in {"prototype", "knn"} and data.Q is None and _text_unused(data, cfg):
        return _fast_leave_one_out(data, cfg, progress)
    out = HeldOut.empty(n, C)
    folds = _folds(data.y, k, seed)
    for done, test in enumerate(folds):
        if progress:
            progress(done, len(folds))
        _fold(data, cfg, test, out)
    if progress:
        progress(len(folds), len(folds))
    return out


def _fold(data: ClassData, cfg: TaskConfig, test: np.ndarray, out: HeldOut) -> None:
    """Fit on every example but ``test`` and record the predictions for ``test`` in ``out``."""
    C = len(data.classes)
    sub, back = _subset(data, np.setdiff1d(np.arange(len(data.y)), test))
    if len(sub.classes) < min(2, C):
        return
    clf = new_classifier(cfg).fit(sub)
    if data.Q is not None and data.Q.ndim == 3:
        p, s, _ = predict_views(clf, data.Q[test], crop_search(cfg) == "best")
    else:
        p, s = clf.predict((data.X if data.Q is None else data.Q)[test])
    full = np.zeros((len(test), C))  # probabilities over all classes, 0 for those left out
    full[:, back] = p
    out.record(test, full, s, data.y[test], np.isin(data.y[test], back))


def _text_unused(data: ClassData, cfg: TaskConfig) -> bool:
    """Whether text plays no part in any leave-one-out fold: there are no descriptions and no
    names that a fold might use as text, or the text's weight is 0 and every class keeps an
    example when one is held out (a class left with only its description would score through it)."""
    if not data.text and not (data.use_names and data.names):
        return True
    return cfg.text_weight == 0 and int(np.bincount(data.y, minlength=len(data.classes)).min()) >= 2


def _ranks(probs: np.ndarray, truth: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Rank of each row's true class (0 = most probable); the number of classes where the true
    class wasn't among those trained on (``known`` False). Ties count against the true class: kNN
    gives every class without a near neighbour the same tiny score, and counting those ties in the
    true class's favour would credit it with a top-k place it never earned."""
    true_p = probs[np.arange(len(truth)), truth]
    ranks: np.ndarray = np.where(known, (probs >= true_p[:, None]).sum(1) - 1, probs.shape[1])
    return ranks


LOO_CHUNK = 1024  # examples held out at once by the fast leave-one-out: bounds its memory to LOO_CHUNK x N


def _fast_leave_one_out(data: ClassData, cfg: TaskConfig,
                        progress: Callable[[int, int], None] | None) -> HeldOut:
    """Leave-one-out for the prototype and kNN classifiers without refitting per example: each
    example's own contribution is taken out of the fitted model. Gives the same results as
    refitting, for tasks without text descriptions."""
    clf = new_classifier(cfg)
    X, y = data.X.astype(np.float64), data.y
    n, C = len(y), len(data.classes)
    present = np.ones((n, C), bool)  # classes left with examples once example i is held out
    present[np.arange(n), y] = np.bincount(y, minlength=C)[y] > 1
    out = HeldOut.empty(n, C)
    for start in range(0, n, LOO_CHUNK):
        if progress:
            progress(start, n)
        rows = np.arange(start, min(start + LOO_CHUNK, n))
        if isinstance(clf, PrototypeClassifier):
            probs, sim = _loo_prototype(clf, X, y, rows, present[rows])
        else:
            assert isinstance(clf, KNNClassifier)
            probs, sim = _loo_knn(clf, X, y, rows, present[rows])
        probs = temper(probs, clf.temperature)
        ok = present[rows].sum(1) >= min(2, C)  # as many classes as refitting would need
        out.record(rows[ok], probs[ok], sim[ok], y[rows[ok]], present[rows[ok], y[rows[ok]]])
    if progress:
        progress(n, n)
    return out


def _masked_softmax(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    z = np.where(mask, z, -np.inf)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.where(mask, np.exp(z), 0.0)
    return e / e.sum(1, keepdims=True)


def _loo_prototype(clf: PrototypeClassifier, X: np.ndarray, y: np.ndarray, rows: np.ndarray,
                   present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities and best similarity for ``rows``, each against prototypes built without it."""
    C = present.shape[1]
    sums = np.zeros((C, X.shape[1]))
    np.add.at(sums, y, X)
    norms = np.linalg.norm(sums, axis=1).clip(1e-12)
    xs = X[rows]
    cos = (xs @ sums.T) / norms
    own = sums[y[rows]] - xs  # the example's class sum without it
    cos[np.arange(len(rows)), y[rows]] = (xs * own).sum(1) / np.linalg.norm(own, axis=1).clip(1e-12)
    with np.errstate(invalid="ignore"):  # rows with no class present are dropped by the caller
        probs = _masked_softmax(clf.scale * cos, present)
    return probs, np.where(present, cos, -np.inf).max(1)


def _loo_knn(clf: KNNClassifier, X: np.ndarray, y: np.ndarray, rows: np.ndarray,
             present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities and the similarity to the predicted class (its nearest other example) for
    ``rows``, each voted on by the other examples."""
    C = present.shape[1]
    S = knn_similarity(X[rows], X)  # as KNNClassifier computes it, so ties break the same way
    S[np.arange(len(rows)), rows] = -np.inf  # not its own neighbour
    k = min(clf.k, len(X) - 1)
    if k < 1:  # a single example: nothing left to vote
        return np.zeros((len(rows), C)), np.full(len(rows), -np.inf)
    top = top_k(S, k)  # ties broken as KNNClassifier breaks them
    top_s = np.take_along_axis(S, top, axis=1)
    votes = np.exp(clf.scale * (top_s - top_s.max(axis=1, keepdims=True)))
    scores = np.where(present, 1e-6, 0.0)  # the same floor as KNNClassifier, for classes still present
    np.add.at(scores, (np.repeat(np.arange(len(rows)), k), y[top.ravel()]), votes.ravel())
    pred = scores.argmax(1)
    sim = np.array([S[i, y == c].max() for i, c in enumerate(pred)])
    return scores / scores.sum(1, keepdims=True), sim


def _per_class(classes: list[str], cm: np.ndarray) -> dict[str, dict[str, Any]]:
    """Support, recall and precision per class from a confusion matrix (rows = truth)."""
    out = {}
    for i, c in enumerate(classes):
        tp, support, predicted = cm[i, i], cm[i].sum(), cm[:, i].sum()
        out[c] = {
            "support": int(support),
            "recall": float(tp / support) if support else None,
            "precision": float(tp / predicted) if predicted else None,
        }
    return out


def _predictions(cfg: TaskConfig, data: ClassData, h: HeldOut) -> list[dict[str, Any]]:
    """The held-out prediction for every scored example, in task order."""
    exs = cfg.examples
    return [{"id": exs[i].id, "source": exs[i].source, "true": data.classes[data.y[i]], "pred": data.classes[h.pred[i]],
             "confidence": round(float(h.conf[i]), 4), "similarity": round(float(h.sim[i]), 4),
             "correct": bool(h.pred[i] == data.y[i])}
            for i in np.flatnonzero(h.pred >= 0)]


def _ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Expected calibration error (how far confidence is from accuracy, weighted by how many
    predictions have that confidence) and the per-bin reliability it is computed from."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    ece, table = 0.0, []
    for b in range(bins):
        sel = which == b
        if sel.any():
            ece += abs(float(conf[sel].mean()) - float(correct[sel].mean())) * float(sel.mean())
            table.append({"confidence": round(float(conf[sel].mean()), 4),
                          "accuracy": round(float(correct[sel].mean()), 4), "count": int(sel.sum())})
    return round(ece, 4), table


TEMPERATURE_MARGIN = 0.005  # how much lower the calibration error must get for a temperature to be worth setting
MIN_CALIBRATION = 50  # scored examples needed before a temperature is suggested (fewer: too noisy)


TEMPERATURES = np.geomspace(0.01, 100, 81)  # the range a task's temperature may take


def _fit_temperature(P: np.ndarray, t: np.ndarray) -> float:
    """The grid temperature minimising cross-entropy against the true labels, smoothed by
    1/(n+2): held-out predictions that were all right still don't prove the model is never wrong,
    and fitting them as certain would push the temperature (and every confidence) to the limit.
    Tempering by T divides the log-probabilities by T (see ``temper``)."""
    with np.errstate(divide="ignore"):
        logs = np.log(P)
    best = int(np.argmin(nll_grid(logs, 1.0 / TEMPERATURES, t, smooth=True, floor=1e-12)))
    log_clamped("temperature", TEMPERATURES, best)
    return float(TEMPERATURES[best])


def _cross_fitted(P: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``P`` with each half of its rows tempered by a temperature fitted on the other half."""
    half = np.arange(len(t)) % 2 == 0
    Q = np.empty_like(P)
    for fit, score in ((half, ~half), (~half, half)):
        Q[score] = temper(P[score], _fit_temperature(P[fit], t[fit]))
    return Q


def _calibration(h: HeldOut, truth: np.ndarray, current: float) -> dict[str, Any] | None:
    """A temperature that makes held-out confidence match held-out accuracy (fitted by maximum
    likelihood over a grid), with the calibration error before and after, and whether setting it
    is worth it (``temperature_helps``: it lowers the error by more than ``TEMPERATURE_MARGIN``,
    so no interface suggests one that makes no real difference). ``None`` with too few
    scored examples or classes. The temperature is absolute: ``current`` times the one fitted
    on top of the task's present setting, kept within the range settings allow.

    The error "after" is cross-fitted: each half of the predictions is scored with a temperature
    fitted on the other half, so it isn't flattered by fitting and scoring the same predictions."""
    # Rows whose true class its fold trained on: not every row with the true class above 0, which
    # would also leave out the most confidently wrong ones, whose true class underflowed to 0.
    rows = np.flatnonzero((h.pred >= 0) & (h.rank < h.probs.shape[1]))
    if len(rows) < MIN_CALIBRATION or h.probs.shape[1] < 2:
        return None
    P, t = h.probs[rows], truth[rows]
    best = _fit_temperature(P, t)
    correct = (P.argmax(1) == t).astype(float)
    ece, table = _ece(P.max(1), correct)
    ece_after, table_after = _ece(_cross_fitted(P, t).max(1), correct)
    absolute = min(max(current * best, float(TEMPERATURES[0])), float(TEMPERATURES[-1]))
    return {"temperature": round(absolute, 4), "ece": ece, "ece_calibrated": ece_after,
            "temperature_helps": bool(ece_after < ece - TEMPERATURE_MARGIN),
            "reliability": table, "reliability_calibrated": table_after}


def _macro_f1(cm: np.ndarray) -> float | None:
    """Mean F1 over the classes with examples (None if none were scored)."""
    support, predicted, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    has = support > 0
    if not has.any():
        return None
    return float(np.mean(2 * tp[has] / (support[has] + predicted[has])))


def keep_threshold(sims: np.ndarray) -> float:
    """The similarity that a new member, as similar as the held-out members ``sims`` were,
    reaches with probability at least ``KEEP_CORRECT``: the k-th lowest of n, k = floor((1 -
    KEEP_CORRECT) (n + 1)) (a conformal bound; for exchangeable similarities a new one falls below
    it with probability k / (n + 1)). The 5% quantile of the sample is lower than that only on
    average for large n: at n = 5 it kept about 80% of new members. Below n = 19 there is no such
    order statistic, so it is the lowest (which a new member then reaches with probability
    n / (n + 1)). Rounded down to 3 decimals, so the rounding never rejects that member."""
    s = np.sort(sims)
    k = int(np.floor((1 - KEEP_CORRECT) * (len(s) + 1) + 1e-9))
    return math.floor(float(s[max(k, 1) - 1]) * 1000) / 1000


def _suggest_threshold(h: HeldOut, truth: np.ndarray) -> float | None:
    """A reject threshold that keeps ``KEEP_CORRECT`` of the correct predictions (see
    ``keep_threshold``): images less similar to the task's examples than nearly all real members
    are likely outsiders."""
    ok = (h.pred >= 0) & (h.pred == truth)
    if not ok.any():
        return None
    return keep_threshold(h.sim[ok])


MIN_CLASS_THRESHOLD = 5  # correct held-out predictions of a class needed to suggest its own threshold


def _suggest_class_thresholds(h: HeldOut, truth: np.ndarray, classes: list[str]) -> dict[str, float]:
    """Like ``_suggest_threshold``, one per class, from the class's correct held-out predictions.
    Classes with fewer than ``MIN_CLASS_THRESHOLD`` of them get none (the estimate would be noise)."""
    ok = (h.pred >= 0) & (h.pred == truth)
    out = {}
    for i, c in enumerate(classes):
        sims = h.sim[ok & (truth == i)]
        if len(sims) >= MIN_CLASS_THRESHOLD:
            out[c] = keep_threshold(sims)
    return out


def _confusion(truth: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrix: rows are true classes, columns predicted ones."""
    cm = np.zeros((n_classes, n_classes), int)
    np.add.at(cm, (truth, pred), 1)
    return cm


def _stage(progress: EvalProgress | None, stage: str) -> Callable[[int, int], None] | None:
    """``progress`` with its stage name filled in."""
    if progress is None:
        return None
    return lambda done, total: progress(stage, done, total)


def evaluate_task(pipe: Pipeline, task: Task, folds: int | None = None, seed: int = 0,  # pylint: disable=too-many-arguments,too-many-positional-arguments
                  progress: EvalProgress | None = None, cfg: TaskConfig | None = None) -> dict[str, Any]:
    """Cross-validate the task's current settings (or ``cfg``, a variant of them) on its own
    labelled examples.

    Defaults to leave-one-out for up to 300 examples with the prototype and kNN classifiers or 100
    with the others, then 10-fold up to 300 examples and 5-fold beyond. Leave-one-out refits once
    per example, except that for prototype and kNN it is computed in closed form when no text can
    play a part (see ``_text_unused``): with names-as-text on (the default) and a text-capable
    embedder, each fold decides afresh whether the names are used, so those refit too. Every
    held-out example is predicted by a classifier that never saw it.
    ``progress(stage, done, total)`` is called with stage ``"embedding"`` (images) and then
    ``"evaluating"`` (folds); it may raise to cancel.
    """
    cfg = cfg or task.config  # one snapshot, so a concurrent edit can't misalign examples and results
    if folds is not None and folds < 2:
        raise ValueError(f"folds must be at least 2, got {folds}")
    check_evaluable(cfg)
    # Examples whose files can't be read are left out, as predicting leaves them out, and warned of.
    cfg, data, skipped = pipe.readable_data(task, cfg, _stage(progress, "embedding"))
    if not cfg.examples:
        raise NoExamples(f"None of the task's examples can be read: {skipped[0]}"
                         + (f" (and {len(skipped) - 1} more)" if len(skipped) > 1 else ""), task=cfg.name)
    n, C = len(data.y), len(data.classes)
    k = folds or (n if n <= (300 if cfg.classifier in {"prototype", "knn"} else 100) else 10 if n <= 300 else 5)
    h = _cross_val_predict(data, cfg, k, seed, _stage(progress, "evaluating"))

    scored = h.pred >= 0
    cm = _confusion(data.y[scored], h.pred[scored], C)
    predictions = _predictions(cfg, data, h)
    return {
        "revision": cfg.revision,
        "method": "leave-one-out" if k >= n else f"{k}-fold",
        "n_scored": int(scored.sum()),
        "n_examples": n,
        "accuracy": float((h.pred[scored] == data.y[scored]).mean()) if scored.any() else None,
        "macro_f1": _macro_f1(cm),
        "top_k_accuracy": {str(t): float((h.rank[scored] < t).mean()) for t in TOP_K if t < C and scored.any()},
        "classes": data.classes,
        "confusion": cm.tolist(),
        "per_class": _per_class(data.classes, cm),
        "mistakes": sorted((p for p in predictions if not p["correct"]), key=lambda m: -m["confidence"]),
        "predictions": predictions,
        "suggested_reject_below": _suggest_threshold(h, data.y),
        "suggested_class_thresholds": _suggest_class_thresholds(h, data.y, data.classes),
        "calibration": _calibration(h, data.y, cfg.temperature or 1.0),
        "warnings": skipped + ([f"Only one class ({data.classes[0]}): every example is predicted as it, so accuracy "
                                "is always 1.0; what this tells is how far its images reach (suggested_reject_below, "
                                "for one-class detection)"] if C == 1 else []),
        # How it was made, to compare or reproduce it.
        "embedder": cfg.embedder,
        "embedder_label": preset_label(cfg.embedder),
        "classifier": cfg.classifier,
        "classifier_params": cfg.classifier_params,
        "folds": min(k, n),
        "finished_at": _now(),
    }


def compare_embedders(pipe: Pipeline, task: Task, embedders: Sequence[str], folds: int | None = None,  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
                      seed: int = 0, progress: EvalProgress | None = None,
                      again: dict[str, Any] | None = None) -> dict[str, Any]:
    """Cross-validate the task with each embedder in turn (its other settings unchanged, except the
    calibration temperature, which belongs to one model), to choose a model on the task's own labels.

    Each result has ``embedder``, ``accuracy``, ``macro_f1``, ``top_k_accuracy``, ``n_scored`` and
    ``seconds`` (embedding and evaluation; images already in the cache embed almost instantly), or
    ``error`` if that model couldn't be used. ``best`` is the most accurate. ``progress`` gets stages
    like ``"2/3 embedding"`` and may raise to cancel. ``again``, an earlier report of this
    comparison of the task as it is now, is run again: the embedders it has results for keep them.
    """
    specs = list(dict.fromkeys(embedders))
    if not specs:
        raise ValueError("Give at least one embedder to compare")
    base = task.config  # one snapshot for every run
    check_evaluable(base)
    kept = {r["embedder"]: r for r in again["results"] if "error" not in r} if again else {}
    results = []
    for n, spec in enumerate(specs, 1):
        if spec in kept:
            results.append(kept[spec])
            continue
        def step(stage: str, done: int, total: int, n: int = n) -> None:
            if progress:
                progress(f"{n}/{len(specs)} {stage}", done, total)

        cfg = base.model_copy(update={"embedder": spec, "temperature": None,
                                      "flip": base.flip and spec_media(spec) == "image"})  # mirror images: images only
        results.append(_compare_one(partial(_evaluate_as, pipe, task, folds, seed, step, cfg), spec))
    scored = [r for r in results if r.get("accuracy") is not None]
    best = max(scored, key=lambda r: (r["accuracy"], r["macro_f1"] or 0.0), default=None)
    return {"revision": base.revision, "current": base.embedder, "n_examples": len(base.examples),
            "results": results, "best": best["embedder"] if best else None}


def _evaluate_as(pipe: Pipeline, task: Task, folds: int | None, seed: int, step: Callable[[str, int, int], None],  # pylint: disable=too-many-arguments,too-many-positional-arguments
                 cfg: TaskConfig) -> dict[str, Any]:
    """``evaluate_task`` with ``cfg``, refused (``ValueError``) for an embedder of the other kind
    of file, which couldn't read the task's examples."""
    held, media = spec_media(task.config.embedder), spec_media(cfg.embedder)
    if media != held:
        raise ValueError(f"It embeds {media}, and the task holds {'images' if held == 'image' else 'audio files'}")
    return evaluate_task(pipe, task, folds, seed, step, cfg=cfg)


def _compare_one(run: Callable[[], dict[str, Any]], spec: str) -> dict[str, Any]:
    """The headline of ``run()``, an evaluation with embedder ``spec``, timed; or the error that
    stopped it, for a model that can't load or run. ``error`` tells it as a failed job's error
    is told: a refusal (``ValueError``) in full, anything else (an OSError or a torch error, which
    may name paths on the server) only by its kind; then ``error_detail`` has the whole message,
    for the command line and the server log (the API's response models leave it out)."""
    start = time.perf_counter()
    try:
        r = run()
    except (ValueError, OSError, RuntimeError) as e:
        detail = message(e) or type(e).__name__
        if http_status(e) < 500:
            return {"embedder": spec, "error": detail}
        return {"embedder": spec, "error": f"{type(e).__name__} (see the server log)", "error_detail": detail}
    return {"embedder": spec, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
            "top_k_accuracy": r["top_k_accuracy"], "n_scored": r["n_scored"],
            "seconds": round(time.perf_counter() - start, 2), "method": r["method"]}


def load_folder_dataset(folder: Path, media: str = "image") -> dict[str, list[Path]]:
    """Map each subfolder name of ``folder`` to its sorted image (or audio) files; empty classes,
    and hidden or system folders such as ``__MACOSX``, are skipped (as ``fewshot import`` does)."""
    return class_folders(folder, media=media)


@dataclass
class _EpisodeSampler:
    """Draws N-way K-shot episodes from a folder dataset's precomputed embeddings."""

    names: list[str]  # sorted class names
    sizes: list[int]  # number of images per class
    E: np.ndarray  # embeddings of every image, grouped by class in ``names`` order
    T: np.ndarray | None  # one text embedding per class, or None
    N: np.ndarray | None = None  # one embedding of each class's name ("a photo of a <name>."), or None

    @classmethod
    def embed(cls, pipe: Pipeline, ds: dict[str, list[Path]], embedder: str,  # pylint: disable=too-many-arguments,too-many-positional-arguments
              text_template: str | None, progress: Callable[[str], None] | None, flip: bool = False,
              names: bool = False) -> _EpisodeSampler:
        """Embed every image in ``ds`` (and each class's ``text_template`` text, if given; a
        template of several lines gives several prompts, which are averaged; with ``names``,
        each class's name as a task would offer it to its classifier)."""
        classes = sorted(ds)
        files = [f for c in classes for f in ds[c]]
        if progress:
            progress(f"Embedding {len(files)} images with {embedder} (cached after first run)")
        E = pipe.embed_files(embedder, files, flip=flip)
        T = N = None
        if text_template:
            T = pipe.embed_descriptions(embedder, [fill_template(text_template, c) for c in classes])
        if names:
            N = pipe.embed_descriptions(embedder, [fill_template(name_template(embedder), c) for c in classes])
        return cls(classes, [len(ds[c]) for c in classes], E, T, N)

    def sample(self, rng: np.random.Generator, way: int, shot: int, query: int
               ) -> tuple[ClassData, np.ndarray, np.ndarray]:
        """Return support ClassData, query embeddings and query labels for one episode: ``shot``
        examples of each class and up to ``query`` of its other images to classify."""
        cls = rng.choice(len(self.names), way, replace=False)
        Xs, Xq, yq, text, names = [], [], [], {}, {}
        for j, ci in enumerate(cls):
            pick = rng.choice(self.sizes[ci], min(shot + query, self.sizes[ci]), replace=False) + sum(self.sizes[:ci])
            Xs.append(self.E[pick[:shot]])
            Xq.append(self.E[pick[shot:]])
            yq += [j] * (len(pick) - shot)
            if self.T is not None:
                text[j] = self.T[ci]
            if self.N is not None:
                names[j] = self.N[ci]
        data = ClassData([self.names[c] for c in cls], np.concatenate(Xs), np.repeat(np.arange(way), shot), text,
                         names, use_names=self.N is not None)
        return data, np.concatenate(Xq), np.array(yq, int)


# The many arguments are benchmark's public API (the CLI passes them positionally); pylint also
# counts those 13 parameters as locals, which alone nearly exhaust the too-many-locals budget.
def benchmark(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pipe: Pipeline,
    folder: Path,
    embedder: str,
    classifier: str = "gda",
    way: int = 5,
    shot: int = 5,
    query: int = 15,
    episodes: int = 200,
    text_template: str | None = None,
    text_weight: float = 1.0,
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
    flip: bool = False,
    names: bool = False,
    **classifier_params: Any,
) -> dict[str, Any]:
    """Mean accuracy over random N-way K-shot episodes from ``folder/<class>/*``: each episode
    draws ``way`` classes (0: every class), ``shot`` examples of each and up to ``query`` of its
    other images to classify. A class needs ``shot + 1`` images; those with fewer are left out,
    and ``progress`` names them. With ``way=0``, ``query=50`` and a few episodes this is the
    benchmark protocol of docs/models.md.

    ``shot=0`` with a ``text_template`` such as ``"a photo of a {}"`` measures
    CLIP zero-shot accuracy. ``flip`` averages each image with its mirror image. ``names``
    offers the classifier each class's name as text, as a task does by default (``names_as_text``),
    for runs without a ``text_template`` with an embedder that has text; the result's ``names``
    says whether they were offered (the classifier still decides whether they match).
    """
    for arg, value, low in (("shot", shot, 0), ("query", query, 1), ("episodes", episodes, 1)):
        if value < low:
            raise ValueError(f"{arg} must be at least {low}, got {value}")
    if way == 1 or way < 0:
        raise ValueError(f"way must be at least 2, or 0 for every class; got {way}")
    if shot == 0 and not text_template:  # checked before embedding the whole dataset
        raise ValueError("shot=0 (zero-shot) needs a text_template such as 'a photo of a {}'")
    if flip and spec_media(embedder) == "audio":  # as a task refuses it
        raise ValueError("flip (averaging each image with its mirror image) is for images, not audio")
    found = load_folder_dataset(folder, spec_media(embedder))
    ds = {c: fs for c, fs in found.items() if len(fs) > shot}  # at least one image to classify
    way = way or len(ds)  # 0: every class with enough images
    if len(ds) < max(way, 2):
        raise ValueError(f"Only {len(ds)} classes have >= {shot + 1} images; need {max(way, 2)}")
    if (left := sorted(set(found) - set(ds))) and progress:
        progress(f"Leaving out {len(left)} classes with {shot} images or fewer: {', '.join(left[:5])}"
                 + (", ..." if len(left) > 5 else ""))
    names = names and not text_template and spec_supports_text(embedder)
    sampler = _EpisodeSampler.embed(pipe, ds, embedder, text_template, progress, flip, names)

    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(episodes):
        data, Q, yq = sampler.sample(rng, way, shot, query)
        p, _ = make_classifier(classifier, text_weight=text_weight, **classifier_params).fit(data).predict(Q)
        accs.append(float((p.argmax(1) == yq).mean()))
    a = np.array(accs)
    return {
        "embedder": embedder, "classifier": classifier, "way": way, "shot": shot, "query": query,
        "episodes": episodes, "seed": seed, "text_template": text_template, "flip": flip, "names": names,
        "accuracy": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,  # over episodes
        "ci95": float(1.96 * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0,
    }
