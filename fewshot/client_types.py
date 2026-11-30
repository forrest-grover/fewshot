"""The API's response types for ``fewshot.client``: plain dicts at runtime, typed as the
``TypedDict`` of their schema. They mirror ``fewshot.schemas``; a test keeps them in sync."""

from __future__ import annotations

from typing import Any, TypedDict


# pylint: disable=duplicate-code
class Health(TypedDict):
    """GET /api/health."""

    status: str
    version: str
    api_version: str
    auth_required: bool
    models_loaded: list[str]
    jobs_running: int
    jobs_cancelling: int
    url_fetch: bool
    max_request_bytes: int
    max_upload_bytes: int


class LastEvaluation(TypedDict):
    """The headline of a task's last evaluation."""

    at: str
    revision: int | None
    method: str | None
    accuracy: float | None
    macro_f1: float | None
    n_scored: int | None
    n_examples: int | None


class TaskSummary(TypedDict):
    """One entry of ``tasks()``."""

    name: str
    uid: str  # tells a task from one deleted and re-created under its name
    embedder: str
    media: str  # "image" or "audio": what the task holds
    classifier: str
    n_classes: int
    n_examples: int
    n_inbox: int
    counts: dict[str, int]
    created: str
    revision: int
    last_evaluation: LastEvaluation | None
    warnings: list[str]


class ClassInfo(TypedDict):
    """A class of a task."""

    name: str
    description: str
    count: int
    reject_below: float | None


class Example(TypedDict):
    """A labelled example image."""

    id: str
    label: str
    file: str
    source: str
    added: str
    tags: list[str]
    note: str
    region: list[float] | None  # [left, top, right, bottom] the example is learnt from; None: the whole image


class InboxItem(TypedDict):
    """An unlabelled image waiting in a task's inbox."""

    id: str
    file: str
    source: str
    added: str


class TaskDetail(TypedDict):
    """A task's settings, classes and examples."""

    name: str
    uid: str  # tells a task from one deleted and re-created under its name
    embedder: str
    media: str  # "image" or "audio": what the task holds
    supports_text: bool
    classifier: str
    classifier_params: dict[str, Any]
    text_weight: float
    reject_below: float | None
    reject_below_zero_shot: float | None
    flip: bool
    crop_search: str  # "auto", "off", "combined" or "best"
    names_as_text: bool
    temperature: float | None
    revision: int
    inbox_count: int
    can_undo: bool
    can_redo: bool
    undo_label: str
    undo_group: str | None
    redo_label: str
    classes: list[ClassInfo]
    examples: list[Example]


class TaskEdited(TaskDetail):
    """``accept_inbox()``: the task, and the classes the change created."""

    created_classes: list[str]


class ExamplePage(TypedDict):
    """One page of ``examples()``."""

    total: int
    offset: int
    examples: list[Example]


class FileError(TypedDict):
    """A file (or URL) that could not be used; ``file`` is None for a whole batch refused."""

    file: str | None
    error: str


class MovedExample(TypedDict):
    """An image that was an example of another class, moved by adding it."""

    id: str
    previous_label: str


class AddResult(TypedDict):
    """``add_examples()``: what was new, already there, moved, and couldn't be used."""

    added: list[Example]
    unchanged: list[Example]
    moved: list[MovedExample]
    errors: list[FileError]
    created_classes: list[str]
    task: TaskDetail


class InboxAdded(TypedDict):
    """``add_to_inbox()``."""

    added: list[InboxItem]
    unchanged: list[InboxItem]
    errors: list[FileError]
    task: TaskDetail


class Evidence(TypedDict):
    """A labelled example similar to a predicted image."""

    id: str
    label: str
    similarity: float


class Prediction(TypedDict):
    """The result for one image; with ``error`` set, the scores are None and the lists empty."""

    file: str | None
    label: str | None
    labels: list[str]
    top_label: str | None
    scores: dict[str, float]
    confidence: float | None
    similarity: float | None
    rejected: bool
    evidence: list[Evidence]
    error: str | None
    revision: int | None


class InboxEntry(InboxItem):
    """An inbox image with the model's suggestion (None while the task has no classes)."""

    prediction: Prediction | None
    margin: float | None


class InboxPage(TypedDict):
    """One page of ``inbox()``."""

    total: int
    offset: int
    items: list[InboxEntry]


class DuplicatePair(TypedDict):
    """Two examples whose embeddings are nearly the same."""

    a: str
    b: str
    similarity: float
    labels: list[str]
    sources: list[str]
    same_label: bool


class ClassMetrics(TypedDict):
    """Per-class evaluation results."""

    support: int
    recall: float | None
    precision: float | None


class HeldOutPrediction(TypedDict):
    """An example's prediction by a classifier that didn't see it."""

    id: str
    source: str
    true: str
    pred: str
    confidence: float
    similarity: float
    correct: bool


class ReliabilityBin(TypedDict):
    """Predictions with about this confidence, and how often they were right."""

    confidence: float
    accuracy: float
    count: int


class Calibration(TypedDict):
    """How well confidence matches accuracy, and the temperature that would make it match."""

    temperature: float
    ece: float
    ece_calibrated: float
    temperature_helps: bool
    reliability: list[ReliabilityBin]
    reliability_calibrated: list[ReliabilityBin]


class EvalReport(TypedDict):
    """A cross-validation report."""

    revision: int
    method: str
    n_scored: int
    n_examples: int
    accuracy: float | None
    macro_f1: float | None
    top_k_accuracy: dict[str, float]
    classes: list[str]
    confusion: list[list[int]]
    per_class: dict[str, ClassMetrics]
    mistakes: list[HeldOutPrediction]
    predictions: list[HeldOutPrediction]
    suggested_reject_below: float | None
    suggested_class_thresholds: dict[str, float]
    calibration: Calibration | None
    warnings: list[str]
    embedder: str | None  # how it was made (None in reports from older servers)
    embedder_label: str | None
    classifier: str | None
    classifier_params: dict[str, Any]
    folds: int | None
    finished_at: str | None


class EvalHeadline(LastEvaluation):
    """One evaluation in a task's history, with how it was made."""

    embedder: str | None
    embedder_label: str | None
    classifier: str | None
    classifier_params: dict[str, Any]
    folds: int | None


class CompareResult(TypedDict):
    """One embedder's cross-validation on the task, or why it couldn't be used."""

    embedder: str
    accuracy: float | None
    macro_f1: float | None
    top_k_accuracy: dict[str, float]
    n_scored: int
    seconds: float | None
    method: str | None
    error: str | None


class CompareReport(TypedDict):
    """Several embedders evaluated on the same labelled examples."""

    revision: int
    current: str
    n_examples: int
    results: list[CompareResult]
    best: str | None


class Evaluation(TypedDict):
    """``last_evaluation()``: the task's revision now, its last evaluation report (None if
    none), the last 20 evaluations' headlines (newest first) and its last comparison."""

    revision: int
    report: EvalReport | None
    history: list[EvalHeadline]
    comparison: CompareReport | None


class JobInfo(TypedDict):
    """A background job, as the server reports it (``Job.info``)."""

    id: str
    task: str
    kind: str
    status: str  # running | cancelling | done | failed | cancelled
    stage: str
    done: int
    total: int
    result: Any  # EvalReport or CompareReport, once done
    error: str | None
    problem: dict[str, Any] | None
    expired: bool


# pylint: enable=duplicate-code
