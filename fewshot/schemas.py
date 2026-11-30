"""Request and response models of the REST API, so /docs shows (and clients can generate) exact types."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .classifiers import CLASSIFIERS, SETTING_MAX
from .models import MAX_NOTE
from .responses import FileError, Problem
from .text import MAX_DESCRIPTION

MAX_URLS = 100  # per request


class Health(BaseModel):
    """GET /api/health."""

    status: str
    version: str  # of fewshot
    api_version: str  # within one, responses only gain fields (see docs/api.md#versions-and-compatibility)
    auth_required: bool
    models_loaded: list[str]
    jobs_running: int
    jobs_cancelling: int  # asked to stop, still running until their next progress step
    url_fetch: bool  # whether the .../urls endpoints are enabled
    max_request_bytes: int  # largest upload request accepted (fewshot.client batches below it)
    max_upload_bytes: int  # largest image accepted


class EmbedderOut(BaseModel):
    """An embedder preset."""

    spec: str
    label: str
    supports_text: bool
    notes: str
    media: Literal["image", "audio"]  # what a task with this embedder holds


class ModelsOut(BaseModel):
    """GET /api/models."""

    embedders: list[EmbedderOut]
    classifiers: list[str]


class LastEvaluation(BaseModel):
    """The headline of a task's last evaluation."""

    at: str
    revision: int | None
    method: str | None
    accuracy: float | None
    macro_f1: float | None
    n_scored: int | None
    n_examples: int | None


class TaskSummary(BaseModel):
    """One entry of GET /api/tasks."""

    name: str
    uid: str  # tells a task from one deleted (or renamed away) and re-created under its name
    embedder: str
    media: Literal["image", "audio"]  # what the task holds: images, or audio files
    classifier: str
    n_classes: int
    n_examples: int
    n_inbox: int
    counts: dict[str, int]  # examples per class
    created: str
    revision: int
    last_evaluation: LastEvaluation | None  # the last evaluation's headline, if any
    warnings: list[str]  # problems worth fixing


class ClassOut(BaseModel):
    """A class of a task."""

    name: str
    description: str  # text prompts, one per line
    count: int  # examples
    reject_below: float | None  # the class's own reject threshold (None: the task's)


class ExampleOut(BaseModel):
    """A labelled example image."""

    id: str
    label: str
    file: str
    source: str
    added: str
    tags: list[str]
    note: str
    # The part of the image the example is learnt from, [left, top, right, bottom] as shares of
    # its width and height; None for the whole image.
    region: list[float] | None = None


class InboxItemOut(BaseModel):
    """An unlabelled image waiting in a task's inbox."""

    id: str
    file: str
    source: str
    added: str


class TaskDetail(BaseModel):
    """A task's settings, classes and examples."""

    name: str
    uid: str  # tells a task from one deleted (or renamed away) and re-created under its name
    embedder: str
    media: Literal["image", "audio"]  # what the task holds: images, or audio files (its embedder's kind)
    supports_text: bool
    classifier: str
    classifier_params: dict[str, Any]
    text_weight: float
    reject_below: float | None
    reject_below_zero_shot: float | None
    flip: bool
    # Whether images to predict are also embedded as crops, and how they are scored: "combined"
    # (the whole image plus each class's best crop), "best" (the best crop alone), "off", or
    # "auto": "combined" when some example has a highlighted region, else "off".
    crop_search: Literal["auto", "off", "combined", "best"]
    names_as_text: bool
    temperature: float | None
    revision: int
    inbox_count: int  # images waiting in the inbox (listed by GET .../inbox)
    can_undo: bool
    can_redo: bool
    undo_label: str  # what undo would take back, e.g. "delete 3 examples" ("" if unknown)
    undo_group: str | None = None  # the ``undo_group`` id the change undo would take back was sent with, if any
    redo_label: str
    classes: list[ClassOut]
    examples: list[ExampleOut]


class TaskEdited(TaskDetail):
    """The task after labelling inbox images or relabelling examples, which creates a class named
    for the first time: ``created_classes`` names those this change created."""

    created_classes: list[str]


class ExamplePage(BaseModel):
    """GET .../examples: ``examples`` is the page starting at ``offset`` of ``total`` matches."""

    total: int
    offset: int
    examples: list[ExampleOut]


class MovedExample(BaseModel):
    """An image added as an example that was already an example of another class: adding it moved it."""

    id: str
    previous_label: str


class AddResult(BaseModel):
    """POST .../examples. Images are deduplicated by content: ``added`` lists the examples new to
    the task, ``unchanged`` those that were examples of this class already (so sending an upload
    again is safe), and ``moved`` those that were examples of another class and now are of this
    one. ``created_classes`` names the class, if the upload created it."""

    added: list[ExampleOut]
    unchanged: list[ExampleOut]
    moved: list[MovedExample]
    errors: list[FileError]
    created_classes: list[str]
    task: TaskDetail


class Evidence(BaseModel):
    """A labelled example similar to a predicted image."""

    id: str
    label: str
    similarity: float


class PredictionOut(BaseModel):
    """The result for one image. When ``error`` is set (the image couldn't be read), the other
    fields are empty: ``label``, ``top_label``, ``confidence`` and ``similarity`` are null,
    ``scores`` and ``labels`` empty, and ``rejected`` false."""

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "file": "new.jpg", "label": "Beagle", "labels": ["Beagle"], "top_label": "Beagle",
        "scores": {"Beagle": 0.91, "Basset_Hound": 0.09}, "confidence": 0.91, "similarity": 0.83, "rejected": False,
        "evidence": [], "error": None, "revision": 12}]})

    file: str | None = None  # the uploaded file's name or URL (not given for inbox suggestions)
    label: str | None  # None when rejected as unknown, or on error
    labels: list[str]  # every class the image matches (multi-label), ``label`` first unless rejected
    top_label: str | None  # the most probable class, even if rejected (None on error)
    scores: dict[str, float]  # probability per class, highest first
    confidence: float | None  # None on error
    similarity: float | None  # None on error
    rejected: bool
    evidence: list[Evidence]  # the most similar labelled examples, when asked for (?evidence=N)
    error: str | None
    revision: int | None = None  # the task version that made the prediction


class InboxEntry(InboxItemOut):
    """An inbox image with the model's suggestion (absent while the task has no classes)."""

    prediction: PredictionOut | None = None
    margin: float | None = None  # top probability minus the second: small means unsure


class InboxPage(BaseModel):
    """GET .../inbox: ``items`` is the page starting at ``offset`` of ``total``, in the sort asked for."""

    total: int
    offset: int
    items: list[InboxEntry]


class InboxAdded(BaseModel):
    """POST .../inbox. Images are deduplicated by content: ``added`` lists the images new to the
    inbox, ``unchanged`` those waiting there already."""

    added: list[InboxItemOut]
    unchanged: list[InboxItemOut]
    errors: list[FileError]
    task: TaskDetail


class DuplicatePair(BaseModel):
    """Two examples whose embeddings are nearly the same."""

    a: str
    b: str
    similarity: float
    labels: list[str]
    sources: list[str]  # the two images' file names, as added
    same_label: bool


class ClassMetrics(BaseModel):
    """Per-class evaluation results."""

    support: int
    recall: float | None
    precision: float | None


class HeldOutPrediction(BaseModel):
    """An example's prediction by a classifier that didn't see it."""

    id: str
    source: str  # the image's file name, as added
    true: str
    pred: str
    confidence: float
    similarity: float
    correct: bool


class ReliabilityBin(BaseModel):
    """Predictions with about this confidence, and how often they were right."""

    confidence: float
    accuracy: float
    count: int


class Calibration(BaseModel):
    """How well confidence matches accuracy, and the temperature that would make it match."""

    temperature: float  # the setting to use (absolute)
    ece: float  # expected calibration error now
    ece_calibrated: float  # ... with ``temperature``
    temperature_helps: bool  # whether ``temperature`` lowers the error enough to be worth setting
    reliability: list[ReliabilityBin]
    reliability_calibrated: list[ReliabilityBin]


class EvalReport(BaseModel):
    """Cross-validation report."""

    revision: int  # of the task when evaluated
    method: str
    n_scored: int
    n_examples: int
    accuracy: float | None
    macro_f1: float | None
    top_k_accuracy: dict[str, float]  # "2", "3", "5" -> accuracy counting the top k guesses
    classes: list[str]
    confusion: list[list[int]]  # rows: true class, columns: predicted
    per_class: dict[str, ClassMetrics]
    mistakes: list[HeldOutPrediction]  # most confident first
    predictions: list[HeldOutPrediction]  # every scored example, in task order
    suggested_reject_below: float | None  # keeps 95% of correct predictions
    suggested_class_thresholds: dict[str, float]  # the same per class, for classes with 5+ correct
    calibration: Calibration | None  # None with fewer than 50 scored examples
    warnings: list[str]  # what makes the numbers misleading, such as a task with one class
    # How it was made, to compare or reproduce it (missing from reports made by older versions).
    embedder: str | None = None  # spec
    embedder_label: str | None = None  # the preset's friendly name, if it is one
    classifier: str | None = None
    classifier_params: dict[str, Any] = {}
    folds: int | None = None  # folds used (the number of examples for leave-one-out)
    finished_at: str | None = None


class EvalHeadline(BaseModel):
    """One evaluation in a task's history: how well, and how it was made."""

    at: str
    revision: int | None
    method: str | None
    accuracy: float | None
    macro_f1: float | None
    n_scored: int | None
    n_examples: int | None
    embedder: str | None = None
    embedder_label: str | None = None
    classifier: str | None = None
    classifier_params: dict[str, Any] = {}
    folds: int | None = None


class CompareResult(BaseModel):
    """One embedder's cross-validation on the task (or why it couldn't be used)."""

    embedder: str
    accuracy: float | None = None
    macro_f1: float | None = None
    top_k_accuracy: dict[str, float] = {}
    n_scored: int = 0
    seconds: float | None = None  # embedding (cached images are fast) and evaluation
    method: str | None = None
    error: str | None = None


class CompareReport(BaseModel):
    """Several embedders evaluated on the same labelled examples."""

    revision: int
    current: str  # the task's embedder
    n_examples: int
    results: list[CompareResult]  # in the order asked for
    best: str | None  # the most accurate embedder


class EvaluationOut(BaseModel):
    """GET .../evaluation: the task's last evaluation and comparison, kept across restarts. Each
    has the ``revision`` it was made at: if that isn't the task's, the task changed since."""

    revision: int  # the task's, now
    report: EvalReport | None  # the last evaluation's report (None if never, or only a headline was kept)
    history: list[EvalHeadline]  # the last 20 evaluations, newest first
    comparison: CompareReport | None  # the last comparison of embedders


InboxSort = Literal["uncertain", "confident", "novel", "added"]  # GET .../inbox's orders
JobStatus = Literal["running", "cancelling", "done", "failed", "cancelled"]


class JobOut(BaseModel):
    """A background job: poll it while ``status`` is running or cancelling (the response says how
    soon in Retry-After)."""

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "id": "3f2a9c01d4e5", "task": "pets", "kind": "evaluate", "status": "running", "stage": "embedding",
        "done": 120, "total": 400, "result": None, "error": None, "problem": None, "expired": False}]})

    id: str
    task: str
    kind: str
    status: JobStatus
    stage: str
    done: int
    total: int
    result: EvalReport | CompareReport | None
    error: str | None  # why it failed, for people
    problem: Problem | None = None  # why it failed, with its stable ``code``
    expired: bool = False  # finished long enough ago that ``result`` is no longer kept


# ---- request bodies -----------------------------------------------------
class _Body(BaseModel):
    """Request bodies refuse unknown fields, so a misspelt setting is an error, not a no-op."""

    model_config = ConfigDict(extra="forbid")


class Login(_Body):
    """Body of POST /api/login."""

    token: str


def _classifier(v: str | None) -> str | None:
    if v is not None and v not in CLASSIFIERS:
        raise ValueError(f"classifier must be one of {', '.join(sorted(CLASSIFIERS))}; got {v!r}")
    return v


Similarity = Annotated[float, Field(ge=-1, le=1)]
CLEARABLE = ("reject_below", "reject_below_zero_shot", "temperature")  # settings null clears
CLEAR_FLAGS = {"reject_below": "clear_reject", "reject_below_zero_shot": "clear_reject_zero_shot",
               "temperature": "clear_temperature"}  # the deprecated fields that clear them


class TaskCreate(_Body):
    """Body of POST /api/tasks."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"name": "pets", "embedder": "openclip:PE-Core-B-16"}]})

    name: str
    embedder: str | None = None  # default: the server's default model
    classifier: str = "gda"  # one of GET /api/models' classifiers

    _check_classifier = field_validator("classifier")(_classifier)


class TaskSettings(_Body):
    """Body of PATCH /api/tasks/{name} (JSON Merge Patch): omitted fields are left unchanged, and
    null clears ``reject_below``, ``reject_below_zero_shot`` or ``temperature``."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"classifier": "knn", "reject_below": 0.6},
                                                              {"temperature": None}]})

    embedder: str | None = None
    classifier: str | None = None
    classifier_params: dict[str, Any] | None = None
    text_weight: float | None = Field(None, ge=0, le=SETTING_MAX["text_weight"])
    reject_below: Similarity | None = None
    clear_reject: bool = Field(False, json_schema_extra={"deprecated": True})  # send reject_below: null instead
    reject_below_zero_shot: Similarity | None = None
    clear_reject_zero_shot: bool = Field(False, json_schema_extra={"deprecated": True})  # send ..._zero_shot: null
    flip: bool | None = None
    crop_search: Literal["auto", "off", "combined", "best"] | None = None
    names_as_text: bool | None = None
    temperature: float | None = Field(None, ge=0.01, le=100)  # 1 means none
    clear_temperature: bool = Field(False, json_schema_extra={"deprecated": True})  # send temperature: null instead

    _check_classifier = field_validator("classifier")(_classifier)


class Rename(_Body):
    """Body of POST .../rename."""

    name: str


class Duplicate(_Body):
    """Body of POST .../duplicate."""

    name: str
    examples: bool = True  # copy the examples (else only settings and classes)
    inbox: bool = False


class ClassBody(_Body):
    """Body of POST .../classes. A description holds at most ``MAX_PROMPTS`` prompts (lines)."""

    name: str
    description: str | None = Field(None, max_length=MAX_DESCRIPTION)  # null or left out: an existing class's stays
    new_class: bool = False  # create it even if its name is close to an existing class's (else 422)


class ClassPatch(_Body):
    """Body of PATCH .../classes/{label}: rename and/or set the description."""

    name: str | None = None
    description: str | None = Field(None, max_length=MAX_DESCRIPTION)


class Describe(_Body):
    """Body of POST .../describe."""

    template: str = Field("a photo of a {}", max_length=MAX_DESCRIPTION)
    overwrite: bool = False


class ClassThresholds(_Body):
    """Body of PUT .../class-thresholds."""

    thresholds: dict[str, Similarity | None] = Field(min_length=1)  # class -> similarity, or null for the task's


class Urls(_Body):
    """Body of POST .../predict/urls."""

    urls: list[str] = Field(min_length=1, max_length=MAX_URLS)


NEW_CLASS = Field(False, description="Create the class even if its name is close to an existing class's (which "
                                      "is otherwise refused as a likely typo, 422 CLASS_NAME_NEAR_MISS)")


class LabelledUrls(Urls):
    """Body of POST .../examples/urls."""

    label: str
    new_class: bool = NEW_CLASS


class ExampleEdit(_Body):
    """Body of PATCH .../examples/{eid}: any of a new label, tags (replacing them) and a note."""

    label: str | None = None
    new_class: bool = NEW_CLASS
    tags: list[str] | None = None
    note: str | None = Field(None, max_length=MAX_NOTE)


class RegionEdit(_Body):
    """Body of PUT .../examples/{eid}/region: the part of the image that tells its class."""

    region: list[float] = Field(min_length=4, max_length=4, description=(
        "[left, top, right, bottom] as shares (0 to 1) of the image's width and height; for audio, "
        "of its spectrogram's"))


class ExampleIds(_Body):
    """Body of POST .../examples/delete."""

    ids: list[str] = Field(min_length=1)


class BulkEdit(ExampleIds):
    """Body of PATCH .../examples: a new label and/or tags to add or remove."""

    label: str | None = None
    new_class: bool = NEW_CLASS
    add_tags: list[str] = Field(default_factory=list)
    remove_tags: list[str] = Field(default_factory=list)


class InboxLabels(_Body):
    """Body of POST .../inbox/accept: the class for each inbox image to label."""

    labels: dict[str, str] = Field(min_length=1)
    new_class: bool = NEW_CLASS


class AcceptConfident(_Body):
    """Body of POST .../inbox/accept-confident."""

    min_confidence: float = Field(ge=0, le=1)
    ids: list[str] | None = None  # only these inbox images (default: all)


class Compare(_Body):
    """Body of POST .../compare/jobs."""

    embedders: list[str]
    folds: int | None = Field(None, ge=2)  # default: as POST .../evaluate chooses
