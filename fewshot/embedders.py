"""Image or audio (and optionally text) embedders.

Every embedder returns L2-normalised float32 vectors so downstream classifiers
can use dot products as cosine similarity. Embedders are identified by a spec
string of the form ``<backend>:<model>[@<pretrained>]``:

    openclip:PE-Core-B-16@meta
    timm:vit_small_patch14_dinov2.lvd142m
    clap:laion/larger_clap_general  (audio; see fewshot.audio)
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from .exceptions import ModelLoading

# torch is imported inside functions so that importing this module (for PRESETS)
# stays fast for the CLI.
if TYPE_CHECKING:
    import torch

Vectors = npt.NDArray[np.float32]  # L2-normalised embeddings, one per row
GROW_AFTER = 20  # batches that must fit before a batch size halved by an out-of-memory error doubles


@dataclass(frozen=True)
class EmbedderInfo:
    """Description of an embedder preset for display in the UI and CLI."""

    spec: str
    label: str
    supports_text: bool
    notes: str
    media: str = "image"  # what a task with this embedder holds: "image" or "audio"


# Presets shown in the UI/CLI. Any valid spec string also works. The notes say what each model
# takes and needs, not how it scores: `fewshot compare` measures that on a task's own examples.
PRESETS: list[EmbedderInfo] = [
    EmbedderInfo(
        "openclip:PE-Core-B-16@meta",
        "PE Core B/16 (Meta)",
        True,
        "Default. Supports text descriptions.",
    ),
    EmbedderInfo(
        "openclip:PE-Core-L-14-336@meta",
        "PE Core L/14, 336 px (Meta)",
        True,
        "Large. Supports text descriptions.",
    ),
    EmbedderInfo(
        "openclip:ViT-B-16-SigLIP2-256@webli",
        "SigLIP 2 B/16, 256 px (WebLI)",
        True,
        "Reads descriptions in many languages. Needs `pip install transformers`.",
    ),
    EmbedderInfo(
        "openclip:ViT-B-32@laion2b_s34b_b79k",
        "CLIP ViT-B/32 (LAION-2B)",
        True,
        "Smallest download. Supports text descriptions.",
    ),
    EmbedderInfo(
        "timm:vit_small_patch14_dinov2.lvd142m",
        "DINOv2 ViT-S/14",
        False,
        "Image-only, small.",
    ),
    EmbedderInfo(
        "timm:vit_large_patch14_dinov2.lvd142m",
        "DINOv2 ViT-L/14",
        False,
        "Image-only, large.",
    ),
    EmbedderInfo(
        "clap:laion/larger_clap_general",
        "CLAP (LAION, general audio)",
        True,
        "Audio: sounds, animals, machines, music. Supports text descriptions.",
        "audio",
    ),
    EmbedderInfo(
        "whisper:openai/whisper-small",
        "Whisper small encoder (OpenAI)",
        False,
        "Audio: spoken words and voices. No text descriptions.",
        "audio",
    ),
]

DEFAULT_SPEC = PRESETS[0].spec


def preset_label(spec: str) -> str | None:
    """The friendly name of preset ``spec`` (e.g. "PE Core B/16 (Meta)"), or None for another spec."""
    return next((p.label for p in PRESETS if p.spec == spec), None)


def check_device(device: str, name: str = "FEWSHOT_DEVICE") -> str:
    """``device`` (e.g. ``cpu``, ``cuda:1``, ``mps``) if it is a torch device this machine has;
    else ``ValueError`` saying why, naming the setting it came from (``name``)."""
    import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

    try:
        dev = torch.device(device)
    except RuntimeError as e:
        raise ValueError(f"{name}={device!r} is not a torch device: {e}") from None
    # Checked now, so a missing device fails with a clear message rather than inside a model load.
    if dev.type == "cuda" and (dev.index or 0) >= torch.cuda.device_count():
        raise ValueError(f"{name}={device!r}: this machine has {torch.cuda.device_count()} CUDA devices")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError(f"{name}={device!r}: Apple's GPU (MPS) is not available here")
    return device


def _device() -> str:
    """``$FEWSHOT_DEVICE`` if set (e.g. ``cpu``, ``cuda:1``, ``mps``), else CUDA, then Apple's GPU
    (MPS), then the CPU, whichever is available first."""
    import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

    if forced := os.environ.get("FEWSHOT_DEVICE", "").strip():
        return check_device(forced)
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _autocast(device: str) -> AbstractContextManager[Any]:
    """Half-precision autocast on CUDA; a no-op context on other devices."""
    if not device.startswith("cuda"):
        return contextlib.nullcontext()
    import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

    return torch.autocast("cuda", dtype=torch.float16)


def _is_oom(e: BaseException) -> bool:
    """Whether ``e`` is the device running out of memory: CUDA's own error, or a RuntimeError
    from MPS ("out of memory") or the CPU's allocator ("can't allocate memory")."""
    import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

    return isinstance(e, torch.cuda.OutOfMemoryError) or (
        isinstance(e, RuntimeError) and any(m in str(e).lower() for m in ("out of memory", "can't allocate memory")))


def _l2(x: torch.Tensor) -> Vectors:
    x = x.float()
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    out: Vectors = x.cpu().numpy().astype(np.float32)
    return out


class Embedder(ABC):
    """Base class: batches images/texts and returns L2-normalised float32 rows."""

    spec: str
    media: str = "image"  # what it embeds: "image", or "audio" (``fewshot.audio.AudioEmbedder``)
    supports_text: bool = False
    # Text hook: embedders that set ``supports_text`` provide this; ``embed_texts`` checks the flag first.
    _embed_text_batch: Callable[[list[str]], Vectors]
    batch_size: int = 64
    # For a registered embedder: a name for its weights in the embedding cache, changed whenever the
    # model changes. None (the default) uses a fingerprint of the model's output instead.
    cache_version: str | None = None

    def __init__(self) -> None:
        # Models are shared across API request threads; serialise GPU use. The lock is taken per batch
        # and only around the forward pass, so one long job doesn't hold off other requests.
        self._lock = threading.Lock()
        self.users = 0  # embed calls in progress; a model in use is never unloaded
        self._full_batch: int | None = None  # batch_size before out-of-memory halving
        self._good_batches = 0  # batches that fitted since the last halving

    @contextlib.contextmanager
    def _in_use(self) -> Iterator[None]:
        with _load_lock:
            self.users += 1
        try:
            yield
        finally:
            with _load_lock:
                self.users -= 1
                evicted = _evict_locked() if not self.users else []
            if evicted:  # models loaded meanwhile went over the limit only because this one was busy
                _free_gpu_memory()

    @abstractmethod
    def _embed_image_batch(self, images: Sequence[Image.Image]) -> Vectors: ...

    @property
    @abstractmethod
    def dim(self) -> int:
        """Length of each embedding vector."""

    @property
    def _name(self) -> str:
        """The embedder in messages: its ``spec`` (which ``register_embedder`` sets, if the
        subclass didn't), else its class name."""
        return getattr(self, "spec", None) or type(self).__name__

    def _prepare_images(self, images: list[Image.Image]) -> Any:
        """CPU-side preprocessing of one batch, run without holding the model lock.

        The default passes the images through to ``_embed_image_batch`` unchanged.
        """
        return images

    def _embed_prepared(self, batch: Any) -> Vectors:
        """Embed one ``_prepare_images`` result; runs under the model lock."""
        return self._embed_image_batch(batch)

    def embed_images(self, images: Sequence[Image.Image]) -> Vectors:
        """Embed images (converted to RGB) in batches of ``batch_size``; returns an ``(n, dim)`` array.

        Raises ``ValueError`` if the model returns the wrong shape or non-finite values; rows that
        aren't unit length are normalised.
        """
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)

        out: list[Vectors] = []
        i = 0
        with self._in_use():
            while i < len(images):
                batch = [im.convert("RGB") for im in images[i : i + self.batch_size]]
                out.append(self._embed_halving(self._prepare_images(batch), len(batch), self._embed_prepared))
                i += len(batch)
        return np.concatenate(out)

    def _embed_halving(self, batch: Any, n: int, forward: Callable[[Any], Vectors]) -> Vectors:
        """Run ``forward`` (under the model lock) on a batch of ``n`` prepared images or texts. If
        the GPU runs out of memory, free what it can, halve ``batch_size`` for the rest of this
        embedder's life, and run the batch in halves."""
        import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

        try:
            with self._lock, torch.inference_mode():
                vecs = self._checked(forward(batch), n)
                self._fitted_batch()
            return vecs
        except Exception as e:  # pylint: disable=broad-exception-caught  # only OOM is handled; re-raised
            if n == 1 or not _is_oom(e):
                raise
        # Retry only here, outside the except block: inside it, the exception's traceback would keep
        # the failed forward pass's tensors alive, so freeing memory couldn't help the retry.
        _free_gpu_memory()
        half = n // 2
        with self._lock:  # like ``_fitted_batch``: another job's update mustn't interleave
            self._full_batch = self._full_batch or self.batch_size
            self._good_batches = 0
            self.batch_size = max(1, min(self.batch_size, half))
        return np.concatenate([self._embed_halving(batch[:half], half, forward),
                               self._embed_halving(batch[half:], n - half, forward)])

    def _fitted_batch(self) -> None:
        """Count a batch that fitted; after ``GROW_AFTER`` in a row, double a halved ``batch_size``
        again (up to its original size), since an out-of-memory error may have been caused by
        another job that has finished since. Called holding the model lock."""
        if self._full_batch is None or self.batch_size >= self._full_batch:
            return
        self._good_batches += 1
        if self._good_batches >= GROW_AFTER:
            self.batch_size = min(self._full_batch, self.batch_size * 2)
            self._good_batches = 0

    def embed_texts(self, texts: Sequence[str]) -> Vectors:
        """Embed texts into the image embedding space, ``batch_size`` at a time; raises
        NotImplementedError if unsupported."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if not self.supports_text:
            raise NotImplementedError(f"{self._name} does not support text embeddings")
        texts = list(texts)
        out = []
        i = 0
        with self._in_use():
            while i < len(texts):  # in batches, like images, so a long prompt ensemble fits in memory
                batch = texts[i : i + self.batch_size]
                out.append(self._embed_halving(batch, len(batch), self._embed_text_batch))
                i += len(batch)
        return np.concatenate(out)

    def probe(self) -> Vectors:
        """The embedding of a fixed input (an image here; a sound for an audio embedder), which
        fingerprints the model (see ``cache_namespace``)."""
        return self.embed_images([_probe_image()])

    def _checked(self, vecs: Any, n: int) -> Vectors:
        """``vecs`` as ``(n, dim)`` float32 unit rows; ``ValueError`` names the embedder if it can't be."""
        v = np.asarray(vecs, dtype=np.float32)
        if v.shape != (n, self.dim):
            raise ValueError(f"Embedder {self._name!r} returned shape {v.shape}, expected {(n, self.dim)}")
        if not np.isfinite(v).all():
            raise ValueError(f"Embedder {self._name!r} returned NaN or infinite values")
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        if not np.allclose(norms, 1.0, atol=1e-3):
            v = v / np.maximum(norms, 1e-12)
        return v


class OpenCLIPEmbedder(Embedder):
    """OpenCLIP image/text model; image and text vectors share one space."""

    supports_text = True

    def __init__(self, spec: str, model_name: str, pretrained: str | None) -> None:
        super().__init__()
        import open_clip  # pylint: disable=import-outside-toplevel  # lazy: heavy import, keeps CLI startup fast

        self.spec = spec
        self.device = _device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        dim = getattr(self.model.visual, "output_dim", None)
        if dim is None:  # e.g. SigLIP's timm vision tower: measure it on a blank image
            import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

            with torch.inference_mode():
                dim = self._embed_image_batch([Image.new("RGB", (32, 32))]).shape[1]
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        return self._dim

    def _prepare_images(self, images: list[Image.Image]) -> torch.Tensor:
        import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

        return torch.stack([self.preprocess(im) for im in images])

    def _embed_prepared(self, batch: torch.Tensor) -> Vectors:
        with _autocast(self.device):
            return _l2(self.model.encode_image(batch.to(self.device)))

    def _embed_image_batch(self, images: Sequence[Image.Image]) -> Vectors:
        return self._embed_prepared(self._prepare_images(list(images)))

    def _embed_text_batch(self, texts: list[str]) -> Vectors:
        tok = self.tokenizer(texts).to(self.device)
        with _autocast(self.device):
            return _l2(self.model.encode_text(tok))


class TimmEmbedder(Embedder):
    """Image-only timm backbone (e.g. DINOv2) with its classifier head removed."""

    def __init__(self, spec: str, model_name: str) -> None:
        super().__init__()
        import timm  # pylint: disable=import-outside-toplevel  # lazy: heavy import, keeps CLI startup fast

        self.spec = spec
        self.device = _device()
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0).to(self.device).eval()
        cfg = timm.data.resolve_data_config({}, model=self.model)
        self.preprocess = timm.data.create_transform(**cfg)
        self._dim = int(self.model.num_features)

    @property
    def dim(self) -> int:
        return self._dim

    def _prepare_images(self, images: list[Image.Image]) -> torch.Tensor:
        import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

        return torch.stack([self.preprocess(im) for im in images])

    def _embed_prepared(self, batch: torch.Tensor) -> Vectors:
        with _autocast(self.device):
            return _l2(self.model(batch.to(self.device)))

    def _embed_image_batch(self, images: Sequence[Image.Image]) -> Vectors:
        return self._embed_prepared(self._prepare_images(list(images)))


_loaded: dict[str, Embedder] = {}  # in least- to most-recently used order
LOAD_WAIT = 5.0  # seconds a server request waits for other requests' work (see ``bounded_waits``) before giving up
FAILED_LOAD_KEPT = 30.0  # seconds a failed load is remembered, so requests for it fail at once
_load_lock = threading.Lock()  # guards the dicts here; never held while a model loads
_spec_locks: dict[str, _Loading] = {}  # spec -> its load, while one is under way or awaited
_failed: dict[str, tuple[float, str]] = {}  # spec -> when its load last failed, and why (see get_embedder)
_waiting = threading.local()  # .check: see ``cancellable``
_registered: set[str] = set()  # specs whose embedder came from register_embedder
_held: dict[str, int] = {}  # spec -> operations in progress that may embed with it (see ``hold``)
_namespaces: dict[str, str] = {}  # registered spec -> its cache namespace, once computed
_reporter: list[Callable[[str], None]] = []  # who is told about loads and downloads (see ``report_loading``)


def max_models() -> int:
    """Most built-in models kept loaded at once (``$FEWSHOT_MAX_MODELS``, default 2); loading
    another unloads the least recently used. Registered embedders don't count and stay loaded."""
    raw = os.environ.get("FEWSHOT_MAX_MODELS", "2")
    try:
        return max(1, int(raw))
    except ValueError:
        raise ValueError(f"FEWSHOT_MAX_MODELS must be a whole number, got {raw!r}") from None


def _probe_image() -> Image.Image:
    """A fixed, deterministic image used to fingerprint a model."""
    a = np.indices((32, 32)).sum(0) * 4
    return Image.fromarray(np.stack([a, a[::-1], a.T], -1).astype(np.uint8))


def _fingerprint(emb: Embedder) -> str:
    v = emb.probe()
    return hashlib.sha256(np.round(v, 4).astype(np.float32).tobytes()).hexdigest()[:12]


def cache_namespace(spec: str) -> str:
    """The name under which embeddings for ``spec`` are cached.

    A built-in spec names its weights, so it is its own namespace. A registered embedder can be
    replaced under the same spec, so its namespace adds its ``cache_version`` or, by default, a
    fingerprint of its output on a fixed image: a new model never gets the old one's vectors, and
    the same model gets them back in a later process.

    Neither names the library versions or the device. A change to how images are turned into
    pixels is marked per image instead (see ``images.conversion_key``), re-embedding only the
    images it changes. Half precision on CUDA and full precision on the CPU agree to a cosine of
    0.99996 or more (PE Core B/16, 96 DTD images; similarities differ by at most 0.002), so they
    share vectors; versioning the namespace by device or by open_clip and timm releases would
    re-embed every image after each switch or upgrade for differences no prediction shows.
    """
    with _load_lock:
        emb = _loaded.get(spec) if spec in _registered else None
        ns = _namespaces.get(spec)
    if emb is None:
        return spec
    if ns is None:
        ns = f"{spec}#{emb.cache_version or _fingerprint(emb)}"
        with _load_lock:
            if _loaded.get(spec) is emb:
                _namespaces[spec] = ns
    return ns


@dataclass(eq=False)
class _Loading:
    """A load of one model: the lock its loader holds, and how many threads want it."""

    lock: threading.Lock
    users: int = 0


@contextlib.contextmanager
def cancellable(check: Callable[[], None]) -> Iterator[None]:
    """While the block runs, a wait in this thread for another thread's work (a model it is
    loading, say) calls ``check()`` every tenth of a second, and lasts until that work ends (even
    in a ``bounded_waits`` block) unless ``check`` raises: a background job, which nobody waits
    on, gives up when cancelled."""
    before = getattr(_waiting, "check", None)
    _waiting.check = check
    try:
        yield
    finally:
        _waiting.check = before


def _failure(spec: str) -> ValueError | None:
    """The error of a load of ``spec`` that failed less than ``FAILED_LOAD_KEPT`` seconds ago, if
    any (call holding ``_load_lock``)."""
    failed = _failed.get(spec)
    return ValueError(failed[1]) if failed and time.monotonic() - failed[0] < FAILED_LOAD_KEPT else None


@contextlib.contextmanager
def bounded_waits() -> Iterator[None]:
    """Within the block (a server request's work, see ``Server.run``), this thread's waits for
    other requests' work (see ``wait_for_other``) last ``LOAD_WAIT`` seconds in all, not each, then
    raise ``ModelLoading``: a slow download doesn't take every worker thread with it, and a request
    queued behind another that is waiting for a model gives up when the model would have made it
    give up. Outside any (the Python library, the CLI, ``watch``), they last until the work ends. A
    block inside another shares its budget."""
    if getattr(_waiting, "left", None) is not None:
        yield
        return
    _waiting.left = LOAD_WAIT
    try:
        yield
    finally:
        _waiting.left = None


def wait_for_other(ready: Callable[[float], bool], busy: str) -> None:
    """Wait for another thread's work: ``ready(timeout)`` waits up to ``timeout`` seconds and says
    whether it ended (a lock taken, say). In a ``bounded_waits`` block (a server request), waits
    at most what is left of its ``LOAD_WAIT`` seconds, then raises ``ModelLoading(busy)``; in a
    ``cancellable`` block, until the work ends unless the check raises; otherwise until it ends."""
    check: Callable[[], None] | None = getattr(_waiting, "check", None)
    if check is not None:
        while not ready(0.1):
            check()
        return
    left: float | None = getattr(_waiting, "left", None)
    if left is None:  # not a server request: nothing would try again, so wait as long as it takes
        while not ready(LOAD_WAIT):
            pass
        return
    start = time.monotonic()
    done = ready(max(0.0, left))
    _waiting.left = max(0.0, left - (time.monotonic() - start))
    if not done:
        raise ModelLoading(busy)


def _wait_for(load: _Loading, spec: str) -> None:
    """Take ``load.lock``, waiting for the thread loading ``spec`` as ``wait_for_other`` does."""
    wait_for_other(lambda timeout: load.lock.acquire(timeout=timeout),
                   f"Model {spec!r} is still loading (for another request); try again shortly")


def get_embedder(spec: str = DEFAULT_SPEC) -> Embedder:
    """Load (once per process) and return the embedder for ``spec``.

    Loading one model (which may mean downloading it) doesn't block requests for other models. A
    request for a model another thread is loading waits for that load as ``wait_for_other`` does:
    until it ends, but in a server request for ``LOAD_WAIT`` seconds at most (then
    ``ModelLoading``), so a slow download doesn't take every worker thread with it. Raises
    ``ValueError`` with a short reason if the model can't be loaded (a bad spec, no network, a
    model that doesn't exist); that is remembered for ``FAILED_LOAD_KEPT`` seconds, so the
    requests queued behind a failing load, and those right after, fail with it at once instead
    of each trying again.
    """
    with _load_lock:
        if spec in _loaded:
            _loaded[spec] = emb = _loaded.pop(spec)  # now most recently used
            return emb
        if failed := _failure(spec):
            raise failed
        load = _spec_locks.setdefault(spec, _Loading(threading.Lock()))
        load.users += 1
    try:
        if not load.lock.acquire(blocking=False):
            _wait_for(load, spec)
        try:
            return _load(spec)
        finally:
            load.lock.release()
    finally:
        with _load_lock:
            load.users -= 1
            if not load.users:  # loaded (later requests don't come here), or failed: forget it
                del _spec_locks[spec]


def _load(spec: str) -> Embedder:
    """Load ``spec``'s model for ``get_embedder``, holding its load's lock: unless another thread
    did meanwhile, or failed to lately."""
    with _load_lock:
        if spec in _loaded:  # another thread loaded it while we waited
            return _loaded[spec]
        if failed := _failure(spec):  # ... or failed to
            raise failed
    gpu = _device() != "cpu"  # a bad FEWSHOT_DEVICE is reported as such, not as a model that couldn't load
    # Room for it first (idle models only), so a GPU that fits one model can switch models; on the
    # CPU memory is rarely what runs out, so no model that may be wanted is unloaded there while
    # this load takes minutes or fails. (A spec that failed lately was refused above; one that
    # failed longer ago, say for want of memory while another model was busy, gets its room.)
    with _load_lock:
        evicted = _evict_locked(room=1) if gpu else []
    if evicted:
        _free_gpu_memory()
    try:
        emb = _build(spec)
    # Model loaders (open_clip, timm, hub downloads) raise many unrelated exception types.
    except Exception as e:  # pylint: disable=broad-exception-caught
        msg = str(e).split(". Available:", maxsplit=1)[0]  # open_clip appends every known model name
        error = f"Could not load embedder {spec!r}: {msg[:300]}"
        with _load_lock:
            now = time.monotonic()
            for old in [s for s, (when, _) in _failed.items() if now - when >= FAILED_LOAD_KEPT]:
                del _failed[old]
            _failed[spec] = now, error
        raise ValueError(error) from e
    with _load_lock:
        if spec in _loaded:  # registered while we were loading: the registration wins
            return _loaded[spec]
        _loaded[spec] = emb
        _failed.pop(spec, None)
        evicted = _evict_locked(keep=spec)
    if evicted:
        _free_gpu_memory()
    return emb


@contextlib.contextmanager
def hold(spec: str) -> Iterator[None]:
    """Keep ``spec``'s model loaded (if it is, or once it is) until the block ends.

    ``Embedder.users`` only counts calls into the model, so an operation that embeds batch by
    batch, decoding images or reading files in between, would leave it idle between calls; held
    for the whole operation (embedding a task, predicting, evaluating), the model can't be
    unloaded for another one halfway and loaded again for the next batch. Doesn't load anything.
    When the last hold ends, models over the limit (kept only because this one was held) go."""
    with _load_lock:
        _held[spec] = _held.get(spec, 0) + 1
    try:
        yield
    finally:
        evicted: list[str] = []
        with _load_lock:
            _held[spec] -= 1
            if not _held[spec]:
                del _held[spec]
                evicted = _evict_locked()
        if evicted:
            _free_gpu_memory()


def _build(spec: str) -> Embedder:
    backend, _, rest = spec.partition(":")
    if not rest:
        raise ValueError(f"Bad embedder spec {spec!r}; expected '<backend>:<model>'")
    if backend == "openclip":
        model, _, pretrained = rest.partition("@")
        if not pretrained:  # open_clip would quietly build the model with random weights
            raise ValueError(f"{spec!r} names no pretrained weights; add them as 'openclip:{model}@<pretrained>'")
        return _reported(spec, lambda: OpenCLIPEmbedder(spec, model, pretrained))
    if backend == "timm":
        return _reported(spec, lambda: TimmEmbedder(spec, rest))
    if backend in AUDIO_BACKENDS:
        audio = importlib.import_module("fewshot.audio")  # by name: it imports this module, and loads PyAV
        kind = {"clap": audio.ClapEmbedder, "whisper": audio.WhisperEmbedder}[backend]
        return _reported(spec, lambda: kind(spec, rest))
    raise ValueError(f"Unknown embedder backend {backend!r} "
                     "(use 'openclip' or 'timm', or 'clap' or 'whisper' for audio)")


def report_loading(reporter: Callable[[str], None] | None) -> None:
    """Have ``reporter(message)`` told when a built-in model starts loading, and when its weights
    have to be downloaded (``None``: stop). While one is set, a model is first loaded from the
    Hugging Face cache without contacting the Hub (no request, no warning about it), and downloaded
    only if that fails; this flips huggingface_hub's offline switch for the whole process meanwhile,
    so set a reporter only in a program that loads one model at a time, such as the CLI."""
    _reporter[:] = [reporter] if reporter else []


def _reported(spec: str, make: Callable[[], Embedder]) -> Embedder:
    """``make()``, telling the reporter (if any) about it: see ``report_loading``."""
    if not _reporter:
        return make()
    import huggingface_hub.constants as hub  # pylint: disable=import-outside-toplevel  # comes with open_clip and timm

    report = _reporter[0]
    report(f"Loading {spec} on {_device()}...")
    offline = hub.HF_HUB_OFFLINE
    hub.HF_HUB_OFFLINE = True  # from the cache only
    try:
        return make()
    except Exception as e:  # pylint: disable=broad-exception-caught  # whatever the loader raises
        if not _not_downloaded(e):
            raise
        if offline:
            raise ValueError("it isn't downloaded, and HF_HUB_OFFLINE=1 is set (unset it to download it)") from e
    finally:
        hub.HF_HUB_OFFLINE = offline
    report(f"Downloading {spec} from the Hugging Face Hub to {hub.HF_HUB_CACHE}...")
    return make()


def _not_downloaded(e: BaseException | None) -> bool:
    """Whether ``e`` (or an error that led to it) says that weights aren't in the Hugging Face cache."""
    from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled  # pylint: disable=import-outside-toplevel

    while e is not None:
        if isinstance(e, (LocalEntryNotFoundError, OfflineModeIsEnabled)):
            return True
        e = e.__cause__ or e.__context__
    return False


def _evict_locked(keep: str | None = None, room: int = 0) -> list[str]:
    """Drop least recently used built-in models beyond ``max_models()`` (less ``room``, kept for
    models about to load); returns their specs.

    A model in use (embedding right now, or held by an operation, see ``hold``) is skipped, so a
    later request can't load a second copy of it while the first still holds its memory; the limit
    may be exceeded until it is free.
    """
    built_in = [s for s in _loaded if s not in _registered]
    idle = [s for s in built_in  # never the model just loaded
            if _loaded[s].users == 0 and not _held.get(s) and s != keep]
    gone = idle[: max(0, len(built_in) + room - max_models())]
    for spec in gone:
        del _loaded[spec]
    return gone


def _free_gpu_memory() -> None:
    """Return unloaded models' GPU memory to the driver (a model still in use is freed after its job)."""
    import gc  # pylint: disable=import-outside-toplevel  # only needed when a model is unloaded

    import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def loaded_embedders() -> list[str]:
    """Specs of the embedders currently loaded, least recently used first."""
    with _load_lock:
        return list(_loaded)


def check_embedder(spec: str) -> None:
    """Load the embedder for ``spec`` now, raising ``ValueError`` with a short reason if it can't be.

    Used where a spec is chosen (task create and settings) so a bad one fails there, not at
    predict time. A preset may be downloaded on first use.
    """
    if not spec.strip():
        raise ValueError("Embedder spec is empty")
    get_embedder(spec)


def register_embedder(spec: str, embedder: Embedder) -> None:
    """Make ``get_embedder(spec)`` return ``embedder``, replacing any embedder loaded under ``spec``.

    Use this to plug in your own ``Embedder`` subclass under any spec string. An embedder without a
    ``spec`` of its own is given this one.
    """
    if not getattr(embedder, "spec", None):
        embedder.spec = spec
    with _load_lock:
        _loaded[spec] = embedder
        _registered.add(spec)
        _namespaces.pop(spec, None)
        _failed.pop(spec, None)


def unregister_embedder(spec: str) -> None:
    """Forget the embedder registered or loaded under ``spec``; does nothing if there is none."""
    with _load_lock:
        _loaded.pop(spec, None)
        _registered.discard(spec)
        _namespaces.pop(spec, None)


def is_registered(spec: str) -> bool:
    """Whether ``spec`` names an embedder added with ``register_embedder``."""
    with _load_lock:
        return spec in _registered


def spec_supports_text(spec: str) -> bool:
    """Whether the embedder for ``spec`` can embed text.

    A registered or already-loaded embedder answers through its ``supports_text`` flag; for any other
    spec, only the OpenCLIP backend can.
    """
    with _load_lock:
        emb = _loaded.get(spec)
    return emb.supports_text if emb is not None else spec.startswith(("openclip:", "clap:"))


AUDIO_BACKENDS = ("clap", "whisper")


def spec_media(spec: str) -> str:
    """What the embedder for ``spec`` embeds, "image" or "audio": a registered or loaded embedder
    says through its ``media``; for any other spec, the ``clap`` and ``whisper`` backends are audio."""
    with _load_lock:
        emb = _loaded.get(spec)
    if emb is not None:
        return emb.media
    return "audio" if spec.partition(":")[0] in AUDIO_BACKENDS else "image"
