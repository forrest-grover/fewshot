"""Audio files: format detection, decoding to mono samples, and the audio embedders.

Decoding uses PyAV (FFmpeg), so any common format works: WAV, FLAC, MP3, Ogg Vorbis or Opus,
AAC/M4A, WebM and AIFF. A clip is embedded in windows of the model's length (10 s for CLAP, 30 s
for Whisper), whose vectors are averaged; a clip longer than ``MAX_SECONDS`` is embedded from its
start only.
"""

from __future__ import annotations

import io
from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from .embedders import Embedder, Vectors, _autocast, _device, _l2

if TYPE_CHECKING:
    from PIL import Image

MAX_SECONDS = 300  # the most of a clip decoded and embedded: 30 windows of 10 s
# The largest share of a file's packets that may fail to decode, skipped, before the file is refused.
# Each lost packet is a gap of a few tens of ms; past a quarter, the clip is more gap than sound.
# Failures in a run that starts with an ID3 tag aren't counted: a second MP3 joined to the first
# has one, and FFmpeg splits any cover art in it into packets at false syncs (some 160 per MB).
MAX_BAD_SHARE = 0.25
# Decoding stops, refusing the file, once the packets read pass ``PACKET_SLACK`` plus
# ``MAX_PACKET_RATE`` per second of sound decoded, so a file of tiny packets (one sample each, or
# invalid frames that give none) is read at most ~900 000 packets deep (5 minutes of sound), not to
# its end at one packet per few bytes. Common encoders stay far below: Opus's shortest frames are
# 2.5 ms, 400 a second; MP3 and AAC are ~40, PCM in WAV ~15. The cap is FLAC's smallest legal block,
# 16 samples, at 48 kHz (3000 a second; at 96 kHz, blocks of 32 or more pass). Decoding that many
# takes ~11 s for 5 minutes of sound on one core, about what embedding them takes. The slack lets a
# damaged or tagged start be skipped.
MAX_PACKET_RATE = 3000
PACKET_SLACK = 1024
# Mono samples at an embedder's ``sample_rate``: FFmpeg's downmix of a file's channels, which can
# exceed [-1, 1] even where no channel does (stereo is mixed as (L + R) / sqrt(2), for one).
Samples = npt.NDArray[np.float32]
# Decoded samples are clipped to this: a float WAV can hold any value, and one of 1e30 overflows a
# model's spectrogram to infinity. Sound is within [-1, 1], a downmix of loud channels a little past.
MAX_AMPLITUDE = 16.0

# The extension stored for each container PyAV reads (its ``format.name``); others are refused.
_EXTS = {"wav": "wav", "flac": "flac", "mp3": "mp3", "ogg": "ogg", "aac": "aac", "aiff": "aiff",
         "mov,mp4,m4a,3gp,3g2,mj2": "m4a", "matroska,webm": "webm"}


def _av() -> Any:
    """The ``av`` module, or ``ValueError`` saying how to install it."""
    try:
        import av  # pylint: disable=import-outside-toplevel  # optional: only audio tasks need it
    except ImportError:
        raise ValueError("Audio needs PyAV: pip install 'fewshot[audio]'") from None
    return av


def decode_audio(source: bytes | Path, rate: int, max_seconds: float = MAX_SECONDS) -> Samples:
    """The first ``max_seconds`` of an audio file as mono float32 samples at ``rate`` Hz; raises
    ``ValueError`` if it isn't a readable audio file, holds no sound at all or has samples that
    aren't finite numbers. Samples are clipped to ``MAX_AMPLITUDE``.

    A packet FFmpeg can't decode (a damaged frame, or the tag at the start of a second MP3 joined
    to the first) is skipped, as players do; the file is refused if more than ``MAX_BAD_SHARE``
    of the packets read are (then it is mostly damage, or not this codec at all), or if it has
    more packets than ``MAX_PACKET_RATE`` allows for the sound they give."""
    av = _av()
    try:
        with av.open(io.BytesIO(source) if isinstance(source, bytes) else str(source)) as c:
            if not c.streams.audio:
                raise ValueError("Not a readable audio file: it has no audio stream")
            limit = int(max_seconds * rate)
            samples = _decode(av, c.demux(c.streams.audio[0]), rate, limit)
    except MemoryError:
        raise
    except av.FFmpegError as e:  # pylint: disable=no-member  # a C extension; some are ValueErrors: caught first
        raise ValueError(f"Not a readable audio file: {e.strerror or type(e).__name__}") from e
    except Exception as e:  # pylint: disable=broad-exception-caught  # FFmpeg reports damage many ways
        if isinstance(e, ValueError) and str(e).startswith("Not a readable audio file"):
            raise
        raise ValueError(f"Not a readable audio file: {e or type(e).__name__}") from e
    if samples.size == 0:
        raise ValueError("Not a readable audio file: it holds no sound")
    if not np.isfinite(samples).all():  # a float WAV can hold NaN or infinity, which no model can embed
        raise ValueError("Not a readable audio file: some of its samples are NaN or infinite")
    return np.clip(samples, -MAX_AMPLITUDE, MAX_AMPLITUDE, out=samples)


def _decode(av: Any, demuxed: Any, rate: int, limit: int) -> Samples:  # pylint: disable=too-many-locals
    """Decode the packets of one stream (``demuxed``) to at most ``limit`` mono samples at
    ``rate``, skipping those that fail; raises ``ValueError`` if too many fail, or if the packets
    are too many for the sound they give (see ``decode_audio``)."""
    resampler: Any = None
    setup = None
    buf = np.empty(0, np.float32)
    n = read = bad = tagged = 0
    tag = False  # in a run of failures that began with an ID3 tag
    why = ""  # the first failure's message: only it is kept, not every error (and its traceback)
    for packet in demuxed:
        if read >= PACKET_SLACK + MAX_PACKET_RATE * n / rate:
            _check_bad(bad, read - tagged, why)
            raise ValueError(f"Not a readable audio file: no sound in its first {read} packets" if not n else
                             f"Not a readable audio file: {read} packets for {n / rate:.2f} s of sound")
        read += 1
        try:
            frames = packet.decode()
        except MemoryError:  # FFmpeg's ENOMEM (av.error.MemoryError) is an FFmpegError too: not damage
            raise
        except av.FFmpegError as e:  # pylint: disable=no-member  # one damaged packet: skip it
            # A tag (a second MP3's cover art, say) is split into packets at false syncs that fail.
            tag = tag or bytes(memoryview(packet)[:3]) == b"ID3"
            if tag:
                tagged += 1
            else:
                bad += 1
                why = why or e.strerror or type(e).__name__
            continue
        tag = False
        for frame in frames:
            if (frame.format.name, frame.layout.name, frame.sample_rate) != setup:
                # A resampler takes one input format, so a stream that changes its rate or
                # channels part way (two files joined, say) gets a new one, the old flushed.
                out = _flush(resampler)
                resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
                setup = (frame.format.name, frame.layout.name, frame.sample_rate)
            else:
                out = []
            for chunk in out + [o.to_ndarray().reshape(-1) for o in resampler.resample(frame)]:
                buf, n = _put(buf, n, chunk, limit)
            if n >= limit:
                _check_bad(bad, read - tagged, why)
                return buf
    _check_bad(bad, read - tagged, why)
    for chunk in _flush(resampler):
        buf, n = _put(buf, n, chunk, limit)
    return buf[:n].copy() if n < len(buf) else buf


def _put(buf: Samples, n: int, chunk: Samples, limit: int) -> tuple[Samples, int]:
    """``buf``, holding ``n`` samples, with as much of ``chunk`` after them as ``limit`` leaves
    room for, and its new count. ``buf`` grows by doubling (up to ``limit``), so a clip of many
    tiny packets is copied a few times in all, not kept as one array per packet."""
    end = min(n + len(chunk), limit)
    if end > len(buf):
        grown = np.empty(min(max(2 * len(buf), end, 1 << 16), limit), np.float32)
        grown[:n] = buf[:n]
        buf = grown
    buf[n:end] = chunk[:end - n]
    return buf, end


def _check_bad(bad: int, packets: int, why: str) -> None:
    """Refuse (``ValueError``) a file whose ``bad`` failed packets, the first failing for ``why``,
    are more than ``MAX_BAD_SHARE`` of the ``packets`` read."""
    if bad > MAX_BAD_SHARE * packets:
        raise ValueError(f"Not a readable audio file: {why} ({bad} of {packets} packets)")


def _flush(resampler: Any) -> list[Samples]:
    """The samples ``resampler`` (if any) still holds."""
    return [out.to_ndarray().reshape(-1) for out in resampler.resample(None)] if resampler else []


def audio_ext(data: bytes) -> str:
    """File extension for audio bytes from their container ("wav", "mp3", "m4a"...), after
    decoding the part that is embedded; raises ``ValueError`` if they aren't readable audio."""
    av = _av()
    try:
        with av.open(io.BytesIO(data)) as c:
            fmt, sound = c.format.name, bool(c.streams.audio)
    except MemoryError:
        raise
    except Exception as e:  # pylint: disable=broad-exception-caught  # not a container FFmpeg knows
        raise ValueError("Not a readable audio file: unrecognised file format") from e
    if fmt not in _EXTS:  # an image FFmpeg can read, say, or a format a browser can't play
        raise ValueError(f"Not a readable audio file: {fmt} files aren't supported" if sound else
                         "Not a readable audio file: unrecognised file format")
    decode_audio(data, 8000)
    return _EXTS[fmt]


def windows(samples: Samples, size: int) -> list[Samples]:
    """``samples`` cut into windows of ``size``; a last window shorter than a quarter of ``size``
    is dropped (unless it is the only one), since mostly padding it would skew the average."""
    if len(samples) <= size:
        return [samples]
    cut = [samples[i:i + size] for i in range(0, len(samples), size)]
    return [w for w in cut if len(w) * 4 >= size]


def _no_images(spec: str) -> Vectors:
    """Refuse (``NotImplementedError``) to embed images with audio embedder ``spec``."""
    raise NotImplementedError(f"{spec} embeds audio, not images")


def probe_audio(rate: int) -> Samples:
    """A fixed, deterministic second of sound used to fingerprint an audio model."""
    t = np.arange(rate, dtype=np.float32) / rate
    return (0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1250 * t * t)).astype(np.float32)


class AudioEmbedder(Embedder):
    """Base class of audio models: ``embed_audio`` embeds clips (decoded at ``sample_rate``) in
    windows of ``window_seconds``, averaging each clip's windows. Subclasses provide
    ``_embed_audio_batch`` (one window per clip, at most ``window_seconds`` long)."""

    media = "audio"
    sample_rate: int = 16000
    window_seconds: float = 10.0

    def _embed_image_batch(self, images: Sequence[Image.Image]) -> Vectors:
        return _no_images(self._name)

    @abstractmethod
    def _embed_audio_batch(self, clips: list[Samples]) -> Vectors: ...

    def probe(self) -> Vectors:
        return self.embed_audio([probe_audio(self.sample_rate)])

    def embed_audio(self, clips: Sequence[Samples]) -> Vectors:
        """Embed clips in batches of ``batch_size`` windows; returns an ``(n, dim)`` array of the
        normalised mean of each clip's windows."""
        if not clips:
            return np.zeros((0, self.dim), dtype=np.float32)
        size = int(self.window_seconds * self.sample_rate)
        flat: list[Samples] = []
        owner: list[int] = []
        for i, clip in enumerate(clips):
            ws = windows(clip, size)
            flat += ws
            owner += [i] * len(ws)
        out: list[Vectors] = []
        with self._in_use():
            for i in range(0, len(flat), self.batch_size):
                batch = flat[i:i + self.batch_size]
                out.append(self._embed_halving(batch, len(batch), self._embed_audio_batch))
        v, who = np.concatenate(out), np.array(owner)
        mean = np.stack([v[who == i].mean(0) for i in range(len(clips))])
        out_: Vectors = (mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        return out_


class ClapEmbedder(AudioEmbedder):
    """A CLAP model from the Hugging Face Hub (``clap:laion/larger_clap_general``): audio and
    text vectors share one space, so class descriptions and zero-shot work as with OpenCLIP."""

    supports_text = True
    sample_rate = 48000
    batch_size = 32

    def __init__(self, spec: str, repo: str) -> None:
        super().__init__()
        from transformers import ClapModel, ClapProcessor  # pylint: disable=import-outside-toplevel,import-error  # optional, heavy

        self.spec = spec
        self.device = _device()
        self.model = cast(Any, ClapModel).from_pretrained(repo).to(self.device).eval()
        self.processor = ClapProcessor.from_pretrained(repo)
        self._dim = int(self.model.config.projection_dim)

    @property
    def dim(self) -> int:
        return self._dim

    def _embed_audio_batch(self, clips: list[Samples]) -> Vectors:
        inputs = self.processor(audio=clips, sampling_rate=self.sample_rate, return_tensors="pt")
        # A fused model's extractor marks a random window as over 10 s when none is, so a clip's
        # vector would depend on chance and its batch. No window ever is (unfused models ignore it).
        inputs["is_longer"] = inputs["is_longer"].new_zeros(inputs["is_longer"].shape)
        with _autocast(self.device):
            out = self.model.get_audio_features(**{k: v.to(self.device) for k, v in inputs.items()})
        return _l2(getattr(out, "pooler_output", out))

    def _embed_text_batch(self, texts: list[str]) -> Vectors:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        with _autocast(self.device):
            out = self.model.get_text_features(**{k: v.to(self.device) for k, v in inputs.items()})
        return _l2(getattr(out, "pooler_output", out))


class WhisperEmbedder(AudioEmbedder):
    """The encoder of a Whisper speech model from the Hugging Face Hub (``whisper:openai/whisper-small``),
    averaged over the frames that hold the clip (not Whisper's padding to 30 s). Audio only, no
    text; much better than CLAP at telling spoken words apart, much worse at other sounds."""

    window_seconds = 30.0  # what one pass of the encoder takes
    batch_size = 16

    def __init__(self, spec: str, repo: str) -> None:
        super().__init__()
        from transformers import WhisperFeatureExtractor, WhisperModel  # pylint: disable=import-outside-toplevel,import-error  # optional

        self.spec = spec
        self.device = _device()
        self.encoder = cast(Any, WhisperModel).from_pretrained(repo).encoder.to(self.device).eval()
        self.extractor = WhisperFeatureExtractor.from_pretrained(repo)
        self._dim = int(self.encoder.config.d_model)

    @property
    def dim(self) -> int:
        return self._dim

    def _embed_audio_batch(self, clips: list[Samples]) -> Vectors:
        import torch  # pylint: disable=import-outside-toplevel  # lazy: keeps CLI startup fast

        inputs = self.extractor(clips, sampling_rate=self.sample_rate, return_tensors="pt")
        with _autocast(self.device):
            hidden = self.encoder(inputs["input_features"].to(self.device)).last_hidden_state
        frames = hidden.shape[1] / self.window_seconds  # encoder frames per second (50)
        used = [max(1, min(hidden.shape[1], int(np.ceil(len(c) / self.sample_rate * frames)))) for c in clips]
        return _l2(torch.stack([hidden[i, :n].mean(0) for i, n in enumerate(used)]))
