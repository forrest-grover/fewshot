"""A picture of an audio clip, for highlighting the stretch of it that tells its class."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from .audio import decode_audio

RATE = 16000  # samples per second the clip is drawn from: frequencies up to 8 kHz
N_FFT = 512  # samples per column's spectrum (32 ms)
FLOOR_DB = 80.0  # quieter than the loudest point by more than this is drawn black
WIDTH, HEIGHT = 1200, 256  # at most; a short clip gets a column per spectrum
# Colours from quiet to loud (black, purple, red, orange, pale yellow), interpolated between.
_STOPS = np.array([[0, 0, 4], [80, 18, 123], [182, 54, 121], [251, 136, 97], [252, 253, 191]], float)


def spectrogram_png(source: bytes | Path, width: int | None = None) -> bytes:
    """A PNG of ``source``'s spectrogram: time left to right over the whole clip as it is embedded
    (its first ``audio.MAX_SECONDS``), so a share of the width is the same share of the clip;
    frequency bottom to top on the mel scale, up to 8 kHz. ``WIDTH`` by ``HEIGHT`` pixels at most,
    or with ``width`` a thumbnail at most that wide and half as tall. ``ValueError`` if it isn't audio."""
    x = decode_audio(source, RATE)
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)
    hop = max(1, -(-len(frames) // (2 * WIDTH)))  # at most 2 spectra per column, then averaged down
    power = np.abs(np.fft.rfft(frames[::hop] * np.hanning(N_FFT), axis=1)) ** 2  # (time, frequency)
    db = 10 * np.log10(power + 1e-12)
    db = (db - db.max() + FLOOR_DB).clip(0, None) / FLOOR_DB  # 0 (quiet) to 1 (loudest)
    mels = np.linspace(0, _mel(RATE / 2), HEIGHT)[::-1]  # top row: highest frequency
    bins = _hz(mels) / (RATE / 2) * (N_FFT // 2)
    rows = np.stack([np.interp(bins, np.arange(db.shape[1]), col) for col in db], axis=1)  # (height, time)
    rgb = np.stack([np.interp(rows, np.linspace(0, 1, len(_STOPS)), _STOPS[:, c]) for c in range(3)], axis=-1)
    im = Image.fromarray(rgb.astype(np.uint8))
    w, h = (WIDTH, HEIGHT) if width is None else (min(width, WIDTH), min(width // 2, HEIGHT))
    if im.width > w or im.height > h:
        im = im.resize((min(im.width, w), h), Image.Resampling.BOX)
    out = io.BytesIO()
    im.save(out, "PNG", optimize=True)
    return out.getvalue()


def band_pass(x: np.ndarray, rate: int, top: float, bottom: float) -> np.ndarray:
    """``x`` (samples at ``rate``) keeping only the frequencies between ``top`` and ``bottom``, shares
    of the spectrogram's height from its top (the 8 kHz row) down (0 Hz). An edge at the very top keeps
    everything above it too, so a box up to the top doesn't cut what the spectrogram doesn't draw."""
    if top <= 0 and bottom >= 1:
        return x
    top_mel = float(_mel(RATE / 2))
    lo = float(_hz(np.asarray((1 - bottom) * top_mel)))
    hi = float(_hz(np.asarray((1 - top) * top_mel))) if top > 0 else np.inf
    freqs = np.fft.rfftfreq(len(x), 1 / rate)
    spectrum = np.fft.rfft(x)
    spectrum[(freqs < lo) | (freqs > hi)] = 0
    return np.fft.irfft(spectrum, len(x)).astype(x.dtype, copy=False)


def _mel(hz: float | np.ndarray) -> np.ndarray:
    return np.asarray(2595 * np.log10(1 + np.asarray(hz) / 700))


def _hz(mel: np.ndarray) -> np.ndarray:
    return np.asarray(700 * (10 ** (mel / 2595) - 1))
