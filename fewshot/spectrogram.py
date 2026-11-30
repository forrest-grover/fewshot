"""A picture of an audio clip, for highlighting the stretch of it that tells its class."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from .audio import decode_audio

RATE = 16000  # samples per second the clip is drawn from: frequencies up to 8 kHz
N_FFT = 512  # samples per spectrum (32 ms)
STEP = N_FFT // 2  # samples between spectra at most: a column of a long clip is the loudest of its spectra
FLOOR_DB = 80.0  # quieter than the loudest point by more than this is drawn black
TOP_DB = -60.0  # dB of a full-scale tone at least drawn as the loudest colour: (near) silence draws black
FULL_SCALE = (np.hanning(N_FFT).sum() / 2) ** 2  # the power a full-scale tone peaks at, 0 dB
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
    db = 10 * np.log10(_power(x) / FULL_SCALE + 1e-20)  # (time, frequency)
    db = (db - max(float(db.max()), TOP_DB) + FLOOR_DB).clip(0, None) / FLOOR_DB  # 0 (quiet) to 1 (loudest)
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


def _power(x: np.ndarray) -> np.ndarray:
    """The power spectrum (columns, frequencies) of a column of ``x`` (samples at ``RATE``, at least
    ``N_FFT``) every ``hop`` samples, at most ``2 * WIDTH`` of them: of a short clip, the spectrum
    starting there; of a long one (``hop`` over ``STEP``), the loudest at each frequency of its
    spectra every ``STEP`` samples from there to the next column, so every stretch of the clip is
    analysed and a short click between columns still shows."""
    n = len(x) - N_FFT + 1  # spectra that fit
    hop = max(1, -(-n // (2 * WIDTH)))  # at most 2 columns per pixel, then averaged down
    step = min(hop, STEP)
    cols = -(-n // hop)
    # The spectra each column starts at, and where the last one ends; ``x`` is padded by a step so
    # the last column, which may be shorter than a step, has a spectrum too.
    bounds = -(-np.arange(cols + 1) * hop // step)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, step)), N_FFT)[::step]
    window = np.hanning(N_FFT)
    out = np.empty((cols, N_FFT // 2 + 1))
    for c in range(0, cols, COLUMNS):  # a few columns at a time, so a long clip's spectra stay small
        first, last = bounds[c], bounds[min(c + COLUMNS, cols)]
        power = np.abs(np.fft.rfft(frames[first:last] * window, axis=1)) ** 2
        out[c : c + COLUMNS] = np.maximum.reduceat(power, bounds[c : min(c + COLUMNS, cols)] - first, axis=0)
    return out


COLUMNS = 64  # columns of a spectrogram whose spectra are computed at once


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
