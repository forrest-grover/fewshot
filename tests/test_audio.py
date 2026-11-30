"""Audio tasks: decoding and formats, windowed embedding, the CLAP and Whisper embedders (with tiny
fake models), and audio files through the store, the pipeline, import/export, the API and the CLI."""

import io
import json
import struct
import sys
import types
import zipfile
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from fewshot import audio as audio_module
from fewshot import embedders
from fewshot.audio import ClapEmbedder, WhisperEmbedder, audio_ext, decode_audio, probe_audio, windows
from fewshot.embedders import register_embedder, spec_media, spec_supports_text, unregister_embedder
from fewshot.evaluate import evaluate_task
from fewshot.media import media_ext
from fewshot.pipeline import Pipeline, name_template
from tests.conftest import HIGH, LOW, MID, RED, TONE_RATE, TextTone, ToneEmbedder, encoded, png, tone, wav


def tone_task(ws, name="s", n=3):
    """Audio task ``name`` with ``n`` low, mid and high tones."""
    t = ws.create(name, embedder="fake:tone")
    t.add_examples([(wav(f, seed=i), label, f"{label}{i}.wav")
                    for label, f in (("low", LOW), ("mid", MID), ("high", HIGH)) for i in range(n)])
    return t


# ---- decoding and formats ------------------------------------------------------------------------
def test_decoding_gives_mono_samples_at_the_rate_asked(tmp_path):
    """A stereo WAV at 8 kHz is read as mono at 16 kHz, from bytes or a path; the start of a long
    clip only, when ``max_seconds`` cuts it."""
    data = wav(LOW, seconds=0.5, channels=2)
    x = decode_audio(data, 16000)
    assert (x.dtype == np.float32, x.ndim, abs(len(x) - 8000) < 200) == (True, 1, True)
    (tmp_path / "a.wav").write_bytes(data)
    assert len(decode_audio(tmp_path / "a.wav", 8000)) == 4000
    assert len(decode_audio(wav(LOW, seconds=2), 8000, max_seconds=0.5)) == 4000


@pytest.mark.parametrize(("fmt", "codec", "ext"), [
    ("mp3", "libmp3lame", "mp3"), ("ogg", "libopus", "ogg"), ("flac", "flac", "flac"),
    ("ipod", "aac", "m4a"), ("webm", "libopus", "webm"), ("adts", "aac", "aac"), ("aiff", "pcm_s16be", "aiff")])
def test_each_common_format_is_read_and_named(fmt, codec, ext):
    """MP3, Ogg Opus, FLAC, M4A, WebM, AAC and AIFF are stored under their container's extension."""
    data = encoded(LOW, fmt, codec, rate=48000 if "opus" in codec else 16000)
    assert (audio_ext(data), media_ext(data, "audio")) == (ext, ext)
    assert len(decode_audio(data, 8000)) > 2000


def test_files_that_arent_audio_are_refused():
    """An image, junk, a container without sound, or one FFmpeg reads but isn't served, each
    raise ValueError saying why."""
    with pytest.raises(ValueError, match="unrecognised file format"):
        audio_ext(b"junk" * 10)
    with pytest.raises(ValueError, match="Not a readable audio file: unrecognised file format"):
        audio_ext(png(RED))  # FFmpeg reads PNGs, but with no sound in them
    with pytest.raises(ValueError, match="Not a readable audio file: au files aren't supported"):
        audio_ext(encoded(LOW, "au", "pcm_s16be"))
    with pytest.raises(ValueError, match="Not a readable audio file"):
        decode_audio(b"junk" * 10, 8000)
    with pytest.raises(ValueError, match="holds no sound"):
        decode_audio(wav(LOW, seconds=0), 8000)
    with pytest.raises(ValueError, match="has no audio stream"):
        decode_audio(_video_only(), 8000)
    with pytest.raises(ValueError, match="Not a readable image"):
        media_ext(wav(LOW))  # an image task: audio isn't an image


def _float_wav(x, rate=TONE_RATE):
    """WAV bytes of samples ``x`` as 32-bit floats, which can hold any value: NaN and infinity too."""
    data = np.asarray(x, "<f4").tobytes()
    return (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE" + b"fmt "
            + struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32) + b"data" + struct.pack("<I", len(data)) + data)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_samples_that_arent_numbers_are_refused_and_huge_ones_clipped(bad):
    """A float WAV with one NaN or infinite sample is not a readable audio file (no model can embed
    it); finite samples far past full scale are clipped to MAX_AMPLITUDE, so no model overflows."""
    x = tone(LOW)
    assert np.allclose(decode_audio(_float_wav(x), TONE_RATE), x, atol=1e-6)
    x[100] = bad
    with pytest.raises(ValueError, match="Not a readable audio file: some of its samples are NaN or infinite"):
        audio_ext(_float_wav(x))
    x[100] = 1e30
    assert decode_audio(_float_wav(x), TONE_RATE).max() == audio_module.MAX_AMPLITUDE
    assert decode_audio(_float_wav(-x), TONE_RATE).min() == -audio_module.MAX_AMPLITUDE


def _video_only():
    """A WebM file holding one video frame and no sound."""
    import av  # pylint: disable=import-outside-toplevel

    buf = io.BytesIO()
    with av.open(buf, "w", format="webm") as c:
        s = c.add_stream("libvpx", rate=1)
        s.width = s.height = 16
        s.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), np.uint8), format="rgb24")
        for pkt in [*s.encode(frame), *s.encode(None)]:
            c.mux(pkt)
    return buf.getvalue()


def test_any_failure_while_decoding_is_an_unreadable_file(monkeypatch):
    """An error FFmpeg doesn't report as its own (a damaged file can raise others) is still one
    unreadable file."""
    import av  # pylint: disable=import-outside-toplevel

    def broken(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr(av, "open", broken)
    with pytest.raises(ValueError, match="Not a readable audio file: boom"):
        decode_audio(wav(LOW), 8000)


def test_a_stream_that_changes_rate_part_way_is_read_whole():
    """Two AAC streams of different rates joined into one file (as a concatenated download can
    be) decode to both halves, the resampler rebuilt for the second."""
    data = encoded(LOW, "adts", "aac", rate=16000) + encoded(LOW, "adts", "aac", rate=22050)
    assert 0.95 < len(decode_audio(data, 8000)) / 8000 < 1.2


def _mp3(seconds, rate=44100):
    """``seconds`` of ``tone(LOW)`` as an MP3 without an ID3 tag or Xing header."""
    import av  # pylint: disable=import-outside-toplevel

    buf = io.BytesIO()
    with av.open(buf, "w", format="mp3", options={"id3v2_version": "0", "write_xing": "0"}) as c:
        s = c.add_stream("libmp3lame", rate=rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(tone(LOW, seconds, rate=rate).reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = rate
        for pkt in [*s.encode(frame), *s.encode(None)]:
            c.mux(pkt)
    return buf.getvalue()


def _decoded_whole_stream(data, rate, max_seconds=300):
    """``decode_audio`` as it was before damaged packets were skipped: FFmpeg's decoding of the
    whole stream at once, which stops at the first damaged packet."""
    import av  # pylint: disable=import-outside-toplevel

    opened: Any = av.open(io.BytesIO(data))
    resampler: Any = None
    setup, parts = None, []
    with opened as c:
        for frame in c.decode(c.streams.audio[0]):
            if (frame.format.name, frame.layout.name, frame.sample_rate) != setup:
                parts += [o.to_ndarray().reshape(-1) for o in resampler.resample(None)] if resampler else []
                resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
                setup = (frame.format.name, frame.layout.name, frame.sample_rate)
            parts += [o.to_ndarray().reshape(-1) for o in resampler.resample(frame)]
        parts += [o.to_ndarray().reshape(-1) for o in resampler.resample(None)]
    return np.concatenate(parts)[:int(max_seconds * rate)]


def test_files_without_damage_decode_as_they_did_before_damage_was_skipped():
    """Decoding packet by packet (to skip damaged ones) gives the very samples decoding the whole
    stream did, for every format, a stereo file, a stream that changes rate and a cut clip."""
    files = [encoded(LOW, fmt, codec, rate=48000 if "opus" in codec else 16000) for fmt, codec in (
        ("mp3", "libmp3lame"), ("ogg", "libopus"), ("flac", "flac"), ("ipod", "aac"), ("webm", "libopus"),
        ("adts", "aac"), ("aiff", "pcm_s16be"))]
    files += [wav(LOW, channels=2), encoded(LOW, "adts", "aac", rate=16000) + encoded(LOW, "adts", "aac", rate=22050)]
    for data in files:
        for rate in (8000, 48000):
            assert np.array_equal(decode_audio(data, rate), _decoded_whole_stream(data, rate))
    assert np.array_equal(decode_audio(_mp3(2), 16000, max_seconds=0.7), _decoded_whole_stream(_mp3(2), 16000, 0.7))


def test_joined_mp3s_and_a_damaged_packet_are_read_around():
    """Two MP3s joined (the second's ID3 tag is junk in the middle of the stream) decode to both,
    and a file with one damaged packet decodes to the rest, as players play them; a file that is
    mostly damage is refused, saying how much."""
    data = encoded(LOW, "mp3", "libmp3lame") + encoded(HIGH, "mp3", "libmp3lame", rate=22050)
    assert data.count(b"ID3") == 2
    assert 1.0 < len(decode_audio(data, 8000)) / 8000 < 1.2
    damaged = bytearray(_mp3(3))
    damaged[len(damaged) // 2:len(damaged) // 2 + 40] = b"\xff" * 40
    assert 2.9 < len(decode_audio(bytes(damaged), 8000)) / 8000 < 3.1
    junk = bytearray(b"".join(encoded(LOW, "adts", "aac") for _ in range(6)))
    for i in range(100, len(junk), 50):
        junk[i:i + 20] = bytes(range(20))
    with pytest.raises(ValueError, match=r"Not a readable audio file: Invalid data .* \(\d+ of \d+ packets\)"):
        decode_audio(bytes(junk), 8000)


def test_a_file_of_tiny_invalid_frames_is_refused_without_reading_it_all():
    """A few MB of minimum-size ADTS frames that all fail to decode is refused once
    ``PACKET_SLACK`` of them have failed, not demuxed to its end with every error kept."""
    header = bytes([0xFF, 0xF1, 0x50, 0x40, 0x01, 0x3F, 0xFC])  # AAC LC, 44.1 kHz, mono, 9 bytes
    data = (header + b"\x00\x00") * (3_000_000 // 9)
    with pytest.raises(ValueError, match=rf"\({audio_module.PACKET_SLACK} of {audio_module.PACKET_SLACK} packets\)"):
        decode_audio(data, 8000)


def test_a_stream_of_packets_without_sound_is_refused_early():
    """Packets that decode to nothing are read only ``PACKET_SLACK`` deep."""
    import av  # pylint: disable=import-outside-toplevel

    read = []

    class Silent:  # pylint: disable=too-few-public-methods
        """A packet that decodes to no frames."""

        def decode(self):
            """No frames, noting that it was read."""
            read.append(self)
            return []
    with pytest.raises(ValueError, match=rf"no sound in its first {audio_module.PACKET_SLACK} packets"):
        audio_module._decode(av, (Silent() for _ in range(10 * audio_module.PACKET_SLACK)), 8000, 8000)  # pylint: disable=protected-access
    assert len(read) == audio_module.PACKET_SLACK


class _Packet:
    """A demuxed packet of bytes ``data`` that decodes to ``frames``, or raises ``error``."""

    def __init__(self, data=b"", frames=(), error=None, read=None):
        self.data, self.frames, self.error, self.read = data, list(frames), error, read

    def __buffer__(self, _flags):
        return memoryview(self.data)

    def decode(self):
        """The frames, or the error, noting that it was read."""
        if self.read is not None:
            self.read.append(self)
        if self.error:
            raise self.error
        return self.frames


def _frame(samples, rate=8000):
    """A mono float frame of ``samples`` samples at ``rate``."""
    import av  # pylint: disable=import-outside-toplevel

    f = av.AudioFrame.from_ndarray(np.full((1, samples), 0.1, np.float32), format="flt", layout="mono")
    f.sample_rate = rate
    return f


def test_packets_too_many_for_their_sound_are_refused_early():
    """Packets that each decode to a sample or so are read only as deep as ``MAX_PACKET_RATE`` a
    second of sound (past ``PACKET_SLACK``) allows, not to the end of the file at a few bytes
    apiece; as many packets of the shortest length allowed decode to the end."""
    import av  # pylint: disable=import-outside-toplevel

    read: list[Any] = []
    tiny = (_Packet(frames=[_frame(1)], read=read) for _ in range(1_000_000))
    with pytest.raises(ValueError, match=r"Not a readable audio file: \d+ packets for 0\.\d+ s of sound"):
        audio_module._decode(av, tiny, 8000, 300 * 8000)  # pylint: disable=protected-access
    assert len(read) < audio_module.PACKET_SLACK * 2
    per = 48000 // audio_module.MAX_PACKET_RATE
    ok = audio_module._decode(av, (_Packet(frames=[_frame(per, 48000)]) for _ in range(5000)), 48000, 300 * 48000)  # pylint: disable=protected-access
    assert len(ok) > 5000 * per - 100


def test_a_real_file_of_one_sample_packets_is_refused():
    """A Matroska file of PCM packets one sample long is refused once its packets outrun its sound."""
    import av  # pylint: disable=import-outside-toplevel

    buf = io.BytesIO()
    with av.open(buf, "w", format="matroska") as c:
        s = c.add_stream("pcm_s16le", rate=48000, layout="mono")
        for i in range(5000):
            f = av.AudioFrame.from_ndarray(np.full((1, 1), 1000 * (i % 3), np.int16), format="s16", layout="mono")
            f.sample_rate, f.pts = 48000, i
            for pkt in s.encode(f):
                c.mux(pkt)
    with pytest.raises(ValueError, match=r"packets for 0\.0\d s of sound"):
        decode_audio(buf.getvalue(), 48000)


@pytest.mark.parametrize(("fmt", "codec", "block", "rate"), [
    ("flac", "flac", 16, 48000), ("flac", "flac", 32, 96000), ("matroska", "pcm_s16le", 32, 48000)])
def test_files_of_the_smallest_legal_blocks_decode(fmt, codec, block, rate):
    """FLAC of its smallest blocks (16 samples) at 48 kHz, 3000 packets a second, or 32-sample
    blocks at 96 kHz, and PCM in Matroska of 32-sample blocks, are read to their end."""
    import av  # pylint: disable=import-outside-toplevel

    x = tone(LOW, 3, 0, rate)
    buf = io.BytesIO()
    with av.open(buf, "w", format=fmt) as c:
        s = c.add_stream(codec, rate=rate, layout="mono", options={"frame_size": str(block)} if codec == "flac" else {})
        rs = av.AudioResampler(format=s.codec_context.format.name, layout="mono", rate=rate, frame_size=block)
        frame = av.AudioFrame.from_ndarray(x.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = rate
        for f in rs.resample(frame) + rs.resample(None) + [None]:
            for pkt in s.encode(f):
                c.mux(pkt)
    with av.open(io.BytesIO(buf.getvalue()), "r") as c:
        assert sum(1 for p in c.demux(c.streams.audio[0]) if p.size) >= 3 * rate // block
    assert abs(len(decode_audio(buf.getvalue(), 16000)) - 3 * 16000) < 100


def test_a_failing_run_after_an_id3_tag_isnt_counted_as_damage():
    """Packets that fail in a run starting with an ID3 tag (a joined MP3's cover art) don't count
    toward ``MAX_BAD_SHARE``; failures after the next good packet do again."""
    import av  # pylint: disable=import-outside-toplevel

    def run(*kinds):
        packets = {"good": lambda: _Packet(frames=[_frame(80)]), "tag": lambda: _Packet(b"ID3\x03", error=bad),
                   "bad": lambda: _Packet(b"\xff\xfb", error=bad)}
        return (packets[k]() for k in kinds)
    bad = av.error.InvalidDataError(1094995529, "Invalid data found when processing input")  # pylint: disable=c-extension-no-member
    tagged = audio_module._decode(av, run(*["good"] * 10, "tag", *["bad"] * 300, *["good"] * 10), 8000, 8000)  # pylint: disable=protected-access
    assert len(tagged) > 1500
    with pytest.raises(ValueError, match=r"\(30 of 50 packets\)"):
        audio_module._decode(av, run(*["good"] * 10, "tag", "bad", *["good"] * 10, *["bad"] * 30), 8000, 8000)  # pylint: disable=protected-access


def test_joined_mp3s_with_cover_art_are_read():
    """A second MP3 with a megabyte of cover art in its ID3 tag, joined to a short first one, is
    read to its end: the art's false syncs aren't damage."""
    first, second = _mp3(1), _mp3(1)
    pic = b"\x00image/jpeg\x00\x03\x00" + np.random.default_rng(0).bytes(1_000_000)
    frame = b"APIC" + len(pic).to_bytes(4, "big") + b"\x00\x00" + pic
    size = bytes((len(frame) >> s) & 127 for s in (21, 14, 7, 0))
    assert 1.9 < len(decode_audio(first + b"ID3\x03\x00\x00" + size + frame + second, 8000)) / 8000 < 2.2


def test_ffmpeg_running_out_of_memory_is_not_a_damaged_packet():
    """FFmpeg's ENOMEM while decoding a packet propagates as a ``MemoryError``, though PyAV makes
    it an ``FFmpegError`` too, rather than being skipped as damage or blamed on the file."""
    import errno  # pylint: disable=import-outside-toplevel

    import av  # pylint: disable=import-outside-toplevel

    read: list[Any] = []
    enomem = av.error.MemoryError(errno.ENOMEM, "Cannot allocate memory")  # pylint: disable=c-extension-no-member
    packets = (_Packet(error=enomem, read=read) for _ in range(10))
    with pytest.raises(MemoryError):
        audio_module._decode(av, packets, 8000, 8000)  # pylint: disable=protected-access
    assert len(read) == 1


def test_running_out_of_memory_is_not_an_unreadable_file(monkeypatch):
    """Python's own ``MemoryError`` propagates rather than blaming the file."""
    import av  # pylint: disable=import-outside-toplevel

    def exhausted(*_a, **_k):
        raise MemoryError
    monkeypatch.setattr(av, "open", exhausted)
    with pytest.raises(MemoryError):
        decode_audio(wav(LOW), 8000)
    with pytest.raises(MemoryError):
        audio_ext(wav(LOW))


def test_decoding_stops_at_max_seconds_counting_flushed_samples(monkeypatch):
    """The samples a resampler gives up when the stream changes rate count toward ``max_seconds``,
    so a stream that changes often isn't decoded past it."""
    import av  # pylint: disable=import-outside-toplevel

    real, fed = av.AudioResampler, []

    class Holding:  # pylint: disable=too-few-public-methods
        """A resampler that gives nothing until flushed, then everything."""

        def __init__(self, **k):
            self.inner, self.held = real(**k), []

        def resample(self, frame):
            """Hold ``frame``, or give all held frames resampled (``None``)."""
            if frame is not None:
                fed.append(frame)
                self.held.append(frame)
                return []
            return [o for f in [*self.held, None] for o in self.inner.resample(f)]
    monkeypatch.setattr(av, "AudioResampler", Holding)
    data = b"".join(encoded(LOW, "adts", "aac", rate=r) for r in (16000, 22050) * 4)  # 4 s
    assert len(decode_audio(data, 8000, max_seconds=1.0)) == 8000
    assert sum(f.samples / f.sample_rate for f in fed) < 2.0


def test_other_value_errors_while_decoding_are_an_unreadable_file(monkeypatch):
    """A ValueError from PyAV itself (not one of ours) says the file is unreadable too."""
    import av  # pylint: disable=import-outside-toplevel

    class Broken:  # pylint: disable=too-few-public-methods
        """A resampler that refuses every frame."""

        def __init__(self, **_k):
            pass

        def resample(self, _frame):
            """Refuse the frame."""
            raise ValueError("Frame does not match AudioResampler setup.")
    monkeypatch.setattr(av, "AudioResampler", Broken)
    with pytest.raises(ValueError, match="Not a readable audio file: Frame does not match"):
        decode_audio(wav(LOW), 8000)


def test_pyav_missing_is_explained(monkeypatch):
    """Without PyAV, reading audio says how to install it."""
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(ValueError, match=r"pip install 'fewshot\[audio\]'"):
        decode_audio(wav(LOW), 8000)


def test_windows_cover_the_clip_and_drop_a_short_tail():
    """A clip no longer than a window is one window; a last window under a quarter long is dropped."""
    x = np.arange(10, dtype=np.float32)
    assert [len(w) for w in windows(x, 10)] == [10]
    assert [len(w) for w in windows(x[:4], 10)] == [4]
    assert [len(w) for w in windows(np.arange(21, dtype=np.float32), 10)] == [10, 10]
    assert [len(w) for w in windows(np.arange(25, dtype=np.float32), 10)] == [10, 10, 5]


# ---- embedders ------------------------------------------------------------------------------------
def test_an_audio_embedder_averages_its_windows():
    """A clip of a low then a high tone embeds as the normalised mean of its two windows; no clips
    give an empty array, and images can't be embedded."""
    emb = ToneEmbedder()
    low, high = tone(LOW, 1.0), tone(HIGH, 1.0)
    both = emb.embed_audio([np.concatenate([low, high]), low])
    parts = emb.embed_audio([low, high])
    mean = parts.mean(0) / np.linalg.norm(parts.mean(0))
    assert np.allclose(both[0], mean, atol=1e-5)
    assert np.allclose(both[1], parts[0])
    assert emb.embed_audio([]).shape == (0, 3)
    with pytest.raises(NotImplementedError, match="embeds audio, not images"):
        emb.embed_images([Image.new("RGB", (4, 4))])


def test_media_comes_from_the_spec_or_the_embedder():
    """clap: and whisper: specs are audio before loading; a registered embedder says through
    ``media``; clap: has text, whisper: doesn't."""
    assert [spec_media(s) for s in ("clap:x", "whisper:x", "openclip:x@y", "timm:x", "fake:tone", "fake:color")] == [
        "audio", "audio", "image", "image", "audio", "image"]
    assert (spec_supports_text("clap:x"), spec_supports_text("whisper:x")) == (True, False)
    assert name_template("fake:tone") == "the sound of {}."
    assert name_template("fake:color") == "a photo of a {}."


def test_a_registered_audio_embedder_is_fingerprinted_with_a_sound():
    """Without a ``cache_version``, an audio embedder's cache namespace comes from its output on a
    fixed sound, not on an image."""
    emb = ToneEmbedder()
    emb.cache_version = None
    register_embedder("fake:tone2", emb)
    try:
        ns = embedders.cache_namespace("fake:tone2")
        assert ns.startswith("fake:tone2#")
        assert ns == embedders.cache_namespace("fake:tone2")
    finally:
        unregister_embedder("fake:tone2")
    assert len(probe_audio(8000)) == 8000


class _Out:  # pylint: disable=too-few-public-methods
    """A model output with ``pooler_output``, as transformers returns."""

    def __init__(self, pooled):
        self.pooler_output = pooled


class _FakeClap:
    """Tiny stand-in for transformers' ClapModel: 4-d vectors from the mean of the input."""

    config = types.SimpleNamespace(projection_dim=4)

    @classmethod
    def from_pretrained(cls, repo):
        """The model, from the only repo the tests name."""
        assert repo == "org/tiny"
        return cls()

    def to(self, _device):
        """On any device: itself."""
        return self

    def eval(self):
        """In eval mode: itself."""
        return self

    @staticmethod
    def get_audio_features(input_features, is_longer):
        """One 4-d vector per window, from the mean of its features and whether it is marked as
        over 10 s (which a fused model's vector depends on)."""
        m = input_features.float().mean(dim=tuple(range(1, input_features.dim())))
        return _Out(torch.stack([m, m + 1, m - 1, 1 + is_longer.float().view(-1)], 1))

    @staticmethod
    def get_text_features(input_ids):
        """One 4-d vector per text, from its length."""
        return torch.stack([input_ids[:, 0].float(), torch.ones(len(input_ids)), torch.zeros(len(input_ids)),
                            torch.ones(len(input_ids))], 1)



class _FakeWhisperEncoder(torch.nn.Module):
    """Tiny stand-in for a Whisper encoder: 10 frames per input (one per 3 s of the 30 s it
    takes), each of 4 dimensions, frame ``j`` holding ``j`` in its first one."""

    config = types.SimpleNamespace(d_model=4)

    def forward(self, input_features):
        """Ten frames per input (see the class)."""
        n = len(input_features)
        frames = torch.arange(10, dtype=torch.float32).view(1, 10, 1).expand(n, 10, 1)
        return types.SimpleNamespace(last_hidden_state=torch.cat([frames, torch.ones(n, 10, 3)], 2))


class _FakeWhisper:  # pylint: disable=too-few-public-methods
    """Stand-in for WhisperModel: only its encoder is used."""

    @classmethod
    def from_pretrained(cls, repo):
        """A model whose encoder is the fake above."""
        assert repo == "org/tiny"
        return types.SimpleNamespace(encoder=_FakeWhisperEncoder())


class _FakeProcessor:
    """Stand-in for ClapProcessor and WhisperFeatureExtractor: one feature per window."""

    @classmethod
    def from_pretrained(cls, repo):
        """The processor, from the only repo the tests name."""
        assert repo == "org/tiny"
        return cls()

    def __call__(self, clips=None, audio=None, text=None, sampling_rate=None, return_tensors=None, padding=None):  # pylint: disable=too-many-arguments,too-many-positional-arguments,unused-argument
        if text is not None:
            return {"input_ids": torch.tensor([[len(t), 1] for t in text])}
        clips = audio if audio is not None else clips
        feats = torch.tensor([[[float(np.abs(c).mean())]] for c in clips])
        # As transformers' CLAP extractor does with truncation="fusion": when no clip is over
        # 10 s, a random one is marked as over.
        longer = torch.zeros(len(clips), 1, dtype=torch.bool)
        longer[np.random.default_rng().integers(len(clips))] = True
        return {"input_features": feats, "is_longer": longer}


@pytest.fixture(name="fake_transformers")
def fake_transformers_fixture(monkeypatch):
    """A ``transformers`` module whose CLAP and Whisper classes are the tiny fakes above."""
    mod: Any = types.ModuleType("transformers")
    mod.ClapModel, mod.WhisperModel = _FakeClap, _FakeWhisper
    mod.ClapProcessor = mod.WhisperFeatureExtractor = _FakeProcessor
    monkeypatch.setitem(sys.modules, "transformers", mod)
    monkeypatch.setenv("FEWSHOT_DEVICE", "cpu")


def test_clap_embeds_audio_and_text_into_one_space(fake_transformers):  # pylint: disable=unused-argument
    """ClapEmbedder runs the model at 48 kHz on each window and the text tower on texts."""
    emb = ClapEmbedder("clap:org/tiny", "org/tiny")
    assert (emb.dim, emb.sample_rate, emb.supports_text, emb.media) == (4, 48000, True, "audio")
    v = emb.embed_audio([tone(LOW, 0.1, rate=48000), tone(LOW, 25, rate=48000)])
    assert v.shape == (2, 4)
    assert np.allclose(np.linalg.norm(v, axis=1), 1)
    assert emb.embed_texts(["the sound of rain"]).shape == (1, 4)


def test_a_fused_clap_vector_doesnt_depend_on_chance_or_its_batch(fake_transformers):  # pylint: disable=unused-argument
    """No window is over 10 s, so none is passed to the model as one, whatever the extractor's
    random choice: a clip embeds the same alone and in any batch."""
    emb = ClapEmbedder("clap:org/tiny", "org/tiny")
    low = tone(LOW, 1, rate=48000)
    alone = emb.embed_audio([low])
    assert np.allclose(emb.embed_audio([low, low, low]), alone)


def test_whisper_averages_the_frames_that_hold_the_clip(fake_transformers):  # pylint: disable=unused-argument
    """WhisperEmbedder runs the encoder at 16 kHz in windows of 30 s and averages only the frames
    covering the clip, not the padding; no text."""
    emb = WhisperEmbedder("whisper:org/tiny", "org/tiny")
    assert (emb.dim, emb.sample_rate, emb.window_seconds, emb.supports_text) == (4, 16000, 30.0, False)
    short, full = emb.embed_audio([tone(MID, 6, rate=16000), tone(MID, 30, rate=16000)])
    # 6 s are frames 0-1 (mean 0.5), 30 s all ten (mean 4.5), each with three ones after it.
    assert np.allclose(short, np.array([0.5, 1, 1, 1]) / np.linalg.norm([0.5, 1, 1, 1]), atol=1e-5)
    assert np.allclose(full, np.array([4.5, 1, 1, 1]) / np.linalg.norm([4.5, 1, 1, 1]), atol=1e-5)
    with pytest.raises(NotImplementedError):
        emb.embed_texts(["x"])


def test_audio_specs_build_their_backend(fake_transformers, monkeypatch):  # pylint: disable=unused-argument
    """``clap:`` and ``whisper:`` specs load through get_embedder like any other."""
    monkeypatch.setattr(embedders, "_loaded", {})
    assert isinstance(embedders.get_embedder("clap:org/tiny"), ClapEmbedder)
    assert isinstance(embedders.get_embedder("whisper:org/tiny"), WhisperEmbedder)
    assert spec_media("clap:org/tiny") == "audio"
    with pytest.raises(ValueError, match="'clap' or 'whisper' for audio"):
        embedders.get_embedder("wav2vec:x")


# ---- tasks ----------------------------------------------------------------------------------------
def test_an_audio_task_stores_predicts_and_evaluates(ws):
    """Examples are stored as their audio files; tones are told apart; images are refused."""
    t = tone_task(ws)
    assert (t.media, t.summary()["media"]) == ("audio", "audio")
    assert sorted({e.file.rsplit(".", 1)[1] for e in t.config.examples}) == ["wav"]
    pipe = Pipeline(ws)
    preds = pipe.predict(t, [wav(LOW, seed=9), wav(HIGH, seed=9), encoded(MID, "mp3", "libmp3lame", rate=8000)])
    assert [p.label for p in preds] == ["low", "high", "mid"]
    bad = t.add_examples([(png(RED), "low", "red.png")])
    assert isinstance(bad[0], ValueError)
    assert "Not a readable audio file" in str(bad[0])
    assert (pipe.predict(t, [png(RED)])[0].error or "").startswith("Not a readable audio file")
    with pytest.raises(ValueError, match="Not a readable audio file: an image"):
        pipe.embed_images("fake:tone", [(None, Image.new("RGB", (4, 4)))])


def test_a_clip_with_nan_samples_is_refused_and_predicted_around(ws, caplog):
    """A clip with a NaN sample isn't added as an example, and as a file to predict gets an error
    while the rest are classified. One stored before samples were checked is left out of the task's
    fit and evaluation with a warning naming it, as a damaged stored image is, and the rest predict."""
    x = tone(LOW)
    x[100] = np.nan
    old = tone_task(ws, "old")
    ex = old.config.examples[0]
    (old.path / ex.file).write_bytes(_float_wav(x))  # as if stored before the check
    pipe = Pipeline(ws)
    assert [p.label for p in pipe.predict(old, [wav(LOW, seed=9), wav(HIGH, seed=9)])] == ["low", "high"]
    assert f"Example {ex.id} of class 'low' ({ex.file}) is left out: Not a readable audio file: some of its" \
        in caplog.text
    r = evaluate_task(pipe, old)
    assert r["n_examples"] == 8
    assert ex.id not in {p["id"] for p in r["predictions"]}
    assert r["warnings"][0].startswith(f"Example {ex.id} of class 'low'")
    t = tone_task(ws)
    bad = t.add_examples([(_float_wav(x), "low", "bad.wav")])
    assert "some of its samples are NaN or infinite" in str(bad[0])
    preds = pipe.predict(t, [wav(LOW, seed=9), _float_wav(x), wav(HIGH, seed=9)])
    assert [p.label for p in preds] == ["low", None, "high"]
    assert (preds[1].error or "").startswith("Not a readable audio file: some of its samples")


def test_audio_names_go_to_a_text_model_as_sounds(ws, monkeypatch):
    """With a text-capable audio embedder, a class's name is embedded as "the sound of <name>."."""
    register_embedder("clap:fake-text", TextTone())
    seen = []
    real = TextTone.embed_texts

    def spy(self, texts):
        seen.extend(texts)
        return real(self, texts)
    monkeypatch.setattr(TextTone, "embed_texts", spy)
    try:
        t = ws.create("s", embedder="clap:fake-text")
        t.add_examples([(wav(LOW, seed=i), "low", f"l{i}.wav") for i in range(2)]
                       + [(wav(HIGH, seed=i), "high", f"h{i}.wav") for i in range(2)])
        assert Pipeline(ws).predict(t, [wav(LOW, seed=7)])[0].label == "low"
        assert "the sound of low." in seen
    finally:
        unregister_embedder("clap:fake-text")


def test_the_inbox_takes_audio(ws):
    """Unlabelled audio goes to the inbox of an audio task; an image doesn't."""
    t = tone_task(ws)
    added = t.add_to_inbox([(wav(MID, seed=5), "m.wav"), (png(RED), "r.png")])
    assert isinstance(added[1], ValueError)
    assert len(t.config.inbox) == 1
    assert t.config.inbox[0].file.endswith(".wav")


def test_a_folder_of_audio_classes_is_imported(ws, tmp_path):
    """Import reads audio files in an audio task (and leaves images out), images in an image task."""
    for label, f in (("low", LOW), ("high", HIGH)):
        (tmp_path / "in" / label).mkdir(parents=True)
        (tmp_path / "in" / label / "a.wav").write_bytes(wav(f))
        (tmp_path / "in" / label / "b.png").write_bytes(png(RED, noise=9, seed=f))  # not the same image twice
    t = ws.create("s", embedder="fake:tone")
    assert t.add_examples_from_dir(tmp_path / "in") == 2
    img = ws.create("i", embedder="fake:color")
    assert img.add_examples_from_dir(tmp_path / "in") == 2
    assert {e.file.rsplit(".", 1)[1] for e in img.config.examples} == {"png"}


def test_an_audio_task_exports_and_imports(ws, tmp_path):
    """An export holds the audio files, checked again when imported: one stored under another
    format's extension is refused."""
    from fewshot.archive import export_task, import_task  # pylint: disable=import-outside-toplevel

    tone_task(ws, n=1)
    buf = io.BytesIO()
    export_task(ws, "s", buf)
    buf.seek(0)
    assert import_task(ws, buf, name="copy").media == "audio"
    renamed = tmp_path / "renamed.zip"
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z, zipfile.ZipFile(renamed, "w") as w:
        member = next(n for n in z.namelist() if n.endswith(".wav"))
        file = member.rsplit("/", 1)[1]
        for n in z.namelist():
            data = z.read(n)
            if n.endswith("task.json"):
                data = data.replace(file.encode(), file.replace(".wav", ".mp3").encode())
            w.writestr(n.replace(".wav", ".mp3") if n == member else n, data)
    with pytest.raises(ValueError, match=r"is really a \.wav file"):
        import_task(ws, renamed, name="renamed")



def _export(ws, name):
    from fewshot.archive import export_task  # pylint: disable=import-outside-toplevel

    buf = io.BytesIO()
    export_task(ws, name, buf)
    buf.seek(0)
    return buf


def test_an_import_takes_only_files_its_embedder_reads(ws):
    """An export imported with an embedder of the other kind (audio files with an image model,
    images with an audio one) is refused before anything is written, as is an export whose
    files aren't all of the kind its own embedder takes."""
    from fewshot.archive import import_task  # pylint: disable=import-outside-toplevel

    tone_task(ws, n=1)
    with pytest.raises(ValueError, match=r"holds audio files \(e\.g\. .*\.wav\), and fake:color embeds image"):
        import_task(ws, _export(ws, "s"), name="as-images", embedder="fake:color")
    img = ws.create("i", embedder="fake:color")
    img.add_example(png(RED), "red")
    with pytest.raises(ValueError, match=r"holds images .*, and fake:tone embeds audio"):
        import_task(ws, _export(ws, "i"), name="as-audio", embedder="fake:tone")
    with zipfile.ZipFile(_export(ws, "s")) as z, zipfile.ZipFile(_export(ws, "i")) as zi:
        cfg = json.loads(z.read("task.json"))
        picture = next(e for e in json.loads(zi.read("task.json"))["examples"])
        cfg["examples"].append(picture)  # an image in an audio task
        mixed = io.BytesIO()
        with zipfile.ZipFile(mixed, "w") as w:
            for n in z.namelist():
                w.writestr(n, json.dumps(cfg) if n == "task.json" else z.read(n))
            w.writestr(picture["file"], zi.read(picture["file"]))
    mixed.seek(0)
    with pytest.raises(ValueError, match=r"holds images .*, and fake:tone embeds audio"):
        import_task(ws, mixed, name="mixed")
    assert {t.name for t in ws.list_tasks()} == {"s", "i"}


def test_an_image_task_imported_for_audio_drops_flip(ws):
    """flip (for images) is turned off when an empty image task is imported with an audio embedder."""
    from fewshot.archive import import_task  # pylint: disable=import-outside-toplevel

    ws.create("i", embedder="fake:color").update_settings(flip=True)
    t = import_task(ws, _export(ws, "i"), name="sounds", embedder="fake:tone")
    assert t.media == "audio"
    assert not t.config.flip
    assert import_task(ws, _export(ws, "i"), name="pictures", embedder="fake:color").config.flip

def test_settings_keep_a_task_to_one_kind_of_file(ws):
    """flip is refused for audio; an embedder of the other kind is refused while the task holds
    files, and allowed while it is empty."""
    t = tone_task(ws, n=1)
    with pytest.raises(ValueError, match=r"flip .* is for images, not audio"):
        t.update_settings(flip=True)
    with pytest.raises(ValueError, match="fake:color embeds image, and the task holds audio files"):
        t.update_settings(embedder="fake:color")
    img = ws.create("i", embedder="fake:color")
    img.add_example(png(RED), "red")
    with pytest.raises(ValueError, match="fake:tone embeds audio, and the task holds images"):
        img.update_settings(embedder="fake:tone")
    empty = ws.create("e", embedder="fake:color")
    empty.update_settings(embedder="fake:tone")
    assert empty.media == "audio"


def test_comparing_with_an_image_model_says_it_cant(ws):
    """An image embedder in a comparison of an audio task is reported as unusable, not run."""
    from fewshot.evaluate import compare_embedders  # pylint: disable=import-outside-toplevel

    t = tone_task(ws, n=3)
    r = compare_embedders(Pipeline(ws), t, ["fake:tone", "fake:color"], folds=3)
    assert r["results"][0]["accuracy"] == 1.0
    assert r["results"][1] == {"embedder": "fake:color", "error": "It embeds image, and the task holds audio files"}


def test_bench_reads_audio_folders(ws, tmp_path):
    """bench runs an audio embedder on a folder of audio class folders."""
    from fewshot.evaluate import benchmark  # pylint: disable=import-outside-toplevel

    for label, f in (("low", LOW), ("mid", MID), ("high", HIGH)):
        (tmp_path / "ds" / label).mkdir(parents=True)
        for i in range(4):
            (tmp_path / "ds" / label / f"{i}.wav").write_bytes(wav(f, seed=i))
    r = benchmark(Pipeline(ws), tmp_path / "ds", "fake:tone", way=0, shot=2, query=2, episodes=2)
    assert r["accuracy"] == 1.0
    with pytest.raises(ValueError, match=r"flip .* is for images, not audio"):  # as a task refuses it
        benchmark(Pipeline(ws), tmp_path / "ds", "fake:tone", way=0, shot=2, query=2, episodes=2, flip=True)


def test_decoding_audio_uses_the_embedders_rate(ws, monkeypatch):
    """Files are decoded at the embedder's sample rate, a few clips at a time."""
    rates = []
    real = decode_audio

    def spy(src, rate):
        rates.append(rate)
        return real(src, rate)
    monkeypatch.setattr("fewshot.pipeline.decode_audio", spy)
    monkeypatch.setattr("fewshot.pipeline.AUDIO_CHUNK", 2)
    t = tone_task(ws, n=1)
    Pipeline(ws).predict(t, [wav(LOW, seed=11), wav(MID, seed=11), wav(HIGH, seed=11)])
    assert set(rates) == {TONE_RATE}
    assert len(rates) >= 3


# ---- API and CLI ----------------------------------------------------------------------------------
def test_the_api_says_what_a_task_holds_and_serves_its_audio(client):
    """Task details, summaries and presets carry ``media``; an audio example is served as its file,
    even when a thumbnail size is asked for; the UI may play audio."""
    assert client.post("/api/tasks", json={"name": "s", "embedder": "fake:tone"}).status_code == 201
    files = [("files", (f"l{i}.wav", wav(LOW, seed=i), "audio/wav")) for i in range(2)]
    r = client.post("/api/tasks/s/examples", data={"label": "low"}, files=files)
    assert r.status_code == 201
    assert r.json()["task"]["media"] == "audio"
    assert [t["media"] for t in client.get("/api/tasks").json()] == ["audio"]
    eid = r.json()["added"][0]["id"]
    for url in (f"/api/tasks/s/examples/{eid}/image", f"/api/tasks/s/examples/{eid}/image?size=96"):
        got = client.get(url)
        assert (got.status_code, got.headers["content-type"], got.content[:4]) == (200, "audio/wav", b"RIFF")
    assert {p["media"] for p in client.get("/api/models").json()["embedders"]} >= {"image", "audio"}
    assert "media-src 'self' blob:" in client.get("/").headers.get("content-security-policy", "media-src 'self' blob:")
    r = client.post("/api/tasks/s/examples", data={"label": "low"}, files=[("files", ("r.png", png(RED), "image/png"))])
    assert r.status_code == 400
    assert "Not a readable audio file" in r.text


def test_the_cli_talks_about_audio_files(run, tmp_path, monkeypatch):
    """add, import, predict and the inbox count audio files in an audio task, and folders give their audio."""
    assert run("create", "s", "--embedder", "fake:tone").exit_code == 0
    d = tmp_path / "in" / "low"
    d.mkdir(parents=True)
    (d / "a.wav").write_bytes(wav(LOW))
    (d / "x.png").write_bytes(png(RED))
    r = run("import", "s", tmp_path / "in")
    assert (r.exit_code, "Imported 1 audio file into s" in r.output) == (0, True), r.output
    (tmp_path / "high.wav").write_bytes(wav(HIGH))
    assert "Added 1 audio file to the inbox" in run("inbox", "add", "s", tmp_path / "high.wav").output
    r = run("add", "s", "low", d)
    assert "Nothing new: the audio file is already an example of low in s" in r.output, r.output
    r = run("predict", "s", d)
    assert (r.exit_code, "a.wav: low" in r.output) == (0, True), r.output
    from fewshot import cli_eval  # pylint: disable=import-outside-toplevel
    from fewshot.embedders import EmbedderInfo  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(cli_eval, "PRESETS", [EmbedderInfo("fake:color", "c", False, ""),
                                              EmbedderInfo("clap:fake-text", "t", True, "", "audio")])
    register_embedder("clap:fake-text", TextTone())
    try:
        r = run("compare", "s", "--presets", "--json")
    finally:
        unregister_embedder("clap:fake-text")
    assert ("clap:fake-text" in r.output, "fake:color" in r.output) == (True, False), r.output  # audio presets only
    (tmp_path / "empty").mkdir()
    assert "No audio files found in" in run("predict", "s", tmp_path / "empty").output


# ---- spectrograms of long and silent clips -------------------------------------------------------
def _samples_wav(x, rate=16000):
    """WAV bytes (16-bit PCM) of the samples ``x``."""
    import wave  # pylint: disable=import-outside-toplevel

    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    w.close()
    return buf.getvalue()


def _drawn(data):
    from fewshot.spectrogram import spectrogram_png  # pylint: disable=import-outside-toplevel

    return np.asarray(Image.open(io.BytesIO(spectrogram_png(data)))).astype(int)


def test_a_long_clip_is_analysed_throughout():
    """A clip too long for a spectrum per column (here 100 s: over 4 spectra each) has every stretch
    analysed, each column the loudest of its spectra: a 6 ms click between two columns' starts
    still shows, in the column its time maps to, and the picture keeps its size."""
    from fewshot.spectrogram import HEIGHT, WIDTH  # pylint: disable=import-outside-toplevel

    rate, seconds = 16000, 100
    x = np.zeros(seconds * rate)
    hop = -(-(len(x) - 511) // (2 * WIDTH))  # samples between columns' starts: 667
    clicks = [k * hop + 530 for k in (300, 1095, 2200)]  # each from 18 to 118 samples after a column's spectrum ends
    for at in clicks:
        x[at : at + 100] = 0.9 * np.sin(np.arange(100) * 2 * np.pi * 3000 / rate)
    a = _drawn(_samples_wav(x))
    assert a.shape == (HEIGHT, WIDTH, 3)
    lit = np.flatnonzero(a.mean(axis=(0, 2)) > a.mean(axis=(0, 2)).min() + 5)
    assert len(lit) >= len(clicks)
    for at in clicks:
        assert np.abs(lit - at / (2 * hop)).min() <= 1  # two columns of spectra a pixel


def test_silence_is_drawn_dark():
    """The colours are anchored to full scale, not only to the clip's own loudest point: digital
    silence draws black and the hiss of the last bit dim, never in the loudest colours, while a
    quiet tone still uses the whole scale."""
    black = [0, 0, 4]  # the quietest colour
    assert (_drawn(_samples_wav(np.zeros(16000))) == black).all()
    hiss = _drawn(_samples_wav(np.random.default_rng(0).integers(-1, 2, 16000) / 32767))
    assert hiss.max() < 200
    quiet = _drawn(_samples_wav(0.01 * np.sin(np.arange(16000) * 2 * np.pi * 440 / 16000)))
    assert quiet.max() > 240
