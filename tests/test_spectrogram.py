"""Audio spectrograms: the picture of a clip the web UI's player seeks on, and its API route."""

import io

import pytest
from PIL import Image

from fewshot.spectrogram import HEIGHT, WIDTH, spectrogram_png
from tests.conftest import HIGH, LOW, RED, png, wav


def test_spectrograms(tmp_path):
    """A clip is drawn over its whole length, at most WIDTH columns, HEIGHT rows, or as a thumbnail
    at most the width asked and half as tall; a clip shorter than one spectrum is padded; something
    that isn't audio is refused."""
    long = Image.open(io.BytesIO(spectrogram_png(wav(LOW, seconds=2))))
    assert long.size == (WIDTH, HEIGHT)
    assert long.mode == "RGB"
    f = tmp_path / "short.wav"
    f.write_bytes(wav(HIGH, seconds=0.02))
    short = Image.open(io.BytesIO(spectrogram_png(f)))
    assert short.size[1] == HEIGHT
    assert short.size[0] < WIDTH
    assert Image.open(io.BytesIO(spectrogram_png(wav(LOW, seconds=2), 240))).size == (240, 120)
    assert Image.open(io.BytesIO(spectrogram_png(f, 4000))).size == short.size  # never bigger than the full one
    with pytest.raises(ValueError, match="audio"):
        spectrogram_png(png(RED))


def test_api_spectrogram(client, task_t, monkeypatch):
    """An audio example's spectrogram is a PNG; an image task has none; a missing or unreadable
    file is a 404 or a 400."""
    ids = [e["id"] for e in client.get(f"/api/tasks/{task_t}").json()["examples"]]
    assert client.get(f"/api/tasks/{task_t}/examples/{ids[0]}/spectrogram").status_code == 400
    assert client.post("/api/tasks", json={"name": "s", "embedder": "fake:tone"}).status_code == 201
    files = [("files", ("a.wav", wav(LOW), "audio/wav"))]
    eid = client.post("/api/tasks/s/examples", data={"label": "low"}, files=files).json()["added"][0]["id"]
    r = client.get(f"/api/tasks/s/examples/{eid}/spectrogram")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    small = client.get(f"/api/tasks/s/examples/{eid}/spectrogram?size=64")
    assert Image.open(io.BytesIO(small.content)).size[1] == 32
    assert client.get(f"/api/tasks/s/examples/{eid}/spectrogram?size=8").status_code == 422
    assert client.get("/api/tasks/s/examples/nope/spectrogram").status_code == 404

    def bad(_data, _size):
        raise ValueError("Not a readable audio file")

    monkeypatch.setattr("fewshot.api_media.spectrogram_png", bad)
    assert client.get(f"/api/tasks/s/examples/{eid}/spectrogram").status_code == 400
