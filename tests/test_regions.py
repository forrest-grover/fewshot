"""Highlighted regions of examples, crop search over images to predict, and audio spectrograms."""

import io

import numpy as np
import pytest
from PIL import Image

from fewshot import cli_data
from fewshot.cache import EmbeddingCache, image_keys, prune_unused, region_key
from fewshot.classifiers import Classifier, temper
from fewshot.embedders import cache_namespace
from fewshot.evaluate import evaluate_task
from fewshot.models import MIN_REGION, Example, check_region
from fewshot.pipeline import Crop, Pipeline, _cut, new_classifier
from fewshot.spectrogram import HEIGHT, WIDTH, _mel, band_pass, spectrogram_png
from fewshot.spectrogram import RATE as SPECTROGRAM_RATE
from fewshot.views import AUDIO_VIEWS, IMAGE_VIEWS, WHOLE, crop_search, predict_views, views
from tests.conftest import BLUE, GREEN, HIGH, LOW, RED, TONE_RATE, ToneEmbedder, png, tone, wav

GREY = (128, 128, 128)
LEFT = (0.0, 0.0, 0.5, 1.0)  # the left half
TONE = ToneEmbedder()


def halves(left, right, size=16):
    """PNG bytes: the left half of the image ``left``, the right half ``right``."""
    a = np.zeros((size, size, 3), np.uint8)
    a[:, : size // 2], a[:, size // 2 :] = left, right
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    return buf.getvalue()


def corner(rgb, rest=GREY, size=16):
    """PNG bytes of an image of ``rest`` with its top left quarter ``rgb``."""
    a = np.full((size, size, 3), rest, np.uint8)
    a[: size // 2, : size // 2] = rgb
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    return buf.getvalue()


def lit_task(ws, name="t"):
    """Task with a red and a blue example, each the left half of an image whose right half is
    green, highlighted; plus a plain green one. Returns it and the ids of the two highlighted."""
    t = ws.create(name, embedder="fake:color")
    r = t.add_example(halves(RED, GREEN), "red")
    b = t.add_example(halves(BLUE, GREEN), "blue")
    t.add_example(png(GREEN), "green")
    t.set_region(r.id, LEFT)
    t.set_region(b.id, LEFT)
    return t, r.id, b.id


def wav_with_gap(freq, rate=TONE_RATE):
    """WAV bytes: half a second of silence, then half a second of a tone at ``freq``."""
    return wav_bytes(np.concatenate([np.zeros(rate // 2, np.float32), tone(freq, 0.5, 0, rate)]), rate)


def wav_bytes(x, rate=TONE_RATE):
    """WAV bytes (16-bit PCM, mono) of samples ``x`` in [-1, 1]."""
    import wave  # pylint: disable=import-outside-toplevel

    buf = io.BytesIO()
    with wave.Wave_write(buf) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _q_shape(data):
    """The shape of ``data.Q``, which must be set."""
    assert data.Q is not None
    return data.Q.shape


# ---- the model -------------------------------------------------------------------------------------
def test_a_region_is_a_box_inside_the_image():
    """Coordinates are shares from 0 to 1, rounded to 4 places; a box must be at least
    MIN_REGION wide and tall, with its right and bottom past its left and top."""
    assert check_region((0.123456, 0, 1, 0.5)) == (0.1235, 0.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        check_region((0, 0, 1.2, 1))
    with pytest.raises(ValueError, match="at least"):
        check_region((0.5, 0, 0.5 + MIN_REGION / 2, 1))
    with pytest.raises(ValueError, match="at least"):
        check_region((0.6, 0, 0.4, 1))
    assert Example(id="a" * 16, file=f"images/{'a' * 16}.png", label="x", region=(0, 0, 0.5, 0.5)).region == (
        0.0, 0.0, 0.5, 0.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        Example(id="a" * 16, file=f"images/{'a' * 16}.png", label="x", region=(0, 0, 2, 2))


def test_highlighting_an_example_is_saved_and_undone(ws):
    """set_region stores the box (one undo step each), None clears it; an unknown id or a bad box
    changes nothing."""
    t, rid, _ = lit_task(ws)
    assert ws.get("t").example(rid).region == LEFT
    t.set_region(rid, None)
    assert t.example(rid).region is None
    t.undo()
    assert ws.get("t").example(rid).region == LEFT
    rev = t.config.revision
    with pytest.raises(KeyError):
        t.set_region("nope", LEFT)
    with pytest.raises(ValueError, match="at least"):
        t.set_region(rid, (0, 0, 0.001, 1))
    assert t.config.revision == rev


def test_an_audio_region_is_a_box_on_the_spectrogram(ws):
    """An audio region keeps its top and bottom: the band of frequencies it covers."""
    t = ws.create("s", embedder="fake:tone")
    e = t.add_example(wav(LOW), "low")
    t.set_region(e.id, (0.25, 0.4, 0.75, 0.6))
    assert t.example(e.id).region == (0.25, 0.4, 0.75, 0.6)


# ---- embedding ------------------------------------------------------------------------------------
def test_a_highlighted_example_is_learnt_from_its_region(ws):
    """The example is embedded as its region (cached under its id plus the region's key), and
    whole when asked; the data's Q holds the examples as images to predict."""
    t, rid, _ = lit_task(ws)
    pipe = Pipeline(ws)
    red = pipe.embed_images("fake:color", [(None, png(RED))])[0]
    X = pipe.example_embeddings(t)
    W = pipe.example_embeddings(t, whole=True)
    assert X[0] @ red > 0.999 > W[0] @ red
    assert np.allclose(X[2], W[2])  # not highlighted: the same either way
    ns = cache_namespace("fake:color")
    assert rid + region_key(LEFT) in pipe.cache.get_many(ns, [rid + region_key(LEFT)])
    t.update_settings(crop_search="off")
    d = pipe.class_data(t)
    assert d.Q is not None
    assert np.allclose(d.Q, W)
    assert np.allclose(d.X, X)
    assert _q_shape(pipe.class_data(t, exclude={0})) == (2, 3)
    t.update_settings(crop_search="auto")
    assert _q_shape(pipe.class_data(t)) == (3, len(IMAGE_VIEWS), 3)
    t.set_region(rid, None)
    t.set_region(t.config.examples[1].id, None)
    assert crop_search(t.config) == "off"
    assert pipe.class_data(t).Q is None
    assert pipe.near_duplicates(t, threshold=0.0)  # compares the whole images


def test_views_of_images_decode_each_once(ws, monkeypatch):
    """embed_views returns (items, views, dim), decodes each source once for all its views, and
    reports an unreadable item once, by its own index."""
    pipe = Pipeline(ws)
    assert pipe.embed_views("fake:color", []).shape == (0, len(IMAGE_VIEWS), 0)
    calls = []
    real = Image.open

    def counting(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr("fewshot.images.Image.open", counting)
    errors: dict[int, str] = {}
    V = pipe.embed_views("fake:color", [(None, corner(RED)), (None, b"junk")], errors)
    assert V.shape == (2, len(IMAGE_VIEWS), 3)
    assert list(errors) == [1]
    assert not V[1].any()
    red = pipe.embed_images("fake:color", [(None, png(RED))])[0]
    assert V[0, 1] @ red > 0.999  # the top left crop
    assert len(calls) <= 4  # a couple per source, not one per view


def test_cutting_images_and_clips():
    """The whole box is the source itself; a part is at least a pixel or a sample."""
    im = Image.new("RGB", (10, 10))
    assert _cut(im, WHOLE, TONE) is im
    assert _cut(im, (0.0, 0.0, 0.01, 0.01), TONE).size == (1, 1)
    x = np.arange(100, dtype=np.float32)
    assert np.array_equal(_cut(x, (0.25, 0, 0.5, 1), TONE), x[25:50])
    assert len(_cut(x, (1.0, 0, 1.0, 1), TONE)) == 1
    assert Crop(b"x", LEFT).box == LEFT


def test_views_by_media():
    """Images get the whole and a 3x3 grid of half-size crops; clips the whole and 3 windows."""
    assert views("fake:color") == IMAGE_VIEWS
    assert len(IMAGE_VIEWS) == 10
    assert views("fake:tone") == AUDIO_VIEWS
    assert AUDIO_VIEWS[0] == WHOLE


# ---- predicting -----------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["combined", "best", "off"])
def test_crop_search_finds_a_small_object(ws, mode):
    """A query that is mostly grey with a red corner: the crops find the red, so crop search
    predicts red; the probabilities sum to 1 and evidence comes from the whole image."""
    t, _, _ = lit_task(ws)
    t.update_settings(crop_search=mode)
    pipe = Pipeline(ws)
    preds = pipe.predict(t, [corner(RED), corner(BLUE), b"junk"], evidence=1)
    assert preds[2].error
    if mode != "off":
        assert [p.label for p in preds[:2]] == ["red", "blue"]
    for p in preds[:2]:
        assert sum(p.scores.values()) == pytest.approx(1.0)
        assert len(p.evidence) == 1


def test_predict_views_best_and_combined(ws):
    """``best`` takes each class's best view; combined adds the whole image's log-probability."""
    t, _, _ = lit_task(ws)
    pipe = Pipeline(ws)
    clf = new_classifier(t.config).fit(pipe.class_data(t))
    Q = pipe.embed_views("fake:color", [(None, corner(RED))])
    pb, sb, cb = predict_views(clf, Q, best=True)
    pc, sc, cc = predict_views(clf, Q)
    assert pb.shape == pc.shape == (1, 3)
    assert np.allclose(cb, cc)
    assert sb == sc
    assert pb[0].sum() == pytest.approx(1)
    assert pc[0].sum() == pytest.approx(1)


class _Fixed(Classifier):  # pylint: disable=abstract-method  # never fitted: its probabilities are given
    """A classifier whose probabilities for the queries are given (``P``), tempered as a real one's are."""

    def __init__(self, P):
        super().__init__()
        self.P = P

    def predict_full(self, Q):
        p = temper(self.P, self.temperature)
        return p, p.max(1), p


def test_a_temperature_never_changes_a_crop_search_prediction():
    """The views are fused untempered and the task's temperature applied once, to the result: under
    crop search, as without, it changes confidence and never the predicted class."""
    rng = np.random.default_rng(0)
    m, v, C = 500, len(IMAGE_VIEWS), 5
    clf = _Fixed(rng.dirichlet(np.full(C, 0.5), size=m * v))
    Q = np.zeros((m, v, 3))
    for best in (False, True):
        clf.temperature = 1.0
        base = predict_views(clf, Q, best)[0]
        for T in (0.1, 0.5, 2.0, 10.0):
            clf.temperature = T
            p = predict_views(clf, Q, best)[0]
            assert np.allclose(p, temper(base, T))
            assert (p.argmax(1) == base.argmax(1)).all()
            assert clf.temperature == T  # left as it was, for other threads predicting with it


def test_audio_regions_and_window_search(ws):
    """An audio example highlighted where its tone is, and window search over clips to predict."""
    t = ws.create("s", embedder="fake:tone")
    lo = t.add_example(wav_with_gap(LOW), "low")
    hi = t.add_example(wav_with_gap(HIGH), "high")
    for e in (lo, hi):
        t.set_region(e.id, (0.5, 0, 1, 1))
    t.update_settings(crop_search="best")
    preds = Pipeline(ws).predict(t, [wav_with_gap(LOW), wav_with_gap(HIGH), png(RED)])
    assert [p.label for p in preds[:2]] == ["low", "high"]
    assert "Not a readable" in (preds[2].error or "")
    assert _q_shape(Pipeline(ws).class_data(t)) == (2, len(AUDIO_VIEWS), 3)
    pil = Pipeline(ws).predict(t, [Image.new("RGB", (4, 4))])
    assert pil[0].error


def _share(hz):
    """How far down the spectrogram (a share of its height from the top) ``hz`` is drawn."""
    return 1 - float(_mel(hz) / _mel(SPECTROGRAM_RATE / 2))


def test_an_audio_region_keeps_only_its_band_of_frequencies(ws):
    """A clip of two tones highlighted around one of them is learnt as that tone alone; a box up to
    the spectrogram's top keeps everything above it as well, and a full-height box keeps it all."""
    t = ws.create("s", embedder="fake:tone")
    pipe = Pipeline(ws)
    mixed = (tone(LOW) + tone(HIGH)) / 2
    e = t.add_example(wav_bytes(mixed), "mixed")
    band = {LOW: 0, HIGH: 2}  # ToneEmbedder's vector: the energy around LOW, MID and HIGH
    for box, kept in [((0, _share(HIGH * 1.2), 1, _share(HIGH / 1.2)), HIGH),
                      ((0, _share(LOW * 1.2), 1, 1), LOW),
                      ((0, 0, 1, _share(LOW * 2)), HIGH)]:
        t.set_region(e.id, box)
        (x,) = pipe.example_embeddings(t)
        assert x[band[kept]] > 0.9, box
        assert x[band[LOW + HIGH - kept]] < 0.05, box
    t.set_region(e.id, (0, 0, 0.99, 1))
    (x,) = pipe.example_embeddings(t)
    assert min(x[0], x[2]) > 0.5
    x = np.arange(10, dtype=np.float32)
    assert band_pass(x, 8000, 0, 1) is x


# ---- evaluation -----------------------------------------------------------------------------------
@pytest.mark.parametrize(("classifier", "mode"), [("gda", "off"), ("gda", "combined"), ("gda", "best"),
                                                  ("prototype", "off"), ("knn", "auto")])
def test_cross_validation_predicts_held_out_examples_as_new_images(ws, classifier, mode):
    """With regions, held-out examples are scored whole (or as their views with crop search),
    never as their region; the closed-form leave-one-out is not used then."""
    t, _, _ = lit_task(ws)
    for i in range(2):
        t.add_example(halves(RED, GREEN, size=16 + 2 * i), "red")
        t.add_example(halves(BLUE, GREEN, size=16 + 2 * i), "blue")
        t.add_example(png(GREEN, noise=5, seed=i), "green")
    t.update_settings(classifier=classifier, crop_search=mode)
    r = evaluate_task(Pipeline(ws), t)
    assert r["n_scored"] == len(t.config.examples)


# ---- the cache ------------------------------------------------------------------------------------
def test_pruning_keeps_region_and_view_vectors(ws):
    """The vectors of highlighted regions, and with crop search of every example's and inbox
    image's views, survive pruning; a cleared region's go."""
    t, rid, bid = lit_task(ws)
    t.add_to_inbox([(corner(RED), "q.png")])
    pipe = Pipeline(ws)
    pipe.class_data(t)
    pipe.inbox_suggestions(t)
    keys = image_keys(rid, [LEFT]) + image_keys(t.config.inbox[0].id, IMAGE_VIEWS[1:])
    ns = cache_namespace("fake:color")
    before = set(EmbeddingCache(ws.cache_path).get_many(ns, list(keys)))
    assert rid + region_key(LEFT) in before
    assert t.config.inbox[0].id + region_key(IMAGE_VIEWS[1]) in before
    cleared = bid + region_key(LEFT)
    assert cleared in EmbeddingCache(ws.cache_path).get_many(ns, [cleared])
    t.set_region(bid, None)
    prune_unused(ws)
    cache = EmbeddingCache(ws.cache_path)
    assert set(cache.get_many(ns, list(keys))) == before
    assert not cache.get_many(ns, [cleared])


def test_region_keys():
    """A region's key suffix lists its edges; image_keys adds each region's keys to the image's."""
    assert region_key((0, 0, 0.5, 1)) == ":box=0.0000,0.0000,0.5000,1.0000"
    assert len(image_keys("a", [LEFT, WHOLE])) == 3 * len(image_keys("a"))


# ---- spectrograms ---------------------------------------------------------------------------------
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


# ---- API ------------------------------------------------------------------------------------------
def test_api_regions(client, task_t):
    """PUT sets an example's region, DELETE clears it; a bad box is refused."""
    ids = [e["id"] for e in client.get(f"/api/tasks/{task_t}").json()["examples"]]
    url = f"/api/tasks/{task_t}/examples/{ids[0]}/region"
    r = client.put(url, json={"region": [0.1, 0.2, 0.6, 0.9]})
    assert r.status_code == 200
    assert r.json()["examples"][0]["region"] == [0.1, 0.2, 0.6, 0.9]
    assert r.json()["crop_search"] == "auto"
    assert client.delete(url).json()["examples"][0]["region"] is None
    assert client.put(url, json={"region": [0.1, 0.2, 0.6]}).status_code == 422
    assert client.put(url, json={"region": [0.1, 0.2, 1.6, 0.9]}).status_code == 400
    assert client.put(f"/api/tasks/{task_t}/examples/nope/region", json={"region": [0, 0, 1, 1]}).status_code == 404
    t = client.patch(f"/api/tasks/{task_t}", json={"crop_search": "best"}).json()
    assert t["crop_search"] == "best"
    assert client.patch(f"/api/tasks/{task_t}", json={"crop_search": "on"}).status_code == 422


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


# ---- CLI ------------------------------------------------------------------------------------------
def test_cli_regions(run, root):
    """`fewshot example region` sets and clears a highlight, which `example ls` shows; it needs
    the 4 edges or --clear, and refuses a bad box; `config --crop-search` sets the scoring."""
    folder = root.parent / "imgs"
    (folder / "red").mkdir(parents=True)
    (folder / "red" / "a.png").write_bytes(halves(RED, GREEN))
    assert run("create", "t", "-e", "fake:color").exit_code == 0
    assert run("import", "t", folder).exit_code == 0
    eid = run("example", "ls", "t").output.split()[0]
    r = run("example", "region", "t", eid, 0, 0, 0.5, 1)
    assert r.exit_code == 0
    assert "Highlight saved" in r.output
    assert "@0,0,0.5,1" in run("example", "ls", "t").output
    r = run("example", "region", "t", eid, "--clear")
    assert r.exit_code == 0
    assert "Highlight cleared" in r.output
    assert "@" not in run("example", "ls", "t").output
    for bad in ([eid], [eid, 0, 0, 1], [eid, 0, 0, 1, 1, "--clear"]):
        assert run("example", "region", "t", *bad).exit_code == 2
    assert run("example", "region", "t", eid, 0, 0, 0.001, 1).exit_code == 1
    assert run("example", "region", "t", "ffff0000", 0, 0, 1, 1).exit_code == 1
    r = run("config", "t", "--crop-search", "best")
    assert r.exit_code == 0
    assert "crop_search: best" in r.output
    assert cli_data.example_region.__doc__
