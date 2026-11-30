"""Decoding images (fewshot.images): pixel limits, shrinking before embedding, transparency and
high bit depths."""

import base64
import io
import struct
import tracemalloc
import zlib

import numpy as np
import pytest
from PIL import Image, ImageOps

from fewshot import images, pipeline
from fewshot.images import load_image, to_rgb
from tests.conftest import BLUE, RED, query_files, red_blue_task
from tests.conftest import png as png_bytes


def _jpeg_of(size):
    buf = io.BytesIO()
    Image.new("RGB", size, RED).save(buf, "JPEG")
    return buf.getvalue()


def _png_of(mode, size):
    buf = io.BytesIO()
    Image.new(mode, size).save(buf, "PNG")
    return buf.getvalue()


def test_pixel_limit(monkeypatch):
    """An image over MAX_PIXELS is refused before decoding; a JPEG counts at its draft scale."""
    monkeypatch.setattr(images, "MAX_PIXELS", 10_000)
    with pytest.raises(ValueError, match=r"200x200 is over the 0\.01 megapixel limit"):
        images.load_image(_png_of("1", (200, 200)))
    with pytest.raises(ValueError, match="megapixel limit"):
        images.image_ext(_png_of("1", (200, 200)))
    monkeypatch.setattr(images, "VERIFY_SIDE", 50)
    assert images.image_ext(_jpeg_of((400, 400))) == "jpg"  # verified at 1/8 scale: 50x50


def test_images_are_shrunk_before_embedding(monkeypatch):
    """Decoded images, and PIL images passed in, are scaled to fit EMBED_MAX_SIDE."""
    assert images.load_image(_png_of("RGB", (300, 150)), max_side=100).size == (100, 50)
    assert images.load_image(_png_of("RGB", (30, 15)), max_side=100).size == (30, 15)
    monkeypatch.setattr(pipeline, "EMBED_MAX_SIDE", 64)
    assert pipeline._to_pil(_png_of("RGB", (256, 128))).size == (64, 32)  # pylint: disable=protected-access
    assert pipeline._to_pil(Image.new("L", (128, 256))).size == (32, 64)  # pylint: disable=protected-access
    assert pipeline._to_pil(Image.new("L", (16, 16))).mode == "RGB"  # pylint: disable=protected-access


def test_transparent_pixels_become_white():
    """RGBA, LA and palette transparency are composited onto white; opaque images are unchanged;
    PIL images passed to predict are turned upright too."""
    for im in (Image.new("RGBA", (4, 4), (0, 0, 0, 0)), Image.new("LA", (4, 4), (0, 0))):
        assert to_rgb(im).getpixel((0, 0)) == (255, 255, 255)
    buf = io.BytesIO()
    Image.new("P", (4, 4), 0).save(buf, "PNG", transparency=0)
    assert load_image(buf.getvalue()).getpixel((0, 0)) == (255, 255, 255)
    assert to_rgb(Image.new("RGB", (4, 4), RED)).getpixel((0, 0)) == RED
    tall = Image.new("RGB", (4, 8), RED)
    exif = tall.getexif()
    exif[0x0112] = 6  # rotated 90 degrees
    buf = io.BytesIO()
    tall.save(buf, "JPEG", exif=exif.tobytes())
    assert pipeline._to_pil(Image.open(io.BytesIO(buf.getvalue()))).size == (8, 4)  # pylint: disable=protected-access


def test_transparency_is_composited_a_strip_at_a_time(monkeypatch):
    """A large transparent image is composited on white a few rows at a time, so it never needs
    several full-size copies at once; the result is the same as compositing it whole."""
    a = np.random.default_rng(0).integers(0, 256, (37, 10, 4), dtype=np.uint8)
    rgba = Image.fromarray(a, "RGBA")
    whole = Image.alpha_composite(Image.new("RGBA", rgba.size, (255,) * 4), rgba).convert("RGB")
    sizes = []
    composite = Image.alpha_composite

    def spy(under, over):
        sizes.append(over.size)
        return composite(under, over)
    monkeypatch.setattr(Image, "alpha_composite", spy)
    monkeypatch.setattr(images, "ALPHA_CHUNK", 40)
    assert np.array_equal(np.asarray(to_rgb(rgba)), np.asarray(whole))
    assert np.array_equal(np.asarray(to_rgb(rgba.convert("LA"))),
                          np.asarray(to_rgb(rgba.convert("LA").convert("RGBA"))))
    assert set(sizes) == {(10, 4), (10, 1)}  # 4 rows at a time, then the one left


def test_lab_images_have_no_alpha():
    """A CIE L*a*b* image's "A" band is a*, not alpha: it converts as colour (Pillow's neutral is
    a = b = 128) and keeps the plain cache key."""
    buf = io.BytesIO()
    Image.new("LAB", (2, 2), (128, 128, 128)).save(buf, "TIFF")
    assert images.conversion_key(buf.getvalue()) == ""
    assert load_image(buf.getvalue()).getpixel((0, 0)) == (119, 119, 119)
    assert to_rgb(Image.new("LAB", (1, 1), (128, 0, 0))).getpixel((0, 0)) == (0, 165, 255)


def _saved(a, fmt, **kw):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, fmt, **kw)
    return buf.getvalue()


def _with_sbit(png, bits):
    """``png`` with an sBIT chunk (which Pillow doesn't write) after its IHDR."""
    body = b"sBIT" + bytes([bits])
    chunk = (1).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")
    return png[:33] + chunk + png[33:]  # signature (8) + IHDR (25)


def _gray(data):
    return np.asarray(load_image(data))[..., 0].astype(float)


def test_high_bit_depth_grayscale_is_rescaled():
    """16-bit PNG and TIFF gradients load as gradients, not clipped to white at 255; 12-bit data
    stored in 16 bits fills the 8-bit range; 32-bit and float images are scaled to their range."""
    full = np.linspace(0, 65535, 256 * 16).reshape(16, 256).astype(np.uint16)
    for fmt in ("PNG", "TIFF"):
        g = _gray(_saved(full, fmt))
        assert (g == 255).mean() < 0.01
        assert g[0, 0] == 0
        assert g[-1, -1] == 255
        assert abs(g.mean() - 127.5) < 1
    twelve = _gray(_saved((full >> 4).astype(np.uint16), "PNG"))
    assert twelve.max() == 255
    assert abs(twelve.mean() - 127.5) < 1
    big = np.asarray(to_rgb(Image.fromarray(np.array([[-100, 100_000]], np.int32))))[..., 0]
    assert big.tolist() == [[0, 255]]
    eight = np.asarray(to_rgb(Image.fromarray(np.array([[0, 200]], np.uint16))))[0, :, 0]
    assert eight.tolist() == [0, 255]  # no known depth: the brightest pixel is white
    assert np.asarray(to_rgb(Image.fromarray(np.zeros((2, 2), np.uint16)))).max() == 0
    sparse = np.zeros((40, 40), np.uint16)
    sparse[0, 0] = 9
    assert _gray(_saved(sparse, "PNG"))[0, 0] == 255  # under 0.1% lit: the brightest is white


def test_bit_depth_is_not_guessed_from_the_brightest_pixel():
    """One hot pixel doesn't change how an image is scaled (the 99.9th percentile is white), and
    neither does crossing a power of two: a scene from a 12-bit camera with its brightest pixel at
    1023 and one at 1024 look alike."""
    base = np.random.default_rng(0).integers(0, 1000, (64, 64)).astype(np.uint16)
    means = []
    for peak in (1023, 1024, 4095, 65535):
        a = base.copy()
        a[0, 0] = peak
        means.append(_gray(_saved(a, "PNG"))[1:, 1:].mean())
    assert max(means) - min(means) < 0.5
    assert abs(means[0] - 127.5) < 3


def test_white_level_from_metadata():
    """A file that says which value is white is scaled by it, so its absolute brightness is kept:
    a TIFF's MaxSampleValue or BitsPerSample, or a PNG's sBIT, which per the PNG standard means
    the samples fill all 16 bits."""
    dark = np.full((4, 4), 3000, np.uint16)
    assert (_gray(_saved(dark, "TIFF", tiffinfo={281: 4095})) == round(3000 * 255 / 4095)).all()
    assert (_gray(_saved(dark, "PNG")) == 255).all()  # no metadata: auto exposure
    assert (_gray(_with_sbit(_saved(dark, "PNG"), 12)) == round(3000 / 257)).all()
    twelve = Image.fromarray(dark)
    twelve.tag_v2 = {258: (12,)}  # type: ignore[attr-defined]  # as Pillow reads a 12-bit TIFF
    assert images.white_level(twelve) == 4095
    twelve.tag_v2 = {258: (16,)}  # type: ignore[attr-defined]
    assert images.white_level(twelve) is None
    assert images.white_level(Image.new("L", (1, 1))) is None
    assert images.white_level(Image.fromarray(dark), _png_of("L", (1, 1))) is None  # no sBIT before IDAT
    assert images.white_level(Image.fromarray(dark), b"\x89PNG\r\n\x1a\n") is None  # truncated


def test_white_level_of_a_png_opened_from_a_file(tmp_path):
    """A 16-bit PNG given as an opened PIL image keeps its sBIT chunk's white level if it was
    opened from a file (whose start is read for it); from bytes, it is auto-exposed."""
    data = _with_sbit(_saved(np.full((4, 4), 3000, np.uint16), "PNG"), 12)
    (tmp_path / "a.png").write_bytes(data)
    with Image.open(tmp_path / "a.png") as im:
        assert images.white_level(im) == 65535.0
    with Image.open(io.BytesIO(data)) as im:
        assert images.white_level(im) is None
    with Image.open(tmp_path / "a.png") as im:
        (tmp_path / "a.png").unlink()
        assert images.white_level(im) is None  # the file is gone


def test_float_images():
    """Floats from 0 to 2 are the 0..1 range, overshoot clipped (not stretched); a constant one
    isn't black; others are scaled as integers are, or stretched if they go negative."""
    unit = Image.fromarray(np.array([[0, 0.5, 1]], np.float32))
    assert np.asarray(to_rgb(unit))[0, :, 0].tolist() == [0, 128, 255]
    over = Image.fromarray(np.array([[0.5, 1.5, np.nan]], np.float32))
    assert np.asarray(to_rgb(over))[0, :, 0].tolist() == [128, 255, 0]
    assert np.asarray(to_rgb(Image.fromarray(np.full((2, 2), np.nan, np.float32)))).max() == 0
    for v in (0.5, 2.0, 200.0):
        assert np.asarray(to_rgb(Image.fromarray(np.full((3, 3), v, np.float32)))).min() > 0
    wide = np.random.default_rng(0).uniform(0, 255, (32, 32)).astype(np.float32)
    assert abs(_gray(_saved(wide, "TIFF")).mean() - wide.mean()) < 1
    signed = np.linspace(-1, 1, 1000, dtype=np.float32).reshape(10, 100)
    g = np.asarray(to_rgb(Image.fromarray(signed)))[..., 0]
    assert g[0, 0] == 0
    assert g[-1, -1] == 255
    assert abs(g.mean() - 127.5) < 1
    assert np.asarray(to_rgb(Image.fromarray(np.full((2, 2), -3.0, np.float32)))).max() == 0


def test_single_transparent_colour_becomes_white():
    """PNG's tRNS on grayscale (8- and 16-bit) and RGB makes that colour white, as for palettes."""
    gray = np.array([[0, 10, 20]], np.uint8)
    assert _gray(_saved(gray, "PNG", transparency=10)).tolist() == [[0, 255, 20]]
    deep = np.array([[0, 30000, 60000]], np.uint16)
    assert _gray(_saved(deep, "PNG", transparency=0)).tolist()[0][0] == 255
    rgb = io.BytesIO()
    Image.new("RGB", (2, 2), (1, 2, 3)).save(rgb, "PNG", transparency=(1, 2, 3))
    assert load_image(rgb.getvalue()).getpixel((0, 0)) == (255, 255, 255)
    assert load_image(_saved(gray, "PNG")).getpixel((1, 0)) == (10, 10, 10)


def test_conversion_key():
    """Images whose conversion to RGB changed get CONVERSION_KEY, judged from the header alone."""
    deep = _saved(np.zeros((2, 2), np.uint16), "PNG")
    keyed = _saved(np.zeros((2, 2), np.uint8), "PNG", transparency=0)
    assert images.conversion_key(deep) == images.conversion_key(keyed) == images.CONVERSION_KEY
    assert images.conversion_key(Image.new("F", (1, 1))) == images.CONVERSION_KEY
    for plain in (_png_of("L", (2, 2)), _jpeg_of((2, 2)), b"not an image"):
        assert images.conversion_key(plain) == ""
    assert images.conversion_key(Image.new("RGB", (1, 1))) == ""


def test_transparent_images_get_their_own_key():
    """Images with an alpha band or transparent palette entries, whose transparent pixels became
    white instead of black, get ``ALPHA_KEY``: vectors cached before that change aren't reused.
    WebP files can have alpha too, so they are opened."""
    for mode in ("RGBA", "LA", "PA"):
        assert images.conversion_key(Image.new(mode, (1, 1))) == images.ALPHA_KEY
    assert images.conversion_key(_png_of("RGBA", (2, 2))) == images.ALPHA_KEY
    pal = Image.new("P", (2, 2))
    pal.info["transparency"] = 0
    assert images.conversion_key(pal) == images.ALPHA_KEY
    assert images.conversion_key(Image.new("P", (2, 2))) == ""
    buf = io.BytesIO()
    Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(buf, "WEBP", lossless=True)
    assert images.conversion_key(buf.getvalue()) == images.ALPHA_KEY


def test_conversion_key_of_files(tmp_path):
    """Files are judged from their header; JPEG files, which can't change, aren't opened."""
    (tmp_path / "a.png").write_bytes(_saved(np.zeros((2, 2), np.uint16), "PNG"))
    (tmp_path / "b.jpg").write_bytes(b"not even a JPEG")
    assert images.conversion_key(tmp_path / "a.png") == images.CONVERSION_KEY
    assert images.conversion_key(str(tmp_path / "b.jpg")) == ""
    assert images.conversion_key(tmp_path / "missing.png") == ""


# Files found by fuzzing that Pillow fails on with errors other than OSError: a PNG with a broken
# chunk (SyntaxError) and a damaged TIFF (TypeError). zlib, then base64.
DAMAGED = {
    "broken.png": (
        "eNoBwQE+/olQTkcNChoKAAAADUlIRFIAAAAQAAAAEAgEAAAAtfo36gAAATZJREFUeJwFwT1IlAEAAND3fSkkpaWZaXZeVqCk"
        "hyJSOGQR2eBSOJS0SeRgGQVaNGRDGA1BRZjgElw/bkoEJgWCSUioRGDcQYXJJRT0I5ihol7vBV3pUx5o9ctXKTOOSHqm2wfr"
        "ttkh3C8uzztxxQ6ZtM+0Xo+dVW1Vg/CnmEBSSpFxndbcNuS3Nd8tuCjsV+iEA3LdU2ZYm0HNan0RNS1HcDNdqk/MrEeaHcMT"
        "5c776JuIEmGeXnWOimlw3F0LOmUplfLKGx2CtnSu0HZ1pswr8UJMVEraZ2PahJUGzFsRV2BElk8iNrpvyUmN8oVjolaNK/ZW"
        "lSUX9EiIibqhXrWwXqhZhbgaKa/9cMe6NUntHpoThmpcUaxDtmUJVUaNKPNSrXyDguF0t0U5Kow6Z5enprR77oxsBf7ImLVT"
        "uYQKA7bK1OKgCa2GRORbEZ62blGlqKvyxPUoVSRHxIQCmwRN6fcKXbPFdbf8E+iy1wbLmsS1yrisz1+7TbqkOIzDlmy2R6Nu"
        "czL9B0jMfd8I+RYhAAAAAElFTkSuQmCCXrDI5A=="
    ),
    "broken.tif": (
        "eNrz9NRi4GBgAGFGFgZGIEsAiBmR2MyMzGA2CLMhsQUZ2cF0HhCLIakXh7IVgFgGST0IRE1dt/bqqSSdUNNJl2I1p+ZqdS9N"
        "nTGlW3vV1VVB0lO3rAQA32cSOA=="
    ),
}


def _damaged(name):
    return zlib.decompress(base64.b64decode(DAMAGED[name]))


@pytest.mark.parametrize("name", sorted(DAMAGED))
def test_damaged_files_are_unreadable_images_not_crashes(name):
    """Whatever error Pillow raises for a damaged file, it is one unreadable image (ValueError)."""
    data = _damaged(name)
    with pytest.raises(ValueError, match=r"^Not a readable image: "):
        load_image(data)
    with pytest.raises(ValueError, match=r"^Not a readable image: "):
        images.image_ext(data)
    assert images.conversion_key(data) in {"", *images.CONVERSION_KEYS}


def test_a_damaged_file_gets_its_own_error_over_the_api(client, task_t):
    """One damaged file among good ones is a per-file error in predictions and uploads, not a
    failed request."""
    damaged = [("files", (name, _damaged(name), "image/png")) for name in sorted(DAMAGED)]
    r = client.post(f"/api/tasks/{task_t}/predict", files=[*damaged, *query_files(1)])
    assert r.status_code == 200
    assert [p["error"] is None for p in r.json()] == [False, False, True]
    r = client.post(f"/api/tasks/{task_t}/examples", data={"label": "red"}, files=[*damaged, *query_files(1)])
    assert r.status_code == 201
    assert (len(r.json()["added"]), len(r.json()["errors"])) == (1, 2)


def test_high_bit_depth_is_rescaled_without_float_copies_of_the_whole_image(monkeypatch):
    """A 16-bit image is rescaled a few rows at a time, so a small file holding a large image (a
    PNG of few values compresses hundreds of times) can't take gigabytes: under 5 bytes a pixel,
    where whole-image float64 copies took 40."""
    for name in ("SCALE_CHUNK", "STRETCH_SAMPLE"):  # small next to the image, as for a large one
        monkeypatch.setattr(images, name, 1 << 16)
    a = np.random.default_rng(0).integers(0, 65535, (2000, 2000)).astype(np.uint16)
    im = Image.fromarray(a)
    tracemalloc.start()
    try:
        out = images._to_8bit(im)  # pylint: disable=protected-access
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5 * a.size
    top = np.percentile(a.ravel()[:: max(1, a.size // images.STRETCH_SAMPLE)].astype(np.float64),
                        images.STRETCH_PERCENTILE)
    expected = np.rint(a * (255 / top)).clip(0, 255).astype(np.uint8)
    assert np.array_equal(np.asarray(out), expected)


def test_images_are_turned_upright_without_a_copy(monkeypatch):
    """A JPEG with an EXIF rotation is decoded turned upright, pixel for pixel as Pillow turns it;
    one without is decoded with a single copy of its pixels (the conversion to RGB), not two."""
    a = np.random.default_rng(0).integers(0, 256, (8, 4, 3), dtype=np.uint8)
    tall = Image.fromarray(a)
    exif = tall.getexif()
    exif[0x0112] = 6  # rotated 90 degrees
    buf = io.BytesIO()
    tall.save(buf, "JPEG", exif=exif.tobytes())
    upright = ImageOps.exif_transpose(Image.open(io.BytesIO(buf.getvalue())))
    out = load_image(buf.getvalue())
    assert (out.size, np.array_equal(np.asarray(out), np.asarray(upright))) == ((8, 4), True)
    data = _png_of("RGB", (5, 3))
    expected = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    copies = []
    copy = Image.Image.copy

    def spy(im):
        copies.append(im.size)
        return copy(im)
    monkeypatch.setattr(Image.Image, "copy", spy)
    assert np.array_equal(np.asarray(load_image(data)), expected)
    assert copies == [(5, 3)]


EPS = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nnewpath 0 0 moveto 10 10 lineto stroke\nshowpage\n%%EOF\n"


def _encoded(fmt, im=None, **kw):
    buf = io.BytesIO()
    (im or Image.new("RGB", (16, 16), RED)).save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["PCX", "TGA", "ICO", "QOI", "SGI", "DDS", "PPM", "JPEG2000"])
def test_new_images_are_only_in_formats_browsers_show(fmt, tmp_path):
    """Formats Pillow reads but that aren't behind IMAGE_EXTS (shown by browsers) aren't taken as
    new images, as junk isn't; earlier versions took them, so a stored one is still read, with
    the cache key it always had."""
    data = _encoded(fmt, Image.new("RGBA", (16, 16), (*RED, 128)) if fmt in {"ICO", "TGA", "QOI"} else None)
    with pytest.raises(ValueError, match=r"^Not a readable image: unrecognised file format$"):
        images.image_ext(data)
    assert load_image(data).size == (16, 16)
    fmt_name = str(Image.open(io.BytesIO(data)).format).lower()
    assert images.image_exts(data) == (fmt_name,)
    (tmp_path / f"a.{fmt_name}").write_bytes(data)
    with Image.open(io.BytesIO(data)) as im:  # as keys were made before formats were limited
        key = images._changed(im)  # pylint: disable=protected-access
    assert images.conversion_key(data) == images.conversion_key(tmp_path / f"a.{fmt_name}") == key
    if fmt in {"ICO", "TGA", "QOI"}:
        assert key == images.ALPHA_KEY


def _iptc_wrapping(data):
    """An IPTC file whose image is ``data`` (Pillow opens it in any format it reads)."""
    def field(record, dataset, value):
        return bytes([0x1C, record, dataset]) + struct.pack(">H", len(value)) + value

    return (field(3, 60, b"\x01\x00") + field(3, 20, struct.pack(">I", 8)) + field(3, 30, struct.pack(">I", 8))
            + field(3, 120, b"\x05") + field(8, 10, data) + b"\x00" * 5)


@pytest.mark.parametrize("data", [EPS, _iptc_wrapping(EPS)], ids=["eps", "eps-in-iptc"])
def test_an_eps_is_never_opened(data, tmp_path, monkeypatch):
    """An EPS, which Pillow draws by running Ghostscript, is an unreadable image whether new or
    stored, and so is an IPTC file wrapping one: Ghostscript never runs."""
    from PIL import EpsImagePlugin  # pylint: disable=import-outside-toplevel

    def no(*_a, **_kw):
        raise AssertionError("Ghostscript ran")

    monkeypatch.setattr(EpsImagePlugin, "Ghostscript", no)
    monkeypatch.setattr(EpsImagePlugin, "has_ghostscript", lambda: True)
    with pytest.raises(ValueError, match=r"^Not a readable image: unrecognised file format$"):
        images.image_ext(data)
    with pytest.raises(ValueError, match=r"^Not a readable image: unrecognised file format$"):
        load_image(data)
    with pytest.raises(ValueError, match=r"^Not a readable image: unrecognised file format$"):
        images.image_exts(data)
    (tmp_path / "a.eps").write_bytes(data)
    assert images.conversion_key(data) == images.conversion_key(tmp_path / "a.eps") == ""


def test_each_format_behind_the_extensions_is_read():
    """Every format behind IMAGE_EXTS (AVIF included) is read and named by an extension among
    them; a camera's JPEG holding more pictures (MPO) is a JPEG, stored as .jpg though earlier
    versions stored it as .mpo."""
    a = Image.new("RGB", (8, 8), RED)
    for fmt in images.IMAGE_FORMATS:
        assert "." + images.image_ext(_encoded(fmt, a)) in images.IMAGE_EXTS
    assert images.image_ext(_encoded("AVIF", a)) == "avif"
    data = _encoded("MPO", a, save_all=True, append_images=[a])
    assert Image.open(io.BytesIO(data)).format == "MPO"
    assert images.image_ext(data) == "jpg"
    assert images.image_exts(data) == ("jpg", "mpo")
    assert images.image_exts(_encoded("JPEG", a)) == ("jpg", "jpeg")


def test_a_task_holding_an_image_in_a_format_no_longer_taken_still_predicts(ws):
    """An example stored in a format earlier versions took (AVIF, ICO...) still trains the task."""
    t = red_blue_task(ws)
    for ex, fmt in zip(t.config.examples, ("ICO", "PPM"), strict=False):
        (t.path / ex.file).write_bytes(_encoded(fmt, Image.new("RGB", (16, 16), RED if ex.label == "red" else BLUE)))
    pred = pipeline.Pipeline(ws).predict(t, [png_bytes(RED, noise=5, seed=7)])[0]
    assert pred.label == "red"
