"""HTTP API: an example's media. Its image (or thumbnail) or audio file; the part of it highlighted
as what tells its class; and an audio example drawn as a spectrogram, to highlight a box on."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, Response

from . import errors
from .errors import ApiProblem, from_error, refusals
from .images import thumbnail
from .responses import ERRORS, PRECONDITION
from .routing import IF_MATCH, json_only, known_params, task_json
from .schemas import RegionEdit, TaskDetail
from .server import Server, Srv
from .spectrogram import spectrogram_png

router = APIRouter(responses=ERRORS, dependencies=[Depends(known_params), Depends(json_only)])
# Image ids are content hashes, so an image never changes; "private": kept by the browser only, not by
# shared caches (it may need the token). Other /api responses get "no-store" (see guard.Stamp).
CACHE_FOREVER = {"Cache-Control": "private, max-age=31536000, immutable"}
IMAGE_HEADERS = {"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; sandbox"}
IMAGE_BYTES = {"schema": {"type": "string", "format": "binary"}}


def _image(srv: Server, name: str, eid: str, size: int | None) -> FileResponse | Response:
    with refusals():
        path = srv.task(name).image_path(eid)
    audio = AUDIO_TYPES.get(path.suffix.lower())
    if size is None or audio:  # audio has no thumbnail: the file itself
        # Only ever served as an image or audio (never e.g. HTML from a crafted import), and never sniffed.
        kind = IMAGE_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or ""
        safe = audio or (kind if kind.startswith("image/") and kind != "image/svg+xml" else "application/octet-stream")
        return FileResponse(path, media_type=safe, headers={**CACHE_FOREVER, **IMAGE_HEADERS})
    data = _read(path, eid)
    try:
        data = thumbnail(data, size)
    except ValueError as e:
        raise from_error(e) from e
    return Response(data, media_type="image/jpeg", headers={**CACHE_FOREVER, **IMAGE_HEADERS})


def _read(path: Path, eid: str) -> bytes:
    """The bytes of example ``eid``'s file at ``path``: 404 if it is gone (deleted between the
    lookup and the read); 400 if it can't be read (no permission, say), as for a damaged file."""
    try:
        return path.read_bytes()
    except FileNotFoundError as e:
        raise ApiProblem(404, errors.EXAMPLE_NOT_FOUND, f"No example {eid!r}", example_id=eid) from e
    except OSError as e:  # the reason only: the path is the server's business
        raise from_error(ValueError(f"Example {eid!r}'s file can't be read: {e.strerror or type(e).__name__}")) from e


# Image extensions ``mimetypes`` doesn't know: earlier versions stored a camera's JPEG holding more
# pictures (MPO) as ``.mpo``.
IMAGE_TYPES = {".mpo": "image/jpeg"}


# How each audio extension a task stores is served (an audio-only WebM is not video/webm).
AUDIO_TYPES = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg",
               ".aac": "audio/aac", ".m4a": "audio/mp4", ".webm": "audio/webm", ".aiff": "audio/aiff"}


@router.get("/api/tasks/{name}/examples/{eid}/image", response_model=None, response_class=Response, tags=["examples"],
            summary="Get an example's image or thumbnail, or its audio file", responses={200: {
                "description": "The image file as stored (image/*, or application/octet-stream for a type not "
                               "served as an image), or with size a JPEG thumbnail; for an audio task the audio "
                               "file as stored (audio/*), with or without size",
                "content": {"image/*": IMAGE_BYTES, "audio/*": IMAGE_BYTES,
                            "application/octet-stream": IMAGE_BYTES}}})
async def example_image(srv: Srv, name: str, eid: str,
                        size: int | None = Query(None, ge=16, le=2048)) -> FileResponse | Response:
    """Serve an example's image file, or with ``size`` a JPEG scaled down to fit in that many pixels;
    an audio example's file either way."""
    return await srv.run(_image, srv, name, eid, size)


@router.put("/api/tasks/{name}/examples/{eid}/region", response_model=TaskDetail, tags=["examples"],
            summary="Highlight the part of an example that tells its class", dependencies=IF_MATCH,
            responses=PRECONDITION)
def set_region(srv: Srv, name: str, eid: str, body: RegionEdit) -> Response:
    """Learn the example from part of its image, ``region``, instead of all of it: say, the bird
    and not the branch it sits on. Images to predict are still seen whole. For audio the region is a
    box on its spectrogram: the stretch from left to right, keeping the pitches from top to bottom
    (0 and 1 keep them all). One undo step."""
    t = srv.task(name)
    with refusals():
        x0, y0, x1, y1 = body.region
        t.set_region(eid, (x0, y0, x1, y1))
    return task_json(t)


@router.delete("/api/tasks/{name}/examples/{eid}/region", response_model=TaskDetail, tags=["examples"],
               summary="Clear an example's highlight", dependencies=IF_MATCH, responses=PRECONDITION)
def clear_region(srv: Srv, name: str, eid: str) -> Response:
    """Learn the example from its whole image again."""
    t = srv.task(name)
    with refusals():
        t.set_region(eid, None)
    return task_json(t)


def _spectrogram(srv: Server, name: str, eid: str, size: int | None) -> Response:
    t = srv.task(name)
    with refusals():
        if t.media != "audio":
            raise ValueError("Only audio examples have a spectrogram; this task's are images")
        path = t.image_path(eid)
    data = _read(path, eid)
    try:
        data = spectrogram_png(data, size)
    except ValueError as e:
        raise from_error(e) from e
    return Response(data, media_type="image/png", headers={**CACHE_FOREVER, **IMAGE_HEADERS})


@router.get("/api/tasks/{name}/examples/{eid}/spectrogram", response_model=None, response_class=Response,
            tags=["examples"], summary="Get a picture of an audio example",
            responses={200: {"description": "A PNG spectrogram: time left to right over the whole clip as it is "
                                            "embedded, frequency (mel scale, up to 8 kHz) bottom to top; "
                                            "with size, at most that wide and half as tall",
                             "content": {"image/png": IMAGE_BYTES}}})
async def example_spectrogram(srv: Srv, name: str, eid: str,
                              size: int | None = Query(None, ge=32, le=1200)) -> Response:
    """Draw an audio example as a spectrogram, on which to highlight the box that tells its class (a
    region's edges are shares of this picture's width and height), or with ``size`` a thumbnail."""
    return await srv.run(_spectrogram, srv, name, eid, size)
