"""What a task holds, images or audio: the file extensions of each, and checking a file's bytes."""

from __future__ import annotations

from .images import IMAGE_EXTS, image_ext

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".webm", ".aiff", ".aif"}
MEDIA_EXTS = {"image": IMAGE_EXTS, "audio": AUDIO_EXTS}
NOUN = {"image": "image", "audio": "audio file"}  # one item of each, in messages


def media_ext(data: bytes, media: str = "image") -> str:
    """File extension for ``data`` from its actual format ("jpg", "wav"...), after decoding it as
    ``media``; raises ``ValueError`` if it isn't a readable file of that kind."""
    if media == "audio":
        from .audio import audio_ext  # pylint: disable=import-outside-toplevel  # loads PyAV and the embedders

        return audio_ext(data)
    return image_ext(data)
