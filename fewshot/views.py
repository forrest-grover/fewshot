"""The parts of an image (or clip) to predict that crop search embeds, and when it does."""

from __future__ import annotations

import copy

import numpy as np

from .classifiers import Classifier, Scores, _log_softmax, _softmax, temper
from .embedders import spec_media
from .models import Region, TaskConfig

WHOLE: Region = (0.0, 0.0, 1.0, 1.0)
# The views of an image to predict that crop search embeds (``TaskConfig.crop_search``): the whole
# image and a 3x3 grid of half-size crops. On cluttered COCO photos (20 classes, the object 3-25%
# of the image; examples learnt from their objects' boxes, PE Core B/16, image only) "best" scoring
# took accuracy from 45.3/52.4/58.0/62.6% to 45.5/56.6/64.5/68.6% at 1/2/4/8 examples per class
# (5 more crops at 70% added 0.4 at most), "combined" to 47.0/55.2/61.5/64.5%. On Oxford Pets,
# where the animal fills the image, "best" lost 1.4-2.1 points and "combined" gained 0-0.5, so
# "auto" uses "combined". Without highlighted examples crop search adds 1-2 points.
IMAGE_VIEWS: tuple[Region, ...] = (WHOLE, *((x, y, x + 0.5, y + 0.5) for y in (0, 0.25, 0.5) for x in (0, 0.25, 0.5)))
# A clip's: the whole and three half-length windows. On ESC-50 (CLAP, 5 s clips; the loud stretch of
# each example as its region) neither regions nor windows changed accuracy by more than a point,
# except "best", which lost 1-1.4: CLAP already finds a short sound in a quiet clip.
AUDIO_VIEWS: tuple[Region, ...] = (WHOLE, (0.0, 0.0, 0.5, 1.0), (0.25, 0.0, 0.75, 1.0), (0.5, 0.0, 1.0, 1.0))


def views(spec: str) -> tuple[Region, ...]:
    """The views crop search embeds of each image (or clip) to predict, for embedder ``spec``."""
    return AUDIO_VIEWS if spec_media(spec) == "audio" else IMAGE_VIEWS


def crop_search(cfg: TaskConfig) -> str:
    """How ``cfg`` scores the views of images to predict: "off", "combined" or "best" ("auto" is
    "combined" if some example has a region, else "off")."""
    if cfg.crop_search != "auto":
        return cfg.crop_search
    return "combined" if any(e.region for e in cfg.examples) else "off"


def predict_views(clf: Classifier, Q: Scores, best: bool = False) -> tuple[Scores, Scores, Scores]:
    """``clf.predict_full`` of images each seen as several views, ``Q`` (images, views, dim), the
    first the whole image: each class's log-probability is that of its most probable view
    (normalised over the classes), plus unless ``best`` the whole image's; its similarity is its
    most similar view's.

    The views are fused untempered and ``clf.temperature`` is applied once to the result, so, as
    without views, the temperature changes only confidence, never the predicted class, and the
    temperature evaluation fits on these probabilities is the one that calibrates them."""
    m, v, d = Q.shape
    raw = copy.copy(clf)  # shares the fitted state; another thread may be predicting with ``clf``
    raw.temperature = 1.0
    probs, _, per_view = raw.predict_full(Q.reshape(m * v, d))
    C = probs.shape[1]
    logp = np.log(probs.clip(1e-300)).reshape(m, v, C)
    z = _log_softmax(logp.max(axis=1))
    probs = temper(_softmax(z if best else z + logp[:, 0]), clf.temperature)
    per_class = per_view.reshape(m, v, C).max(axis=1)
    return probs, per_class[np.arange(m), probs.argmax(axis=1)], per_class
