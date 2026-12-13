"""Feature extraction: compute the 9 raw quality metrics for an image."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Mapping, Union

import numpy as np

from pcm_qar import config
from pcm_qar.errors import PcmQarError
from pcm_qar.loader import crop_border, load_image
from pcm_qar.metrics import (
    compute_all_exposure_metrics,
    compute_all_noise_metrics,
    compute_all_sharpness_metrics,
)


class ImageReadError(PcmQarError):
    """Raised when an image file cannot be read or is invalid."""


def _sanitize_float(value: float) -> float:
    """Replace NaN with 0.0 and +/-inf with +/-1e6."""
    val = float(value)
    if math.isnan(val):
        return 0.0
    if math.isinf(val):
        return 1e6 if val > 0 else -1e6
    return val


def extract_features(path: Union[str, Path]) -> Dict[str, float]:
    """Load an image, crop border, and return the 9 raw metrics in METRIC_NAMES order."""
    try:
        img, _ = load_image(path)
    except Exception as exc:
        raise ImageReadError(f"Cannot read image '{path}': {exc}") from exc

    cropped = crop_border(img)
    sharp = compute_all_sharpness_metrics(cropped)
    noise = compute_all_noise_metrics(cropped)
    expo = compute_all_exposure_metrics(cropped)
    combined = {**sharp, **noise, **expo}

    return {name: _sanitize_float(combined[name]) for name in config.METRIC_NAMES}


def features_vector(
    features_or_path: Union[Mapping[str, float], str, Path],
) -> np.ndarray:
    """Return a 1D float64 vector of the 9 metrics in METRIC_NAMES order."""
    if isinstance(features_or_path, (str, Path)):
        feats: Mapping[str, float] = extract_features(features_or_path)
    else:
        feats = features_or_path
    return np.array(
        [_sanitize_float(feats[name]) for name in config.METRIC_NAMES],
        dtype=np.float64,
    )
