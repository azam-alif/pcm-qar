"""In-process DeBCR model loading and inference (lazy TensorFlow/debcr imports)."""

from __future__ import annotations

import contextlib
import io
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from pcm_qar import config
from pcm_qar.errors import PcmQarError


class RestoreError(PcmQarError, RuntimeError):
    """Raised when DeBCR restoration cannot run (missing package, weights, or failure)."""


def get_pcm_qar_home(home_override: Optional[Path] = None) -> Path:
    """Return the pcm-qar user data directory."""
    if home_override is not None:
        return Path(home_override)
    env_home = os.environ.get("PCM_QAR_HOME")
    if env_home:
        return Path(env_home)
    if sys.platform.startswith("win"):
        local_app = os.environ.get("LOCALAPPDATA")
        base = Path(local_app) if local_app else Path.home() / "AppData" / "Local"
        return base / "pcm-qar"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "pcm-qar"
    return Path.home() / ".local" / "share" / "pcm-qar"


def get_weights_root(home_override: Optional[Path] = None) -> Path:
    """Return the directory where DeBCR weights are stored."""
    env_dir = os.environ.get("PCM_QAR_WEIGHTS_DIR")
    if env_dir:
        return Path(env_dir)
    return get_pcm_qar_home(home_override) / "weights"


def resolve_weights_dir(home_override: Optional[Path] = None) -> Path:
    """Locate the extracted DeBCR checkpoint directory, or raise RestoreError."""
    root = get_weights_root(home_override)
    if (root / "checkpoint").is_file():
        return root
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "checkpoint").is_file():
                return child
    raise RestoreError(
        f"DeBCR weights not found in '{root}'. "
        "Run `pcm-qar setup` first (or pass `--no-restore`)."
    )


def _import_debcr() -> Any:
    """Lazily import debcr after silencing TensorFlow log noise."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    logging.getLogger("absl").setLevel(logging.ERROR)
    try:
        import debcr  # type: ignore
    except ImportError as exc:
        raise RestoreError(
            "DeBCR restoration requires the `restore` extra. "
            'Install it with `pip install ".[restore]"` or run with `--no-restore`.'
        ) from exc
    return debcr


def load_model(home_override: Optional[Path] = None) -> Any:
    """Load the trained DeBCR model once for reuse across a session."""
    weights_dir = resolve_weights_dir(home_override)
    debcr = _import_debcr()
    with contextlib.redirect_stdout(io.StringIO()):
        model = debcr.model.init(str(weights_dir), input_size=config.PATCH_SIZE)
    return model


def ensure_restore_ready(home_override: Optional[Path] = None) -> Any:
    """Verify TensorFlow/debcr and weights are present, and return the loaded model."""
    return load_model(home_override)


def predict_patches(
    patches: np.ndarray,
    model: Optional[Any] = None,
    batch_size: int = 32,
    home_override: Optional[Path] = None,
) -> np.ndarray:
    """Run DeBCR inference on prepared patches of shape (N, 128, 128)."""
    if patches.ndim != 3 or patches.shape[1:] != (config.PATCH_SIZE, config.PATCH_SIZE):
        raise ValueError(
            f"Expected patches of shape (N, {config.PATCH_SIZE}, {config.PATCH_SIZE}), "
            f"got {patches.shape}."
        )
    if model is None:
        model = load_model(home_override)
    debcr = _import_debcr()

    arr = np.asarray(patches, dtype=np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        pred = debcr.model.predict(model, arr, batch_size=batch_size)

    pred = np.asarray(pred, dtype=np.float32)
    # debcr.model.predict squeezes 1-patch inputs to 2D (128, 128)
    if pred.ndim == 2:
        pred = pred[None, :, :]
    return pred
