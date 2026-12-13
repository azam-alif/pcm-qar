"""Where the GUI stores its calibration (never in the working directory).

Pure Python, no Qt. The calibration lives in
``<user-data-dir>/pcm-qar/calibration/`` next to (never inside) the
engine's DeBCR ``weights/`` folder. ``PCM_QAR_HOME``, when set, is the
pcm-qar data folder itself, matching the engine's convention.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Optional, Union

from platformdirs import user_data_dir


@dataclass
class CalibrationInfo:
    """Sidecar metadata describing the GUI-saved calibration."""

    version: str
    date: str
    n_images: int

    @property
    def package_version(self) -> str:
        """Alias for version (the key used in weights.json)."""
        return self.version


def _base_dir() -> Path:
    """Return the pcm-qar user data folder (tests redirect this)."""
    env_home = os.environ.get("PCM_QAR_HOME")
    if env_home:
        return Path(env_home)
    return Path(user_data_dir("pcm-qar", appauthor=False))


def calibration_dir() -> Path:
    """Return the folder holding the GUI calibration files."""
    return _base_dir() / "calibration"


def weights_path() -> Path:
    """Return the path of the GUI-saved weights.json."""
    return calibration_dir() / "weights.json"


def meta_path() -> Path:
    """Return the path of the calibration sidecar metadata file."""
    return calibration_dir() / "calibration_meta.json"


def is_calibrated() -> bool:
    """True when a GUI-saved weights file exists."""
    return weights_path().is_file()


def load_info() -> Optional[CalibrationInfo]:
    """Load calibration sidecar metadata, or None if missing/corrupt."""
    path = meta_path()
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    version = raw.get("version")
    date_str = raw.get("date")
    n_images = raw.get("n_images")
    if not isinstance(version, str) or not isinstance(date_str, str):
        return None
    if not isinstance(n_images, int) or isinstance(n_images, bool):
        return None
    return CalibrationInfo(version=version, date=date_str, n_images=n_images)


def _info_from_result(result: Any) -> CalibrationInfo:
    """Build CalibrationInfo from a CalibrationResult/Calibration/info."""
    if isinstance(result, CalibrationInfo):
        return result
    calibration = getattr(result, "calibration", None)
    if calibration is not None:
        return CalibrationInfo(
            version=str(calibration.package_version),
            date=date.today().isoformat(),
            n_images=int(getattr(result, "n_used", calibration.n_images)),
        )
    version = getattr(result, "package_version", None) or getattr(result, "version", "")
    n_images = getattr(result, "n_images", None)
    if n_images is None:
        n_images = getattr(result, "n_used", 0)
    return CalibrationInfo(
        version=str(version), date=date.today().isoformat(), n_images=int(n_images)
    )


def save_info(result: Any) -> CalibrationInfo:
    """Atomically write the calibration sidecar metadata for ``result``."""
    info = _info_from_result(result)
    directory = calibration_dir()
    directory.mkdir(parents=True, exist_ok=True)
    target: Union[str, Path] = meta_path()
    fd, tmp_name = tempfile.mkstemp(
        dir=str(directory), prefix=".calibration_meta-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {"version": info.version, "date": info.date, "n_images": info.n_images},
                f,
                indent=2,
            )
            f.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return info
