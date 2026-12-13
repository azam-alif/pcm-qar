"""Calibration weights dataclass, JSON serialization, and strict validation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Union

from pcm_qar import __version__, config
from pcm_qar.errors import PcmQarError

SCHEMA_VERSION = 1


class CalibrationError(PcmQarError, ValueError):
    """Raised when a calibration/weights file is missing, malformed, or invalid."""


@dataclass
class Calibration:
    """Self-contained calibration parameters for scoring microscopy images."""

    metric_names: List[str]
    weights: List[float]
    mins: List[float]
    maxs: List[float]
    directions: List[str]
    n_images: int
    rating_max: float = config.RATING_MAX
    ridge_lambda: float = config.RIDGE_LAMBDA
    train_rmse: float = 0.0
    train_mae: float = 0.0
    train_spearman: float = 0.0
    package_version: str = __version__
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.metric_names = list(self.metric_names)
        self.weights = [float(x) for x in self.weights]
        self.mins = [float(x) for x in self.mins]
        self.maxs = [float(x) for x in self.maxs]
        self.directions = list(self.directions)
        self.n_images = int(self.n_images)
        self.rating_max = float(self.rating_max)
        self.ridge_lambda = float(self.ridge_lambda)
        self.train_rmse = float(self.train_rmse)
        self.train_mae = float(self.train_mae)
        self.train_spearman = float(self.train_spearman)
        self.schema_version = int(self.schema_version)
        self.validate()

    def validate(self) -> None:
        """Strictly validate all calibration fields."""
        if self.schema_version != SCHEMA_VERSION:
            raise CalibrationError(
                f"Unsupported weights schema_version {self.schema_version} "
                f"(expected {SCHEMA_VERSION})."
            )
        n_metrics = len(config.METRIC_NAMES)
        if self.metric_names != list(config.METRIC_NAMES):
            raise CalibrationError(
                f"metric_names must match {list(config.METRIC_NAMES)}, "
                f"got {self.metric_names}."
            )
        for field_name, seq in (
            ("weights", self.weights),
            ("mins", self.mins),
            ("maxs", self.maxs),
            ("directions", self.directions),
        ):
            if len(seq) != n_metrics:
                raise CalibrationError(
                    f"'{field_name}' must have length {n_metrics}, got {len(seq)}."
                )

        for i, w in enumerate(self.weights):
            if not math.isfinite(w) or w < 0.0:
                raise CalibrationError(
                    f"Invalid weight at index {i} ({self.metric_names[i]}): {w} (must be >= 0)."
                )
        w_sum = sum(self.weights)
        if abs(w_sum - 1.0) > 1e-6:
            raise CalibrationError(
                f"Weights must sum to 1.0 within 1e-6, got {w_sum:.9f}."
            )

        for i, (lo, hi) in enumerate(zip(self.mins, self.maxs)):
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise CalibrationError(
                    f"Non-finite min/max for '{self.metric_names[i]}': [{lo}, {hi}]."
                )
            if lo > hi:
                raise CalibrationError(
                    f"min > max for '{self.metric_names[i]}': {lo} > {hi}."
                )

        for i, d in enumerate(self.directions):
            if d not in ("H", "L"):
                raise CalibrationError(
                    f"Invalid direction '{d}' for '{self.metric_names[i]}' (must be 'H' or 'L')."
                )

        if self.n_images < 1:
            raise CalibrationError(f"n_images must be >= 1, got {self.n_images}.")
        if not math.isfinite(self.rating_max) or self.rating_max <= 0.0:
            raise CalibrationError(f"rating_max must be > 0, got {self.rating_max}.")

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary matching the schema."""
        data = asdict(self)
        # Put schema_version and package_version first for readability
        ordered = {
            "schema_version": data["schema_version"],
            "package_version": data["package_version"],
            "metric_names": data["metric_names"],
            "weights": data["weights"],
            "mins": data["mins"],
            "maxs": data["maxs"],
            "directions": data["directions"],
            "n_images": data["n_images"],
            "rating_max": data["rating_max"],
            "ridge_lambda": data["ridge_lambda"],
            "train_rmse": data["train_rmse"],
            "train_mae": data["train_mae"],
            "train_spearman": data["train_spearman"],
        }
        return ordered

    def save(self, path: Union[str, Path]) -> Path:
        """Save calibration to a JSON file."""
        self.validate()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.write("\n")
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Calibration":
        """Load and strictly validate a calibration JSON file."""
        in_path = Path(path)
        if not in_path.exists():
            raise CalibrationError(
                f"Weights file not found: {in_path}. Run `pcm-qar calibrate` first."
            )
        try:
            with in_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:
            raise CalibrationError(f"Cannot parse weights file '{in_path}': {exc}") from exc

        if not isinstance(raw, dict):
            raise CalibrationError(f"Weights file '{in_path}' must contain a JSON object.")

        required = (
            "schema_version",
            "package_version",
            "metric_names",
            "weights",
            "mins",
            "maxs",
            "directions",
            "n_images",
            "rating_max",
            "ridge_lambda",
            "train_rmse",
            "train_mae",
            "train_spearman",
        )
        missing = [k for k in required if k not in raw]
        if missing:
            raise CalibrationError(
                f"Weights file '{in_path}' is missing required fields: {missing}."
            )

        try:
            return cls(
                schema_version=raw["schema_version"],
                package_version=str(raw["package_version"]),
                metric_names=raw["metric_names"],
                weights=raw["weights"],
                mins=raw["mins"],
                maxs=raw["maxs"],
                directions=raw["directions"],
                n_images=raw["n_images"],
                rating_max=raw["rating_max"],
                ridge_lambda=raw["ridge_lambda"],
                train_rmse=raw["train_rmse"],
                train_mae=raw["train_mae"],
                train_spearman=raw["train_spearman"],
            )
        except CalibrationError:
            raise
        except Exception as exc:
            raise CalibrationError(
                f"Invalid weights file '{in_path}': {exc}"
            ) from exc
