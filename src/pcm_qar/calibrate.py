"""Calibration: fit simplex weights from rated images using projected gradient descent."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from pcm_qar import __version__, config
from pcm_qar.features import ImageReadError, extract_features
from pcm_qar.metrics import spearman_rank_correlation
from pcm_qar.scoring import normalise
from pcm_qar.weights import Calibration, CalibrationError

PGD_MAX_ITER = 10000
PGD_TOL = 1e-12


@dataclass
class CalibrationReport:
    """Summary of a calibration run."""

    calibration: Calibration
    out_path: Path
    n_used: int
    skipped: List[Tuple[str, str]]
    warnings: List[str]


@dataclass
class CalibrationResult:
    """Result of calibrating from image/rating pairs."""

    calibration: Calibration
    weights_path: Optional[Path]
    n_used: int
    skipped: List[Tuple[str, str]]
    warnings: List[str]

    @property
    def weights(self) -> List[float]:
        """Fitted metric weights in METRIC_NAMES order."""
        return list(self.calibration.weights)

    @property
    def n_skipped(self) -> int:
        """Number of pairs skipped because the image was missing/unreadable."""
        return len(self.skipped)

    @property
    def rmse(self) -> float:
        """Training root-mean-square error."""
        return self.calibration.train_rmse

    @property
    def mae(self) -> float:
        """Training mean absolute error."""
        return self.calibration.train_mae

    @property
    def spearman(self) -> float:
        """Training Spearman rank correlation."""
        return self.calibration.train_spearman

    # Aliases matching the field names on Calibration.
    train_rmse = rmse
    train_mae = mae
    train_spearman = spearman


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of v onto {w >= 0, sum(w) = 1} (Duchi et al. 2008)."""
    v = np.asarray(v, dtype=np.float64)
    m = v.size
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, m + 1) > (css - 1.0))[0]
    if rho.size == 0:
        theta = 0.0
    else:
        idx = int(rho[-1])
        theta = (css[idx] - 1.0) / (idx + 1.0)
    w = np.maximum(v - theta, 0.0)
    s = float(w.sum())
    if s > 0.0:
        w = w / s
    else:
        w = np.full(m, 1.0 / m, dtype=np.float64)
    return w


def fit_simplex_weights(
    F: np.ndarray,
    r: np.ndarray,
    ridge_lambda: float = config.RIDGE_LAMBDA,
    rating_max: float = config.RATING_MAX,
    max_iter: int = PGD_MAX_ITER,
    tol: float = PGD_TOL,
) -> np.ndarray:
    """Minimise (1/N)||rating_max * F w - r||^2 + lambda * ||w - 1/9||^2 on the simplex.

    Uses projected gradient descent with exact step size 1/L where L is the
    largest eigenvalue of the Hessian.
    """
    n, m = F.shape
    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    A = rating_max * F  # (N, m)

    # Hessian H = (2/N) A^T A + 2 * lambda * I
    H = (2.0 / n) * (A.T @ A) + 2.0 * ridge_lambda * np.eye(m, dtype=np.float64)
    L = float(np.linalg.eigvalsh(H)[-1])
    step = 1.0 / max(L, 1e-12)

    w = w0.copy()
    for _ in range(max_iter):
        residual = A @ w - r
        grad = (2.0 / n) * (A.T @ residual) + 2.0 * ridge_lambda * (w - w0)
        w_new = project_simplex(w - step * grad)
        if np.linalg.norm(w_new - w) < tol:
            w = w_new
            break
        w = w_new

    return w


def _read_ratings_csv(
    csv_path: Path, rating_max: float
) -> List[Tuple[str, float]]:
    """Read (image_name, rating) pairs from a CSV file (case-insensitive headers)."""
    if not csv_path.exists():
        raise CalibrationError(f"Ratings CSV not found: {csv_path}")

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise CalibrationError(f"Ratings CSV '{csv_path}' is empty.")

            col_map = {name.strip().lower(): name for name in reader.fieldnames}
            if "image" not in col_map or "rating" not in col_map:
                raise CalibrationError(
                    f"Ratings CSV '{csv_path}' must have 'image' and 'rating' columns "
                    f"(found: {reader.fieldnames})."
                )
            img_col = col_map["image"]
            rat_col = col_map["rating"]

            rows: List[Tuple[str, float]] = []
            for row_idx, row in enumerate(reader, start=2):
                img_name = (row.get(img_col) or "").strip()
                rat_str = (row.get(rat_col) or "").strip()
                if not img_name and not rat_str:
                    continue
                if not img_name:
                    raise CalibrationError(
                        f"Missing image name at row {row_idx} in '{csv_path}'."
                    )
                try:
                    rating = float(rat_str)
                except ValueError as exc:
                    raise CalibrationError(
                        f"Invalid rating '{rat_str}' for '{img_name}' at row {row_idx}."
                    ) from exc
                if not math.isfinite(rating) or rating < 0.0 or rating > rating_max:
                    raise CalibrationError(
                        f"Rating {rating} for '{img_name}' is outside [0, {rating_max}]."
                    )
                rows.append((img_name, rating))
    except CalibrationError:
        raise
    except Exception as exc:
        raise CalibrationError(f"Failed to read '{csv_path}': {exc}") from exc

    return rows


def calibrate_pairs(
    pairs: Sequence[Tuple[Union[str, Path], float]],
    out_path: Optional[Union[str, Path]] = Path("weights.json"),
    ridge_lambda: float = config.RIDGE_LAMBDA,
    rating_max: float = config.RATING_MAX,
) -> CalibrationResult:
    """Calibrate quality weights from (image_path, rating) pairs.

    Missing or unreadable images are skipped (recorded in the result).
    Raises CalibrationError for invalid ratings, too few usable images,
    or identical ratings. When out_path is given, weights are saved there.
    """
    checked: List[Tuple[Path, float]] = []
    for img_path_raw, rating_raw in pairs:
        img_path = Path(img_path_raw)
        try:
            rating = float(rating_raw)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise CalibrationError(
                f"Invalid rating '{rating_raw}' for '{img_path.name}'."
            ) from exc
        if not math.isfinite(rating) or rating < 0.0 or rating > rating_max:
            raise CalibrationError(
                f"Rating {rating} for '{img_path.name}' is outside [0, {rating_max}]."
            )
        checked.append((img_path, rating))

    usable_vectors: List[np.ndarray] = []
    usable_ratings: List[float] = []
    skipped: List[Tuple[str, str]] = []
    warnings: List[str] = []

    for img_path, rating in checked:
        if not img_path.exists():
            skipped.append((img_path.name, "file not found"))
            continue
        try:
            feats = extract_features(img_path)
        except ImageReadError as exc:
            skipped.append((img_path.name, str(exc)))
            continue
        vec = np.array([feats[m] for m in config.METRIC_NAMES], dtype=np.float64)
        usable_vectors.append(vec)
        usable_ratings.append(rating)

    n_used = len(usable_vectors)
    if n_used < config.MIN_CALIBRATION_IMAGES:
        raise CalibrationError(
            f"Only {n_used} usable rated images found; at least "
            f"{config.MIN_CALIBRATION_IMAGES} are required "
            f"({config.RECOMMENDED_CALIBRATION_IMAGES} or more recommended)."
        )

    r = np.array(usable_ratings, dtype=np.float64)
    spread = float(np.max(r) - np.min(r))
    if spread == 0.0:
        raise CalibrationError(
            "All ratings are identical; cannot calibrate without variation in ratings."
        )
    if spread < 3.0:
        warnings.append(
            f"Rating spread is only {spread:.2f} points (< 3.0). "
            "For better calibration, rate a wider range of image quality."
        )

    X = np.vstack(usable_vectors)  # (N, 9)
    mins = np.min(X, axis=0)
    maxs = np.max(X, axis=0)
    directions = [config.DIRECTIONS[m] for m in config.METRIC_NAMES]

    for i, name in enumerate(config.METRIC_NAMES):
        if maxs[i] == mins[i]:
            warnings.append(
                f"Metric '{name}' is constant across calibration images (min == max); "
                "its normalised value is fixed to 0.5."
            )

    # Build temporary calibration with uniform weights to normalise F
    temp_cal = Calibration(
        metric_names=list(config.METRIC_NAMES),
        weights=[1.0 / len(config.METRIC_NAMES)] * len(config.METRIC_NAMES),
        mins=mins.tolist(),
        maxs=maxs.tolist(),
        directions=directions,
        n_images=n_used,
        rating_max=rating_max,
        ridge_lambda=ridge_lambda,
        package_version=__version__,
    )
    F = np.vstack([normalise(X[j], temp_cal) for j in range(n_used)])

    w = fit_simplex_weights(
        F, r, ridge_lambda=ridge_lambda, rating_max=rating_max
    )

    q_pred = rating_max * (F @ w)
    errors = q_pred - r
    train_rmse = float(np.sqrt(np.mean(errors ** 2)))
    train_mae = float(np.mean(np.abs(errors)))
    train_spearman = float(spearman_rank_correlation(q_pred, r))

    cal = Calibration(
        metric_names=list(config.METRIC_NAMES),
        weights=w.tolist(),
        mins=mins.tolist(),
        maxs=maxs.tolist(),
        directions=directions,
        n_images=n_used,
        rating_max=rating_max,
        ridge_lambda=ridge_lambda,
        train_rmse=train_rmse,
        train_mae=train_mae,
        train_spearman=train_spearman,
        package_version=__version__,
    )
    saved_path = cal.save(out_path) if out_path is not None else None

    return CalibrationResult(
        calibration=cal,
        weights_path=saved_path,
        n_used=n_used,
        skipped=skipped,
        warnings=warnings,
    )


def run_calibration(
    images_dir: Union[str, Path],
    ratings_csv: Union[str, Path],
    out_path: Union[str, Path] = Path("weights.json"),
    ridge_lambda: float = config.RIDGE_LAMBDA,
    rating_max: float = config.RATING_MAX,
) -> CalibrationReport:
    """Calibrate quality weights from rated images and write weights.json."""
    img_dir = Path(images_dir)
    if not img_dir.is_dir():
        raise CalibrationError(f"Images directory not found: {img_dir}")

    csv_path = Path(ratings_csv)
    rows = _read_ratings_csv(csv_path, rating_max=rating_max)

    pairs = [(img_dir / img_name, rating) for img_name, rating in rows]
    result = calibrate_pairs(
        pairs, out_path=out_path, ridge_lambda=ridge_lambda, rating_max=rating_max
    )
    return CalibrationReport(
        calibration=result.calibration,
        out_path=result.weights_path if result.weights_path is not None else Path(out_path),
        n_used=result.n_used,
        skipped=result.skipped,
        warnings=result.warnings,
    )
