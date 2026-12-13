"""Session sorting: score images, copy to good/bad, and optionally restore bad images."""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

from pcm_qar import config
from pcm_qar.errors import PcmQarError
from pcm_qar.features import extract_features
from pcm_qar.scoring import score
from pcm_qar.weights import Calibration


class SortError(PcmQarError, ValueError):
    """Raised when a sort session cannot be started (invalid dirs, empty, etc.)."""


@dataclass
class SortEvent:
    """Progress event for one image in a sort run."""

    index: int
    total: int
    name: str
    score: Optional[float]
    label: str  # "good", "bad", or "error"
    restored_path: Optional[Path] = None
    error: Optional[str] = None


@dataclass
class SortSummary:
    """Summary of a completed sort run."""

    total: int = 0
    good: int = 0
    bad: int = 0
    restored: int = 0
    errors: int = 0
    output_dir: Optional[Path] = None
    scores_csv: Optional[Path] = None
    out_dir: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.output_dir is None:
            self.output_dir = self.out_dir
        if self.output_dir is not None:
            self.output_dir = Path(self.output_dir)
        self.out_dir = self.output_dir
        if self.scores_csv is not None:
            self.scores_csv = Path(self.scores_csv)


def _default_out_dir(session_dir: Path) -> Path:
    """Generate a unique <YYYY-MM-DD_HH-MM-SS>_sorted folder next to session_dir."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base_name = f"{stamp}_sorted"
    parent = session_dir.parent
    candidate = parent / base_name
    idx = 2
    while candidate.exists():
        candidate = parent / f"{base_name}_{idx}"
        idx += 1
    return candidate


def _unique_path(directory: Path, filename: str) -> Path:
    """Return a non-colliding path inside directory, adding _2, _3 on clash."""
    target = directory / filename
    if not target.exists():
        return target
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    idx = 2
    while True:
        candidate = directory / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def validate_sort_paths(
    session_dir: Union[str, Path], out_dir: Union[str, Path]
) -> None:
    """Validate session/output directories for a sort run.

    Raises SortError if the session is missing, the output exists and is
    not an empty directory, or the output is inside the session folder.
    """
    sess_path = Path(session_dir)
    if not sess_path.is_dir():
        raise SortError(f"Session directory not found: {sess_path}")

    resolved_out = Path(out_dir)
    if resolved_out.exists():
        if not resolved_out.is_dir():
            raise SortError(
                f"Output path '{resolved_out}' exists and is not a directory."
            )
        if any(resolved_out.iterdir()):
            raise SortError(
                f"Output directory '{resolved_out}' already exists and is not empty. "
                "Please choose another name with --out."
            )

    session_resolved = sess_path.resolve()
    out_check = resolved_out.resolve()
    if out_check == session_resolved or session_resolved in out_check.parents:
        raise SortError(
            f"Output directory '{resolved_out}' cannot be inside the session directory "
            f"'{sess_path}'."
        )


def _validate_dirs(session_dir: Path, out_dir: Optional[Path]) -> Path:
    """Validate session_dir and resolve/validate out_dir."""
    if not session_dir.is_dir():
        raise SortError(f"Session directory not found: {session_dir}")

    if out_dir is None:
        return _default_out_dir(session_dir.resolve())

    validate_sort_paths(session_dir, out_dir)
    return out_dir


def _scan_images(session_dir: Path) -> List[Path]:
    """Scan session_dir non-recursively for visible supported image files."""
    exts = {e.lower() for e in config.IMAGE_EXTENSIONS}
    images: List[Path] = []
    for entry in sorted(session_dir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith("."):
            continue
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in exts:
            continue
        images.append(entry)
    return images


def format_sort_event(event: SortEvent) -> str:
    """Format a SortEvent as the CLI's traditional one-line progress text."""
    prefix = f"[{event.index}/{event.total}] {event.name}:"
    if event.label == "error":
        return f"{prefix} ERROR ({event.error})"
    if event.label == "good":
        return f"{prefix} {event.score:.2f}/10 -> good"  # type: ignore[union-attr]
    extra = ""
    if event.restored_path is not None:
        extra = f" -> restored/{event.restored_path.name}"
    elif event.error:
        extra = f" ({event.error})"
    return f"{prefix} {event.score:.2f}/10 -> bad{extra}"  # type: ignore[union-attr]


def format_sort_summary(summary: SortSummary) -> str:
    """Format a SortSummary as the CLI's traditional summary text."""
    return (
        f"Summary: total={summary.total}, good={summary.good}, bad={summary.bad}, "
        f"restored={summary.restored}, errors={summary.errors}. "
        f"Output: {summary.output_dir}"
    )


def sort_session(
    session_dir: Union[str, Path],
    out_dir: Optional[Union[str, Path]],
    weights_path: Union[str, Path],
    threshold: float = config.DEFAULT_THRESHOLD,
    restore: bool = True,
    progress: Optional[Callable[[SortEvent], None]] = None,
) -> SortSummary:
    """Score all images in session_dir and sort into good/, bad/, and restored/.

    out_dir may be None, in which case a timestamped folder next to the
    session folder is used. ``progress``, if given, is called once per
    image with a SortEvent. Expected failures raise PcmQarError subclasses.
    """
    sess_path = Path(session_dir)
    out_path_arg = Path(out_dir) if out_dir is not None else None

    cal = Calibration.load(Path(weights_path))
    target_out = _validate_dirs(sess_path, out_path_arg)
    images = _scan_images(sess_path)
    if not images:
        raise SortError(f"No supported image files found in '{sess_path}'.")

    restore_fn = None
    if restore:
        from pcm_qar.restore.runner import ensure_restore_ready
        from pcm_qar.restore import restore_image_with_model

        model = ensure_restore_ready()
        restore_fn = lambda src, dst: restore_image_with_model(src, dst, model=model)

    good_dir = target_out / "good"
    bad_dir = target_out / "bad"
    restored_dir = target_out / "restored"

    good_dir.mkdir(parents=True, exist_ok=True)
    bad_dir.mkdir(parents=True, exist_ok=True)
    if restore:
        restored_dir.mkdir(parents=True, exist_ok=True)

    scores_csv = target_out / "scores.csv"
    rows: List[Tuple[str, str, str, str, str]] = []
    n_good = 0
    n_bad = 0
    n_restored = 0
    n_errors = 0
    total = len(images)

    for idx, img_path in enumerate(images, start=1):
        try:
            feats = extract_features(img_path)
            q = score(feats, cal)
        except Exception as exc:  # per-image failure must not stop the run
            n_errors += 1
            reason = str(exc).replace("\n", " ")
            rows.append((img_path.name, "", "", "", f"error: {reason}"))
            if progress:
                progress(
                    SortEvent(
                        index=idx,
                        total=total,
                        name=img_path.name,
                        score=None,
                        label="error",
                        error=reason,
                    )
                )
            continue

        if q >= threshold:
            dest_file = _unique_path(good_dir, img_path.name)
            shutil.copy2(img_path, dest_file)
            n_good += 1
            rows.append((img_path.name, f"{q:.4f}", "good", "", "ok"))
            if progress:
                progress(
                    SortEvent(
                        index=idx, total=total, name=img_path.name,
                        score=q, label="good",
                    )
                )
        else:
            dest_file = _unique_path(bad_dir, img_path.name)
            shutil.copy2(img_path, dest_file)
            n_bad += 1
            restored_name = ""
            restored_path: Optional[Path] = None
            status = "ok"
            if restore and restore_fn is not None:
                cand_name = f"{img_path.stem}.png"
                if (restored_dir / cand_name).exists():
                    ext_tag = img_path.suffix.lstrip(".").lower() or "img"
                    cand_name = f"{img_path.stem}_{ext_tag}.png"
                restored_dest = _unique_path(restored_dir, cand_name)
                try:
                    restore_fn(img_path, restored_dest)
                    restored_name = restored_dest.name
                    restored_path = restored_dest
                    n_restored += 1
                except Exception as exc:
                    reason = str(exc).replace("\n", " ")
                    status = f"restore-failed: {reason}"
            rows.append((img_path.name, f"{q:.4f}", "bad", restored_name, status))
            if progress:
                progress(
                    SortEvent(
                        index=idx,
                        total=total,
                        name=img_path.name,
                        score=q,
                        label="bad",
                        restored_path=restored_path,
                        error=status if status.startswith("restore-failed") else None,
                    )
                )

    with scores_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "score", "destination", "restored_file", "status"])
        writer.writerows(rows)

    return SortSummary(
        total=total,
        good=n_good,
        bad=n_bad,
        restored=n_restored,
        errors=n_errors,
        output_dir=target_out,
        scores_csv=scores_csv,
    )


def run_sort(
    session_dir: Union[str, Path],
    weights_path: Union[str, Path] = Path("weights.json"),
    threshold: float = config.DEFAULT_THRESHOLD,
    out_dir: Optional[Union[str, Path]] = None,
    restore: bool = True,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> SortSummary:
    """Legacy string-progress wrapper around sort_session (CLI-compatible)."""
    def _progress(event: SortEvent) -> None:
        if progress_cb:
            progress_cb(format_sort_event(event))

    summary = sort_session(
        session_dir,
        out_dir,
        weights_path,
        threshold=threshold,
        restore=restore,
        progress=_progress,
    )
    if progress_cb:
        progress_cb(format_sort_summary(summary))
    return summary
