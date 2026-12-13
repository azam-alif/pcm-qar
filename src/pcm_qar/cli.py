"""Command-line interface for pcm-qar."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from pcm_qar import __version__, config
from pcm_qar.calibrate import run_calibration
from pcm_qar.environment import run_check, run_setup
from pcm_qar.errors import PcmQarError
from pcm_qar.features import ImageReadError, extract_features
from pcm_qar.restore.runner import RestoreError
from pcm_qar.scoring import score
from pcm_qar.sorting import (
    SortError,
    format_sort_event,
    format_sort_summary,
    sort_session,
)
from pcm_qar.weights import Calibration, CalibrationError


def _cmd_score(args: argparse.Namespace) -> int:
    cal = Calibration.load(Path(args.weights))
    img_path = Path(args.image)
    feats = extract_features(img_path)
    q = score(feats, cal)
    print(f"Image: {img_path.name}  Quality Score: {q:.2f}/10")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    report = run_calibration(
        images_dir=Path(args.images_dir),
        ratings_csv=Path(args.ratings_csv),
        out_path=Path(args.out),
    )
    cal = report.calibration
    print(f"Calibrated on {report.n_used} images (skipped: {len(report.skipped)})")
    for name, reason in report.skipped:
        print(f"  skipped {name}: {reason}", file=sys.stderr)
    for warn in report.warnings:
        print(f"Warning: {warn}", file=sys.stderr)
    print("Weights:")
    for name, w in zip(cal.metric_names, cal.weights):
        print(f"  {name:<22s} {w:.4f}")
    print(
        f"Train RMSE: {cal.train_rmse:.4f}  "
        f"MAE: {cal.train_mae:.4f}  "
        f"Spearman: {cal.train_spearman:+.4f}"
    )
    print(f"Saved weights to: {report.out_path}")
    return 0


def _cmd_sort(args: argparse.Namespace) -> int:
    summary = sort_session(
        session_dir=Path(args.session_dir),
        out_dir=Path(args.out) if args.out is not None else None,
        weights_path=Path(args.weights),
        threshold=float(args.threshold),
        restore=not args.no_restore,
        progress=lambda event: print(format_sort_event(event)),
    )
    print(format_sort_summary(summary))
    return 0


def _cmd_setup(args: argparse.Namespace) -> int:
    home_override = Path(args.home) if args.home is not None else None
    run_setup(home_override=home_override)
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    try:
        from pcm_qar.gui.app import main as gui_main
    except Exception as exc:
        print(f"Error: cannot start the desktop app: {exc}", file=sys.stderr)
        if sys.platform.startswith("linux"):
            print(
                "Hint: on Linux you may need: sudo apt install libxcb-cursor0",
                file=sys.stderr,
            )
        return 2
    try:
        gui_args = ["--self-test"] if getattr(args, "self_test", False) else []
        return int(gui_main(gui_args))
    except Exception as exc:
        print(f"Error: cannot start the desktop app: {exc}", file=sys.stderr)
        if sys.platform.startswith("linux"):
            print(
                "Hint: on Linux you may need: sudo apt install libxcb-cursor0",
                file=sys.stderr,
            )
        return 2


def _cmd_check(args: argparse.Namespace) -> int:
    home_override = Path(args.home) if args.home is not None else None
    rows, all_ok = run_check(home_override=home_override)
    for row in rows:
        line = f"{row.component:<20s} {row.status:<8s} {row.detail}"
        if row.status == "FAIL" and row.fix:
            line += f"  (fix: {row.fix})"
        print(line)
    return 0 if all_ok else 2


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser."""
    parser = argparse.ArgumentParser(
        prog="pcm-qar",
        description="Phase-contrast microscopy quality assessment and restoration.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score a single microscopy image.")
    p_score.add_argument("image", help="Path to the image file.")
    p_score.add_argument(
        "--weights",
        default="weights.json",
        help="Path to calibrated weights.json (default: weights.json).",
    )
    p_score.set_defaults(func=_cmd_score)

    p_cal = sub.add_parser(
        "calibrate", help="Calibrate quality weights from rated images."
    )
    p_cal.add_argument("images_dir", help="Directory containing rated images.")
    p_cal.add_argument("ratings_csv", help="CSV file with 'image' and 'rating' columns.")
    p_cal.add_argument(
        "--out",
        default="weights.json",
        help="Output path for weights.json (default: weights.json).",
    )
    p_cal.set_defaults(func=_cmd_calibrate)

    p_sort = sub.add_parser(
        "sort",
        help="Score a session folder and sort images into good/, bad/, and restored/.",
    )
    p_sort.add_argument("session_dir", help="Directory containing session images.")
    p_sort.add_argument(
        "--threshold",
        type=float,
        default=config.DEFAULT_THRESHOLD,
        help=f"Minimum score for good/ (default: {config.DEFAULT_THRESHOLD}).",
    )
    p_sort.add_argument(
        "--weights",
        default="weights.json",
        help="Path to calibrated weights.json (default: weights.json).",
    )
    p_sort.add_argument(
        "--out",
        default=None,
        help="Output directory (default: <YYYY-MM-DD_HH-MM-SS>_sorted next to session).",
    )
    p_sort.add_argument(
        "--no-restore",
        action="store_true",
        help="Skip DeBCR restoration of bad/ images.",
    )
    p_sort.set_defaults(func=_cmd_sort)

    p_setup = sub.add_parser(
        "setup", help="Download and verify trained DeBCR weights."
    )
    p_setup.add_argument(
        "--home",
        default=None,
        help="Override pcm-qar data directory (default: PCM_QAR_HOME or user data dir).",
    )
    p_setup.set_defaults(func=_cmd_setup)

    p_gui = sub.add_parser("gui", help="Launch the desktop app.")
    p_gui.add_argument(
        "--self-test",
        action="store_true",
        help="Build the main window, then exit (used by CI).",
    )
    p_gui.set_defaults(func=_cmd_gui)

    p_check = sub.add_parser(
        "check", help="Check environment, dependencies, weights, and run self-tests."
    )
    p_check.add_argument(
        "--home",
        default=None,
        help="Override pcm-qar data directory.",
    )
    p_check.set_defaults(func=_cmd_check)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning an integer exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else 2

    try:
        return int(args.func(args))
    except (
        PcmQarError,
        CalibrationError,
        ImageReadError,
        RestoreError,
        SortError,
        ValueError,
        FileNotFoundError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1
