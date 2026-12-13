"""Tests for the shared engine API in pcm_qar.pipeline (steps 4-7)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from pcm_qar import environment
from pcm_qar.calibrate import run_calibration
from pcm_qar.pipeline import (
    PcmQarError,
    SortError,
    calibrate_pairs,
    restore_status,
    sort_session,
    validate_sort_paths,
)

DEMO_IMAGES = Path(__file__).resolve().parent.parent / "examples" / "demo" / "images"
DEMO_RATINGS = Path(__file__).resolve().parent.parent / "examples" / "demo" / "ratings.csv"


def _demo_pairs() -> list:
    pairs = []
    with DEMO_RATINGS.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pairs.append((DEMO_IMAGES / row["image"], float(row["rating"])))
    return pairs


def test_calibrate_pairs_matches_folder_csv(tmp_path: Path) -> None:
    pairs_path = tmp_path / "pairs.json"
    result = calibrate_pairs(_demo_pairs(), out_path=pairs_path)
    run_calibration(DEMO_IMAGES, DEMO_RATINGS, out_path=tmp_path / "csv.json")

    from_pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    from_csv = json.loads((tmp_path / "csv.json").read_text(encoding="utf-8"))
    assert from_pairs["weights"] == pytest.approx(from_csv["weights"], abs=1e-12)
    assert result.n_used == 10
    assert result.n_skipped == 0
    assert result.weights == pytest.approx(from_csv["weights"], abs=1e-12)
    assert result.rmse == pytest.approx(from_csv["train_rmse"], abs=1e-12)


def test_calibrate_pairs_validation(tmp_path: Path) -> None:
    pairs = _demo_pairs()
    with pytest.raises(PcmQarError, match="at least 9"):
        calibrate_pairs(pairs[:5], out_path=tmp_path / "w.json")
    identical = [(p, 5.0) for p, _ in pairs]
    with pytest.raises(PcmQarError, match="identical"):
        calibrate_pairs(identical, out_path=tmp_path / "w.json")


def test_sort_session_progress_fires_once_per_image(tmp_path: Path) -> None:
    weights = tmp_path / "weights.json"
    calibrate_pairs(_demo_pairs(), out_path=weights)

    events = []
    summary = sort_session(
        DEMO_IMAGES,
        tmp_path / "sorted",
        weights,
        restore=False,
        progress=events.append,
    )
    assert len(events) == 10
    assert [e.index for e in events] == list(range(1, 11))
    assert all(e.total == 10 for e in events)
    assert summary.total == 10
    assert summary.good + summary.bad == 10
    assert summary.output_dir == tmp_path / "sorted"
    assert summary.out_dir == tmp_path / "sorted"
    assert all(e.label in ("good", "bad") for e in events)


def test_validate_sort_paths_rejects_nonempty_and_inside_session(
    tmp_path: Path,
) -> None:
    session = tmp_path / "session"
    session.mkdir()
    non_empty = tmp_path / "out"
    non_empty.mkdir()
    (non_empty / "keep.txt").write_text("hi")

    with pytest.raises(SortError, match="not empty"):
        validate_sort_paths(session, non_empty)
    with pytest.raises(PcmQarError, match="not empty"):
        validate_sort_paths(session, non_empty)
    with pytest.raises(SortError, match="inside the session directory"):
        validate_sort_paths(session, session / "out")

    validate_sort_paths(session, tmp_path / "fresh_out")  # does not raise


def test_restore_status_without_extra() -> None:
    if environment.restore_extra_installed():
        pytest.skip("restore extra is installed")
    ok, reason = restore_status()
    assert ok is False
    assert "restore" in reason.lower()
    # No TensorFlow/debcr import is triggered by asking for the status.
    assert "tensorflow" not in sys.modules
    assert "debcr" not in sys.modules
