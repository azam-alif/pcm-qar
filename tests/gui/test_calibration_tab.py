"""Tests for the Calibration tab widget."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from pcm_qar.calibrate import run_calibration
from pcm_qar.gui import storage
from pcm_qar.gui.calibration_tab import CalibrationTab
from tests.conftest import make_synthetic_image

DEMO_DIR = Path(__file__).resolve().parent.parent.parent / "examples" / "demo"


def _synthetic_paths(tmp_path: Path, n: int) -> list:
    return [
        make_synthetic_image(tmp_path / f"img{i}.png", size=(96, 96), seed=20 + i)
        for i in range(n)
    ]


def _rate(tab: CalibrationTab, score: float) -> None:
    tab.score_spin.setValue(score)
    assert tab.add_current_score() is True


def test_calibrate_disabled_below_9_and_with_identical_scores(qtbot, tmp_path: Path) -> None:
    tab = CalibrationTab()
    qtbot.addWidget(tab)
    paths = _synthetic_paths(tmp_path, 9)
    tab.add_images(paths)

    for i in range(8):
        _rate(tab, 1.0 + i)
    assert tab.counter_label.text() == "Rated: 8 (minimum 9)"
    assert not tab.calibrate_button.isEnabled()

    _rate(tab, 5.0)
    assert tab.calibrate_button.isEnabled()

    # Make every score identical by editing rows through the table/spin.
    for row in range(9):
        tab.table.setCurrentCell(row, 0)
        _rate(tab, 5.0)
    assert not tab.calibrate_button.isEnabled()


def test_add_same_image_replaces_score_and_remove(qtbot, tmp_path: Path) -> None:
    tab = CalibrationTab()
    qtbot.addWidget(tab)
    paths = _synthetic_paths(tmp_path, 3)
    tab.add_images(paths)
    _rate(tab, 4.0)
    _rate(tab, 6.0)
    assert tab.rated_pairs() == [(paths[0], 4.0), (paths[1], 6.0)]

    tab.table.setCurrentCell(0, 0)
    _rate(tab, 9.5)
    assert tab.rated_pairs()[0] == (paths[0], 9.5)
    assert len(tab.rated_pairs()) == 2

    tab.table.setCurrentCell(1, 0)
    assert tab.remove_selected() is True
    assert tab.rated_pairs() == [(paths[0], 9.5)]

    tab.clear_all()
    assert tab.rated_pairs() == []
    assert tab.counter_label.text() == "Rated: 0 (minimum 9)"


def test_calibration_tab_demo_matches_cli(qtbot, tmp_path: Path) -> None:
    ratings = []
    with (DEMO_DIR / "ratings.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ratings.append((row["image"], float(row["rating"])))
    ratings.sort(key=lambda item: int(Path(item[0]).stem))

    tab = CalibrationTab()
    qtbot.addWidget(tab)
    tab.add_images([DEMO_DIR / "images" / name for name, _ in ratings])
    for _name, rating in ratings:
        tab.score_spin.setValue(rating)
        assert tab.add_current_score() is True
    assert tab.calibrate_button.isEnabled()

    with qtbot.waitSignal(tab.calibrated, timeout=180000):
        tab.calibrate_button.click()

    # Expected weights from the folder+CSV (CLI) path on the same demo data.
    expected_path = tmp_path / "expected_weights.json"
    report = run_calibration(
        DEMO_DIR / "images", DEMO_DIR / "ratings.csv", out_path=expected_path
    )
    expected = json.loads(expected_path.read_text(encoding="utf-8"))["weights"]

    gui_weights = json.loads(storage.weights_path().read_text(encoding="utf-8"))["weights"]
    assert gui_weights == pytest.approx(expected, abs=1e-9)
    assert gui_weights == pytest.approx(report.calibration.weights, abs=1e-9)

    info = storage.load_info()
    assert info is not None
    assert info.n_images == 10
    assert "RMSE" in tab.result_text.toPlainText()
