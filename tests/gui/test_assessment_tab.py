"""Tests for the Assessment tab widget."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox

from pcm_qar import environment
from pcm_qar.gui import storage
from pcm_qar.gui.assessment_tab import AssessmentTab
from pcm_qar.pipeline import calibrate_pairs
from tests.conftest import make_synthetic_image

DEMO_DIR = Path(__file__).resolve().parent.parent.parent / "examples" / "demo"


def _demo_pairs() -> list:
    pairs = []
    with (DEMO_DIR / "ratings.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pairs.append((DEMO_DIR / "images" / row["image"], float(row["rating"])))
    return pairs


def _calibrate_into_storage() -> None:
    result = calibrate_pairs(_demo_pairs(), out_path=storage.weights_path())
    storage.save_info(result)


def test_run_disabled_without_calibration(qtbot, tmp_path: Path) -> None:
    tab = AssessmentTab()
    qtbot.addWidget(tab)
    tab.input_dir_edit.setText(str(DEMO_DIR / "images"))
    tab.output_dir_edit.setText(str(tmp_path / "out"))
    assert not tab.run_button.isEnabled()
    assert "No calibration yet" in tab.banner_label.text()

    _calibrate_into_storage()
    tab.refresh_banner()
    assert tab.run_button.isEnabled()
    assert "Calibrated on" in tab.banner_label.text()


def test_restore_checkbox_disabled_when_unavailable(qtbot, monkeypatch) -> None:
    monkeypatch.setattr(
        environment, "restore_status", lambda *a, **k: (False, "no restore here")
    )
    tab = AssessmentTab()
    qtbot.addWidget(tab)
    assert not tab.restore_check.isEnabled()
    assert tab.restore_check.toolTip() == "no restore here"
    assert tab.restore_note.text() == "no restore here"


def test_output_inside_input_rejected(qtbot, tmp_path: Path, monkeypatch) -> None:
    session = tmp_path / "session"
    session.mkdir()
    make_synthetic_image(session / "a.png", size=(96, 96), seed=3)
    _calibrate_into_storage()

    warnings = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: warnings.append(a) or 0),
    )
    tab = AssessmentTab()
    qtbot.addWidget(tab)
    tab.input_dir_edit.setText(str(session))
    tab.output_dir_edit.setText(str(session))  # timestamped target inside input
    tab.refresh_banner()
    assert tab.run_sort() is False
    assert warnings
    assert "inside" in str(warnings[0][-1])


def test_assessment_demo_matches_cli_split(qtbot, tmp_path: Path) -> None:
    tab = AssessmentTab()
    qtbot.addWidget(tab)
    _calibrate_into_storage()
    tab.refresh_banner()
    assert not tab.restore_check.isChecked() or not tab.restore_check.isEnabled()

    out_base = tmp_path / "out"
    tab.input_dir_edit.setText(str(DEMO_DIR / "images"))
    tab.output_dir_edit.setText(str(out_base))
    assert tab.run_button.isEnabled()

    assert tab.run_sort() is True
    qtbot.waitUntil(lambda: "Total:" in tab.summary_label.text(), timeout=180000)

    assert "Total: 10" in tab.summary_label.text()
    assert "Good: 1" in tab.summary_label.text()
    assert "Bad: 9" in tab.summary_label.text()
    assert "Errors: 0" in tab.summary_label.text()

    sorted_dirs = list(out_base.glob("*_sorted"))
    assert len(sorted_dirs) == 1
    result_dir = sorted_dirs[0]
    assert (result_dir / "good" / "7.bmp").is_file()
    assert len(list((result_dir / "bad").iterdir())) == 9
    assert "7.bmp" in tab.log_text.toPlainText()
