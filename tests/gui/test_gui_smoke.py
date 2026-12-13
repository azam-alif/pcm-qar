"""Smoke tests: main window, image view formats, workers, safe close."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox

from pcm_qar.gui.app import MainWindow
from pcm_qar.gui.imageview import ImageView
from pcm_qar.gui.workers import CalibrateWorker
from pcm_qar.pipeline import calibrate_pairs
from tests.conftest import make_synthetic_image


def test_main_window_has_two_tabs(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.tabs.count() == 2
    assert window.tabs.tabText(0) == "Calibration"
    assert window.tabs.tabText(1) == "Assessment"
    assert window.windowTitle().startswith("PCM-QAR ")


def test_imageview_formats(qtbot, tmp_path: Path) -> None:
    view = ImageView()
    qtbot.addWidget(view)
    view.resize(400, 300)

    tiff16 = make_synthetic_image(
        tmp_path / "img16.tif", size=(96, 96), seed=1, bit_depth=16
    )
    bmp8 = tmp_path / "img8.bmp"
    arr = np.tile(np.arange(96, dtype=np.uint8), (96, 1))
    Image.fromarray(arr, mode="L").save(bmp8)
    colour = make_synthetic_image(
        tmp_path / "colour.png", size=(96, 96), seed=2, rgb=True
    )
    low_contrast = tmp_path / "low.png"
    Image.fromarray(
        np.full((96, 96), 128, dtype=np.uint8) + np.arange(96, dtype=np.uint8) // 32,
        mode="L",
    ).save(low_contrast)

    for path in (tiff16, bmp8, colour, low_contrast):
        assert view.show_image(path) is True
        pixmap = view.pixmap()
        assert pixmap is not None and not pixmap.isNull()

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    assert view.show_image(corrupt) is False
    assert "cannot read image" in view.text().lower()


def test_calibrate_worker_matches_pairs(qtbot, tmp_path: Path) -> None:
    pairs = []
    for i in range(9):
        path = make_synthetic_image(
            tmp_path / f"img{i}.png", size=(96, 96), seed=10 + i, blur_passes=i % 3
        )
        pairs.append((path, 1.0 + i))
    worker = CalibrateWorker(pairs, tmp_path / "worker.json")
    with qtbot.waitSignal(worker.done, timeout=60000) as blocker:
        worker.run()  # direct call: run() must not need a running event loop
    result = blocker.args[0]
    expected = calibrate_pairs(pairs, out_path=tmp_path / "expected.json")
    assert result.n_used == 9
    assert result.weights == pytest.approx(expected.weights, abs=1e-12)


class _FakeWorker:
    def __init__(self) -> None:
        self.running = True
        self.waited = False

    def isRunning(self) -> bool:
        return self.running

    def wait(self) -> None:
        self.waited = True
        self.running = False


def test_close_during_run_is_safe(qtbot, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    fake = _FakeWorker()
    window.calibration_tab._worker = fake  # type: ignore[assignment]

    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No)
    )
    window.close()
    assert window.isVisible()  # refused: window stays open
    assert not fake.waited

    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes)
    )
    window.close()
    assert fake.waited  # confirmed: worker waited on, no orphan thread
