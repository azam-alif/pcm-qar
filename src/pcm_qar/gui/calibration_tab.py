"""Calibration tab: preview images, collect ratings, run calibration."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pcm_qar.gui import storage
from pcm_qar.gui.imageview import ImageView
from pcm_qar.gui.workers import CalibrateWorker

_IMAGE_FILTER = "Images (*.bmp *.png *.tif *.tiff *.jpg *.jpeg);;All files (*)"


def _key(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


class CalibrationTab(QWidget):
    """Collect (image, score) pairs and calibrate via the engine."""

    calibrated = Signal(object)
    busy_changed = Signal(bool)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._rated: List[Tuple[Path, float]] = []
        self._queue: List[Path] = []
        self._current: Optional[Path] = None
        self._worker: Optional[CalibrateWorker] = None
        self._running = False

        self.image_view = ImageView()
        self.file_label = QLabel("")
        self.open_button = QPushButton("Open image(s)…")
        self.score_spin = QDoubleSpinBox()
        self.score_spin.setRange(0.0, 10.0)
        self.score_spin.setDecimals(1)
        self.score_spin.setSingleStep(0.5)
        self.score_spin.setValue(5.0)
        self.add_button = QPushButton("Add")
        self.hint_label = QLabel(
            "Use the whole range: some 1 to 3, some mid, some 9 to 10"
        )
        self.counter_label = QLabel("Rated: 0 (minimum 9)")
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Image", "Score"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_widget = self.table
        self.remove_button = QPushButton("Remove")
        self.clear_button = QPushButton("Clear")
        self.calibrate_button = QPushButton("Calibrate")
        self.result_text = QPlainTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("Calibration results will appear here.")
        self.result_box = self.result_text

        self.open_button.clicked.connect(self._open_images)
        self.add_button.clicked.connect(self.add_current_score)
        self.remove_button.clicked.connect(self.remove_selected)
        self.clear_button.clicked.connect(self.clear_all)
        self.calibrate_button.clicked.connect(self.calibrate)
        self.table.currentItemChanged.connect(self._on_row_changed)
        line_edit = self.score_spin.lineEdit()
        if line_edit is not None:
            line_edit.installEventFilter(self)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.image_view, 1)
        left_layout.addWidget(self.file_label)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.addWidget(self.open_button)
        score_row = QHBoxLayout()
        score_row.addWidget(self.score_spin)
        score_row.addWidget(self.add_button)
        controls_layout.addLayout(score_row)
        controls_layout.addWidget(self.hint_label)
        controls_layout.addWidget(self.counter_label)
        controls_layout.addWidget(self.table, 1)
        button_row = QHBoxLayout()
        button_row.addWidget(self.remove_button)
        button_row.addWidget(self.clear_button)
        controls_layout.addLayout(button_row)
        controls_layout.addWidget(self.calibrate_button)
        controls_layout.addWidget(self.result_text, 1)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(controls)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

        self._update_controls()

    # -- queue / preview -------------------------------------------------
    def add_images(self, paths: Sequence[Union[str, Path]]) -> None:
        """Queue images for rating and preview the first unrated one."""
        known = {_key(p) for p in self._queue}
        for raw in paths:
            path = Path(raw)
            if _key(path) not in known:
                self._queue.append(path)
                known.add(_key(path))
        if self._current is None:
            self._preview_next_unrated()

    load_images = add_images

    def _preview_next_unrated(self) -> bool:
        rated_keys = {_key(p) for p, _ in self._rated}
        for path in self._queue:
            if _key(path) not in rated_keys:
                self._show(path)
                return True
        if self._queue:
            if self._current is not None and _key(self._current) in rated_keys:
                return False  # keep previewing the just-rated/selected image
            self._show(self._queue[0])
        return False

    def _show(self, path: Path) -> None:
        self._current = path
        self.file_label.setText(path.name)
        self.image_view.show_image(path)
        self._update_controls()

    def preview_path(self, path: Union[str, Path]) -> None:
        """Preview a single image."""
        self._show(Path(path))

    # -- rating list -----------------------------------------------------
    def rated_pairs(self) -> List[Tuple[Path, float]]:
        """Return the collected (path, score) pairs in table order."""
        return list(self._rated)

    def add_current_score(self) -> bool:
        """Store the spinbox score for the previewed image."""
        if self._current is None or self._running:
            return False
        score = float(self.score_spin.value())
        key = _key(self._current)
        for idx, (path, _old) in enumerate(self._rated):
            if _key(path) == key:
                self._rated[idx] = (path, score)
                break
        else:
            self._rated.append((self._current, score))
        self._rebuild_table()
        self._update_controls()
        self._preview_next_unrated()
        return True

    def _rebuild_table(self) -> None:
        self.table.setRowCount(len(self._rated))
        for row, (path, score) in enumerate(self._rated):
            self.table.setItem(row, 0, QTableWidgetItem(path.name))
            self.table.setItem(row, 1, QTableWidgetItem(f"{score:.1f}"))

    def _on_row_changed(self, current: object, previous: object) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._rated):
            path, score = self._rated[row]
            self.score_spin.setValue(score)
            self._show(path)
        self._update_controls()

    def remove_selected(self) -> bool:
        """Remove the selected rated image."""
        if self._running:
            return False
        row = self.table.currentRow()
        if not (0 <= row < len(self._rated)):
            return False
        del self._rated[row]
        self._rebuild_table()
        self._update_controls()
        if not self._preview_next_unrated():
            self._current = None
            self.image_view.clear_image()
            self.file_label.setText("")
        return True

    def clear_all(self) -> None:
        """Empty the queue, the rated list, and the preview."""
        self._rated = []
        self._queue = []
        self._current = None
        self.table.setRowCount(0)
        self.image_view.clear_image()
        self.file_label.setText("")
        self.result_text.clear()
        self._update_controls()

    clear = clear_all

    # -- controls / running state ----------------------------------------
    def _update_controls(self) -> None:
        n = len(self._rated)
        self.counter_label.setText(f"Rated: {n} (minimum 9)")
        scores = [s for _, s in self._rated]
        can_calibrate = n >= 9 and len(set(scores)) > 1 and not self._running
        self.calibrate_button.setEnabled(can_calibrate)
        enabled = not self._running
        self.open_button.setEnabled(enabled)
        self.score_spin.setEnabled(enabled and self._current is not None)
        self.add_button.setEnabled(enabled and self._current is not None)
        self.clear_button.setEnabled(enabled)
        self.table.setEnabled(enabled)
        has_selection = 0 <= self.table.currentRow() < n
        self.remove_button.setEnabled(enabled and has_selection)

    def _set_running(self, running: bool) -> None:
        if running == self._running:
            return
        self._running = running
        self._update_controls()
        self.busy_changed.emit(running)

    def is_running(self) -> bool:
        """True while a calibration worker is running."""
        return self._worker is not None and self._worker.isRunning()

    def wait_for_worker(self) -> None:
        """Block until the worker (if any) has finished."""
        if self._worker is not None:
            self._worker.wait()

    def _open_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Open image(s)", "", _IMAGE_FILTER
        )
        if files:
            self.add_images(files)

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        if (
            event.type() == QEvent.KeyPress
            and watched is self.score_spin.lineEdit()
        ):
            key_event = event  # type: ignore[assignment]
            if isinstance(key_event, QKeyEvent) and key_event.key() in (
                Qt.Key_Return,
                Qt.Key_Enter,
            ):
                self.add_current_score()
                return True
        return super().eventFilter(watched, event)  # type: ignore[arg-type]

    # -- calibration ------------------------------------------------------
    def calibrate(self) -> bool:
        """Start calibration from the collected pairs (if allowed)."""
        if self._running or not self.calibrate_button.isEnabled():
            return False
        worker = CalibrateWorker(self.rated_pairs(), storage.weights_path(), self)
        self._worker = worker
        worker.progress.connect(self._on_progress)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        self.result_text.setPlainText("Calibrating...")
        self._set_running(True)
        worker.start()
        return True

    run_calibration = calibrate

    def _on_progress(self, current: int, total: int, message: str) -> None:
        if self._running:
            self.result_text.setPlainText(f"{message} ({current}/{total})")

    def _on_done(self, result: object) -> None:
        self._set_running(False)
        try:
            storage.save_info(result)
        except Exception as exc:  # weights exist; meta is a sidecar
            QMessageBox.warning(
                self, "Calibration saved, info not stored", str(exc)
            )
        calibration = result.calibration  # type: ignore[attr-defined]
        lines = [
            f"Calibrated on {result.n_used} images (skipped: {result.n_skipped})",  # type: ignore[attr-defined]
            f"Train RMSE: {result.rmse:.4f}  MAE: {result.mae:.4f}  "  # type: ignore[attr-defined]
            f"Spearman: {result.spearman:+.4f}",  # type: ignore[attr-defined]
            f"Weights saved to: {result.weights_path}",  # type: ignore[attr-defined]
            "Weights:",
        ]
        for name, weight in zip(calibration.metric_names, calibration.weights):
            lines.append(f"  {name:<22s} {weight:.4f}")
        warnings = result.warnings  # type: ignore[attr-defined]
        if warnings:
            lines.append("Warnings:")
            lines.extend(f"  {warning}" for warning in warnings)
        else:
            lines.append("Warnings: none")
        self.result_text.setPlainText("\n".join(lines))
        self.calibrated.emit(result)

    def _on_failed(self, message: str) -> None:
        self._set_running(False)
        self.result_text.setPlainText(f"Calibration failed: {message}")
        QMessageBox.warning(self, "Calibration failed", message)
