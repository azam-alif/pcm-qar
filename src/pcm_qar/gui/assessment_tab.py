"""Assessment tab: pick folders, optionally restore, sort a session."""

from __future__ import annotations

import importlib.metadata
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pcm_qar import config, environment, pipeline
from pcm_qar.errors import PcmQarError
from pcm_qar.gui import storage
from pcm_qar.gui.workers import SortWorker


def _installed_version() -> str:
    try:
        return importlib.metadata.version("pcm-qar")
    except importlib.metadata.PackageNotFoundError:
        from pcm_qar import __version__

        return __version__


class AssessmentTab(QWidget):
    """Sort a session folder using the GUI-saved calibration."""

    busy_changed = Signal(bool)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._worker: Optional[SortWorker] = None
        self._running = False
        self._output_dir: Optional[Path] = None

        self.banner_label = QLabel("")
        self.warning_label = QLabel("")
        self.warning_label.setVisible(False)
        self.input_dir_edit = QLineEdit()
        self.input_dir_edit.setPlaceholderText("Input directory (session images)")
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText("Output directory")
        self.input_edit = self.input_dir_edit
        self.output_edit = self.output_dir_edit
        self.input_browse_button = QPushButton("Browse…")
        self.output_browse_button = QPushButton("Browse…")
        self.restore_check = QCheckBox("Restore bad images (DeBCR)")
        self.restore_note = QLabel("")
        self.run_button = QPushButton("Run")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label = QLabel("")
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setPlaceholderText("Sort log will appear here.")
        self.summary_label = QLabel("")
        self.open_output_button = QPushButton("Open output folder")
        self.open_output_button.setEnabled(False)

        self.input_browse_button.clicked.connect(self._browse_input)
        self.output_browse_button.clicked.connect(self._browse_output)
        self.run_button.clicked.connect(self.run_sort)
        self.open_output_button.clicked.connect(self.open_output_folder)
        self.input_dir_edit.textChanged.connect(self._update_run_enabled)
        self.output_dir_edit.textChanged.connect(self._update_run_enabled)

        layout = QVBoxLayout(self)
        layout.addWidget(self.banner_label)
        layout.addWidget(self.warning_label)

        input_row = QHBoxLayout()
        input_row.addWidget(QLabel("Input directory"))
        input_row.addWidget(self.input_dir_edit, 1)
        input_row.addWidget(self.input_browse_button)
        layout.addLayout(input_row)

        output_row = QHBoxLayout()
        output_row.addWidget(QLabel("Output directory"))
        output_row.addWidget(self.output_dir_edit, 1)
        output_row.addWidget(self.output_browse_button)
        layout.addLayout(output_row)

        layout.addWidget(self.restore_check)
        layout.addWidget(self.restore_note)
        layout.addWidget(self.run_button)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)
        layout.addWidget(self.log_text, 1)
        layout.addWidget(self.summary_label)
        layout.addWidget(self.open_output_button)

        self.refresh_banner()
        self.refresh_restore()
        self._update_run_enabled()

    # -- banner / restoration state --------------------------------------
    def refresh_banner(self) -> None:
        """Refresh the calibration status banner from storage."""
        info = storage.load_info()
        if info is not None:
            self.banner_label.setText(
                f"Calibrated on {info.date}, {info.n_images} images, v{info.version}"
            )
            if info.version != _installed_version():
                self.warning_label.setText(
                    f"Calibration was made with pcm-qar v{info.version}; "
                    "recalibration is recommended."
                )
                self.warning_label.setVisible(True)
            else:
                self.warning_label.setVisible(False)
        elif storage.is_calibrated():
            self.banner_label.setText("Calibrated (calibration details unavailable)")
            self.warning_label.setVisible(False)
        else:
            self.banner_label.setText("No calibration yet: use the Calibration tab")
            self.warning_label.setVisible(False)
        self._update_run_enabled()

    def refresh_restore(self) -> None:
        """Enable/disable restoration from environment.restore_status()."""
        available, reason = environment.restore_status()
        self.restore_check.setEnabled(bool(available))
        self.restore_check.setToolTip(reason)
        if not available:
            self.restore_check.setChecked(False)
        self.restore_note.setText(reason)

    # -- folder picking ----------------------------------------------------
    def _browse_input(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Input directory")
        if chosen:
            self.input_dir_edit.setText(chosen)

    def _browse_output(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Output directory")
        if chosen:
            self.output_dir_edit.setText(chosen)

    def _timestamped_output(self, base: Path) -> Path:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        candidate = base / f"{stamp}_sorted"
        idx = 2
        while candidate.exists():
            candidate = base / f"{stamp}_sorted_{idx}"
            idx += 1
        return candidate

    # -- running ------------------------------------------------------------
    def _update_run_enabled(self) -> None:
        ready = (
            bool(self.input_dir_edit.text().strip())
            and bool(self.output_dir_edit.text().strip())
            and storage.is_calibrated()
            and not self._running
        )
        self.run_button.setEnabled(ready)

    def _set_running(self, running: bool) -> None:
        if running == self._running:
            return
        self._running = running
        self.input_dir_edit.setEnabled(not running)
        self.output_dir_edit.setEnabled(not running)
        self.input_browse_button.setEnabled(not running)
        self.output_browse_button.setEnabled(not running)
        self.restore_check.setEnabled(
            not running and environment.restore_status()[0]
        )
        self._update_run_enabled()
        self.busy_changed.emit(running)

    def is_running(self) -> bool:
        """True while a sort worker is running."""
        return self._worker is not None and self._worker.isRunning()

    def wait_for_worker(self) -> None:
        """Block until the worker (if any) has finished."""
        if self._worker is not None:
            self._worker.wait()

    def run_sort(self) -> bool:
        """Validate paths and start the sort worker."""
        if self._running:
            return False
        session_dir = Path(self.input_dir_edit.text().strip())
        base_out = Path(self.output_dir_edit.text().strip())
        target = self._timestamped_output(base_out)
        try:
            pipeline.validate_sort_paths(session_dir, target)
        except PcmQarError as exc:
            QMessageBox.warning(self, "Cannot start assessment", str(exc))
            return False
        if not storage.is_calibrated():
            QMessageBox.warning(
                self,
                "Cannot start assessment",
                "No calibration yet: use the Calibration tab first.",
            )
            return False

        restore = self.restore_check.isChecked() and self.restore_check.isEnabled()
        worker = SortWorker(
            session_dir,
            target,
            storage.weights_path(),
            threshold=config.DEFAULT_THRESHOLD,
            restore=restore,
            parent=self,
        )
        self._worker = worker
        worker.progress.connect(self._on_progress)
        worker.log.connect(self._on_log)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)

        self.log_text.clear()
        self.summary_label.setText("")
        self.open_output_button.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText("Running...")
        self._set_running(True)
        worker.start()
        return True

    start_run = run_sort

    def _on_progress(self, index: int, total: int, message: str) -> None:
        self.progress_bar.setRange(0, max(total, 1))
        self.progress_bar.setValue(index)
        self.status_label.setText(message)

    def _on_log(self, message: str) -> None:
        self.log_text.appendPlainText(message)

    def _on_done(self, summary: object) -> None:
        self._set_running(False)
        total = summary.total  # type: ignore[attr-defined]
        self.progress_bar.setRange(0, max(total, 1))
        self.progress_bar.setValue(total)
        self.status_label.setText("Done")
        self.summary_label.setText(
            f"Total: {summary.total}  Good: {summary.good}  "  # type: ignore[attr-defined]
            f"Bad: {summary.bad}  Restored: {summary.restored}  "  # type: ignore[attr-defined]
            f"Errors: {summary.errors}"  # type: ignore[attr-defined]
        )
        output_dir = getattr(summary, "output_dir", None) or getattr(
            summary, "out_dir", None
        )
        self._output_dir = Path(output_dir) if output_dir is not None else None
        self.open_output_button.setEnabled(self._output_dir is not None)

    def _on_failed(self, message: str) -> None:
        self._set_running(False)
        self.status_label.setText("Failed")
        self.log_text.appendPlainText(f"Error: {message}")
        QMessageBox.warning(self, "Assessment failed", message)

    def open_output_folder(self) -> None:
        """Open the last output folder in the system file manager."""
        if self._output_dir is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._output_dir)))
