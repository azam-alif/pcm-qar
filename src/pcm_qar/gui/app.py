"""Desktop application entry point and main window."""

from __future__ import annotations

import importlib.metadata
import sys
from typing import List, Optional, Sequence

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QTabWidget

from pcm_qar.gui.assessment_tab import AssessmentTab
from pcm_qar.gui.calibration_tab import CalibrationTab


def _version() -> str:
    try:
        return importlib.metadata.version("pcm-qar")
    except importlib.metadata.PackageNotFoundError:
        from pcm_qar import __version__

        return __version__


class MainWindow(QMainWindow):
    """Two-tab main window: Calibration and Assessment."""

    def __init__(self) -> None:
        super().__init__()
        self.calibration_tab = CalibrationTab()
        self.assessment_tab = AssessmentTab()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.calibration_tab, "Calibration")
        self.tabs.addTab(self.assessment_tab, "Assessment")
        self.setCentralWidget(self.tabs)
        self.setWindowTitle(f"PCM-QAR {_version()}")
        self.setMinimumSize(900, 600)

        self.calibration_tab.calibrated.connect(self.assessment_tab.refresh_banner)
        self.calibration_tab.busy_changed.connect(
            lambda busy: self.assessment_tab.setEnabled(not busy)
        )
        self.assessment_tab.busy_changed.connect(
            lambda busy: self.calibration_tab.setEnabled(not busy)
        )

    def is_busy(self) -> bool:
        """True while either tab has a worker running."""
        return self.calibration_tab.is_running() or self.assessment_tab.is_running()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.is_busy():
            answer = QMessageBox.question(
                self,
                "Close PCM-QAR",
                "A job is still running. Close the window anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.calibration_tab.wait_for_worker()
            self.assessment_tab.wait_for_worker()
        event.accept()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the desktop app; ``--self-test`` builds the window and exits 0."""
    args: List[str] = list(sys.argv[1:] if argv is None else argv)
    self_test = "--self-test" in args
    qt_args = [sys.argv[0]] + [a for a in args if a != "--self-test"]
    app = QApplication(qt_args)
    app.setApplicationName("pcm-qar")
    window = MainWindow()
    window.show()
    if self_test:
        app.processEvents()
        return 0
    return int(app.exec())


if __name__ == "__main__":
    sys.exit(main())
