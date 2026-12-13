"""Background workers: engine calls on QThreads, signals only (no widgets)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

from PySide6.QtCore import QObject, QThread, Signal

from pcm_qar import config, environment, pipeline


def _failure_message(exc: Exception) -> str:
    message = str(exc).strip()
    return message if message else f"{type(exc).__name__}: unexpected error"


class CalibrateWorker(QThread):
    """Run pipeline.calibrate_pairs off the GUI thread."""

    progress = Signal(int, int, str)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        pairs: Sequence[Tuple[Union[str, Path], float]],
        out_path: Union[str, Path],
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._pairs = list(pairs)
        self._out_path = Path(out_path)

    def run(self) -> None:
        total = len(self._pairs)
        self.progress.emit(0, total, "Calibrating...")
        try:
            result = pipeline.calibrate_pairs(self._pairs, out_path=self._out_path)
        except Exception as exc:
            self.failed.emit(_failure_message(exc))
            return
        for warning in result.warnings:
            self.log.emit(f"Warning: {warning}")
        for name, reason in result.skipped:
            self.log.emit(f"Skipped {name}: {reason}")
        self.progress.emit(result.n_used, total, "Calibration finished")
        self.done.emit(result)


class SortWorker(QThread):
    """Run pipeline.sort_session off the GUI thread."""

    progress = Signal(int, int, str)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        session_dir: Union[str, Path],
        out_dir: Union[str, Path],
        weights_path: Union[str, Path],
        threshold: float = config.DEFAULT_THRESHOLD,
        restore: bool = False,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._session_dir = Path(session_dir)
        self._out_dir = Path(out_dir)
        self._weights_path = Path(weights_path)
        self._threshold = float(threshold)
        self._restore = bool(restore)

    def run(self) -> None:
        try:
            if self._restore and not environment.restore_model_present():
                self.log.emit("Downloading the DeBCR restoration model (first run only)...")
                environment.ensure_restore_model(progress=self.log.emit)

            def _on_event(event: object) -> None:
                line = pipeline.format_sort_event(event)  # type: ignore[arg-type]
                self.progress.emit(event.index, event.total, line)  # type: ignore[attr-defined]
                self.log.emit(line)

            summary = pipeline.sort_session(
                self._session_dir,
                self._out_dir,
                self._weights_path,
                threshold=self._threshold,
                restore=self._restore,
                progress=_on_event,
            )
        except Exception as exc:
            self.failed.emit(_failure_message(exc))
            return
        self.log.emit(pipeline.format_sort_summary(summary))
        self.done.emit(summary)
