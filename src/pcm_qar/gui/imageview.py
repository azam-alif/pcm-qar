"""Image preview widget: engine loader, display-only contrast stretch."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap, QResizeEvent
from PySide6.QtWidgets import QLabel, QWidget

from pcm_qar.loader import read_grayscale_float


class ImageView(QLabel):
    """QLabel showing an image at its aspect ratio, resized with the window.

    Pixels come from the engine loader (``read_grayscale_float``), so all
    engine formats work. Display conversion stretches percentiles to 8-bit;
    it never affects the scientific pipeline.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setText("No image loaded")
        self._pixmap: Optional[QPixmap] = None
        self._path: Optional[Path] = None

    @property
    def path(self) -> Optional[Path]:
        """Path of the currently shown image, if any."""
        return self._path

    def show_image(self, path: Union[str, Path]) -> bool:
        """Load and display an image; returns False if it cannot be read."""
        img_path = Path(path)
        self._path = img_path
        try:
            arr, _meta = read_grayscale_float(img_path)
        except Exception:
            self._pixmap = None
            self.setPixmap(QPixmap())
            self.setText("Cannot read image")
            return False

        display = self._to_display(arr)
        height, width = display.shape
        image = QImage(
            display.tobytes(), width, height, width, QImage.Format_Grayscale8
        ).copy()
        self._pixmap = QPixmap.fromImage(image)
        self.setText("")
        self._update_pixmap()
        return True

    # Alias with the engine-loader verb.
    load_image = show_image

    def clear_image(self) -> None:
        """Remove the current image and show the placeholder text."""
        self._path = None
        self._pixmap = None
        self.setPixmap(QPixmap())
        self.setText("No image loaded")

    @staticmethod
    def _to_display(arr: np.ndarray) -> np.ndarray:
        """Stretch percentiles of a [0, 1] float image to contiguous uint8."""
        values = np.asarray(arr, dtype=np.float64)
        lo, hi = np.percentile(values, [1.0, 99.0])
        if hi > lo:
            scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
        else:
            scaled = np.clip(values, 0.0, 1.0)
        return np.ascontiguousarray(np.round(scaled * 255.0).astype(np.uint8))

    def _update_pixmap(self) -> None:
        if self._pixmap is None:
            return
        if self.width() > 1 and self.height() > 1:
            scaled = self._pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.setPixmap(scaled)
        else:
            self.setPixmap(self._pixmap)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_pixmap()
