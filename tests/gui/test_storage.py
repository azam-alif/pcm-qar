"""Tests for pcm_qar.gui.storage (base folder redirected by conftest)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from pcm_qar.gui import storage


class _FakeCalibration:
    package_version = "0.2.0"
    n_images = 7


class _FakeResult:
    calibration = _FakeCalibration()
    n_used = 10


def test_save_and_load_info(redirect_storage: Path) -> None:
    assert storage.load_info() is None
    assert not storage.is_calibrated()

    info = storage.save_info(_FakeResult())
    assert info.version == "0.2.0"
    assert info.date == date.today().isoformat()
    assert info.n_images == 10

    loaded = storage.load_info()
    assert loaded is not None
    assert loaded.version == "0.2.0"
    assert loaded.n_images == 10
    assert storage.meta_path().is_file()
    # Atomic write leaves no temp files behind.
    leftovers = [p for p in storage.calibration_dir().iterdir() if p.name.startswith(".")]
    assert leftovers == []


def test_corrupt_meta_returns_none(redirect_storage: Path) -> None:
    storage.calibration_dir().mkdir(parents=True, exist_ok=True)
    storage.meta_path().write_text("{not json", encoding="utf-8")
    assert storage.load_info() is None

    storage.meta_path().write_text('{"version": 3}', encoding="utf-8")
    assert storage.load_info() is None


def test_is_calibrated_uses_weights_file(redirect_storage: Path) -> None:
    assert not storage.is_calibrated()
    storage.weights_path().parent.mkdir(parents=True, exist_ok=True)
    storage.weights_path().write_text("{}", encoding="utf-8")
    assert storage.is_calibrated()
