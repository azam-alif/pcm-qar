"""GUI test configuration: offscreen Qt and redirected storage."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest

from pcm_qar.gui import storage


@pytest.fixture(autouse=True)
def redirect_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point GUI storage at tmp_path so tests never touch real user data."""
    home = tmp_path / "pcm-home"
    monkeypatch.setattr(storage, "_base_dir", lambda: home)
    monkeypatch.setenv("PCM_QAR_HOME", str(home))
    return home
