"""Tests for pcm_qar.weights and pcm_qar.scoring."""

from __future__ import annotations

from pathlib import Path

import pytest

from pcm_qar import config
from pcm_qar.scoring import normalise, score
from pcm_qar.weights import Calibration, CalibrationError


def _make_cal(**overrides) -> Calibration:
    kwargs = dict(
        metric_names=list(config.METRIC_NAMES),
        weights=[1.0 / 9.0] * 9,
        mins=[0.0] * 9,
        maxs=[10.0] * 9,
        directions=[config.DIRECTIONS[m] for m in config.METRIC_NAMES],
        n_images=10,
    )
    kwargs.update(overrides)
    return Calibration(**kwargs)


def test_normalise_direction_flip_and_clipping() -> None:
    cal = _make_cal()
    # edge_width (index 3) and clipping_fraction (index 5) are "L"
    feats = {m: 2.0 for m in config.METRIC_NAMES}
    feats["laplacian_variance"] = 15.0  # above max -> clip to 1.0
    feats["snr_db"] = -5.0  # below min -> clip to 0.0
    feats["edge_width"] = 2.0  # L: 1 - (2-0)/10 = 0.8

    f = normalise(feats, cal)
    assert f[0] == pytest.approx(1.0)
    assert f[4] == pytest.approx(0.0)
    assert f[3] == pytest.approx(0.8)


def test_normalise_constant_metric_gives_half() -> None:
    maxs = [10.0] * 9
    maxs[2] = 0.0  # spectral_slope constant: min == max == 0.0
    cal = _make_cal(maxs=maxs)
    feats = {m: 5.0 for m in config.METRIC_NAMES}
    f = normalise(feats, cal)
    assert f[2] == pytest.approx(0.5)


def test_score_range_and_exact_value() -> None:
    weights = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    cal = _make_cal(weights=weights)
    feats = {m: 0.0 for m in config.METRIC_NAMES}
    feats["laplacian_variance"] = 7.5
    q = score(feats, cal)
    assert q == pytest.approx(7.5)
    assert 0.0 <= q <= 10.0


def test_weights_save_load_roundtrip(tmp_path: Path) -> None:
    cal = _make_cal(train_rmse=0.42, train_mae=0.31, train_spearman=0.95)
    p = tmp_path / "weights.json"
    cal.save(p)
    loaded = Calibration.load(p)
    assert loaded == cal


def test_weights_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError, match="schema_version"):
        _make_cal(schema_version=99)

    with pytest.raises(CalibrationError, match=">= 0"):
        _make_cal(weights=[-0.1, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1])

    with pytest.raises(CalibrationError, match="sum to 1.0"):
        _make_cal(weights=[0.2] * 9)

    with pytest.raises(CalibrationError, match="min > max"):
        _make_cal(mins=[5.0] + [0.0] * 8, maxs=[2.0] + [10.0] * 8)

    with pytest.raises(CalibrationError, match="not found"):
        Calibration.load(tmp_path / "nonexistent.json")
