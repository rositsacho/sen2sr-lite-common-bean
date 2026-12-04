"""Tests for native and reconstructed index comparison."""

import numpy as np
import pandas as pd
import pytest

from src.resolution_comparison import compare_resolutions


def sample_data():
    native = pd.DataFrame({
        "field_date": ["2026-06-01"],
        "acquisition_date": ["2026-06-03"],
        "scene_id": ["test_scene"],
        "index": ["NDVI"],
        "variant": ["V1"],
        "mean": [0.5],
        "area_weighted_mean": [0.5],
        "std": [0.1],
        "n_valid_pixels": [6],
        "valid_area_m2": [600.0],
    })

    reconstructed = native.copy()

    reconstructed["mean"] = 0.52
    reconstructed["area_weighted_mean"] = 0.51
    reconstructed["std"] = 0.12
    reconstructed["n_valid_pixels"] = 96

    return native, reconstructed


def test_comparison_differences():
    native, sr = sample_data()
    df, metrics = compare_resolutions(native, sr)

    assert len(df) == 1
    assert df.iloc[0]["delta_mean"] == pytest.approx(0.02)
    assert df.iloc[0]["delta_weighted_mean"] == pytest.approx(0.01)
    assert df.iloc[0]["delta_std"] == pytest.approx(0.02)
    assert df.iloc[0]["pixel_count_ratio"] == pytest.approx(16)
    assert df.iloc[0]["delta_valid_area_m2"] == pytest.approx(0)


def test_comparison_metrics():
    native, sr = sample_data()
    _, metrics = compare_resolutions(native, sr)

    result = metrics.iloc[0]

    assert result["MAE"] == pytest.approx(0.01)
    assert result["RMSE"] == pytest.approx(0.01)
    assert result["Bias"] == pytest.approx(0.01)
    assert result["Max_abs_difference"] == pytest.approx(0.01)


def test_identical_data():
    native, _ = sample_data()
    _, metrics = compare_resolutions(native, native.copy())

    assert metrics.iloc[0]["MAE"] == pytest.approx(0)
    assert metrics.iloc[0]["RMSE"] == pytest.approx(0)


def test_unmatched_observations():
    native, sr = sample_data()
    sr["variant"] = "V2"

    with pytest.raises(ValueError):
        compare_resolutions(native, sr)


def test_duplicate_observations():
    native, sr = sample_data()
    sr = pd.concat([sr, sr], ignore_index=True)

    with pytest.raises(pd.errors.MergeError):
        compare_resolutions(native, sr)


def test_nonfinite_values():
    native, sr = sample_data()
    sr["area_weighted_mean"] = np.nan

    with pytest.raises(ValueError):
        compare_resolutions(native, sr)
