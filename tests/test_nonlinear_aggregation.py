"""Tests for nonlinear aggregation of reconstructed indices."""

import numpy as np
import pytest

from src.nonlinear_aggregation import (
    aggregate_4x,
    decompose_index,
    difference_metrics,
)


def test_aggregate_constant():
    array = np.full((8, 8), 0.25)

    result = aggregate_4x(array)

    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, 0.25)


def test_aggregate_known_values():
    array = np.arange(16).reshape(4, 4)

    result = aggregate_4x(array)

    np.testing.assert_allclose(result, [[7.5]])


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        aggregate_4x(np.ones((5, 4)))


def test_nan_propagation():
    array = np.ones((4, 4))
    array[0, 0] = np.nan

    assert np.isnan(aggregate_4x(array)[0, 0])


@pytest.mark.parametrize(
    "name", ["NDVI", "SAVI", "MSAVI2"]
)
def test_constant_reflectance_identity(name):
    native_nir = np.array([[0.4]])
    native_red = np.array([[0.1]])

    sr_nir = np.full((4, 4), 0.4)
    sr_red = np.full((4, 4), 0.1)

    A, B, C = decompose_index(
        name,
        native_nir,
        native_red,
        sr_nir,
        sr_red,
    )

    np.testing.assert_allclose(A, B, atol=1e-7)
    np.testing.assert_allclose(B, C, atol=1e-7)


@pytest.mark.parametrize(
    "name", ["NDVI", "SAVI", "MSAVI2"]
)
def test_heterogeneous_reflectance(name):
    sr_nir = np.tile([0.2, 0.6], (4, 2))
    sr_red = np.full((4, 4), 0.1)

    native_nir = aggregate_4x(sr_nir)
    native_red = aggregate_4x(sr_red)

    A, B, C = decompose_index(
        name,
        native_nir,
        native_red,
        sr_nir,
        sr_red,
    )

    np.testing.assert_allclose(A, B, atol=1e-7)

    assert not np.allclose(B, C, atol=1e-6)

    np.testing.assert_allclose(
        C - A,
        (B - A) + (C - B),
        atol=1e-12,
    )


def test_difference_metrics():
    result = difference_metrics([-1, 0, 1])

    assert result["MAE"] == pytest.approx(2 / 3)
    assert result["RMSE"] == pytest.approx(
        np.sqrt(2 / 3)
    )
    assert result["Bias"] == pytest.approx(0)
    assert result["Max_abs"] == pytest.approx(1)
