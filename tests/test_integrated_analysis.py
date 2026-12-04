"""Tests for integrated statistical analysis."""

import numpy as np
import pandas as pd
import pytest

from src.correlation_analysis import (
    pearson_correlation,
    spearman_correlation,
    calculate_correlations,
    compare_correlations,
)

from src.correlation_sensitivity import (
    leave_one_date_out,
    summarize_sensitivity,
)

from src.temporal_offset_sensitivity import (
    evaluate_temporal_offsets,
    compare_offset_scenarios,
)

from src.variant_comparison import (
    compare_variants,
    calculate_contrast_correlations,
)

from src.productivity_analysis import (
    prepare_productivity,
    summarize_productivity,
    compare_productivity,
    productivity_correlations,
)


@pytest.mark.parametrize(
    "function",
    [pearson_correlation, spearman_correlation],
)
def test_perfect_positive_correlation(function):
    assert function(
        [1, 2, 3, 4, 5],
        [2, 4, 6, 8, 10],
    ) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "function",
    [pearson_correlation, spearman_correlation],
)
def test_perfect_negative_correlation(function):
    assert function(
        [1, 2, 3, 4, 5],
        [10, 8, 6, 4, 2],
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "function",
    [pearson_correlation, spearman_correlation],
)
def test_constant_input(function):
    assert np.isnan(
        function([1, 1, 1], [1, 2, 3])
    )


@pytest.mark.parametrize(
    "function",
    [pearson_correlation, spearman_correlation],
)
def test_insufficient_observations(function):
    assert np.isnan(
        function([1, 2], [3, 4])
    )


@pytest.mark.parametrize(
    "function",
    [pearson_correlation, spearman_correlation],
)
def test_missing_values(function):
    assert function(
        [1, 2, np.nan, 4],
        [2, 4, 6, 8],
    ) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "function",
    [pearson_correlation, spearman_correlation],
)
def test_mismatched_inputs(function):
    with pytest.raises(ValueError):
        function([1, 2, 3], [1, 2])


def test_spearman_tied_ranks():
    result = spearman_correlation(
        [1, 1, 2, 3],
        [1, 2, 2, 3],
    )
    assert result == pytest.approx(5 / 6)


def test_pearson_zero_correlation():
    assert pearson_correlation(
        [-1, 0, 1],
        [1, 0, 1],
    ) == pytest.approx(0.0)


@pytest.fixture
def integrated_fixture():

    records = []

    for i, offset in enumerate([2, 0, 0, -1, 1]):

        date = f"2026-06-{i + 1:02d}"

        for variant in ("V1", "V2"):

            adjustment = (
                0.1 * (i + 1)
                if variant == "V2"
                else 0
            )

            air = 28.0 + i
            leaf = air - 2 + adjustment

            record = {
                "field_date": date,
                "variant": variant,
                "phenological_stage": "Flowering",
                "acquisition_date": (
                    pd.Timestamp(date)
                    + pd.Timedelta(days=offset)
                ).strftime("%Y-%m-%d"),
                "signed_day_offset": offset,
                "satellite_available": True,
                "leaf_temperature_c_mean": leaf,
                "delta_temperature_c_mean": leaf - air,
                "air_temperature_12_14_c": air,
                "air_tmax_c": air + 2,
            }

            for index in ("NDVI", "SAVI", "MSAVI2"):

                value = (
                    0.3 + 0.05 * i
                    - 0.1 * adjustment
                )

                record[f"{index}_10m"] = value

                record[f"{index}_2_5m"] = (
                    value + 0.001
                )

            records.append(record)

    return pd.DataFrame(records)


def test_correlation_record_count(integrated_fixture):

    results = calculate_correlations(
        integrated_fixture
    )

    assert len(results) == 48
    assert results["n_paired_dates"].eq(5).all()


def test_resolution_comparison(integrated_fixture):

    results = calculate_correlations(
        integrated_fixture
    )

    comparison = compare_correlations(results)

    assert len(comparison) == 24

    np.testing.assert_allclose(
        comparison["delta_pearson"].dropna(),
        0,
        atol=1e-10,
    )


def test_leave_one_date_out(integrated_fixture):

    details = leave_one_date_out(
        integrated_fixture
    )

    assert len(details) == 240
    assert details["n_paired_dates"].eq(4).all()

    summary = summarize_sensitivity(details)

    assert len(summary) == 96
    assert summary["n_loo_runs"].eq(5).all()


def test_temporal_offset_scenarios(integrated_fixture):

    results = evaluate_temporal_offsets(
        integrated_fixture
    )

    assert len(results) == 144

    for offset, expected in [(2, 5), (1, 4), (0, 2)]:

        subset = results[
            results["max_allowed_offset_days"].eq(offset)
        ]

        assert subset["n_paired_dates"].eq(expected).all()

    same_day = results[
        results["max_allowed_offset_days"].eq(0)
    ]

    assert same_day[
        ["pearson_r", "spearman_rho"]
    ].isna().all().all()

    assert len(compare_offset_scenarios(results)) == 48


def test_variant_contrast_identity(integrated_fixture):

    contrasts = compare_variants(
        integrated_fixture
    )

    assert len(contrasts) == 5

    np.testing.assert_allclose(
        contrasts["leaf_temperature_c_mean_difference"],
        contrasts["delta_temperature_c_mean_difference"],
        atol=1e-10,
    )

    np.testing.assert_allclose(
        contrasts["leaf_temperature_c_mean_difference"],
        [0.1, 0.2, 0.3, 0.4, 0.5],
        atol=1e-10,
    )


def test_variant_contrast_correlations(integrated_fixture):

    contrasts = compare_variants(
        integrated_fixture
    )

    results = calculate_contrast_correlations(
        contrasts
    )

    assert len(results) == 6

    np.testing.assert_allclose(
        results["pearson_r"],
        -1,
        atol=1e-10,
    )


def test_duplicate_variant_records(integrated_fixture):

    duplicated = pd.concat([
        integrated_fixture,
        integrated_fixture.iloc[[0]],
    ])

    with pytest.raises(AssertionError):
        compare_variants(duplicated)


@pytest.fixture
def productivity_fixture():

    records = []

    for variant, weight in [
        ("V1", 5.0),
        ("V2", 4.0),
    ]:

        for i in range(20):

            pods = 20 + i

            records.append({
                "variant": variant,
                "plant_id": f"P{i + 1}",
                "pod_count": pods,
                "yield_g": pods * weight,
            })

    return pd.DataFrame(records)


def test_mean_pod_weight(productivity_fixture):

    result = prepare_productivity(
        productivity_fixture
    )

    assert len(result) == 40

    np.testing.assert_allclose(
        result.loc[
            result["variant"].eq("V1"),
            "mean_pod_weight_g",
        ],
        5.0,
    )


def test_productivity_summary(productivity_fixture):

    prepared = prepare_productivity(
        productivity_fixture
    )

    summary = summarize_productivity(prepared)

    assert len(summary) == 6

    comparison = compare_productivity(summary)

    assert len(comparison) == 3

    weight = comparison[
        comparison["variable"].eq("mean_pod_weight_g")
    ].iloc[0]

    assert weight[
        "relative_difference_percent"
    ] == pytest.approx(-20.0)


def test_productivity_correlations(productivity_fixture):

    prepared = prepare_productivity(
        productivity_fixture
    )

    result = productivity_correlations(prepared)

    np.testing.assert_allclose(
        result["pearson_r"],
        1.0,
    )


def test_invalid_pod_count(productivity_fixture):

    productivity_fixture.loc[0, "pod_count"] = 0

    with pytest.raises(AssertionError):
        prepare_productivity(productivity_fixture)


def test_duplicate_plant_id(productivity_fixture):

    productivity_fixture.loc[1, "plant_id"] = "P1"

    with pytest.raises(AssertionError):
        prepare_productivity(productivity_fixture)
