"""Tests for the descriptive physiology module."""

import math
from pathlib import Path

import pandas as pd
import pytest

from src import physiology as ph

REAL_LEAF = Path("data/processed/field_leaf_temperature.csv")
REAL_PRODUCTIVITY = Path("data/processed/productivity.csv")

DATES = [
    ("2026-06-01", "Flower bud formation"),
    ("2026-06-06", "Flowering"),
    ("2026-06-10", "Flowering"),
]


def make_leaf() -> pd.DataFrame:
    rows = []
    for variant, offset in (("V1", 0.1), ("V2", 0.2)):
        for date, stage in DATES:
            for index in range(3):
                leaf_temperature = 27.0 + offset + index
                rows.append(
                    {
                        "variant": variant,
                        "field_date": date,
                        "phenological_stage": stage,
                        "observation_id": f"L{index + 1}",
                        "leaf_temperature_c": leaf_temperature,
                        "air_tmin_c": 15.0,
                        "air_tmax_c": 32.0,
                        "air_temperature_12_14_c": 29.0,
                        "delta_temperature_c": leaf_temperature - 29.0,
                        "provenance_status": "unconfirmed",
                    }
                )
    return pd.DataFrame(rows)


def make_productivity() -> pd.DataFrame:
    rows = []
    for variant, offset in (("V1", 10), ("V2", 5)):
        for index in range(4):
            rows.append(
                {
                    "variant": variant,
                    "plant_id": f"P{index + 1}",
                    "pod_count": offset + index,
                    "yield_g": 50.0 + offset + 10 * index,
                    "provenance_status": "unconfirmed",
                }
            )
    return pd.DataFrame(rows)


def test_descriptive_stats_known_values() -> None:
    stats = ph.descriptive_stats([1, 2, 3, 4])
    assert stats["n"] == 4
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["median"] == pytest.approx(2.5)
    assert stats["variance"] == pytest.approx(5.0 / 3.0)
    assert stats["std"] == pytest.approx(math.sqrt(5.0 / 3.0))
    assert stats["q1"] == pytest.approx(1.75)
    assert stats["q3"] == pytest.approx(3.25)
    assert stats["iqr"] == pytest.approx(1.5)


def test_descriptive_stats_single_value_has_undefined_spread() -> None:
    stats = ph.descriptive_stats([7])
    assert stats["n"] == 1
    assert stats["mean"] == 7
    assert math.isnan(stats["std"])
    assert math.isnan(stats["variance"])


def test_descriptive_stats_empty() -> None:
    stats = ph.descriptive_stats([])
    assert stats["n"] == 0
    assert math.isnan(stats["mean"])


def test_descriptive_stats_ignores_non_numeric() -> None:
    stats = ph.descriptive_stats([1, "x", None, 3])
    assert stats["n"] == 2
    assert stats["mean"] == pytest.approx(2.0)


def test_provenance_label_single_and_mixed() -> None:
    assert ph._provenance_label(pd.Series(["unconfirmed", "unconfirmed"])) == "unconfirmed"
    assert (
        ph._provenance_label(pd.Series(["unconfirmed", "confirmed"]))
        == "mixed(confirmed;unconfirmed)"
    )
    assert ph._provenance_label(pd.Series([], dtype=object)) == "missing"


def test_build_leaf_summary_shape() -> None:
    summary = ph.build_leaf_summary(make_leaf())
    expected_rows = 2 * len(DATES) * len(ph.LEAF_VARIABLES)
    assert len(summary) == expected_rows
    assert set(summary["variable"]) == set(ph.LEAF_VARIABLES)
    assert (summary["provenance_status"] == "unconfirmed").all()
    v1 = summary[
        (summary["variant"] == "V1")
        & (summary["field_date"] == "2026-06-01")
        & (summary["variable"] == "leaf_temperature_c")
    ].iloc[0]
    assert v1["n"] == 3
    assert v1["mean"] == pytest.approx(28.1)


def test_build_phenology_summary_counts_dates() -> None:
    summary = ph.build_phenology_summary(make_leaf())
    assert len(summary) == 2 * 2 * len(ph.LEAF_VARIABLES)
    flowering = summary[
        (summary["variant"] == "V1")
        & (summary["phenological_stage"] == "Flowering")
        & (summary["variable"] == "leaf_temperature_c")
    ].iloc[0]
    assert flowering["n_dates"] == 2
    assert flowering["n"] == 6


def test_build_productivity_summary() -> None:
    summary = ph.build_productivity_summary(make_productivity())
    assert len(summary) == 2 * len(ph.PRODUCTIVITY_VARIABLES)
    v1_yield = summary[
        (summary["variant"] == "V1") & (summary["variable"] == "yield_g")
    ].iloc[0]
    assert v1_yield["n"] == 4
    assert v1_yield["mean"] == pytest.approx(75.0)


def test_build_variant_differences() -> None:
    differences = ph.build_variant_differences(make_leaf())
    assert len(differences) == len(DATES) * len(ph.LEAF_VARIABLES)
    first = differences[
        (differences["field_date"] == "2026-06-01")
        & (differences["variable"] == "leaf_temperature_c")
    ].iloc[0]
    assert first["v1_mean"] == pytest.approx(28.1)
    assert first["v2_mean"] == pytest.approx(28.2)
    assert first["descriptive_mean_difference_v1_minus_v2"] == pytest.approx(-0.1)


def test_validate_inputs_flags_wrong_counts() -> None:
    checks = ph.validate_inputs(make_leaf(), make_productivity())
    failures = {check.name for check in checks if not check.passed}
    assert "leaf_row_count" in failures
    assert "productivity_row_count" in failures


def test_write_tables(tmp_path: Path) -> None:
    tables = {
        "leaf_summary": ph.build_leaf_summary(make_leaf()),
        "productivity_summary": ph.build_productivity_summary(make_productivity()),
    }
    paths = ph.write_tables(tables, tmp_path)
    assert all(path.exists() for path in paths.values())
    assert set(paths) == {"leaf_summary", "productivity_summary"}


def test_plotting_functions_create_files(tmp_path: Path) -> None:
    leaf = make_leaf()
    productivity = make_productivity()
    outputs = [
        ph.plot_leaf_temperature_boxplots(leaf, tmp_path),
        ph.plot_delta_temperature_boxplots(leaf, tmp_path),
        ph.plot_temperature_profiles(leaf, tmp_path),
        ph.plot_productivity_boxplots(productivity, tmp_path),
        ph.plot_phenology_timeline(leaf, tmp_path),
    ]
    for path in outputs:
        assert path.exists()
        assert path.stat().st_size > 0


@pytest.mark.skipif(not REAL_LEAF.exists(), reason="processed leaf dataset not available")
def test_real_leaf_summary_shape() -> None:
    leaf = ph.load_leaf_temperature(REAL_LEAF)
    summary = ph.build_leaf_summary(leaf)
    assert len(summary) == 2 * 6 * len(ph.LEAF_VARIABLES)
    assert (summary["provenance_status"] == "confirmed_empirical").all()
    assert summary["n"].sum() == 240 * len(ph.LEAF_VARIABLES)


@pytest.mark.skipif(
    not REAL_PRODUCTIVITY.exists(), reason="processed productivity dataset not available"
)
def test_real_productivity_summary_shape() -> None:
    productivity = ph.load_productivity(REAL_PRODUCTIVITY)
    summary = ph.build_productivity_summary(productivity)
    assert len(summary) == 2 * len(ph.PRODUCTIVITY_VARIABLES)
    assert summary["n"].tolist() == [20, 20, 20, 20]
