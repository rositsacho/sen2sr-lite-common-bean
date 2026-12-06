"""Tests for the experimental workbook parser and validation."""

from datetime import date, datetime
from pathlib import Path

import openpyxl
import pytest

from src import data_validation as dv

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = REPO_ROOT / "data" / "raw" / "Sen2sr_Lite_MATE.xlsx"


@pytest.fixture(scope="module")
def parsed():
    if not WORKBOOK.exists():
        pytest.skip("private workbook is not available in data/raw/")
    return dv.build_datasets(WORKBOOK)


def test_parse_date_accepts_ddmmyyyy_text():
    assert dv.parse_date("01.06.2026") == date(2026, 6, 1)
    assert dv.parse_date("30.06.2026") == date(2026, 6, 30)


def test_parse_date_accepts_iso_and_datetime():
    assert dv.parse_date("2026-06-15") == date(2026, 6, 15)
    assert dv.parse_date(datetime(2026, 6, 22, 13, 0)) == date(2026, 6, 22)
    assert dv.parse_date(date(2026, 6, 27)) == date(2026, 6, 27)


def test_parse_date_rejects_invalid():
    with pytest.raises(ValueError):
        dv.parse_date("not-a-date")


def test_to_float_handles_text_artifacts():
    assert dv.to_float("18.399999999999999") == 18.4
    assert dv.to_float("33.299999999999997") == 33.3
    assert dv.to_float("30") == 30.0
    assert dv.to_float(13.7) == 13.7


def test_to_float_handles_missing_and_invalid():
    assert dv.to_float(None) is None
    assert dv.to_float("") is None
    assert dv.to_float("NA") is None
    assert dv.to_float("nan") is None
    assert dv.to_float(True) is None
    with pytest.raises(ValueError):
        dv.to_float("abc")


def test_get_cell_value_resolves_merged_range():
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    worksheet["A4"] = "V1"
    worksheet.merge_cells("A4:A9")
    assert dv.get_cell_value(worksheet, 4, "A") == "V1"
    assert dv.get_cell_value(worksheet, 7, "A") == "V1"
    assert dv.get_cell_value(worksheet, 10, "A") is None


def test_provenance_default_is_confirmed_empirical(parsed):
    datasets, checks = parsed
    leaf = datasets["field_leaf_temperature"]
    assert (leaf["provenance_status"] == "confirmed_empirical").all()


def test_provenance_is_configurable(parsed):
    datasets, checks = dv.build_datasets(
        WORKBOOK, provenance_status="pending_review"
    )
    leaf = datasets["field_leaf_temperature"]
    weather = datasets["weather_observations"]
    productivity = datasets["productivity"]
    assert (leaf["provenance_status"] == "pending_review").all()
    assert (weather["provenance_status"] == "pending_review").all()
    assert (productivity["provenance_status"] == "pending_review").all()


def test_observation_counts(parsed):
    datasets, checks = parsed
    assert len(datasets["field_leaf_temperature"]) == 240
    assert len(datasets["weather_observations"]) == 6
    assert len(datasets["productivity"]) == 40


def test_no_error_checks(parsed):
    _, checks = parsed
    errors = [c for c in checks if c.severity == "error" and not c.passed]
    assert not errors, dv.format_checks(errors)


def test_no_duplicate_keys(parsed):
    datasets, _ = parsed
    leaf = datasets["field_leaf_temperature"]
    productivity = datasets["productivity"]
    assert not leaf.duplicated(
        subset=["variant", "field_date", "observation_id"]
    ).any()
    assert not productivity.duplicated(subset=["variant", "plant_id"]).any()


def test_weather_is_deduplicated(parsed):
    datasets, _ = parsed
    weather = datasets["weather_observations"]
    assert len(weather) == 6
    assert weather["field_date"].is_unique


def test_weather_shared_between_variants_consistently(parsed):
    datasets, _ = parsed
    leaf = datasets["field_leaf_temperature"]
    for field_date in dv.EXPECTED_FIELD_DATES:
        subset = leaf[leaf["field_date"] == field_date]
        assert set(subset["variant"]) == {"V1", "V2"}
        for column in ("air_tmin_c", "air_tmax_c", "air_temperature_12_14_c"):
            values = subset[column].dropna().unique()
            assert len(values) == 1


def test_leaf_and_productivity_id_namespaces_disjoint(parsed):
    datasets, _ = parsed
    leaf_ids = set(datasets["field_leaf_temperature"]["observation_id"])
    plant_ids = set(datasets["productivity"]["plant_id"])
    assert leaf_ids == {f"L{i}" for i in range(1, 21)}
    assert plant_ids == {f"P{i}" for i in range(1, 21)}
    assert not (leaf_ids & plant_ids)


def test_delta_temperature_matches_definition(parsed):
    datasets, _ = parsed
    leaf = datasets["field_leaf_temperature"]
    residual = (
        leaf["leaf_temperature_c"]
        - leaf["air_temperature_12_14_c"]
        - leaf["delta_temperature_c"]
    ).abs()
    assert residual.max() < 1e-9


def test_source_traceability_present(parsed):
    datasets, _ = parsed
    leaf = datasets["field_leaf_temperature"]
    productivity = datasets["productivity"]
    assert leaf[["source_sheet", "source_row", "source_column"]].notna().all().all()
    assert productivity[["source_sheet", "source_column"]].notna().all().all()
    assert set(leaf["source_sheet"]) == {dv.SHEET_NAME}


def test_productivity_non_negative(parsed):
    datasets, _ = parsed
    productivity = datasets["productivity"]
    assert (productivity["pod_count"].fillna(0) >= 0).all()
    assert (productivity["yield_g"].fillna(0) >= 0).all()


def test_field_dates_match_expected(parsed):
    datasets, _ = parsed
    leaf = datasets["field_leaf_temperature"]
    assert set(leaf["field_date"]) == set(dv.EXPECTED_FIELD_DATES)


def test_leaf_observations_per_variant_date(parsed):
    datasets, _ = parsed
    leaf = datasets["field_leaf_temperature"]
    counts = leaf.groupby(["variant", "field_date"]).size()
    assert (counts == 20).all()
