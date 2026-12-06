"""Synthetic-workbook tests that do not require the confidential input file."""

from pathlib import Path

import openpyxl
import pytest

from src import data_validation as dv

SYNTH_DATES = [
    "01.06.2026",
    "06.06.2026",
    "10.06.2026",
    "15.06.2026",
    "22.06.2026",
    "27.06.2026",
]
SYNTH_PHENOLOGY = [
    "Flower bud formation",
    "Flowering",
    "Flowering",
    "Flowering / pod formation",
    "Pod development",
    "Pod development",
]


def make_synthetic_workbook(
    path: Path,
    *,
    tair: float = 29.0,
    drop_pod_cell: tuple[int, int] | None = None,
    non_integer_pod: bool = False,
    harvest_date: str = "30.06.2026",
) -> Path:
    """Create a synthetic workbook with the same layout as the real input."""
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    worksheet.title = dv.SHEET_NAME

    worksheet["C3"] = "Date"
    worksheet["D3"] = "Air Tmin"
    worksheet["E3"] = "Air Tmax"
    worksheet["F3"] = "Air T 12–14h"
    for index in range(20):
        worksheet.cell(3, 7 + index, f"L{index + 1}")
        worksheet.cell(3, 28 + index, f"P{index + 1}")
    worksheet.merge_cells("G2:Z2")

    for start, variant in ((4, "V1"), (16, "V2")):
        worksheet.cell(start, 1, variant)
        worksheet.merge_cells(f"A{start}:A{start + 5}")
        for offset in range(6):
            row = start + offset
            worksheet.cell(row, 2, SYNTH_PHENOLOGY[offset])
            worksheet.cell(row, 3, SYNTH_DATES[offset])
            worksheet.cell(row, 4, 15.0)
            worksheet.cell(row, 5, 32.0)
            worksheet.cell(row, 6, tair)
            for plant in range(20):
                worksheet.cell(row, 7 + plant, 28.0 + 0.1 * plant + 0.01 * offset)

        pod_row = start + 6
        yield_row = start + 7
        worksheet.cell(pod_row, 2, "Harvest")
        worksheet.cell(pod_row, 3, harvest_date)
        worksheet.cell(pod_row, 27, "Pod count")
        worksheet.cell(yield_row, 27, "Yield (g)")
        for plant in range(20):
            pod_count: float = 10 + plant
            if non_integer_pod and plant == 0:
                pod_count = 10.5
            worksheet.cell(pod_row, 28 + plant, pod_count)
            worksheet.cell(yield_row, 28 + plant, 50.0 + plant)

    if drop_pod_cell is not None:
        row, column = drop_pod_cell
        worksheet.cell(row=row, column=column).value = None

    workbook.save(path)
    return path


def _checks_by_name(checks):
    return {check.name: check for check in checks}


def test_synthetic_workbook_parses_cleanly(tmp_path):
    path = make_synthetic_workbook(tmp_path / "synthetic.xlsx")
    datasets, checks = dv.build_datasets(path, provenance_status="unconfirmed")
    errors = [c for c in checks if c.severity == "error" and not c.passed]
    assert not errors, dv.format_checks(errors)
    assert len(datasets["field_leaf_temperature"]) == 240
    assert len(datasets["weather_observations"]) == 6
    assert len(datasets["productivity"]) == 40
    assert (datasets["field_leaf_temperature"]["provenance_status"] == "unconfirmed").all()


def test_synthetic_workbook_default_is_not_empirical(tmp_path):
    path = make_synthetic_workbook(tmp_path / "synthetic.xlsx")
    datasets, _ = dv.build_datasets(path)
    assert (
        datasets["field_leaf_temperature"]["provenance_status"] == "unconfirmed"
    ).all()
    assert (
        datasets["weather_observations"]["provenance_status"] == "unconfirmed"
    ).all()
    assert (datasets["productivity"]["provenance_status"] == "unconfirmed").all()


def test_synthetic_variant_blocks_discovered_from_merges(tmp_path):
    path = make_synthetic_workbook(tmp_path / "synthetic.xlsx")
    worksheet = dv.load_sheet(path)
    blocks = dv.discover_variant_blocks(worksheet)
    assert set(blocks) == {"V1", "V2"}
    assert blocks["V1"] == [4, 5, 6, 7, 8, 9]
    assert blocks["V2"] == [16, 17, 18, 19, 20, 21]


def test_synthetic_header_ids_validated(tmp_path):
    path = make_synthetic_workbook(tmp_path / "synthetic.xlsx")
    _, checks = dv.build_datasets(path, provenance_status="unconfirmed")
    by_name = _checks_by_name(checks)
    assert by_name["leaf_header_ids_match"].passed
    assert by_name["productivity_header_ids_match"].passed


def test_synthetic_missing_productivity_flagged(tmp_path):
    path = make_synthetic_workbook(
        tmp_path / "synthetic.xlsx", drop_pod_cell=(10, 28)
    )
    _, checks = dv.build_datasets(path, provenance_status="unconfirmed")
    by_name = _checks_by_name(checks)
    assert not by_name["productivity_missing_values"].passed


def test_synthetic_non_integer_pod_flagged(tmp_path):
    path = make_synthetic_workbook(
        tmp_path / "synthetic.xlsx", non_integer_pod=True
    )
    _, checks = dv.build_datasets(path, provenance_status="unconfirmed")
    by_name = _checks_by_name(checks)
    assert not by_name["pod_count_integer"].passed


def test_synthetic_meteorological_inconsistency_flagged(tmp_path):
    path = make_synthetic_workbook(tmp_path / "synthetic.xlsx", tair=35.0)
    _, checks = dv.build_datasets(path, provenance_status="unconfirmed")
    by_name = _checks_by_name(checks)
    assert not by_name["meteorological_consistency"].passed


def test_synthetic_wrong_harvest_date_flagged(tmp_path):
    path = make_synthetic_workbook(
        tmp_path / "synthetic.xlsx", harvest_date="01.07.2026"
    )
    _, checks = dv.build_datasets(path, provenance_status="unconfirmed")
    by_name = _checks_by_name(checks)
    assert not by_name["harvest_date_expected"].passed


def test_no_csv_written_when_errors(tmp_path):
    path = make_synthetic_workbook(
        tmp_path / "synthetic.xlsx", drop_pod_cell=(10, 28)
    )
    output_dir = tmp_path / "out"
    return_code = dv.main(
        ["--workbook", str(path), "--output-dir", str(output_dir)]
    )
    assert return_code == 1
    assert not (output_dir / "field_leaf_temperature.csv").exists()
    assert not (output_dir / "weather_observations.csv").exists()
    assert not (output_dir / "productivity.csv").exists()


def test_csv_written_when_no_errors(tmp_path):
    path = make_synthetic_workbook(tmp_path / "synthetic.xlsx")
    output_dir = tmp_path / "out"
    return_code = dv.main(
        ["--workbook", str(path), "--output-dir", str(output_dir)]
    )
    assert return_code == 0
    assert (output_dir / "field_leaf_temperature.csv").exists()
    assert (output_dir / "weather_observations.csv").exists()
    assert (output_dir / "productivity.csv").exists()
