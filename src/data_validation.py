"""Parsing and validation of the experimental workbook.

The authoritative input is a single-worksheet workbook (``Лист1``) stored in the
private ``data/raw/`` directory. This module converts it into three tidy,
traceable analytical datasets:

* ``field_leaf_temperature`` -- one row per valid leaf-temperature observation.
* ``weather_observations``   -- one row per unique field date (shared by V1/V2).
* ``productivity``           -- one row per plant-level harvest record.

Design principles
-----------------
* Variant blocks are discovered from the merged cells in column A, not assumed
  from fixed row numbers.
* Harvest rows are discovered from the ``Pod count`` / ``Yield (g)`` labels in
  column AA.
* Original cell references are preserved for every value (sheet, row, column).
* Numeric values stored as text (including floating-point artefacts such as
  ``18.399999999999999``) are coerced to floats and rounded.
* Provenance is configurable. Only the confirmed authoritative workbook is
  labelled ``confirmed_empirical`` by default; any other workbook defaults to
  ``unconfirmed`` so unrelated or synthetic workbooks are never promoted to
  empirical status automatically.
* Leaf-temperature identifiers (``L1..L20``) and productivity identifiers
  (``P1..P20``) are kept in separate namespaces and are never assumed to refer
  to the same physical plants.
* Shared meteorological values are emitted once per field date; a consistency
  check confirms V1 and V2 report identical weather.
* CSV files are only written when no error-level validation check fails.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import openpyxl
import pandas as pd
from openpyxl.utils import column_index_from_string, get_column_letter

SHEET_NAME = "Лист1"
DEFAULT_WORKBOOK = Path("data/raw/Sen2sr_Lite_MATE.xlsx")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_PROVENANCE_STATUS = "unconfirmed"
CONFIRMED_PROVENANCE_STATUS = "confirmed_empirical"
CONFIRMED_WORKBOOK = (
    Path(__file__).resolve().parents[1] / "data" / "raw" / "Sen2sr_Lite_MATE.xlsx"
)
HEADER_ROW = 3
DATE_COLUMN = "C"
PHENOLOGY_COLUMN = "B"
TMIN_COLUMN = "D"
TMAX_COLUMN = "E"
TAIR_COLUMN = "F"
VARIANT_COLUMN = "A"
PRODUCTIVITY_LABEL_COLUMN = "AA"

VARIANTS: tuple[str, ...] = ("V1", "V2")
LEAF_COLUMNS: list[str] = [get_column_letter(i) for i in range(7, 27)]
PRODUCTIVITY_COLUMNS: list[str] = [get_column_letter(i) for i in range(28, 48)]

EXPECTED_LEAF_IDS: list[str] = [f"L{i}" for i in range(1, 21)]
EXPECTED_PLANT_IDS: list[str] = [f"P{i}" for i in range(1, 21)]

EXPECTED_FIELD_DATES: tuple[str, ...] = (
    "2026-06-01",
    "2026-06-06",
    "2026-06-10",
    "2026-06-15",
    "2026-06-22",
    "2026-06-27",
)
EXPECTED_HARVEST_DATE = "2026-06-30"
EXPECTED_OBSERVATIONS_PER_VARIANT_DATE = 20

LEAF_OUTPUT_COLUMNS = [
    "variant",
    "field_date",
    "phenological_stage",
    "observation_id",
    "leaf_temperature_c",
    "air_tmin_c",
    "air_tmax_c",
    "air_temperature_12_14_c",
    "delta_temperature_c",
    "provenance_status",
    "source_sheet",
    "source_row",
    "source_column",
]
WEATHER_OUTPUT_COLUMNS = [
    "field_date",
    "phenological_stage",
    "air_tmin_c",
    "air_tmax_c",
    "air_temperature_12_14_c",
    "provenance_status",
    "source_sheet",
    "source_row",
]
PRODUCTIVITY_OUTPUT_COLUMNS = [
    "variant",
    "harvest_date",
    "plant_id",
    "pod_count",
    "yield_g",
    "provenance_status",
    "source_sheet",
    "pod_count_source_row",
    "yield_source_row",
    "source_column",
]

OUTPUT_FILENAMES = {
    "field_leaf_temperature": "field_leaf_temperature.csv",
    "weather_observations": "weather_observations.csv",
    "productivity": "productivity.csv",
}


@dataclass
class Check:
    """A single named validation outcome."""

    name: str
    passed: bool
    detail: str = ""
    severity: str = "error"


def get_cell_value(ws: Any, row: int, column: str | int) -> Any:
    """Return a cell value, resolving merged ranges to their top-left value."""
    col_idx = column_index_from_string(column) if isinstance(column, str) else column
    for rng in ws.merged_cells.ranges:
        if rng.min_row <= row <= rng.max_row and rng.min_col <= col_idx <= rng.max_col:
            return ws.cell(rng.min_row, rng.min_col).value
    return ws.cell(row=row, column=col_idx).value


def to_float(value: Any) -> float | None:
    """Coerce a workbook value to a finite float, or return ``None``."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip().replace(",", ".")
        if text == "" or text.lower() in {"na", "n/a", "nan", "-"}:
            return None
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"Cannot convert {value!r} to a number") from exc
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, 6)


def parse_date(value: Any) -> date:
    """Parse a workbook date (text ``dd.mm.yyyy`` or datetime) into a date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognised date value: {value!r}")


def _clean_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def load_sheet(workbook_path: str | Path, sheet_name: str = SHEET_NAME) -> Any:
    """Load and return the requested worksheet from the workbook."""
    path = Path(workbook_path)
    if not path.exists():
        raise FileNotFoundError(f"Workbook not found: {path}")
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=False)
    if sheet_name not in workbook.sheetnames:
        raise ValueError(
            f"Sheet {sheet_name!r} not found; available: {workbook.sheetnames}"
        )
    return workbook[sheet_name]


def resolve_provenance_status(
    workbook_path: str | Path, provenance_status: str | None = None
) -> str:
    """Resolve the provenance label for a workbook.

    An explicit ``provenance_status`` always wins. Otherwise only the confirmed
    authoritative workbook receives ``confirmed_empirical``; every other
    workbook is treated as ``unconfirmed``. This prevents synthetic, test or
    third-party workbooks from being promoted to empirical status implicitly.
    """
    if provenance_status is not None and str(provenance_status).strip():
        return str(provenance_status).strip()
    try:
        candidate = Path(workbook_path).resolve()
        confirmed = CONFIRMED_WORKBOOK.resolve()
    except OSError:
        return DEFAULT_PROVENANCE_STATUS
    if candidate == confirmed:
        return CONFIRMED_PROVENANCE_STATUS
    return DEFAULT_PROVENANCE_STATUS


def discover_variant_blocks(
    ws: Any, expected_variants: Iterable[str] = VARIANTS
) -> dict[str, list[int]]:
    """Discover variant labels from merged cells in column A.

    Returns a mapping ``variant -> list of leaf-temperature rows`` derived from
    the actual merged ranges, validating that every expected variant is present
    and that blocks do not overlap.
    """
    expected = list(expected_variants)
    blocks: dict[str, list[int]] = {}
    occupied: list[tuple[int, int, str]] = []
    for rng in ws.merged_cells.ranges:
        if rng.min_col != 1 or rng.max_col != 1:
            continue
        label = _clean_text(ws.cell(rng.min_row, rng.min_col).value)
        if label not in expected:
            continue
        if label in blocks:
            raise ValueError(f"Duplicate merged variant block for {label!r}")
        rows = list(range(rng.min_row, rng.max_row + 1))
        blocks[label] = rows
        occupied.append((rng.min_row, rng.max_row, label))

    missing = [variant for variant in expected if variant not in blocks]
    if missing:
        raise ValueError(f"Missing merged variant blocks for: {missing}")

    occupied.sort()
    for (_, prev_max, prev_label), (next_min, _, next_label) in zip(
        occupied, occupied[1:]
    ):
        if next_min <= prev_max:
            raise ValueError(
                f"Overlapping variant blocks: {prev_label} and {next_label}"
            )
    return blocks


def discover_harvest_rows(ws: Any, leaf_rows: list[int]) -> dict[str, int]:
    """Discover the pod-count and yield rows from labels in column AA."""
    start = max(leaf_rows) + 1
    pod_row: int | None = None
    yield_row: int | None = None
    for row in range(start, start + 6):
        label = _clean_text(get_cell_value(ws, row, PRODUCTIVITY_LABEL_COLUMN))
        if label == "Pod count":
            pod_row = row
        elif label == "Yield (g)":
            yield_row = row
    if pod_row is None or yield_row is None:
        raise ValueError(
            f"Could not find harvest labels near rows {start}-{start + 5}: "
            f"pod_row={pod_row}, yield_row={yield_row}"
        )
    return {"pod_count": pod_row, "yield_g": yield_row}


def read_header_ids(ws: Any, columns: Iterable[str]) -> list[str]:
    """Read the header identifiers (row 3) for the given columns."""
    return [_clean_text(get_cell_value(ws, HEADER_ROW, column)) for column in columns]


def build_leaf_temperature(
    ws: Any, provenance_status: str, variant_blocks: dict[str, list[int]]
) -> pd.DataFrame:
    """Build the tidy leaf-temperature dataset (one row per valid observation)."""
    records: list[dict[str, Any]] = []
    for variant, rows in variant_blocks.items():
        for row in rows:
            field_date = parse_date(get_cell_value(ws, row, DATE_COLUMN))
            phenology = _clean_text(get_cell_value(ws, row, PHENOLOGY_COLUMN))
            tmin = to_float(get_cell_value(ws, row, TMIN_COLUMN))
            tmax = to_float(get_cell_value(ws, row, TMAX_COLUMN))
            tair = to_float(get_cell_value(ws, row, TAIR_COLUMN))
            for column in LEAF_COLUMNS:
                observation_id = _clean_text(get_cell_value(ws, HEADER_ROW, column))
                leaf = to_float(get_cell_value(ws, row, column))
                if leaf is None:
                    continue
                delta = None if tair is None else round(leaf - tair, 6)
                records.append(
                    {
                        "variant": variant,
                        "field_date": field_date.isoformat(),
                        "phenological_stage": phenology,
                        "observation_id": observation_id,
                        "leaf_temperature_c": leaf,
                        "air_tmin_c": tmin,
                        "air_tmax_c": tmax,
                        "air_temperature_12_14_c": tair,
                        "delta_temperature_c": delta,
                        "provenance_status": provenance_status,
                        "source_sheet": SHEET_NAME,
                        "source_row": row,
                        "source_column": column,
                    }
                )
    return pd.DataFrame.from_records(records, columns=LEAF_OUTPUT_COLUMNS)


def build_weather(
    ws: Any, provenance_status: str, variant_blocks: dict[str, list[int]]
) -> tuple[pd.DataFrame, list[str]]:
    """Build unique weather observations and report V1/V2 consistency issues."""
    per_variant: dict[str, dict[date, dict[str, Any]]] = {
        variant: {} for variant in variant_blocks
    }
    issues: list[str] = []
    for variant, rows in variant_blocks.items():
        for row in rows:
            field_date = parse_date(get_cell_value(ws, row, DATE_COLUMN))
            if field_date in per_variant[variant]:
                issues.append(f"Duplicate weather date {field_date} in {variant}")
            per_variant[variant][field_date] = {
                "phenological_stage": _clean_text(
                    get_cell_value(ws, row, PHENOLOGY_COLUMN)
                ),
                "air_tmin_c": to_float(get_cell_value(ws, row, TMIN_COLUMN)),
                "air_tmax_c": to_float(get_cell_value(ws, row, TMAX_COLUMN)),
                "air_temperature_12_14_c": to_float(
                    get_cell_value(ws, row, TAIR_COLUMN)
                ),
                "source_row": row,
            }

    variant_names = list(variant_blocks)
    reference = variant_names[0]
    reference_dates = set(per_variant[reference])
    for variant in variant_names[1:]:
        other_dates = set(per_variant[variant])
        if other_dates != reference_dates:
            issues.append(
                f"{reference} and {variant} weather dates differ: "
                f"{reference}-only={sorted(reference_dates - other_dates)}, "
                f"{variant}-only={sorted(other_dates - reference_dates)}"
            )

    comparison_fields = (
        "phenological_stage",
        "air_tmin_c",
        "air_tmax_c",
        "air_temperature_12_14_c",
    )
    for variant in variant_names[1:]:
        for field_date in sorted(reference_dates & set(per_variant[variant])):
            ref_record = per_variant[reference][field_date]
            other_record = per_variant[variant][field_date]
            for key in comparison_fields:
                if ref_record[key] != other_record[key]:
                    issues.append(
                        f"Weather mismatch on {field_date} for {key}: "
                        f"{reference}={ref_record[key]!r}, "
                        f"{variant}={other_record[key]!r}"
                    )

    records: list[dict[str, Any]] = []
    for field_date in sorted(per_variant[reference]):
        record = per_variant[reference][field_date]
        records.append(
            {
                "field_date": field_date.isoformat(),
                "phenological_stage": record["phenological_stage"],
                "air_tmin_c": record["air_tmin_c"],
                "air_tmax_c": record["air_tmax_c"],
                "air_temperature_12_14_c": record["air_temperature_12_14_c"],
                "provenance_status": provenance_status,
                "source_sheet": SHEET_NAME,
                "source_row": record["source_row"],
            }
        )
    return pd.DataFrame.from_records(records, columns=WEATHER_OUTPUT_COLUMNS), issues


def build_productivity(
    ws: Any,
    provenance_status: str,
    variant_blocks: dict[str, list[int]],
    harvest_rows: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Build the plant-level productivity dataset (L and P identifiers separate)."""
    records: list[dict[str, Any]] = []
    for variant in variant_blocks:
        rows = harvest_rows[variant]
        pod_row = rows["pod_count"]
        yield_row = rows["yield_g"]
        harvest_date = parse_date(get_cell_value(ws, pod_row, DATE_COLUMN))
        for column in PRODUCTIVITY_COLUMNS:
            plant_id = _clean_text(get_cell_value(ws, HEADER_ROW, column))
            pod_count = to_float(get_cell_value(ws, pod_row, column))
            yield_g = to_float(get_cell_value(ws, yield_row, column))
            if pod_count is None and yield_g is None:
                continue
            records.append(
                {
                    "variant": variant,
                    "harvest_date": harvest_date.isoformat(),
                    "plant_id": plant_id,
                    "pod_count": pod_count,
                    "yield_g": yield_g,
                    "provenance_status": provenance_status,
                    "source_sheet": SHEET_NAME,
                    "pod_count_source_row": pod_row,
                    "yield_source_row": yield_row,
                    "source_column": column,
                }
            )
    return pd.DataFrame.from_records(records, columns=PRODUCTIVITY_OUTPUT_COLUMNS)


def validate_datasets(
    datasets: dict[str, pd.DataFrame],
    provenance_status: str,
    weather_issues: Iterable[str] | None = None,
    leaf_header_ids: list[str] | None = None,
    productivity_header_ids: list[str] | None = None,
) -> list[Check]:
    """Validate the parsed datasets and return a list of named checks."""
    leaf = datasets["field_leaf_temperature"]
    weather = datasets["weather_observations"]
    productivity = datasets["productivity"]
    checks: list[Check] = []

    def add(name: str, passed: bool, detail: str = "", severity: str = "error") -> None:
        checks.append(Check(name, passed, detail, severity))

    add("leaf_observation_count", len(leaf) == 240, f"got {len(leaf)}")
    add("weather_observation_count", len(weather) == 6, f"got {len(weather)}")
    add(
        "productivity_observation_count",
        len(productivity) == 40,
        f"got {len(productivity)}",
    )

    if leaf_header_ids is not None:
        add(
            "leaf_header_ids_match",
            leaf_header_ids == EXPECTED_LEAF_IDS,
            f"got {leaf_header_ids}",
        )
    if productivity_header_ids is not None:
        add(
            "productivity_header_ids_match",
            productivity_header_ids == EXPECTED_PLANT_IDS,
            f"got {productivity_header_ids}",
        )

    leaf_dup = leaf.duplicated(subset=["variant", "field_date", "observation_id"])
    add("leaf_unique_keys", not leaf_dup.any(), f"{int(leaf_dup.sum())} duplicates")

    weather_dup = weather["field_date"].duplicated()
    add("weather_unique_dates", not weather_dup.any(), f"{int(weather_dup.sum())} duplicates")

    prod_dup = productivity.duplicated(subset=["variant", "plant_id"])
    add("productivity_unique_keys", not prod_dup.any(), f"{int(prod_dup.sum())} duplicates")

    leaf_prov_ok = (leaf["provenance_status"] == provenance_status).all()
    add("leaf_provenance_status", bool(leaf_prov_ok), provenance_status)
    weather_prov_ok = (weather["provenance_status"] == provenance_status).all()
    add("weather_provenance_status", bool(weather_prov_ok), provenance_status)
    prod_prov_ok = (productivity["provenance_status"] == provenance_status).all()
    add("productivity_provenance_status", bool(prod_prov_ok), provenance_status)

    leaf_ids_ok = all(
        set(leaf.loc[leaf["variant"] == v, "observation_id"]) == set(EXPECTED_LEAF_IDS)
        for v in VARIANTS
    )
    add("leaf_ids_complete_per_variant", leaf_ids_ok, "expected L1..L20 for V1 and V2")

    plant_ids_ok = all(
        set(productivity.loc[productivity["variant"] == v, "plant_id"])
        == set(EXPECTED_PLANT_IDS)
        for v in VARIANTS
    )
    add(
        "productivity_ids_complete_per_variant",
        plant_ids_ok,
        "expected P1..P20 for V1 and V2",
    )

    namespaces_disjoint = not (
        set(leaf["observation_id"]) & set(productivity["plant_id"])
    )
    add(
        "leaf_and_productivity_id_namespaces_disjoint",
        namespaces_disjoint,
        "L* and P* identifiers are treated as unrelated",
    )

    prod_missing = int(productivity[["pod_count", "yield_g"]].isna().sum().sum())
    add("productivity_missing_values", prod_missing == 0, f"{prod_missing} missing")

    pods = productivity["pod_count"].dropna()
    integer_pods = bool(((pods - pods.round()).abs() < 1e-9).all())
    add("pod_count_integer", integer_pods, "pod counts must be whole numbers")

    prod_non_negative = (
        productivity[["pod_count", "yield_g"]].fillna(0.0) >= 0.0
    ).all().all()
    add("productivity_non_negative", bool(prod_non_negative))

    harvest_dates = set(productivity["harvest_date"])
    add(
        "harvest_date_expected",
        harvest_dates == {EXPECTED_HARVEST_DATE},
        f"got {sorted(harvest_dates)}",
    )
    add(
        "harvest_date_consistent",
        len(harvest_dates) == 1,
        f"{len(harvest_dates)} distinct harvest dates",
    )

    counts = leaf.groupby(["variant", "field_date"]).size()
    expected_groups = len(VARIANTS) * len(EXPECTED_FIELD_DATES)
    per_group_ok = (
        len(counts) == expected_groups
        and (counts == EXPECTED_OBSERVATIONS_PER_VARIANT_DATE).all()
    )
    add(
        "leaf_observations_per_variant_date",
        bool(per_group_ok),
        f"expected {EXPECTED_OBSERVATIONS_PER_VARIANT_DATE} per variant/date",
    )

    weather_complete = (
        weather[["air_tmin_c", "air_tmax_c", "air_temperature_12_14_c"]]
        .notna()
        .all()
        .all()
    )
    add("weather_values_complete", bool(weather_complete))

    met_ok = bool(
        (
            (weather["air_tmin_c"] <= weather["air_temperature_12_14_c"])
            & (weather["air_temperature_12_14_c"] <= weather["air_tmax_c"])
            & (weather["air_tmin_c"] <= weather["air_tmax_c"])
        ).all()
    )
    add(
        "meteorological_consistency",
        met_ok,
        "require Tmin <= Tair(12-14h) <= Tmax",
    )

    leaf_dates = set(leaf["field_date"])
    add(
        "leaf_dates_match_expected",
        leaf_dates == set(EXPECTED_FIELD_DATES),
        f"got {sorted(leaf_dates)}",
        severity="warning",
    )

    leaf_range_ok = leaf["leaf_temperature_c"].between(-20.0, 60.0).all()
    add(
        "leaf_temperature_plausible_range",
        bool(leaf_range_ok),
        "expected -20..60 degC",
        severity="warning",
    )

    delta_ok = leaf["delta_temperature_c"].notna().all()
    add("delta_temperature_computed", bool(delta_ok))

    source_refs_ok = (
        leaf[["source_sheet", "source_row", "source_column"]].notna().all().all()
        and weather[["source_sheet", "source_row"]].notna().all().all()
        and productivity[["source_sheet", "source_column"]].notna().all().all()
    )
    add("source_traceability_present", bool(source_refs_ok))

    for index, issue in enumerate(weather_issues or []):
        add(f"weather_consistency_{index + 1}", False, issue)

    return checks


def build_datasets(
    workbook_path: str | Path = DEFAULT_WORKBOOK,
    sheet_name: str = SHEET_NAME,
    provenance_status: str | None = None,
) -> tuple[dict[str, pd.DataFrame], list[Check]]:
    """Parse the workbook and return datasets plus validation checks.

    When ``provenance_status`` is omitted, the confirmed authoritative workbook
    is labelled ``confirmed_empirical`` and all other workbooks default to
    ``unconfirmed``.
    """
    provenance_status = resolve_provenance_status(workbook_path, provenance_status)
    ws = load_sheet(workbook_path, sheet_name)
    variant_blocks = discover_variant_blocks(ws)
    harvest_rows = {
        variant: discover_harvest_rows(ws, rows)
        for variant, rows in variant_blocks.items()
    }
    leaf = build_leaf_temperature(ws, provenance_status, variant_blocks)
    weather, weather_issues = build_weather(ws, provenance_status, variant_blocks)
    productivity = build_productivity(
        ws, provenance_status, variant_blocks, harvest_rows
    )
    datasets = {
        "field_leaf_temperature": leaf,
        "weather_observations": weather,
        "productivity": productivity,
    }
    checks = validate_datasets(
        datasets,
        provenance_status,
        weather_issues,
        leaf_header_ids=read_header_ids(ws, LEAF_COLUMNS),
        productivity_header_ids=read_header_ids(ws, PRODUCTIVITY_COLUMNS),
    )
    return datasets, checks


def write_datasets(
    datasets: dict[str, pd.DataFrame], output_dir: str | Path = DEFAULT_OUTPUT_DIR
) -> dict[str, Path]:
    """Write the tidy datasets as UTF-8 CSV files and return their paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, filename in OUTPUT_FILENAMES.items():
        path = out / filename
        datasets[key].to_csv(path, index=False, encoding="utf-8")
        paths[key] = path
    return paths


def has_errors(checks: Iterable[Check]) -> bool:
    """Return ``True`` if any error-severity check failed."""
    return any(c.severity == "error" and not c.passed for c in checks)


def format_checks(checks: Iterable[Check]) -> str:
    """Render validation checks as a human-readable summary."""
    lines = []
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        line = f"[{status}] {check.name}"
        if check.detail:
            line += f" -- {check.detail}"
        if check.severity != "error":
            line += f" ({check.severity})"
        lines.append(line)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", default=str(DEFAULT_WORKBOOK))
    parser.add_argument("--sheet", default=SHEET_NAME)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--provenance-status",
        default=None,
        help=(
            "Provenance label assigned to parsed records. When omitted, only "
            f"the confirmed workbook receives {CONFIRMED_PROVENANCE_STATUS}; "
            f"other workbooks default to {DEFAULT_PROVENANCE_STATUS}."
        ),
    )
    parser.add_argument(
        "--no-write", action="store_true", help="Validate without writing CSV files."
    )
    args = parser.parse_args(argv)

    datasets, checks = build_datasets(
        args.workbook, args.sheet, args.provenance_status
    )
    print(format_checks(checks))
    if has_errors(checks):
        print(
            "ERROR: error-level validation checks failed; "
            "CSV files were not written."
        )
        return 1
    if not args.no_write:
        paths = write_datasets(datasets, args.output_dir)
        for key, path in paths.items():
            print(f"Wrote {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
