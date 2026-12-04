"""Sentinel-2 L2A scene-classification (SCL) quality control.

The module evaluates local cloud/quality conditions over the two experimental
polygons and ranks candidate acquisitions. It is provider agnostic: it operates
on local SCL GeoTIFFs produced by :mod:`src.satellite_acquisition`.

SCL class handling
------------------
Valid (retained) classes are vegetation (4) and bare soil / not vegetated (5).
Everything else is excluded: no-data (0), saturated/defective (1), dark area (2),
cloud shadow (3), water (6), unclassified (7), cloud medium/high probability
(8, 9), thin cirrus (10) and snow/ice (11).

The provisional minimum local valid coverage is 80% per variant and is
configurable. Quality is always evaluated separately for V1 and V2, and the
minimum of the two is used for ranking so that both variants remain usable.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from shapely.geometry import mapping
from shapely.ops import transform as shapely_transform

SCL_VALID_CLASSES: tuple[int, ...] = (4, 5)
SCL_EXCLUDED_CLASSES: tuple[int, ...] = (0, 1, 2, 3, 6, 7, 8, 9, 10, 11)
SCL_CLASS_NAMES: dict[int, str] = {
    0: "no_data",
    1: "saturated_or_defective",
    2: "dark_area",
    3: "cloud_shadow",
    4: "vegetation",
    5: "bare_soil_not_vegetated",
    6: "water",
    7: "unclassified",
    8: "cloud_medium_probability",
    9: "cloud_high_probability",
    10: "thin_cirrus",
    11: "snow_or_ice",
}

MIN_LOCAL_VALID_COVERAGE = 0.80
DEFAULT_SCALE = 1.0 / 10_000.0
DEFAULT_OFFSET = 0.0

QUALITY_COLUMNS = [
    "scene_id",
    "field_date",
    "acquisition_date",
    "acquisition_datetime",
    "signed_day_offset",
    "scene_cloud_cover",
    "v1_valid_coverage",
    "v2_valid_coverage",
    "min_valid_coverage",
    "passes_threshold",
    "is_duplicate",
    "rank",
    "selected",
]


def classify_scl(
    scl: np.ndarray, valid_classes: Sequence[int] = SCL_VALID_CLASSES
) -> np.ndarray:
    """Return a boolean mask that is ``True`` for retained SCL classes."""
    return np.isin(scl, tuple(valid_classes))


def mask_statistics(
    scl: np.ndarray, valid_classes: Sequence[int] = SCL_VALID_CLASSES
) -> dict[str, float]:
    """Return pixel counts and the valid fraction for an SCL array."""
    total = int(scl.size)
    valid = int(classify_scl(scl, valid_classes).sum())
    return {
        "total_pixels": total,
        "valid_pixels": valid,
        "invalid_pixels": total - valid,
        "valid_fraction": (valid / total) if total else 0.0,
    }


def rasterize_geometry(
    geometry: Any,
    out_shape: tuple[int, int],
    transform: Any,
    all_touched: bool = False,
) -> np.ndarray:
    """Rasterize a shapely geometry to a boolean mask on the target grid."""
    mask = rasterize(
        [(mapping(geometry), 1)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        all_touched=all_touched,
        dtype="uint8",
    )
    return mask.astype(bool)


def transform_geometry(geometry: Any, src_crs: Any, dst_crs: Any) -> Any:
    """Reproject a shapely geometry between two CRS definitions."""
    if src_crs is None or dst_crs is None:
        return geometry
    src = str(src_crs)
    dst = str(dst_crs)
    if src == dst:
        return geometry
    transformer = Transformer.from_crs(src, dst, always_xy=True)
    return shapely_transform(transformer.transform, geometry)


def coverage_for_geometry(valid_mask: np.ndarray, geometry_mask: np.ndarray) -> float:
    """Return the fraction of geometry pixels that are valid."""
    denominator = int(geometry_mask.sum())
    if denominator == 0:
        return float("nan")
    numerator = int((valid_mask & geometry_mask).sum())
    return numerator / denominator


def local_valid_coverage(
    scl_path: str | Path,
    geometries: Mapping[str, Any],
    valid_classes: Sequence[int] = SCL_VALID_CLASSES,
    geometry_crs: str = "EPSG:4326",
) -> dict[str, float]:
    """Compute valid SCL coverage separately for each named geometry."""
    coverages: dict[str, float] = {}
    with rasterio.open(scl_path) as source:
        scl = source.read(1)
        valid_mask = classify_scl(scl, valid_classes)
        for name, geometry in geometries.items():
            projected = transform_geometry(geometry, geometry_crs, source.crs)
            geometry_mask = rasterize_geometry(
                projected, scl.shape, source.transform
            )
            coverages[name] = coverage_for_geometry(valid_mask, geometry_mask)
    return coverages


def scale_reflectance(
    digital_numbers: np.ndarray,
    scale: float = DEFAULT_SCALE,
    offset: float = DEFAULT_OFFSET,
    nodata: float | None = None,
) -> np.ndarray:
    """Convert raw digital numbers to reflectance and mask nodata as NaN."""
    array = np.asarray(digital_numbers, dtype="float32")
    if nodata is not None:
        array = np.where(array == nodata, np.nan, array)
    return array * scale + offset


def rasters_aligned(paths: Sequence[str | Path]) -> tuple[bool, list[str]]:
    """Check that a group of rasters share CRS, transform, width and height."""
    paths = [Path(path) for path in paths]
    if not paths:
        return True, []
    with rasterio.open(paths[0]) as reference:
        reference_key = (
            reference.crs.to_string() if reference.crs else None,
            tuple(reference.transform)[:6],
            reference.width,
            reference.height,
        )
    mismatches: list[str] = []
    for path in paths[1:]:
        with rasterio.open(path) as source:
            key = (
                source.crs.to_string() if source.crs else None,
                tuple(source.transform)[:6],
                source.width,
                source.height,
            )
        if key != reference_key:
            mismatches.append(str(path))
    return not mismatches, mismatches


def evaluate_candidate_quality(
    candidate: Mapping[str, Any],
    scl_path: str | Path,
    geometries: Mapping[str, Any],
    threshold: float = MIN_LOCAL_VALID_COVERAGE,
) -> dict[str, Any]:
    """Evaluate one candidate acquisition and return a quality row."""
    coverages = local_valid_coverage(scl_path, geometries)
    v1 = coverages.get("V1", float("nan"))
    v2 = coverages.get("V2", float("nan"))
    minimum = min(v1, v2) if not (np.isnan(v1) or np.isnan(v2)) else float("nan")
    return {
        "scene_id": candidate["scene_id"],
        "field_date": candidate["field_date"],
        "acquisition_date": candidate["acquisition_date"],
        "acquisition_datetime": candidate["acquisition_datetime"],
        "signed_day_offset": int(candidate["signed_day_offset"]),
        "scene_cloud_cover": candidate.get("scene_cloud_cover"),
        "v1_valid_coverage": v1,
        "v2_valid_coverage": v2,
        "min_valid_coverage": minimum,
        "passes_threshold": bool(
            not np.isnan(minimum) and minimum >= threshold
        ),
    }


def rank_and_select(
    quality: pd.DataFrame,
    threshold: float = MIN_LOCAL_VALID_COVERAGE,
) -> pd.DataFrame:
    """Rank candidates per field date and mark the best suitable acquisition.

    Ranking order: highest local valid coverage, then smallest absolute temporal
    offset, then lowest scene cloud coverage, then scene id. Duplicates and
    candidates below the coverage threshold are never selected.
    """
    frame = quality.copy()
    if "is_duplicate" not in frame.columns:
        frame["is_duplicate"] = False
    frame["is_duplicate"] = frame["is_duplicate"].fillna(False).astype(bool)
    frame["passes_threshold"] = (
        frame["min_valid_coverage"] >= threshold
    ) & frame["min_valid_coverage"].notna()
    frame["abs_day_offset"] = frame["signed_day_offset"].abs()
    frame["rank"] = np.nan
    frame["selected"] = False

    for _, group in frame.groupby("field_date", sort=True):
        eligible = group[(~group["is_duplicate"]) & group["passes_threshold"]]
        eligible = eligible.sort_values(
            [
                "min_valid_coverage",
                "abs_day_offset",
                "scene_cloud_cover",
                "scene_id",
            ],
            ascending=[False, True, True, True],
            na_position="last",
        )
        for rank, index in enumerate(eligible.index, start=1):
            frame.loc[index, "rank"] = rank
            if rank == 1:
                frame.loc[index, "selected"] = True

    return frame


def build_quality_summary(
    rows: Sequence[Mapping[str, Any]],
    threshold: float = MIN_LOCAL_VALID_COVERAGE,
) -> pd.DataFrame:
    """Build and rank a quality summary from evaluated candidate rows."""
    frame = pd.DataFrame.from_records(list(rows))
    if frame.empty:
        return pd.DataFrame(columns=QUALITY_COLUMNS)
    frame = rank_and_select(frame, threshold)
    ordered = [column for column in QUALITY_COLUMNS if column in frame.columns]
    remaining = [column for column in frame.columns if column not in ordered]
    return frame[ordered + remaining]


def write_quality_summary(
    frame: pd.DataFrame, output_path: str | Path
) -> Path:
    """Write the quality summary to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")
    return path


def format_quality(frame: pd.DataFrame) -> str:
    """Return a compact, coordinate-free textual summary."""
    if frame.empty:
        return "No candidate acquisitions."
    lines = []
    for field_date, group in frame.groupby("field_date", sort=True):
        selected = group[group["selected"]]
        if selected.empty:
            lines.append(f"{field_date}: no acquisition met the quality threshold")
            continue
        row = selected.iloc[0]
        lines.append(
            f"{field_date}: {row['scene_id']} "
            f"(offset {int(row['signed_day_offset']):+d} d, "
            f"scene cloud {row['scene_cloud_cover']}%, "
            f"V1 {row['v1_valid_coverage']:.1%}, "
            f"V2 {row['v2_valid_coverage']:.1%})"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-csv", required=True)
    parser.add_argument("--threshold", type=float, default=MIN_LOCAL_VALID_COVERAGE)
    args = parser.parse_args(argv)
    frame = pd.read_csv(args.quality_csv)
    frame = rank_and_select(frame, args.threshold)
    print(format_quality(frame))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
