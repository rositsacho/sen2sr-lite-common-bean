"""NDVI, SAVI and MSAVI2 at native Sentinel-2 resolution (10 m).

Physical reflectance conversion is applied exactly once from the recorded
raster scale and offset. Raw nodata is masked before conversion. Negative
reflectance values and out-of-range index values are preserved (never silently
clipped). SCL is aligned to the optical grid with nearest-neighbour resampling
and only classes 4 (vegetation) and 5 (bare soil / not vegetated) are retained.

The module deliberately does not:

* download satellite data (it uses the Phase 4 acquisitions),
* apply SEN2SR-Lite model-input normalisation (that is a separate step),
* make causal claims about the two variants,
* treat pixels as independent observations.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from shapely.geometry import Polygon, box

from .geometry import parse_kml_polygons
from .provenance import FIELD_PROVENANCE_STATUS, SATELLITE_PROVENANCE_STATUS

DEFAULT_SELECTED_CSV = Path("outputs/tables/selected_acquisitions.csv")
DEFAULT_RASTER_DIR = Path("data/raw/sentinel2")
DEFAULT_INDEX_DIR = Path("data/processed/vegetation_indices")
DEFAULT_TABLE_DIR = Path("outputs/tables")
DEFAULT_METADATA = Path("outputs/native_index_metadata.json")
DEFAULT_FIGURE_DIR = Path("figures")
DEFAULT_KML = Path("data/raw/bean variants v1_v2.kml")

ALL_FIELD_DATES: tuple[str, ...] = (
    "2026-06-01",
    "2026-06-06",
    "2026-06-10",
    "2026-06-15",
    "2026-06-22",
    "2026-06-27",
)
UNRESOLVED_FIELD_DATES: tuple[str, ...] = ("2026-06-15",)

INDEX_NAMES: tuple[str, ...] = ("NDVI", "SAVI", "MSAVI2")
SCL_VALID_CLASSES: tuple[int, ...] = (4, 5)
DEFAULT_SAVI_L = 0.5
PIXEL_RESOLUTION_M = 10.0
EXPECTED_SCALE = 1.0 / 10_000.0
EXPECTED_OFFSET = -0.1
SCALE_TOLERANCE = 1e-9
ZERO_TOLERANCE = 1e-12
PROVENANCE_STATUS = SATELLITE_PROVENANCE_STATUS

VARIANT_COLORS = {"V1": "#1f77b4", "V2": "#ff7f0e"}

SUMMARY_COLUMNS = [
    "field_date",
    "acquisition_date",
    "acquisition_datetime",
    "signed_day_offset",
    "scene_id",
    "index",
    "variant",
    "provenance_status",
    "polygon_pixels",
    "scl_valid_pixels",
    "scl_valid_coverage",
    "n_valid_pixels",
    "index_valid_coverage",
    "mean",
    "median",
    "std",
    "min",
    "max",
    "q1",
    "q3",
    "iqr",
    "area_weighted_mean",
    "valid_area_m2",
    "polygon_area_m2",
    "pixel_area_m2",
    "equivalent_pixel_area_m2",
    "n_weighted_pixels",
    "independent_observations",
]


def read_raster_scaling(path: str | Path) -> tuple[float | None, float | None]:
    """Read the recorded reflectance scale and offset from a raster."""
    with rasterio.open(path) as source:
        tags = source.tags()
        scale = (
            float(tags["reflectance_scale"])
            if "reflectance_scale" in tags
            else (float(source.scales[0]) if source.scales else None)
        )
        offset = (
            float(tags["reflectance_offset"])
            if "reflectance_offset" in tags
            else (float(source.offsets[0]) if source.offsets else None)
        )
    return scale, offset


def verify_earth_search_scaling(
    path: str | Path,
    expected_scale: float = EXPECTED_SCALE,
    expected_offset: float = EXPECTED_OFFSET,
    tolerance: float = SCALE_TOLERANCE,
) -> dict[str, float]:
    """Verify the Earth Search scale/offset and return them."""
    scale, offset = read_raster_scaling(path)
    if scale is None or offset is None:
        raise ValueError(f"Missing reflectance scale/offset metadata: {path}")
    if abs(scale - expected_scale) > tolerance:
        raise ValueError(
            f"Unexpected scale {scale!r} in {path}; expected {expected_scale!r}"
        )
    if abs(offset - expected_offset) > tolerance:
        raise ValueError(
            f"Unexpected offset {offset!r} in {path}; expected {expected_offset!r}"
        )
    return {"scale": scale, "offset": offset}


def to_reflectance(
    digital_numbers: np.ndarray,
    scale: float,
    offset: float,
    nodata: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw DN to reflectance exactly once, masking raw nodata first."""
    dn = np.asarray(digital_numbers, dtype="float64")
    valid = np.isfinite(dn)
    if nodata is not None:
        nodata_value = float(nodata)
        if not math.isnan(nodata_value):
            valid &= dn != nodata_value
    reflectance = np.full(dn.shape, np.nan, dtype="float64")
    reflectance[valid] = dn[valid] * float(scale) + float(offset)
    return reflectance.astype("float32"), valid


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """NDVI = (NIR - RED) / (NIR + RED); zero denominators become NaN."""
    nir = np.asarray(nir, dtype="float64")
    red = np.asarray(red, dtype="float64")
    denominator = nir + red
    result = np.full(np.broadcast(nir, red).shape, np.nan, dtype="float64")
    valid = (
        np.isfinite(denominator)
        & (np.abs(denominator) > ZERO_TOLERANCE)
        & np.isfinite(nir)
        & np.isfinite(red)
    )
    result[valid] = (nir[valid] - red[valid]) / denominator[valid]
    return result.astype("float32")


def savi(
    nir: np.ndarray, red: np.ndarray, L: float = DEFAULT_SAVI_L
) -> np.ndarray:
    """SAVI = (1 + L) * (NIR - RED) / (NIR + RED + L); zero denominators -> NaN."""
    nir = np.asarray(nir, dtype="float64")
    red = np.asarray(red, dtype="float64")
    denominator = nir + red + float(L)
    result = np.full(np.broadcast(nir, red).shape, np.nan, dtype="float64")
    valid = (
        np.isfinite(denominator)
        & (np.abs(denominator) > ZERO_TOLERANCE)
        & np.isfinite(nir)
        & np.isfinite(red)
    )
    result[valid] = (1.0 + float(L)) * (nir[valid] - red[valid]) / denominator[valid]
    return result.astype("float32")


def msavi2(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """MSAVI2 with invalid square-root domain set to NaN (never clipped)."""
    nir = np.asarray(nir, dtype="float64")
    red = np.asarray(red, dtype="float64")
    radicand = (2.0 * nir + 1.0) ** 2 - 8.0 * (nir - red)
    result = np.full(np.broadcast(nir, red).shape, np.nan, dtype="float64")
    valid = (
        np.isfinite(radicand)
        & (radicand >= -ZERO_TOLERANCE)
        & np.isfinite(nir)
        & np.isfinite(red)
    )
    safe_radicand = np.where(radicand < 0, 0.0, radicand)
    result[valid] = (
        2.0 * nir[valid] + 1.0 - np.sqrt(safe_radicand[valid])
    ) / 2.0
    return result.astype("float32")


def compute_index(
    name: str, nir: np.ndarray, red: np.ndarray, savi_l: float = DEFAULT_SAVI_L
) -> np.ndarray:
    """Dispatch to the requested index."""
    key = name.upper()
    if key == "NDVI":
        return ndvi(nir, red)
    if key == "SAVI":
        return savi(nir, red, savi_l)
    if key == "MSAVI2":
        return msavi2(nir, red)
    raise ValueError(f"Unsupported index: {name}")


def align_scl_to_optical(
    scl_path: str | Path, optical_profile: Mapping[str, Any]
) -> np.ndarray:
    """Resample SCL to the optical grid with nearest-neighbour resampling."""
    with rasterio.open(scl_path) as source:
        scl = source.read(1)
        source_transform = source.transform
        source_crs = source.crs
        source_nodata = source.nodata
    destination = np.zeros(
        (optical_profile["height"], optical_profile["width"]), dtype="uint8"
    )
    reproject(
        source=scl,
        destination=destination,
        src_transform=source_transform,
        src_crs=source_crs,
        src_nodata=source_nodata,
        dst_transform=optical_profile["transform"],
        dst_crs=optical_profile["crs"],
        dst_nodata=0,
        resampling=Resampling.nearest,
    )
    return destination


def reproject_geometry(geometry: Any, src_crs: Any, dst_crs: Any) -> Any:
    """Reproject a shapely geometry using Shapely's vectorised transform."""
    if str(src_crs) == str(dst_crs):
        return geometry
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)

    def _apply(coordinates: np.ndarray) -> np.ndarray:
        x, y = transformer.transform(coordinates[:, 0], coordinates[:, 1])
        return np.column_stack([x, y])

    return shapely.transform(geometry, _apply)


def rasterize_polygon(
    geometry: Any, out_shape: tuple[int, int], transform: Any
) -> np.ndarray:
    """Rasterize a geometry to a boolean mask (pixel-centre rule)."""
    mask = rasterize(
        [(geometry, 1)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    )
    return mask.astype(bool)


def fractional_pixel_weights(
    geometry: Any, transform: Any, shape: tuple[int, int]
) -> list[tuple[int, int, float]]:
    """Return (row, col, fractional overlap) for polygon-intersecting pixels."""
    pixel_area = abs(transform.a * transform.e)
    if pixel_area == 0:
        return []
    min_x, min_y, max_x, max_y = geometry.bounds
    col_min = max(0, int(math.floor((min_x - transform.c) / transform.a)))
    col_max = min(shape[1] - 1, int(math.ceil((max_x - transform.c) / transform.a)))
    if transform.e < 0:
        row_min = max(0, int(math.floor((max_y - transform.f) / transform.e)))
        row_max = min(shape[0] - 1, int(math.ceil((min_y - transform.f) / transform.e)))
    else:
        row_min = max(0, int(math.floor((min_y - transform.f) / transform.e)))
        row_max = min(shape[0] - 1, int(math.ceil((max_y - transform.f) / transform.e)))

    weights: list[tuple[int, int, float]] = []
    for row in range(row_min, row_max + 1):
        for col in range(col_min, col_max + 1):
            x0 = transform.c + col * transform.a
            y0 = transform.f + row * transform.e
            x1 = x0 + transform.a
            y1 = y0 + transform.e
            pixel = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            intersection = geometry.intersection(pixel).area
            if intersection > 0:
                weights.append((row, col, intersection / pixel_area))
    return weights


def area_weighted_mean(
    index_array: np.ndarray,
    geometry: Any,
    transform: Any,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Area-weighted mean using fractional polygon-pixel overlap."""
    pixel_area = abs(transform.a * transform.e)
    weights = fractional_pixel_weights(geometry, transform, index_array.shape)
    weighted_sum = 0.0
    valid_weight = 0.0
    polygon_weight = 0.0
    n_weighted_pixels = 0
    for row, col, weight in weights:
        polygon_weight += weight
        value = index_array[row, col]
        if not np.isfinite(value):
            continue
        if valid_mask is not None and not valid_mask[row, col]:
            continue
        weighted_sum += float(value) * weight
        valid_weight += weight
        n_weighted_pixels += 1
    mean = weighted_sum / valid_weight if valid_weight > 0 else float("nan")
    return {
        "area_weighted_mean": mean,
        "valid_area_m2": valid_weight * pixel_area,
        "polygon_area_m2": polygon_weight * pixel_area,
        "n_weighted_pixels": n_weighted_pixels,
    }


def descriptive_stats(values: np.ndarray) -> dict[str, float]:
    """Descriptive statistics with sample variance (ddof=1)."""
    series = np.asarray(values, dtype="float64")
    series = series[np.isfinite(series)]
    n = int(series.size)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "q1": float("nan"),
            "q3": float("nan"),
            "iqr": float("nan"),
        }
    q1 = float(np.percentile(series, 25))
    q3 = float(np.percentile(series, 75))
    return {
        "n": n,
        "mean": float(series.mean()),
        "median": float(np.median(series)),
        "std": float(series.std(ddof=1)) if n > 1 else float("nan"),
        "min": float(series.min()),
        "max": float(series.max()),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
    }


def zonal_statistics(
    index_array: np.ndarray,
    geometry: Any,
    transform: Any,
    raster_crs: Any,
    geometry_crs: str = "EPSG:4326",
    scl_valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Pixel-centre zonal statistics plus fractional area-weighted mean."""
    raster_geometry = reproject_geometry(geometry, geometry_crs, raster_crs)
    polygon_mask = rasterize_polygon(
        raster_geometry, index_array.shape, transform
    )
    polygon_pixels = int(polygon_mask.sum())
    scl_mask = polygon_mask
    if scl_valid_mask is not None:
        scl_mask = polygon_mask & scl_valid_mask
    scl_valid_pixels = int(scl_mask.sum())
    scl_valid_coverage = (
        scl_valid_pixels / polygon_pixels if polygon_pixels else float("nan")
    )

    values = index_array[scl_mask]
    finite = np.isfinite(values)
    stats = descriptive_stats(values[finite])
    n_valid_pixels = int(stats["n"])
    index_valid_coverage = (
        n_valid_pixels / polygon_pixels if polygon_pixels else float("nan")
    )

    weighted = area_weighted_mean(
        index_array, raster_geometry, transform, scl_valid_mask
    )
    pixel_area = abs(transform.a * transform.e)
    return {
        "polygon_pixels": polygon_pixels,
        "scl_valid_pixels": scl_valid_pixels,
        "scl_valid_coverage": scl_valid_coverage,
        "n_valid_pixels": n_valid_pixels,
        "index_valid_coverage": index_valid_coverage,
        "mean": stats["mean"],
        "median": stats["median"],
        "std": stats["std"],
        "min": stats["min"],
        "max": stats["max"],
        "q1": stats["q1"],
        "q3": stats["q3"],
        "iqr": stats["iqr"],
        "area_weighted_mean": weighted["area_weighted_mean"],
        "valid_area_m2": weighted["valid_area_m2"],
        "polygon_area_m2": weighted["polygon_area_m2"],
        "pixel_area_m2": pixel_area,
        "equivalent_pixel_area_m2": n_valid_pixels * pixel_area,
        "n_weighted_pixels": weighted["n_weighted_pixels"],
    }


def load_geometries(
    kml_path: str | Path = DEFAULT_KML,
) -> tuple[dict[str, Polygon], Polygon]:
    """Load the private KML polygons and their union (EPSG:4326)."""
    polygons = parse_kml_polygons(kml_path)
    geometries = {
        polygon["variant"]: Polygon(polygon["coordinates"])
        for polygon in polygons
    }
    from shapely.ops import unary_union

    return geometries, unary_union(list(geometries.values()))


def write_index_geotiff(
    array: np.ndarray,
    path: str | Path,
    profile: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> Path:
    """Write a native-resolution index GeoTIFF with NaN nodata and tags."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_profile = {
        "driver": "GTiff",
        "height": int(array.shape[0]),
        "width": int(array.shape[1]),
        "count": 1,
        "dtype": "float32",
        "crs": profile["crs"],
        "transform": profile["transform"],
        "nodata": np.nan,
        "compress": "deflate",
    }
    with rasterio.open(destination, "w", **output_profile) as output:
        output.write(array.astype("float32"), 1)
        output.update_tags(**{key: str(value) for key, value in metadata.items()})
    return destination


def _index_formula(name: str, savi_l: float) -> str:
    if name == "NDVI":
        return "(NIR - RED) / (NIR + RED)"
    if name == "SAVI":
        return f"(1 + L) * (NIR - RED) / (NIR + RED + L), L={savi_l}"
    return "(2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - RED))) / 2"


def _scene_paths(scene_dir: Path) -> tuple[Path, Path, Path]:
    return scene_dir / "B04.tif", scene_dir / "B08.tif", scene_dir / "SCL.tif"


def run_pipeline(
    selected_csv: str | Path = DEFAULT_SELECTED_CSV,
    raster_dir: str | Path = DEFAULT_RASTER_DIR,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    table_dir: str | Path = DEFAULT_TABLE_DIR,
    metadata_path: str | Path = DEFAULT_METADATA,
    figure_dir: str | Path = DEFAULT_FIGURE_DIR,
    kml_path: str | Path = DEFAULT_KML,
    savi_l: float = DEFAULT_SAVI_L,
    field_dates: Sequence[str] = ALL_FIELD_DATES,
    write_figures: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calculate indices for all selected scenes and write outputs."""
    selected = pd.read_csv(selected_csv)
    if selected.empty:
        raise ValueError("Selected acquisitions table is empty")
    geometries, _ = load_geometries(kml_path)

    index_arrays: dict[tuple[str, str], np.ndarray] = {}
    summary_rows: list[dict[str, Any]] = []
    scene_records: list[dict[str, Any]] = []

    for _, row in selected.iterrows():
        scene_id = str(row["scene_id"])
        field_date = str(row["field_date"])
        scene_dir = Path(raster_dir) / scene_id
        red_path, nir_path, scl_path = _scene_paths(scene_dir)
        for path in (red_path, nir_path, scl_path):
            if not path.exists():
                raise FileNotFoundError(f"Missing raster: {path}")

        with rasterio.open(red_path) as red_source:
            red = red_source.read(1)
            red_crs = red_source.crs
            red_transform = red_source.transform
            red_nodata = red_source.nodata
        with rasterio.open(nir_path) as nir_source:
            nir = nir_source.read(1)
            nir_crs = nir_source.crs
            nir_transform = nir_source.transform
            nir_nodata = nir_source.nodata
            nir_shape = nir_source.shape

        if (
            red_crs != nir_crs
            or red_transform != nir_transform
            or red.shape != nir_shape
        ):
            raise ValueError(f"Optical bands are not aligned for scene {scene_id}")

        red_scaling = verify_earth_search_scaling(red_path)
        nir_scaling = verify_earth_search_scaling(nir_path)
        red_reflectance, red_valid = to_reflectance(
            red, red_scaling["scale"], red_scaling["offset"], red_nodata
        )
        nir_reflectance, nir_valid = to_reflectance(
            nir, nir_scaling["scale"], nir_scaling["offset"], nir_nodata
        )

        optical_profile = {
            "height": int(red.shape[0]),
            "width": int(red.shape[1]),
            "transform": red_transform,
            "crs": red_crs,
        }
        scl = align_scl_to_optical(scl_path, optical_profile)
        scl_valid = np.isin(scl, SCL_VALID_CLASSES)
        combined_valid = red_valid & nir_valid & scl_valid

        for index_name in INDEX_NAMES:
            index_array = compute_index(
                index_name, nir_reflectance, red_reflectance, savi_l
            )
            index_array = np.where(
                combined_valid, index_array, np.nan
            ).astype("float32")
            index_arrays[(scene_id, index_name)] = index_array
            output_path = (
                Path(index_dir)
                / f"{field_date}_{scene_id}_{index_name}.tif"
            )
            write_index_geotiff(
                index_array,
                output_path,
                {"crs": red_crs, "transform": red_transform},
                {
                    "index": index_name,
                    "formula": _index_formula(index_name, savi_l),
                    "scene_id": scene_id,
                    "field_date": field_date,
                    "acquisition_date": row["acquisition_date"],
                    "acquisition_datetime": row["acquisition_datetime"],
                    "savi_l": savi_l,
                    "reflectance_scale": red_scaling["scale"],
                    "reflectance_offset": red_scaling["offset"],
                    "scl_valid_classes": "4,5",
                    "scl_resampling": "nearest",
                    "provenance_status": PROVENANCE_STATUS,
                },
            )

            for variant, geometry in geometries.items():
                stats = zonal_statistics(
                    index_array,
                    geometry,
                    red_transform,
                    red_crs,
                    geometry_crs="EPSG:4326",
                    scl_valid_mask=scl_valid,
                )
                summary_rows.append(
                    {
                        "field_date": field_date,
                        "acquisition_date": row["acquisition_date"],
                        "acquisition_datetime": row["acquisition_datetime"],
                        "signed_day_offset": int(row["signed_day_offset"]),
                        "scene_id": scene_id,
                        "index": index_name,
                        "variant": variant,
                        "provenance_status": PROVENANCE_STATUS,
                        "polygon_pixels": stats["polygon_pixels"],
                        "scl_valid_pixels": stats["scl_valid_pixels"],
                        "scl_valid_coverage": stats["scl_valid_coverage"],
                        "n_valid_pixels": stats["n_valid_pixels"],
                        "index_valid_coverage": stats["index_valid_coverage"],
                        "mean": stats["mean"],
                        "median": stats["median"],
                        "std": stats["std"],
                        "min": stats["min"],
                        "max": stats["max"],
                        "q1": stats["q1"],
                        "q3": stats["q3"],
                        "iqr": stats["iqr"],
                        "area_weighted_mean": stats["area_weighted_mean"],
                        "valid_area_m2": stats["valid_area_m2"],
                        "polygon_area_m2": stats["polygon_area_m2"],
                        "pixel_area_m2": stats["pixel_area_m2"],
                        "equivalent_pixel_area_m2": stats[
                            "equivalent_pixel_area_m2"
                        ],
                        "n_weighted_pixels": stats["n_weighted_pixels"],
                        "independent_observations": 1,
                    }
                )

        scene_records.append(
            {
                "scene_id": scene_id,
                "field_date": field_date,
                "acquisition_date": str(row["acquisition_date"]),
                "acquisition_datetime": str(row["acquisition_datetime"]),
                "signed_day_offset": int(row["signed_day_offset"]),
                "scene_cloud_cover": _safe_float(row.get("scene_cloud_cover")),
                "red_scale": red_scaling["scale"],
                "red_offset": red_scaling["offset"],
                "nir_scale": nir_scaling["scale"],
                "nir_offset": nir_scaling["offset"],
                "grid": {
                    "crs": red_crs.to_string() if red_crs else None,
                    "width": int(red.shape[1]),
                    "height": int(red.shape[0]),
                    "resolution_m": PIXEL_RESOLUTION_M,
                },
                "scl_native": {
                    "resampling": "nearest",
                    "valid_classes": list(SCL_VALID_CLASSES),
                },
            }
        )

    summary = pd.DataFrame.from_records(summary_rows, columns=SUMMARY_COLUMNS)
    table_directory = Path(table_dir)
    table_directory.mkdir(parents=True, exist_ok=True)
    summary.to_csv(
        table_directory / "native_index_summary.csv",
        index=False,
        encoding="utf-8",
    )

    metadata = build_metadata(
        scene_records,
        summary,
        savi_l,
        field_dates,
    )
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    if write_figures:
        plot_temporal_profiles(summary, figure_dir, field_dates)
        plot_comparative_maps(
            index_arrays,
            scene_records,
            Path(figure_dir) / "fig_native_index_maps.png",
        )

    print(
        f"Scenes: {len(scene_records)} | indices: {len(INDEX_NAMES)} | "
        f"GeoTIFFs: {len(index_arrays)}"
    )
    print(format_summary(summary))
    return summary, metadata


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def build_metadata(
    scenes: Sequence[Mapping[str, Any]],
    summary: pd.DataFrame,
    savi_l: float,
    field_dates: Sequence[str],
) -> dict[str, Any]:
    """Build coordinate-free index metadata."""
    quality = []
    if not summary.empty:
        for (scene_id, variant), group in summary.groupby(
            ["scene_id", "variant"], sort=True
        ):
            first = group.iloc[0]
            quality.append(
                {
                    "scene_id": scene_id,
                    "variant": variant,
                    "polygon_pixels": int(first["polygon_pixels"]),
                    "scl_valid_pixels": int(first["scl_valid_pixels"]),
                    "scl_valid_coverage": _safe_float(
                        first["scl_valid_coverage"]
                    ),
                }
            )
    present_dates = sorted({scene["field_date"] for scene in scenes})
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "provider": "Element 84 Earth Search",
            "collection": "sentinel-2-l2a",
            "acquisitions": "Phase 4 selected_acquisitions.csv",
        },
        "field_dates": list(field_dates),
        "satellite_dates": present_dates,
        "unresolved_field_dates": [
            date for date in field_dates if date not in present_dates
        ],
        "scenes": list(scenes),
        "indices": {
            name: {"formula": _index_formula(name, savi_l)} for name in INDEX_NAMES
        },
        "savi_l": savi_l,
        "reflectance": {
            "scale": EXPECTED_SCALE,
            "offset": EXPECTED_OFFSET,
            "verified_for_all_scenes": True,
            "applied_exactly_once": True,
            "raw_nodata_masked_before_conversion": True,
            "negative_reflectance_clipped": False,
        },
        "quality": {
            "scl_valid_classes": list(SCL_VALID_CLASSES),
            "scl_resampling": "nearest",
            "scl_aligned_to_optical_grid": True,
            "optical_resolution_m": PIXEL_RESOLUTION_M,
            "quality": quality,
        },
        "numerical_handling": {
            "ndvi_zero_denominator": "NaN",
            "savi_zero_denominator": "NaN",
            "msavi2_invalid_sqrt_domain": "NaN",
            "zero_denominator_tolerance": ZERO_TOLERANCE,
            "sqrt_domain_tolerance": ZERO_TOLERANCE,
            "invalid_index_values_clipped": False,
            "nodata_value_in_index_geotiffs": "NaN",
        },
        "statistics": {
            "pixel_counts_are_not_independent_observations": True,
            "independent_observations_per_acquisition": 1,
            "area_weighted_mean": "fractional polygon-pixel overlap",
            "std_ddof": 1,
        },
        "provenance_status": PROVENANCE_STATUS,
        "field_data_provenance_status": FIELD_PROVENANCE_STATUS,
        "satellite_processing_provenance_status": PROVENANCE_STATUS,
        "limitations": [
            "Pixels are not independent observations.",
            "SCL classes 4 and 5 only; other classes masked to NaN.",
            "Negative reflectance and out-of-range indices are preserved.",
            "NDVI/SAVI can exceed nominal ranges where denominators are near zero; values are not clipped.",
            "2026-06-15 has no suitable satellite acquisition.",
            "No SEN2SR-Lite inference or model normalisation was applied.",
            "Descriptive statistics only; no causal interpretation.",
        ],
    }


def format_summary(summary: pd.DataFrame) -> str:
    """Return a compact, coordinate-free textual summary."""
    if summary.empty:
        return "No index statistics."
    lines = []
    for field_date, group in summary.groupby("field_date", sort=True):
        lines.append(field_date)
        for index_name in INDEX_NAMES:
            subset = group[group["index"] == index_name]
            parts = []
            for variant in ("V1", "V2"):
                row = subset[subset["variant"] == variant]
                if row.empty or not np.isfinite(row.iloc[0]["mean"]):
                    parts.append(f"{variant}=NA")
                else:
                    parts.append(
                        f"{variant}={row.iloc[0]['mean']:.4f} "
                        f"(n={int(row.iloc[0]['n_valid_pixels'])})"
                    )
            lines.append(f"  {index_name}: " + ", ".join(parts))
    return "\n".join(lines)


def _prepare_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
        }
    )
    return plt


def plot_temporal_profiles(
    summary: pd.DataFrame,
    output_dir: str | Path = DEFAULT_FIGURE_DIR,
    field_dates: Sequence[str] = ALL_FIELD_DATES,
) -> list[Path]:
    """Create one temporal profile per index, preserving all field dates."""
    plt = _prepare_matplotlib()
    dates = sorted(field_dates)
    positions = {date: index for index, date in enumerate(dates)}
    outputs: list[Path] = []
    for index_name in INDEX_NAMES:
        subset = summary[summary["index"] == index_name]
        figure, axis = plt.subplots(figsize=(10, 5))
        for variant in ("V1", "V2"):
            rows = subset[subset["variant"] == variant].sort_values("field_date")
            if rows.empty:
                continue
            x = [positions[date] for date in rows["field_date"]]
            axis.errorbar(
                x,
                rows["mean"].to_numpy(),
                yerr=rows["std"].to_numpy(),
                marker="o",
                capsize=3,
                color=VARIANT_COLORS[variant],
                label=variant,
            )
        present = set(subset["field_date"])
        for date in dates:
            if date not in present:
                axis.axvline(
                    positions[date], color="gray", linestyle=":", alpha=0.6
                )
                axis.text(
                    positions[date],
                    0.02,
                    "no suitable\nsatellite scene",
                    transform=axis.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="gray",
                )
        axis.set_xticks(range(len(dates)))
        axis.set_xticklabels(dates, rotation=45, ha="right")
        axis.set_xlabel("Physiological observation date")
        axis.set_ylabel(f"Mean {index_name}")
        axis.set_title(f"{index_name} temporal profile (native 10 m)")
        axis.legend(title="Variant")
        figure.text(
            0.5,
            0.005,
            "Field data provenance: confirmed_empirical. Error bars show "
            "pixel SD; pixels are not independent observations.",
            ha="center",
            va="bottom",
            fontsize=8,
            color="dimgray",
        )
        figure.tight_layout()
        path = Path(output_dir) / f"fig_{index_name.lower()}_temporal_profile.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(figure)
        outputs.append(path)
    return outputs


def plot_comparative_maps(
    index_arrays: Mapping[tuple[str, str], np.ndarray],
    scenes: Sequence[Mapping[str, Any]],
    output_path: str | Path = DEFAULT_FIGURE_DIR / "fig_native_index_maps.png",
) -> Path:
    """Plot a scene-by-index grid with consistent per-index colour scales."""
    plt = _prepare_matplotlib()
    ordered = sorted(scenes, key=lambda scene: scene["field_date"])
    limits: dict[str, tuple[float, float]] = {}
    for index_name in INDEX_NAMES:
        values = np.concatenate(
            [
                index_arrays[(scene["scene_id"], index_name)].ravel()
                for scene in ordered
                if (scene["scene_id"], index_name) in index_arrays
            ]
        )
        finite = values[np.isfinite(values)]
        if finite.size:
            vmin, vmax = np.percentile(finite, [2, 98])
        else:
            vmin, vmax = -1.0, 1.0
        if vmin == vmax:
            vmin -= 0.01
            vmax += 0.01
        limits[index_name] = (float(vmin), float(vmax))

    rows = len(ordered)
    figure, axes = plt.subplots(
        rows, len(INDEX_NAMES), figsize=(13, max(3.2 * rows, 4)), squeeze=False
    )
    for row_index, scene in enumerate(ordered):
        for column_index, index_name in enumerate(INDEX_NAMES):
            axis = axes[row_index, column_index]
            array = index_arrays[(scene["scene_id"], index_name)]
            height, width = array.shape
            extent = [0, width * PIXEL_RESOLUTION_M, 0, height * PIXEL_RESOLUTION_M]
            vmin, vmax = limits[index_name]
            image = axis.imshow(
                np.ma.masked_invalid(array),
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
                extent=extent,
                origin="upper",
            )
            axis.set_title(
                f"{index_name}\n{scene['field_date']} | acq {scene['acquisition_date']}",
                fontsize=9,
            )
            axis.set_xlabel("Relative Easting (m)", fontsize=8)
            axis.set_ylabel("Relative Northing (m)", fontsize=8)
            figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(
        "Native-resolution NDVI, SAVI and MSAVI2 (10 m)", fontsize=13
    )
    figure.text(
        0.5,
        0.005,
        "Relative axes; absolute coordinates withheld. "
        "Field data provenance: confirmed_empirical.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.97))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-csv", default=str(DEFAULT_SELECTED_CSV))
    parser.add_argument("--raster-dir", default=str(DEFAULT_RASTER_DIR))
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--table-dir", default=str(DEFAULT_TABLE_DIR))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--figure-dir", default=str(DEFAULT_FIGURE_DIR))
    parser.add_argument("--kml", default=str(DEFAULT_KML))
    parser.add_argument("--savi-l", type=float, default=DEFAULT_SAVI_L)
    parser.add_argument("--field-dates", nargs="*", default=list(ALL_FIELD_DATES))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    run_pipeline(
        selected_csv=args.selected_csv,
        raster_dir=args.raster_dir,
        index_dir=args.index_dir,
        table_dir=args.table_dir,
        metadata_path=args.metadata,
        figure_dir=args.figure_dir,
        kml_path=args.kml,
        savi_l=args.savi_l,
        field_dates=args.field_dates,
        write_figures=not args.no_figures,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
