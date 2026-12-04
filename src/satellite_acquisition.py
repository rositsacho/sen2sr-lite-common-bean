"""Automated Sentinel-2 L2A acquisition and metadata handling.

The module queries a documented STAC API for Sentinel-2 L2A scenes near the
experimental field dates, filters by scene-level cloud cover, resolves temporal
windows, removes duplicate acquisitions, downloads only the required bands and
evaluates local SCL quality through :mod:`src.quality_control`.

Confidentiality
---------------
The KML geometry is used only in memory for authorized STAC queries and local
clipping. Exact coordinates are never printed and are never written to the CSV,
JSON or figure outputs. Raster files keep their native georeferencing but are
stored in the git-ignored ``data/raw/sentinel2`` tree.

Default provider
----------------
Element 84 Earth Search (``https://earth-search.aws.element84.com/v1``), a
documented public Sentinel-2 L2A STAC API, is used because it needs no account
and exposes the ``red``, ``green``, ``blue``, ``nir`` and ``scl`` assets.

Cubo note
---------
The official Cubo package (davemlz/cubo, distributed as ``cubo``) is not used:
its dependency resolution downgrades pandas from 3.x to 2.3.x and pulls
dask/xarray/stackstac, which is incompatible with the pinned environment. The
same data access is implemented directly with ``pystac-client`` plus rasterio.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import rasterio
from pyproj import Geod, Transformer
from rasterio.windows import Window, from_bounds
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .geometry import parse_kml_polygons
from .quality_control import (
    MIN_LOCAL_VALID_COVERAGE,
    build_quality_summary,
    format_quality,
    local_valid_coverage,
)

DEFAULT_STAC_URL = "https://earth-search.aws.element84.com/v1"
DEFAULT_COLLECTION = "sentinel-2-l2a"
DEFAULT_KML = Path("data/raw/bean variants v1_v2.kml")
DEFAULT_RASTER_DIR = Path("data/raw/sentinel2")
DEFAULT_TABLE_DIR = Path("outputs/tables")
DEFAULT_METADATA = Path("outputs/acquisition_metadata.json")
DEFAULT_FIGURE = Path("figures/fig_acquisition_timeline.png")

DEFAULT_FIELD_DATES: tuple[str, ...] = (
    "2026-06-01",
    "2026-06-06",
    "2026-06-10",
    "2026-06-15",
    "2026-06-22",
    "2026-06-27",
)

DEFAULT_PRIMARY_WINDOW_DAYS = 2
DEFAULT_FALLBACK_WINDOW_DAYS = 3
DEFAULT_MAX_CLOUD_PERCENT = 30.0
DEFAULT_CONTEXT_PIXELS = 64
REFERENCE_RESOLUTION_M = 10.0

BAND_ASSETS: dict[str, str] = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B08": "nir",
    "SCL": "scl",
}
BAND_RESOLUTIONS_M: dict[str, int] = {
    "B02": 10,
    "B03": 10,
    "B04": 10,
    "B08": 10,
    "SCL": 20,
}
MODEL_BANDS: tuple[str, ...] = ("B04", "B03", "B02", "B08")
REFLECTANCE_SCALE = 1.0 / 10_000.0
REFLECTANCE_OFFSET = 0.0

_GEOD = Geod(ellps="WGS84")


def geometry_area_m2(geometry: Polygon) -> float:
    """Return the WGS84 geodesic area of a polygon in square metres."""
    area, _ = _GEOD.geometry_area_perimeter(geometry)
    return abs(float(area))


SEN2SR_LITE = {
    "repository": "https://github.com/ESAOpenSR/SEN2SR",
    "model": "SEN2SRLite NonReference_RGBN_x4",
    "model_descriptor": (
        "https://huggingface.co/tacofoundation/sen2sr/resolve/main/"
        "SEN2SRLite/NonReference_RGBN_x4/mlm.json"
    ),
    "input_bands": list(MODEL_BANDS),
    "input_order": ["B04", "B03", "B02", "B08"],
    "input_patch": [128, 128],
    "output_patch": [512, 512],
    "scale_factor": 4,
    "input_resolution_m": 10,
    "output_resolution_m": 2.5,
    "input_scaling": "digital numbers divided by 10000",
    "spatial_context": "128x128 patches; predict_large overlap 32 for large images",
    "pretrained": True,
}

CANDIDATE_COLUMNS = [
    "scene_id",
    "field_date",
    "acquisition_datetime",
    "acquisition_date",
    "signed_day_offset",
    "window_days_used",
    "scene_cloud_cover",
    "platform",
    "mgrs_tile",
    "proj_epsg",
    "has_required_assets",
    "is_duplicate",
    "duplicate_of",
    "available_bands",
]


def parse_datetime(value: Any) -> datetime:
    """Parse an ISO-8601 value into a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        moment = value
    else:
        text = str(value).strip().replace("Z", "+00:00")
        moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def is_cloud_acceptable(
    cloud_cover: Any, max_cloud: float = DEFAULT_MAX_CLOUD_PERCENT
) -> bool:
    """Return ``True`` only when scene cloud cover is strictly below the limit."""
    try:
        value = float(cloud_cover)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value < max_cloud


def _asset_href(asset: Any) -> str | None:
    if hasattr(asset, "href"):
        return asset.href
    if isinstance(asset, Mapping):
        return asset.get("href")
    return None


def _asset_raster_meta(asset: Any) -> dict[str, Any]:
    if hasattr(asset, "extra_fields"):
        fields = asset.extra_fields or {}
    elif isinstance(asset, Mapping):
        fields = asset
    else:
        fields = {}
    bands = fields.get("raster:bands") if isinstance(fields, Mapping) else None
    if bands:
        first = bands[0] if isinstance(bands, Sequence) else bands
        if isinstance(first, Mapping):
            return {
                "scale": first.get("scale"),
                "offset": first.get("offset"),
            }
    return {"scale": None, "offset": None}


def extract_candidate(item: Any, field_date: str) -> dict[str, Any]:
    """Normalise a STAC item (pystac object or mapping) into a candidate dict."""
    properties = item.properties if hasattr(item, "properties") else item["properties"]
    assets = item.assets if hasattr(item, "assets") else item["assets"]
    scene_id = item.id if hasattr(item, "id") else item["id"]

    acquisition = parse_datetime(
        properties.get("datetime") or properties.get("start_datetime")
    )
    field_day = date.fromisoformat(field_date)
    acquisition_day = acquisition.date()

    asset_hrefs: dict[str, str] = {}
    asset_raster_meta: dict[str, dict[str, Any]] = {}
    for band, asset_key in BAND_ASSETS.items():
        asset = assets.get(asset_key)
        href = _asset_href(asset) if asset is not None else None
        if href:
            asset_hrefs[band] = href
            asset_raster_meta[band] = _asset_raster_meta(asset)

    return {
        "scene_id": scene_id,
        "field_date": field_date,
        "acquisition_datetime": acquisition.isoformat(),
        "acquisition_date": acquisition_day.isoformat(),
        "signed_day_offset": (acquisition_day - field_day).days,
        "window_days_used": None,
        "scene_cloud_cover": properties.get("eo:cloud_cover"),
        "platform": properties.get("platform"),
        "mgrs_tile": properties.get("grid:code") or properties.get("s2:mgrs_tile"),
        "proj_epsg": properties.get("proj:epsg"),
        "has_required_assets": all(
            band in asset_hrefs for band in BAND_ASSETS
        ),
        "is_duplicate": False,
        "duplicate_of": None,
        "asset_hrefs": asset_hrefs,
        "asset_raster_meta": asset_raster_meta,
    }


def query_stac(
    client: Any,
    geometry: Mapping[str, Any],
    center: date,
    window_days: int,
    max_cloud: float = DEFAULT_MAX_CLOUD_PERCENT,
    collection: str = DEFAULT_COLLECTION,
) -> list[Any]:
    """Query a STAC client for scenes within ``center +/- window_days``."""
    start = center - timedelta(days=window_days)
    end = center + timedelta(days=window_days)
    datetime_range = (
        f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z"
    )
    search = client.search(
        collections=[collection],
        intersects=geometry,
        datetime=datetime_range,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    return list(search.items())


def search_candidates(
    client: Any,
    geometry: Mapping[str, Any],
    field_dates: Sequence[str],
    collection: str = DEFAULT_COLLECTION,
    max_cloud: float = DEFAULT_MAX_CLOUD_PERCENT,
    primary_window: int = DEFAULT_PRIMARY_WINDOW_DAYS,
    fallback_window: int = DEFAULT_FALLBACK_WINDOW_DAYS,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Search candidates, using the wider window only when the primary is empty."""
    candidates: list[dict[str, Any]] = []
    windows_used: dict[str, int] = {}
    for field_date in field_dates:
        center = date.fromisoformat(field_date)
        items = query_stac(
            client, geometry, center, primary_window, max_cloud, collection
        )
        window = primary_window
        extracted = [
            candidate
            for candidate in (extract_candidate(item, field_date) for item in items)
            if candidate["has_required_assets"]
            and is_cloud_acceptable(candidate["scene_cloud_cover"], max_cloud)
        ]
        if not extracted and fallback_window > primary_window:
            items = query_stac(
                client, geometry, center, fallback_window, max_cloud, collection
            )
            window = fallback_window
            extracted = [
                candidate
                for candidate in (
                    extract_candidate(item, field_date) for item in items
                )
                if candidate["has_required_assets"]
                and is_cloud_acceptable(candidate["scene_cloud_cover"], max_cloud)
            ]
        for candidate in extracted:
            candidate["window_days_used"] = window
        windows_used[field_date] = window
        candidates.extend(extracted)
    return candidates, windows_used


def mark_duplicates(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark repeated scene ids so they are never counted as independent scenes."""
    seen: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        scene_id = candidate["scene_id"]
        if scene_id in seen:
            first = seen[scene_id]
            candidate["is_duplicate"] = True
            candidate["duplicate_of"] = (
                f"{first['scene_id']} (first matched {first['field_date']})"
            )
        else:
            seen[scene_id] = candidate
    return list(candidates)


def candidates_to_frame(candidates: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert candidate dicts to the public candidate table."""
    rows = []
    for candidate in candidates:
        rows.append(
            {
                "scene_id": candidate["scene_id"],
                "field_date": candidate["field_date"],
                "acquisition_datetime": candidate["acquisition_datetime"],
                "acquisition_date": candidate["acquisition_date"],
                "signed_day_offset": candidate["signed_day_offset"],
                "window_days_used": candidate["window_days_used"],
                "scene_cloud_cover": candidate["scene_cloud_cover"],
                "platform": candidate["platform"],
                "mgrs_tile": candidate["mgrs_tile"],
                "proj_epsg": candidate["proj_epsg"],
                "has_required_assets": candidate["has_required_assets"],
                "is_duplicate": candidate["is_duplicate"],
                "duplicate_of": candidate["duplicate_of"],
                "available_bands": ",".join(sorted(candidate["asset_hrefs"])),
            }
        )
    return pd.DataFrame.from_records(rows, columns=CANDIDATE_COLUMNS)


def assign_quality(
    candidates: Sequence[Mapping[str, Any]],
    coverage_by_scene: Mapping[str, Mapping[str, float]],
    threshold: float = MIN_LOCAL_VALID_COVERAGE,
) -> pd.DataFrame:
    """Attach local SCL coverage and rank candidates per field date."""
    rows = []
    for candidate in candidates:
        coverage = coverage_by_scene.get(candidate["scene_id"])
        if coverage:
            v1 = coverage.get("V1", float("nan"))
            v2 = coverage.get("V2", float("nan"))
            minimum = (
                min(v1, v2)
                if not (np.isnan(v1) or np.isnan(v2))
                else float("nan")
            )
        else:
            v1 = v2 = minimum = float("nan")
        rows.append(
            {
                "scene_id": candidate["scene_id"],
                "field_date": candidate["field_date"],
                "acquisition_date": candidate["acquisition_date"],
                "acquisition_datetime": candidate["acquisition_datetime"],
                "signed_day_offset": candidate["signed_day_offset"],
                "scene_cloud_cover": candidate["scene_cloud_cover"],
                "v1_valid_coverage": v1,
                "v2_valid_coverage": v2,
                "min_valid_coverage": minimum,
                "passes_threshold": bool(
                    not np.isnan(minimum) and minimum >= threshold
                ),
                "is_duplicate": candidate["is_duplicate"],
            }
        )
    return build_quality_summary(rows, threshold)


def _clamp_window(
    window: Window, width: int, height: int
) -> Window:
    col_off = max(0, int(round(window.col_off)))
    row_off = max(0, int(round(window.row_off)))
    window_width = min(int(round(window.width)), width - col_off)
    window_height = min(int(round(window.height)), height - row_off)
    if window_width <= 0 or window_height <= 0:
        raise ValueError("Requested window falls outside the raster extent")
    return Window(col_off, row_off, window_width, window_height)


def read_band_window(
    href: str | Path,
    bounds_wgs84: tuple[float, float, float, float],
    context_m: float,
    band: str,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Read a band window around the field geometry with metric context."""
    with rasterio.open(href) as source:
        transformer = Transformer.from_crs(
            "EPSG:4326", source.crs, always_xy=True
        )
        min_x, min_y, max_x, max_y = bounds_wgs84
        xs, ys = transformer.transform([min_x, max_x], [min_y, max_y])
        left, right = sorted(xs)
        bottom, top = sorted(ys)
        left -= context_m
        right += context_m
        bottom -= context_m
        top += context_m
        window = from_bounds(
            left, bottom, right, top, transform=source.transform
        )
        window = _clamp_window(window, source.width, source.height)
        data = source.read(1, window=window)
        transform = source.window_transform(window)
        profile = {
            "driver": "GTiff",
            "height": int(data.shape[0]),
            "width": int(data.shape[1]),
            "count": 1,
            "dtype": data.dtype.name,
            "crs": source.crs,
            "transform": transform,
            "nodata": source.nodata,
            "compress": "deflate",
        }
        metadata = {
            "band": band,
            "shape": [int(data.shape[0]), int(data.shape[1])],
            "dtype": data.dtype.name,
            "nodata": source.nodata,
            "crs": source.crs.to_string() if source.crs else None,
            "native_resolution_m": BAND_RESOLUTIONS_M.get(band),
        }
    return data, profile, metadata


def write_band(
    data: np.ndarray,
    profile: Mapping[str, Any],
    path: str | Path,
    band: str,
    scene_id: str,
    acquisition_datetime: str,
    scale: float,
    offset: float,
    provider: str,
) -> Path:
    """Write a band window as a private GeoTIFF preserving grid metadata."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(destination, "w", **dict(profile)) as output:
        output.write(data, 1)
        output.update_tags(
            scene_id=scene_id,
            band=band,
            acquisition_datetime=acquisition_datetime,
            provider=provider,
            reflectance_scale=str(scale),
            reflectance_offset=str(offset),
        )
        if band != "SCL":
            output.scales = (scale,)
            output.offsets = (offset,)
    return destination


def download_candidate(
    candidate: Mapping[str, Any],
    bounds_wgs84: tuple[float, float, float, float],
    output_dir: str | Path,
    bands: Sequence[str],
    context_px: int = DEFAULT_CONTEXT_PIXELS,
    provider: str = DEFAULT_STAC_URL,
) -> tuple[list[Path], dict[str, dict[str, Any]]]:
    """Download the requested bands for one candidate and return metadata."""
    context_m = context_px * REFERENCE_RESOLUTION_M
    written: list[Path] = []
    band_metadata: dict[str, dict[str, Any]] = {}
    for band in bands:
        href = candidate["asset_hrefs"].get(band)
        if not href:
            continue
        data, profile, metadata = read_band_window(
            href, bounds_wgs84, context_m, band
        )
        raster_meta = candidate.get("asset_raster_meta", {}).get(band, {})
        scale = raster_meta.get("scale")
        offset = raster_meta.get("offset")
        scale = REFLECTANCE_SCALE if scale is None else float(scale)
        offset = REFLECTANCE_OFFSET if offset is None else float(offset)
        destination = (
            Path(output_dir) / candidate["scene_id"] / f"{band}.tif"
        )
        write_band(
            data,
            profile,
            destination,
            band,
            candidate["scene_id"],
            candidate["acquisition_datetime"],
            scale,
            offset,
            provider,
        )
        metadata.update({"scale": scale, "offset": offset})
        band_metadata[band] = metadata
        written.append(destination)
    return written, band_metadata


def load_geometries(
    kml_path: str | Path = DEFAULT_KML,
) -> tuple[dict[str, Polygon], Polygon]:
    """Load the private KML polygons and their union (in EPSG:4326)."""
    polygons = parse_kml_polygons(kml_path)
    geometries = {
        polygon["variant"]: Polygon(polygon["coordinates"])
        for polygon in polygons
    }
    union = unary_union(list(geometries.values()))
    return geometries, union


def geometry_fingerprint(geometry: Polygon) -> str:
    """Return a non-reversible fingerprint of the geometry (no coordinates)."""
    return hashlib.sha256(geometry.wkb).hexdigest()


def build_metadata(
    stac_url: str,
    collection: str,
    field_dates: Sequence[str],
    windows_used: Mapping[str, int],
    union: Polygon,
    quality: pd.DataFrame,
    downloads: Mapping[str, Any],
    max_cloud: float,
    min_valid: float,
    primary_window: int,
    fallback_window: int,
    context_px: int,
) -> dict[str, Any]:
    """Build coordinate-free acquisition metadata."""
    selected = quality[quality["selected"]].copy()
    selected_records = []
    for _, row in selected.iterrows():
        selected_records.append(
            {
                "scene_id": row["scene_id"],
                "field_date": row["field_date"],
                "acquisition_datetime": row["acquisition_datetime"],
                "signed_day_offset": int(row["signed_day_offset"]),
                "scene_cloud_cover": _safe_float(row["scene_cloud_cover"]),
                "v1_valid_coverage": _safe_float(row["v1_valid_coverage"]),
                "v2_valid_coverage": _safe_float(row["v2_valid_coverage"]),
                "min_valid_coverage": _safe_float(row["min_valid_coverage"]),
                "downloads": downloads.get(row["scene_id"], {}),
            }
        )
    unresolved = sorted(
        set(field_dates) - set(selected["field_date"]) if not selected.empty else field_dates
    )
    return {
        "provider": stac_url,
        "collection": collection,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "field_dates": list(field_dates),
        "query": {
            "primary_window_days": primary_window,
            "fallback_window_days": fallback_window,
            "windows_used": dict(windows_used),
            "max_scene_cloud_percent": max_cloud,
            "cloud_filter": "strictly below max_scene_cloud_percent",
            "min_local_valid_coverage": min_valid,
        },
        "geometry": {
            "fingerprint_sha256": geometry_fingerprint(union),
            "gross_area_m2": round(geometry_area_m2(union), 6),
            "crs": "EPSG:4326",
            "coordinates_withheld": True,
        },
        "bands": {
            band: {
                "asset_key": BAND_ASSETS[band],
                "native_resolution_m": BAND_RESOLUTIONS_M[band],
            }
            for band in BAND_ASSETS
        },
        "reflectance": {
            "default_scale": REFLECTANCE_SCALE,
            "default_offset": REFLECTANCE_OFFSET,
            "note": (
                "Scale/offset are taken from STAC raster:bands when present, "
                "otherwise the L2A default DN/10000 is recorded. Raw DN are "
                "preserved in the GeoTIFFs."
            ),
        },
        "sen2sr_lite": SEN2SR_LITE,
        "candidate_count": int(len(quality)),
        "selected_count": int(len(selected)),
        "selected": selected_records,
        "unresolved_field_dates": unresolved,
    }


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def write_metadata_json(metadata: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write acquisition metadata as JSON (no coordinates)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return path


def plot_acquisition_timeline(
    candidates: pd.DataFrame,
    quality: pd.DataFrame,
    output_path: str | Path = DEFAULT_FIGURE,
) -> Path:
    """Plot candidate acquisition offsets coloured by local valid coverage."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
        }
    )

    field_dates = sorted(candidates["field_date"].unique()) if not candidates.empty else []
    positions = {field_date: index for index, field_date in enumerate(field_dates)}
    merged = candidates.merge(
        quality[
            [
                "scene_id",
                "field_date",
                "min_valid_coverage",
                "selected",
                "rank",
            ]
        ],
        on=["scene_id", "field_date"],
        how="left",
        suffixes=("", "_quality"),
    )

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.axhline(0, color="black", linewidth=0.8, linestyle="--")
    if not merged.empty:
        x = merged["field_date"].map(positions)
        y = merged["signed_day_offset"]
        coverage = merged["min_valid_coverage"]
        scatter = axis.scatter(
            x,
            y,
            c=coverage,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            s=70,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        colorbar = figure.colorbar(scatter, ax=axis)
        colorbar.set_label("Minimum local valid coverage (V1/V2)")
        selected = merged[merged["selected"].fillna(False).astype(bool)]
        if not selected.empty:
            axis.scatter(
                selected["field_date"].map(positions),
                selected["signed_day_offset"],
                marker="*",
                s=260,
                facecolor="none",
                edgecolor="red",
                linewidth=1.4,
                zorder=4,
                label="Selected acquisition",
            )
        for _, row in merged.iterrows():
            axis.annotate(
                row["acquisition_date"],
                (positions[row["field_date"]], row["signed_day_offset"]),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=7,
                color="dimgray",
            )
    axis.set_xticks(range(len(field_dates)))
    axis.set_xticklabels(field_dates, rotation=45, ha="right")
    axis.set_xlabel("Field observation date")
    axis.set_ylabel("Signed acquisition offset (days)")
    axis.set_title("Sentinel-2 L2A candidate acquisition timeline")
    axis.legend(loc="best", fontsize=9)
    figure.text(
        0.5,
        0.005,
        "Quality from local SCL; scene metadata only, no field-data provenance implied.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return path


def run_pipeline(
    kml_path: str | Path = DEFAULT_KML,
    stac_url: str = DEFAULT_STAC_URL,
    collection: str = DEFAULT_COLLECTION,
    field_dates: Sequence[str] = DEFAULT_FIELD_DATES,
    raster_dir: str | Path = DEFAULT_RASTER_DIR,
    table_dir: str | Path = DEFAULT_TABLE_DIR,
    metadata_path: str | Path = DEFAULT_METADATA,
    figure_path: str | Path = DEFAULT_FIGURE,
    max_cloud: float = DEFAULT_MAX_CLOUD_PERCENT,
    min_valid: float = MIN_LOCAL_VALID_COVERAGE,
    primary_window: int = DEFAULT_PRIMARY_WINDOW_DAYS,
    fallback_window: int = DEFAULT_FALLBACK_WINDOW_DAYS,
    context_px: int = DEFAULT_CONTEXT_PIXELS,
    download: bool = True,
    client: Any | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full acquisition pipeline and write private outputs."""
    geometries, union = load_geometries(kml_path)
    geometry_geojson = union.__geo_interface__
    bounds = union.bounds

    if client is None:
        from pystac_client import Client

        client = Client.open(stac_url)

    candidates, windows_used = search_candidates(
        client,
        geometry_geojson,
        field_dates,
        collection,
        max_cloud,
        primary_window,
        fallback_window,
    )
    candidates = mark_duplicates(candidates)

    coverage_by_scene: dict[str, dict[str, float]] = {}
    for candidate in candidates:
        if "SCL" not in candidate["asset_hrefs"]:
            continue
        try:
            paths, _ = download_candidate(
                candidate,
                bounds,
                raster_dir,
                bands=["SCL"],
                context_px=context_px,
                provider=stac_url,
            )
            if paths:
                coverage_by_scene[candidate["scene_id"]] = local_valid_coverage(
                    paths[0], geometries
                )
        except Exception as error:  # pragma: no cover - network dependent
            candidate["scl_error"] = str(error)

    quality = assign_quality(candidates, coverage_by_scene, min_valid)

    downloads: dict[str, Any] = {}
    if download:
        selected_ids = set(quality.loc[quality["selected"], "scene_id"])
        for candidate in candidates:
            if candidate["scene_id"] not in selected_ids:
                continue
            try:
                paths, band_metadata = download_candidate(
                    candidate,
                    bounds,
                    raster_dir,
                    bands=list(MODEL_BANDS),
                    context_px=context_px,
                    provider=stac_url,
                )
                downloads[candidate["scene_id"]] = {
                    "files": [str(path) for path in paths],
                    "bands": band_metadata,
                }
            except Exception as error:  # pragma: no cover - network dependent
                downloads[candidate["scene_id"]] = {"error": str(error)}

    candidates_frame = candidates_to_frame(candidates)
    table_directory = Path(table_dir)
    table_directory.mkdir(parents=True, exist_ok=True)
    candidates_frame.to_csv(
        table_directory / "satellite_candidates.csv",
        index=False,
        encoding="utf-8",
    )
    quality[quality["selected"]].to_csv(
        table_directory / "selected_acquisitions.csv",
        index=False,
        encoding="utf-8",
    )
    quality.to_csv(
        table_directory / "satellite_quality_summary.csv",
        index=False,
        encoding="utf-8",
    )

    metadata = build_metadata(
        stac_url,
        collection,
        field_dates,
        windows_used,
        union,
        quality,
        downloads,
        max_cloud,
        min_valid,
        primary_window,
        fallback_window,
        context_px,
    )
    write_metadata_json(metadata, metadata_path)
    plot_acquisition_timeline(candidates_frame, quality, figure_path)

    print(f"Candidates: {len(candidates_frame)}")
    print(format_quality(quality))
    if metadata["unresolved_field_dates"]:
        print(
            "Unresolved field dates: "
            + ", ".join(metadata["unresolved_field_dates"])
        )
    return quality, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kml", default=str(DEFAULT_KML))
    parser.add_argument("--stac-url", default=DEFAULT_STAC_URL)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--field-dates", nargs="*", default=list(DEFAULT_FIELD_DATES))
    parser.add_argument("--raster-dir", default=str(DEFAULT_RASTER_DIR))
    parser.add_argument("--table-dir", default=str(DEFAULT_TABLE_DIR))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--figure", default=str(DEFAULT_FIGURE))
    parser.add_argument("--max-cloud", type=float, default=DEFAULT_MAX_CLOUD_PERCENT)
    parser.add_argument(
        "--min-valid-coverage", type=float, default=MIN_LOCAL_VALID_COVERAGE
    )
    parser.add_argument(
        "--primary-window", type=int, default=DEFAULT_PRIMARY_WINDOW_DAYS
    )
    parser.add_argument(
        "--fallback-window", type=int, default=DEFAULT_FALLBACK_WINDOW_DAYS
    )
    parser.add_argument("--context-px", type=int, default=DEFAULT_CONTEXT_PIXELS)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)

    run_pipeline(
        kml_path=args.kml,
        stac_url=args.stac_url,
        collection=args.collection,
        field_dates=args.field_dates,
        raster_dir=args.raster_dir,
        table_dir=args.table_dir,
        metadata_path=args.metadata,
        figure_path=args.figure,
        max_cloud=args.max_cloud,
        min_valid=args.min_valid_coverage,
        primary_window=args.primary_window,
        fallback_window=args.fallback_window,
        context_px=args.context_px,
        download=not args.no_download,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
