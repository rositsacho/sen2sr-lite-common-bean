"""Tests for Sentinel-2 SCL quality control using synthetic rasters."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from src import quality_control as qc


def write_raster(
    path: Path,
    data: np.ndarray,
    transform,
    crs: str = "EPSG:32635",
    nodata: int | None = 0,
) -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype.name,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as destination:
        destination.write(data, 1)
    return path


def test_classify_scl_keeps_only_vegetation_and_bare_soil() -> None:
    scl = np.array([[4, 5, 3, 9, 0]], dtype="uint8")
    valid = qc.classify_scl(scl)
    assert valid.tolist() == [[True, True, False, False, False]]


def test_mask_statistics() -> None:
    scl = np.array([[4, 4, 3, 3]], dtype="uint8")
    stats = qc.mask_statistics(scl)
    assert stats["total_pixels"] == 4
    assert stats["valid_pixels"] == 2
    assert stats["invalid_pixels"] == 2
    assert stats["valid_fraction"] == pytest.approx(0.5)


def test_coverage_for_geometry() -> None:
    valid = np.array([[True, True, False, False]])
    geometry = np.array([[True, False, True, False]])
    assert qc.coverage_for_geometry(valid, geometry) == pytest.approx(0.5)


def test_coverage_for_empty_geometry_is_nan() -> None:
    valid = np.array([[True, False]])
    geometry = np.array([[False, False]])
    assert np.isnan(qc.coverage_for_geometry(valid, geometry))


def test_local_valid_coverage_per_variant(tmp_path: Path) -> None:
    transform = from_origin(0, 10, 1, 1)
    scl = np.full((10, 10), 4, dtype="uint8")
    scl[:, :5] = 3
    path = write_raster(tmp_path / "scl.tif", scl, transform)
    v1 = Polygon([(0, 0), (5, 0), (5, 10), (0, 10)])
    v2 = Polygon([(5, 0), (10, 0), (10, 10), (5, 10)])
    coverages = qc.local_valid_coverage(
        path, {"V1": v1, "V2": v2}, geometry_crs="EPSG:32635"
    )
    assert coverages["V1"] == pytest.approx(0.0)
    assert coverages["V2"] == pytest.approx(1.0)


def test_scale_reflectance_masks_nodata() -> None:
    data = np.array([[0, 5000, 10000]], dtype="uint16")
    reflectance = qc.scale_reflectance(data, nodata=0)
    assert np.isnan(reflectance[0, 0])
    assert reflectance[0, 1] == pytest.approx(0.5)
    assert reflectance[0, 2] == pytest.approx(1.0)


def test_scale_reflectance_applies_offset() -> None:
    data = np.array([[1000]], dtype="uint16")
    reflectance = qc.scale_reflectance(data, scale=1 / 10000, offset=-0.1)
    assert reflectance[0, 0] == pytest.approx(0.0, abs=1e-6)


def test_rasters_aligned_detects_mismatch(tmp_path: Path) -> None:
    transform = from_origin(0, 10, 1, 1)
    data = np.full((10, 10), 4, dtype="uint8")
    first = write_raster(tmp_path / "a.tif", data, transform)
    second = write_raster(tmp_path / "b.tif", data, transform)
    aligned, mismatches = qc.rasters_aligned([first, second])
    assert aligned is True
    assert mismatches == []

    shifted = write_raster(
        tmp_path / "c.tif", data, from_origin(0, 11, 1, 1)
    )
    aligned, mismatches = qc.rasters_aligned([first, shifted])
    assert aligned is False
    assert mismatches == [str(shifted)]


def _quality_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "scene_id": "low",
                "field_date": "2026-06-01",
                "acquisition_date": "2026-06-01",
                "acquisition_datetime": "2026-06-01T10:00:00+00:00",
                "signed_day_offset": 0,
                "scene_cloud_cover": 5.0,
                "v1_valid_coverage": 0.85,
                "v2_valid_coverage": 0.85,
                "min_valid_coverage": 0.85,
                "is_duplicate": False,
            },
            {
                "scene_id": "best",
                "field_date": "2026-06-01",
                "acquisition_date": "2026-06-03",
                "acquisition_datetime": "2026-06-03T10:00:00+00:00",
                "signed_day_offset": 2,
                "scene_cloud_cover": 15.0,
                "v1_valid_coverage": 0.95,
                "v2_valid_coverage": 0.95,
                "min_valid_coverage": 0.95,
                "is_duplicate": False,
            },
            {
                "scene_id": "weak",
                "field_date": "2026-06-01",
                "acquisition_date": "2026-06-02",
                "acquisition_datetime": "2026-06-02T10:00:00+00:00",
                "signed_day_offset": 1,
                "scene_cloud_cover": 8.0,
                "v1_valid_coverage": 0.60,
                "v2_valid_coverage": 0.60,
                "min_valid_coverage": 0.60,
                "is_duplicate": False,
            },
        ]
    )


def test_rank_and_select_prefers_coverage_then_proximity() -> None:
    ranked = qc.rank_and_select(_quality_frame(), threshold=0.8)
    selected = ranked[ranked["selected"]]
    assert selected["scene_id"].tolist() == ["best"]
    weak = ranked[ranked["scene_id"] == "weak"].iloc[0]
    assert weak["passes_threshold"] is False or weak["passes_threshold"] == False
    assert np.isnan(weak["rank"])


def test_rank_and_select_tie_breaks_on_offset_then_cloud() -> None:
    frame = _quality_frame()
    frame.loc[frame["scene_id"] == "best", "min_valid_coverage"] = 0.85
    frame.loc[frame["scene_id"] == "best", "v1_valid_coverage"] = 0.85
    frame.loc[frame["scene_id"] == "best", "v2_valid_coverage"] = 0.85
    ranked = qc.rank_and_select(frame, threshold=0.8)
    selected = ranked[ranked["selected"]]
    assert selected["scene_id"].tolist() == ["low"]


def test_duplicates_are_never_selected() -> None:
    frame = _quality_frame()
    frame.loc[frame["scene_id"] == "best", "is_duplicate"] = True
    ranked = qc.rank_and_select(frame, threshold=0.8)
    assert ranked[ranked["scene_id"] == "best"]["selected"].iloc[0] == False
    assert ranked[ranked["selected"]]["scene_id"].tolist() == ["low"]


def test_build_quality_summary_empty() -> None:
    summary = qc.build_quality_summary([])
    assert summary.empty
    assert list(summary.columns) == qc.QUALITY_COLUMNS


def test_write_quality_summary(tmp_path: Path) -> None:
    summary = qc.build_quality_summary(_quality_frame().to_dict("records"))
    output = qc.write_quality_summary(summary, tmp_path / "quality.csv")
    assert output.exists()
    assert "scene_id" in output.read_text(encoding="utf-8").splitlines()[0]
