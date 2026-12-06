"""Tests for NDVI, SAVI and MSAVI2 calculations using synthetic rasters."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

from src import vegetation_indices as vi


def write_band(
    path: Path,
    data: np.ndarray,
    transform,
    crs: str = "EPSG:4326",
    nodata: int | None = 0,
    scale: float | None = None,
    offset: float | None = None,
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
        tags = {}
        if scale is not None:
            tags["reflectance_scale"] = str(scale)
        if offset is not None:
            tags["reflectance_offset"] = str(offset)
        if tags:
            destination.update_tags(**tags)
    return path


def test_ndvi_known_values() -> None:
    result = vi.ndvi(np.array([0.4]), np.array([0.2]))
    assert result[0] == pytest.approx(1.0 / 3.0, rel=1e-6)


def test_ndvi_zero_denominator_is_nan() -> None:
    result = vi.ndvi(np.array([0.0, 0.2]), np.array([0.0, -0.2]))
    assert np.isnan(result).all()


def test_savi_known_value_and_l() -> None:
    result = vi.savi(np.array([0.4]), np.array([0.2]), L=0.5)
    assert result[0] == pytest.approx(0.3 / 1.1, rel=1e-6)


def test_savi_zero_denominator_is_nan() -> None:
    result = vi.savi(np.array([0.2]), np.array([-0.7]), L=0.5)
    assert np.isnan(result[0])


def test_msavi2_known_value() -> None:
    result = vi.msavi2(np.array([0.5]), np.array([0.1]))
    expected = (2.0 * 0.5 + 1.0 - np.sqrt((2.0 * 0.5 + 1.0) ** 2 - 8.0 * 0.4)) / 2.0
    assert result[0] == pytest.approx(expected, rel=1e-6)


def test_msavi2_invalid_sqrt_is_nan() -> None:
    result = vi.msavi2(np.array([0.0]), np.array([-1.0]))
    assert np.isnan(result[0])


def test_compute_index_dispatch_and_unknown() -> None:
    nir = np.array([0.4])
    red = np.array([0.2])
    assert vi.compute_index("ndvi", nir, red)[0] == pytest.approx(
        vi.ndvi(nir, red)[0]
    )
    assert vi.compute_index("savi", nir, red, 0.5)[0] == pytest.approx(
        vi.savi(nir, red, 0.5)[0]
    )
    assert vi.compute_index("MSAVI2", nir, red)[0] == pytest.approx(
        vi.msavi2(nir, red)[0]
    )
    with pytest.raises(ValueError):
        vi.compute_index("EVI", nir, red)


def test_to_reflectance_masks_nodata_before_conversion() -> None:
    dn = np.array([[0, 500, 1000, 10000]], dtype="uint16")
    reflectance, valid = vi.to_reflectance(
        dn, scale=1 / 10000, offset=-0.1, nodata=0
    )
    assert np.isnan(reflectance[0, 0])
    assert reflectance[0, 1] == pytest.approx(-0.05, abs=1e-7)
    assert reflectance[0, 2] == pytest.approx(0.0, abs=1e-7)
    assert reflectance[0, 3] == pytest.approx(0.9, abs=1e-7)
    assert valid.tolist() == [[False, True, True, True]]


def test_to_reflectance_preserves_negative_values_without_nodata() -> None:
    dn = np.array([[0, 500]], dtype="uint16")
    reflectance, valid = vi.to_reflectance(dn, 1 / 10000, -0.1, nodata=None)
    assert valid.all()
    assert reflectance[0, 0] == pytest.approx(-0.1, abs=1e-7)
    assert reflectance[0, 1] == pytest.approx(-0.05, abs=1e-7)


def test_read_and_verify_scaling(tmp_path: Path) -> None:
    path = write_band(
        tmp_path / "red.tif",
        np.array([[1000]], dtype="uint16"),
        from_origin(0, 1, 1, 1),
        scale=1 / 10000,
        offset=-0.1,
    )
    scale, offset = vi.read_raster_scaling(path)
    assert scale == pytest.approx(1 / 10000)
    assert offset == pytest.approx(-0.1)
    assert vi.verify_earth_search_scaling(path) == {
        "scale": pytest.approx(1 / 10000),
        "offset": pytest.approx(-0.1),
    }


def test_verify_scaling_rejects_wrong_values(tmp_path: Path) -> None:
    wrong = write_band(
        tmp_path / "wrong.tif",
        np.array([[1000]], dtype="uint16"),
        from_origin(0, 1, 1, 1),
        scale=1 / 5000,
        offset=-0.1,
    )
    with pytest.raises(ValueError):
        vi.verify_earth_search_scaling(wrong)
    missing = write_band(
        tmp_path / "missing.tif",
        np.array([[1000]], dtype="uint16"),
        from_origin(0, 1, 1, 1),
    )
    with pytest.raises(ValueError):
        vi.verify_earth_search_scaling(missing)


def test_align_scl_to_optical_uses_nearest_neighbour(tmp_path: Path) -> None:
    scl = np.array([[4, 3], [5, 4]], dtype="uint8")
    scl_path = write_band(
        tmp_path / "scl.tif",
        scl,
        from_origin(0, 4, 2, 2),
        nodata=0,
    )
    optical_profile = {
        "height": 4,
        "width": 4,
        "transform": from_origin(0, 4, 1, 1),
        "crs": "EPSG:4326",
    }
    aligned = vi.align_scl_to_optical(scl_path, optical_profile)
    expected = np.array(
        [
            [4, 4, 3, 3],
            [4, 4, 3, 3],
            [5, 5, 4, 4],
            [5, 5, 4, 4],
        ],
        dtype="uint8",
    )
    np.testing.assert_array_equal(aligned, expected)


def test_reproject_geometry_identity_and_known_point() -> None:
    polygon = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert vi.reproject_geometry(polygon, "EPSG:4326", "EPSG:4326") is polygon
    point = Point(35.0, 33.0)
    projected = vi.reproject_geometry(point, "EPSG:4326", "EPSG:32635")
    expected = Transformer.from_crs(
        "EPSG:4326", "EPSG:32635", always_xy=True
    ).transform(35.0, 33.0)
    assert projected.x == pytest.approx(expected[0])
    assert projected.y == pytest.approx(expected[1])


def test_rasterize_polygon_uses_pixel_centres() -> None:
    transform = from_origin(0, 2, 1, 1)
    polygon = box(0, 0, 2, 1)
    mask = vi.rasterize_polygon(polygon, (2, 2), transform)
    assert mask.tolist() == [[False, False], [True, True]]


def test_fractional_pixel_weights_sum() -> None:
    transform = from_origin(0, 2, 1, 1)
    full = box(0, 0, 2, 2)
    weights = vi.fractional_pixel_weights(full, transform, (2, 2))
    assert sum(weight for _, _, weight in weights) == pytest.approx(4.0)
    half = box(0, 0, 0.5, 1)
    weights = vi.fractional_pixel_weights(half, transform, (2, 2))
    assert sum(weight for _, _, weight in weights) == pytest.approx(0.5)


def test_zonal_statistics_known_grid() -> None:
    transform = from_origin(0, 2, 1, 1)
    values = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    polygon = box(0, 0, 2, 2)
    stats = vi.zonal_statistics(
        values, polygon, transform, "EPSG:4326", geometry_crs="EPSG:4326"
    )
    assert stats["polygon_pixels"] == 4
    assert stats["scl_valid_pixels"] == 4
    assert stats["scl_valid_coverage"] == pytest.approx(1.0)
    assert stats["n_valid_pixels"] == 4
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["median"] == pytest.approx(2.5)
    assert stats["std"] == pytest.approx(1.290994, rel=1e-5)
    assert stats["q1"] == pytest.approx(1.75)
    assert stats["q3"] == pytest.approx(3.25)
    assert stats["iqr"] == pytest.approx(1.5)
    assert stats["area_weighted_mean"] == pytest.approx(2.5)
    assert stats["valid_area_m2"] == pytest.approx(4.0)
    assert stats["polygon_area_m2"] == pytest.approx(4.0)


def test_zonal_statistics_masks_nan_and_scl_separately() -> None:
    transform = from_origin(0, 2, 1, 1)
    values = np.array([[1.0, 2.0], [3.0, np.nan]], dtype="float32")
    scl_valid = np.array([[True, True], [True, False]])
    polygon = box(0, 0, 2, 2)
    stats = vi.zonal_statistics(
        values,
        polygon,
        transform,
        "EPSG:4326",
        geometry_crs="EPSG:4326",
        scl_valid_mask=scl_valid,
    )
    assert stats["polygon_pixels"] == 4
    assert stats["scl_valid_pixels"] == 3
    assert stats["scl_valid_coverage"] == pytest.approx(0.75)
    assert stats["n_valid_pixels"] == 3
    assert stats["index_valid_coverage"] == pytest.approx(0.75)
    assert stats["mean"] == pytest.approx(2.0)


def test_area_weighted_mean_uses_fractional_overlap() -> None:
    transform = from_origin(0, 2, 1, 1)
    values = np.full((2, 2), 4.0, dtype="float32")
    polygon = box(0, 0, 0.5, 1)
    stats = vi.area_weighted_mean(values, polygon, transform)
    assert stats["area_weighted_mean"] == pytest.approx(4.0)
    assert stats["valid_area_m2"] == pytest.approx(0.5)
    assert stats["polygon_area_m2"] == pytest.approx(0.5)


def test_write_index_geotiff(tmp_path: Path) -> None:
    path = vi.write_index_geotiff(
        np.array([[1.0, np.nan], [0.5, -0.2]], dtype="float32"),
        tmp_path / "index.tif",
        {"crs": "EPSG:4326", "transform": from_origin(0, 2, 1, 1)},
        {"index": "NDVI", "scene_id": "S2B_TEST"},
    )
    with rasterio.open(path) as source:
        assert source.dtypes[0] == "float32"
        assert source.nodata is not None and np.isnan(source.nodata)
        assert source.tags()["index"] == "NDVI"
        assert source.tags()["scene_id"] == "S2B_TEST"
        data = source.read(1)
    assert data[0, 0] == pytest.approx(1.0)
    assert np.isnan(data[0, 1])
    assert data[1, 0] == pytest.approx(0.5)
    assert data[1, 1] == pytest.approx(-0.2)


def test_plot_comparative_maps_writes_requested_file(tmp_path: Path) -> None:
    arrays = {
        ("S2B_TEST", "NDVI"): np.full((2, 2), 0.5, dtype="float32"),
        ("S2B_TEST", "SAVI"): np.full((2, 2), 0.3, dtype="float32"),
        ("S2B_TEST", "MSAVI2"): np.full((2, 2), 0.2, dtype="float32"),
    }
    scenes = [
        {
            "scene_id": "S2B_TEST",
            "field_date": "2026-06-01",
            "acquisition_date": "2026-06-03",
        }
    ]
    output = vi.plot_comparative_maps(
        arrays, scenes, tmp_path / "comparative_maps.png"
    )
    assert output.exists()
    assert output.parent == tmp_path


def _write_kml(path: Path) -> Path:
    path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <Placemark>
      <ExtendedData><SchemaData>
        <SimpleData name="variants">V1</SimpleData>
      </SchemaData></ExtendedData>
      <Polygon><outerBoundaryIs><LinearRing>
        <coordinates>0,0 2,0 2,2 0,2 0,0</coordinates>
      </LinearRing></outerBoundaryIs></Polygon>
    </Placemark>
    <Placemark>
      <ExtendedData><SchemaData>
        <SimpleData name="variants">V2</SimpleData>
      </SchemaData></ExtendedData>
      <Polygon><outerBoundaryIs><LinearRing>
        <coordinates>2,0 4,0 4,2 2,2 2,0</coordinates>
      </LinearRing></outerBoundaryIs></Polygon>
    </Placemark>
  </Document>
</kml>
""",
        encoding="utf-8",
    )
    return path


def test_run_pipeline_end_to_end(tmp_path: Path) -> None:
    scene_id = "S2B_TEST"
    scene_dir = tmp_path / "sentinel2" / scene_id
    scene_dir.mkdir(parents=True)
    optical_transform = from_origin(0, 4, 1, 1)
    red = np.full((4, 4), 1000, dtype="uint16")
    nir = np.full((4, 4), 3000, dtype="uint16")
    scl = np.full((2, 2), 4, dtype="uint8")
    write_band(
        scene_dir / "B04.tif",
        red,
        optical_transform,
        scale=1 / 10000,
        offset=-0.1,
    )
    write_band(
        scene_dir / "B08.tif",
        nir,
        optical_transform,
        scale=1 / 10000,
        offset=-0.1,
    )
    write_band(
        scene_dir / "SCL.tif",
        scl,
        from_origin(0, 4, 2, 2),
        nodata=0,
    )

    selected_csv = tmp_path / "selected.csv"
    pd.DataFrame(
        [
            {
                "field_date": "2026-06-01",
                "acquisition_date": "2026-06-03",
                "acquisition_datetime": "2026-06-03T10:00:00+00:00",
                "signed_day_offset": 2,
                "scene_id": scene_id,
                "scene_cloud_cover": 10.0,
            }
        ]
    ).to_csv(selected_csv, index=False)

    kml_path = _write_kml(tmp_path / "polygons.kml")
    index_dir = tmp_path / "indices"
    table_dir = tmp_path / "tables"
    metadata_path = tmp_path / "metadata.json"

    summary, metadata = vi.run_pipeline(
        selected_csv=selected_csv,
        raster_dir=tmp_path / "sentinel2",
        index_dir=index_dir,
        table_dir=table_dir,
        metadata_path=metadata_path,
        figure_dir=tmp_path / "figures",
        kml_path=kml_path,
        field_dates=("2026-06-01", "2026-06-15"),
        write_figures=False,
    )

    assert len(list(index_dir.glob("*.tif"))) == 3
    assert summary.shape == (6, len(vi.SUMMARY_COLUMNS))
    assert set(summary["index"]) == set(vi.INDEX_NAMES)
    assert set(summary["variant"]) == {"V1", "V2"}
    assert (summary["polygon_pixels"] == 4).all()
    assert (summary["scl_valid_pixels"] == 4).all()
    assert summary["scl_valid_coverage"].eq(1.0).all()
    assert summary["provenance_status"].eq(vi.PROVENANCE_STATUS).all()

    ndvi_mean = summary.loc[summary["index"] == "NDVI", "mean"]
    assert np.allclose(ndvi_mean, 1.0)
    savi_mean = summary.loc[summary["index"] == "SAVI", "mean"]
    assert np.allclose(savi_mean, 3.0 / 7.0)
    msavi_mean = summary.loc[summary["index"] == "MSAVI2", "mean"]
    expected_msavi = (
        2.0 * 0.2 + 1.0 - np.sqrt((2.0 * 0.2 + 1.0) ** 2 - 8.0 * 0.2)
    ) / 2.0
    assert np.allclose(msavi_mean, expected_msavi)

    assert metadata_path.exists()
    assert metadata["unresolved_field_dates"] == ["2026-06-15"]
    assert metadata["savi_l"] == pytest.approx(0.5)
    assert metadata["reflectance"]["applied_exactly_once"] is True
    assert metadata["reflectance"]["negative_reflectance_clipped"] is False
    assert metadata["provenance_status"] == vi.PROVENANCE_STATUS
    assert len(metadata["scenes"]) == 1
    assert metadata["scenes"][0]["grid"]["resolution_m"] == 10.0
