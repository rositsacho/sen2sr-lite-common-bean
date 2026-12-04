"""Tests for Sentinel-2 acquisition using mocked STAC and synthetic rasters."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from src import satellite_acquisition as sa

KML_TEMPLATE = """<Placemark>
  <ExtendedData>
    <SchemaData schemaUrl="#schema">
      <SimpleData name="variants">{variant}</SimpleData>
    </SchemaData>
  </ExtendedData>
  <Polygon>
    <outerBoundaryIs>
      <LinearRing>
        <coordinates>{coordinates}</coordinates>
      </LinearRing>
    </outerBoundaryIs>
  </Polygon>
</Placemark>"""


def write_synthetic_kml(path: Path) -> Path:
    rings = {
        "V1": [(0.100, 0.100), (0.101, 0.100), (0.101, 0.101), (0.100, 0.101), (0.100, 0.100)],
        "V2": [(0.101, 0.100), (0.102, 0.100), (0.102, 0.101), (0.101, 0.101), (0.101, 0.100)],
    }
    placemarks = []
    for variant, ring in rings.items():
        text = " ".join(f"{lon},{lat},0" for lon, lat in ring)
        placemarks.append(KML_TEMPLATE.format(variant=variant, coordinates=text))
    document = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n  <Document>\n'
        + "\n".join(placemarks)
        + "\n  </Document>\n</kml>\n"
    )
    path.write_text(document, encoding="utf-8")
    return path


def make_item(
    scene_id: str,
    datetime_value: str,
    cloud: float = 10.0,
    *,
    include_scl: bool = True,
    include_nir: bool = True,
    raster_bands: list[dict] | None = None,
    href_template: str = "https://example.com/{band}.tif",
) -> dict:
    assets = {}
    for band, asset_key in sa.BAND_ASSETS.items():
        if band == "SCL" and not include_scl:
            continue
        if band == "B08" and not include_nir:
            continue
        asset = {"href": href_template.format(band=band)}
        if raster_bands is not None:
            asset["raster:bands"] = raster_bands
        assets[asset_key] = asset
    return {
        "id": scene_id,
        "properties": {
            "datetime": datetime_value,
            "eo:cloud_cover": cloud,
            "platform": "sentinel-2a",
            "grid:code": "MGRS-X",
            "proj:epsg": 32635,
        },
        "assets": assets,
    }


class FakeSearch:
    def __init__(self, items):
        self._items = list(items)

    def items(self):
        return iter(self._items)


class FakeClient:
    def __init__(self, items):
        self.items = list(items)
        self.calls: list[dict] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        result = self.items
        datetime_range = kwargs.get("datetime")
        if datetime_range:
            start_text, end_text = datetime_range.split("/")
            start = sa.parse_datetime(start_text)
            end = sa.parse_datetime(end_text)
            result = [
                item
                for item in result
                if start
                <= sa.parse_datetime(item["properties"]["datetime"])
                <= end
            ]
        return FakeSearch(result)


def write_band_raster(
    path: Path,
    value: int,
    *,
    crs: str = "EPSG:4326",
    transform=None,
    shape: tuple[int, int] = (20, 20),
    nodata: int = 0,
) -> Path:
    if transform is None:
        transform = from_origin(0.1, 0.12, 0.001, 0.001)
    data = np.full(shape, value, dtype="uint16")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=shape[0],
        width=shape[1],
        count=1,
        dtype="uint16",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as destination:
        destination.write(data, 1)
    return path


def test_geometry_area_m2_is_geodesic() -> None:
    polygon = Polygon(
        [(0.100, 0.100), (0.102, 0.100), (0.102, 0.101), (0.100, 0.101)]
    )
    area = sa.geometry_area_m2(polygon)
    assert area > 10_000


def test_parse_datetime_handles_z_and_naive() -> None:
    parsed = sa.parse_datetime("2026-06-01T10:00:00Z")
    assert parsed.isoformat() == "2026-06-01T10:00:00+00:00"
    naive = sa.parse_datetime("2026-06-01T10:00:00")
    assert naive.tzinfo is not None


def test_cloud_threshold_is_strict() -> None:
    assert sa.is_cloud_acceptable(29.99) is True
    assert sa.is_cloud_acceptable(30.0) is False
    assert sa.is_cloud_acceptable(30.01) is False
    assert sa.is_cloud_acceptable(None) is False
    assert sa.is_cloud_acceptable("not-a-number") is False


def test_extract_candidate_normalises_fields() -> None:
    item = make_item("scene-1", "2026-06-03T10:00:00Z", cloud=12.5)
    candidate = sa.extract_candidate(item, "2026-06-01")
    assert candidate["scene_id"] == "scene-1"
    assert candidate["acquisition_date"] == "2026-06-03"
    assert candidate["signed_day_offset"] == 2
    assert candidate["scene_cloud_cover"] == 12.5
    assert candidate["has_required_assets"] is True
    assert set(candidate["asset_hrefs"]) == set(sa.BAND_ASSETS)


def test_extract_candidate_missing_band() -> None:
    item = make_item("scene-1", "2026-06-01T10:00:00Z", include_nir=False)
    candidate = sa.extract_candidate(item, "2026-06-01")
    assert candidate["has_required_assets"] is False
    assert "B08" not in candidate["asset_hrefs"]


def test_extract_candidate_raster_metadata() -> None:
    item = make_item(
        "scene-1",
        "2026-06-01T10:00:00Z",
        raster_bands=[{"scale": 0.0001, "offset": -0.1}],
    )
    candidate = sa.extract_candidate(item, "2026-06-01")
    assert candidate["asset_raster_meta"]["B04"]["scale"] == pytest.approx(0.0001)
    assert candidate["asset_raster_meta"]["B04"]["offset"] == pytest.approx(-0.1)


def test_search_candidates_uses_primary_window() -> None:
    client = FakeClient([make_item("scene-1", "2026-06-01T10:00:00Z")])
    candidates, windows = sa.search_candidates(
        client, {"type": "Polygon"}, ["2026-06-01"], primary_window=2, fallback_window=3
    )
    assert len(candidates) == 1
    assert windows["2026-06-01"] == 2
    assert candidates[0]["window_days_used"] == 2


def test_search_candidates_falls_back_to_three_days() -> None:
    client = FakeClient([make_item("scene-1", "2026-06-04T10:00:00Z")])
    candidates, windows = sa.search_candidates(
        client, {"type": "Polygon"}, ["2026-06-01"], primary_window=2, fallback_window=3
    )
    assert len(candidates) == 1
    assert windows["2026-06-01"] == 3
    assert candidates[0]["signed_day_offset"] == 3
    assert len(client.calls) == 2


def test_search_candidates_rejects_scene_cloud_at_limit() -> None:
    client = FakeClient([make_item("scene-1", "2026-06-01T10:00:00Z", cloud=30.0)])
    candidates, _ = sa.search_candidates(
        client, {"type": "Polygon"}, ["2026-06-01"], primary_window=2, fallback_window=3
    )
    assert candidates == []


def test_mark_duplicates_across_field_dates() -> None:
    first = sa.extract_candidate(
        make_item("scene-1", "2026-06-01T10:00:00Z"), "2026-06-01"
    )
    second = sa.extract_candidate(
        make_item("scene-1", "2026-06-01T10:00:00Z"), "2026-06-06"
    )
    marked = sa.mark_duplicates([first, second])
    assert marked[0]["is_duplicate"] is False
    assert marked[1]["is_duplicate"] is True
    assert marked[1]["duplicate_of"] is not None


def test_candidates_to_frame_columns() -> None:
    candidate = sa.extract_candidate(
        make_item("scene-1", "2026-06-01T10:00:00Z"), "2026-06-01"
    )
    frame = sa.candidates_to_frame([candidate])
    assert list(frame.columns) == sa.CANDIDATE_COLUMNS
    assert frame.iloc[0]["available_bands"] == "B02,B03,B04,B08,SCL"


def test_assign_quality_ranks_by_local_coverage() -> None:
    first = sa.extract_candidate(
        make_item("scene-a", "2026-06-01T10:00:00Z"), "2026-06-01"
    )
    second = sa.extract_candidate(
        make_item("scene-b", "2026-06-02T10:00:00Z"), "2026-06-01"
    )
    quality = sa.assign_quality(
        [first, second],
        {
            "scene-a": {"V1": 0.85, "V2": 0.85},
            "scene-b": {"V1": 0.95, "V2": 0.95},
        },
        threshold=0.8,
    )
    selected = quality[quality["selected"]]
    assert selected["scene_id"].tolist() == ["scene-b"]


def test_read_and_write_band_window(tmp_path: Path) -> None:
    source = write_band_raster(tmp_path / "red.tif", 5000)
    data, profile, metadata = sa.read_band_window(
        source, (0.100, 0.100, 0.102, 0.102), 0.0, "B04"
    )
    assert data.shape[0] > 0 and data.shape[1] > 0
    assert metadata["crs"] == "EPSG:4326"
    assert metadata["native_resolution_m"] == 10

    output = sa.write_band(
        data,
        profile,
        tmp_path / "out.tif",
        "B04",
        "scene-1",
        "2026-06-01T10:00:00+00:00",
        0.0001,
        0.0,
        "test-provider",
    )
    with rasterio.open(output) as written:
        assert written.crs.to_string() == "EPSG:4326"
        assert written.scales[0] == pytest.approx(0.0001)
        assert written.tags()["scene_id"] == "scene-1"


def test_download_candidate_writes_requested_bands(tmp_path: Path) -> None:
    files = {
        key: write_band_raster(
            tmp_path / f"{key}.tif", 4 if key == "scl" else 1000
        )
        for key in ("blue", "green", "red", "nir", "scl")
    }
    item = {
        "id": "scene-1",
        "properties": {
            "datetime": "2026-06-01T10:00:00Z",
            "eo:cloud_cover": 5.0,
        },
        "assets": {key: {"href": str(path)} for key, path in files.items()},
    }
    candidate = sa.extract_candidate(item, "2026-06-01")
    paths, metadata = sa.download_candidate(
        candidate,
        (0.100, 0.100, 0.102, 0.102),
        tmp_path / "out",
        bands=["B04", "SCL"],
        context_px=0,
    )
    assert len(paths) == 2
    assert (tmp_path / "out" / "scene-1" / "B04.tif").exists()
    assert metadata["B04"]["scale"] == pytest.approx(0.0001)
    assert metadata["SCL"]["native_resolution_m"] == 20


def test_metadata_json_has_no_coordinates(tmp_path: Path) -> None:
    metadata = {
        "geometry": {
            "fingerprint_sha256": "abc",
            "gross_area_m2": 1.0,
            "crs": "EPSG:4326",
            "coordinates_withheld": True,
        }
    }
    output = sa.write_metadata_json(metadata, tmp_path / "meta.json")
    text = output.read_text(encoding="utf-8")
    parsed = json.loads(text)
    assert parsed["geometry"]["coordinates_withheld"] is True
    assert "bounds" not in parsed["geometry"]
    assert "0.100" not in text


def test_plot_acquisition_timeline(tmp_path: Path) -> None:
    candidates = pd.DataFrame(
        [
            {
                "scene_id": "scene-a",
                "field_date": "2026-06-01",
                "acquisition_date": "2026-06-01",
                "signed_day_offset": 0,
                "scene_cloud_cover": 5.0,
            },
            {
                "scene_id": "scene-b",
                "field_date": "2026-06-01",
                "acquisition_date": "2026-06-03",
                "signed_day_offset": 2,
                "scene_cloud_cover": 15.0,
            },
        ]
    )
    quality = pd.DataFrame(
        [
            {
                "scene_id": "scene-a",
                "field_date": "2026-06-01",
                "min_valid_coverage": 0.85,
                "selected": False,
                "rank": 2.0,
            },
            {
                "scene_id": "scene-b",
                "field_date": "2026-06-01",
                "min_valid_coverage": 0.95,
                "selected": True,
                "rank": 1.0,
            },
        ]
    )
    output = sa.plot_acquisition_timeline(
        candidates, quality, tmp_path / "timeline.png"
    )
    assert output.exists()
    assert output.stat().st_size > 0


def test_run_pipeline_end_to_end_with_fake_client(tmp_path: Path) -> None:
    kml = write_synthetic_kml(tmp_path / "synthetic.kml")
    raster_files = {
        key: write_band_raster(
            tmp_path / f"{key}.tif", 4 if key == "scl" else 1000
        )
        for key in ("blue", "green", "red", "nir", "scl")
    }

    def local_item(scene_id: str, datetime_value: str) -> dict:
        return {
            "id": scene_id,
            "properties": {
                "datetime": datetime_value,
                "eo:cloud_cover": 5.0,
                "platform": "sentinel-2a",
                "grid:code": "MGRS-X",
                "proj:epsg": 32635,
            },
            "assets": {key: {"href": str(path)} for key, path in raster_files.items()},
        }

    client = FakeClient(
        [
            local_item("scene-a", "2026-06-01T10:00:00Z"),
            local_item("scene-b", "2026-06-06T10:00:00Z"),
        ]
    )

    quality, metadata = sa.run_pipeline(
        kml_path=kml,
        client=client,
        field_dates=["2026-06-01", "2026-06-06"],
        raster_dir=tmp_path / "rasters",
        table_dir=tmp_path / "tables",
        metadata_path=tmp_path / "metadata.json",
        figure_path=tmp_path / "timeline.png",
        context_px=0,
        download=True,
    )

    assert quality[quality["selected"]]["scene_id"].tolist() == [
        "scene-a",
        "scene-b",
    ]
    assert (tmp_path / "tables" / "satellite_candidates.csv").exists()
    selected_csv = pd.read_csv(tmp_path / "tables" / "selected_acquisitions.csv")
    assert len(selected_csv) == 2
    assert selected_csv["selected"].all()
    assert (tmp_path / "tables" / "satellite_quality_summary.csv").exists()
    assert (tmp_path / "metadata.json").exists()
    assert (tmp_path / "timeline.png").exists()
    assert (tmp_path / "rasters" / "scene-a" / "SCL.tif").exists()
    assert (tmp_path / "rasters" / "scene-a" / "B04.tif").exists()

    assert metadata["candidate_count"] == 2
    assert metadata["selected_count"] == 2
    assert metadata["unresolved_field_dates"] == []
    assert metadata["geometry"]["gross_area_m2"] > 0
    assert set(metadata["geometry"]) == {
        "fingerprint_sha256",
        "gross_area_m2",
        "crs",
        "coordinates_withheld",
    }
    text = (tmp_path / "metadata.json").read_text(encoding="utf-8")
    assert "0.100" not in text
