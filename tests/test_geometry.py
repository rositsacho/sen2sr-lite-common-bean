"""Tests for the geometry module, using synthetic KML and optional real data."""

from pathlib import Path

import pytest

from src import geometry as geo

REAL_KML = Path("data/raw/bean variants v1_v2.kml")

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


def write_synthetic_kml(path: Path, *, shared_edge: bool = True) -> Path:
    """Write two adjacent quadrilaterals labelled V1 and V2."""
    v1 = [(0.100, 0.100), (0.101, 0.100), (0.101, 0.101), (0.100, 0.101), (0.100, 0.100)]
    if shared_edge:
        v2 = [
            (0.101, 0.100),
            (0.102, 0.100),
            (0.102, 0.101),
            (0.101, 0.101),
            (0.101, 0.100),
        ]
    else:
        v2 = [
            (0.200, 0.100),
            (0.201, 0.100),
            (0.201, 0.101),
            (0.200, 0.101),
            (0.200, 0.100),
        ]
    polygons = []
    for variant, ring in (("V1", v1), ("V2", v2)):
        text = " ".join(f"{lon},{lat},0" for lon, lat in ring)
        polygons.append(KML_TEMPLATE.format(variant=variant, coordinates=text))
    body = "\n".join(polygons)
    document = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n  <Document>\n'
        f"{body}\n  </Document>\n</kml>\n"
    )
    path.write_text(document, encoding="utf-8")
    return path


def test_parse_coordinates() -> None:
    result = geo.parse_coordinates("1.5,2.5,0 3.0,4.0,0")
    assert result == [(1.5, 2.5), (3.0, 4.0)]


def test_parse_coordinates_rejects_invalid_token() -> None:
    with pytest.raises(ValueError):
        geo.parse_coordinates("1.5")


def test_utm_epsg_from_lonlat() -> None:
    assert geo.utm_epsg_from_lonlat(0.1, 45.0) == 32631
    assert geo.utm_epsg_from_lonlat(0.1, -45.0) == 32731
    assert geo.utm_epsg_from_lonlat(180.0, 0.0) == 32660


def test_utm_epsg_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        geo.utm_epsg_from_lonlat(200.0, 0.0)


def test_is_ring_closed() -> None:
    assert geo.is_ring_closed([(0, 0), (1, 0), (1, 1), (0, 0)])
    assert not geo.is_ring_closed([(0, 0), (1, 0), (1, 1)])


def test_validate_coordinate_ranges() -> None:
    assert geo.validate_coordinate_ranges([(10.0, 20.0)]) == []
    assert len(geo.validate_coordinate_ranges([(200.0, 20.0)])) == 1


def test_geodesic_area_perimeter_positive() -> None:
    ring = [(0.0, 0.0), (0.001, 0.0), (0.001, 0.001), (0.0, 0.001), (0.0, 0.0)]
    area, perimeter = geo.geodesic_area_perimeter(ring)
    assert area > 0
    assert perimeter > 0


def test_equivalent_pixels() -> None:
    assert geo.equivalent_pixels(400.0, 10.0) == 4.0
    assert geo.equivalent_pixels(400.0, 2.5) == 64.0


def test_parse_kml_polygons_synthetic(tmp_path: Path) -> None:
    kml = write_synthetic_kml(tmp_path / "synthetic.kml")
    polygons = geo.parse_kml_polygons(kml)
    assert [polygon["variant"] for polygon in polygons] == ["V1", "V2"]
    assert all(polygon["coordinates"][0] == polygon["coordinates"][-1] for polygon in polygons)


def test_parse_kml_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        geo.parse_kml_polygons(tmp_path / "missing.kml")


def test_parse_kml_rejects_non_polygon_geometry(tmp_path: Path) -> None:
    kml = tmp_path / "point.kml"
    kml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark>'
        '<ExtendedData><SchemaData>'
        '<SimpleData name="variants">V1</SimpleData>'
        "</SchemaData></ExtendedData>"
        "<Point><coordinates>0.1,0.1,0</coordinates></Point>"
        "</Placemark></Document></kml>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not a Polygon"):
        geo.parse_kml_polygons(kml)


def test_analyze_geometry_synthetic(tmp_path: Path) -> None:
    kml = write_synthetic_kml(tmp_path / "synthetic.kml")
    records, checks = geo.analyze_geometry(kml, expected_utm_epsg=32631)
    assert len(records) == 2
    assert {record.variant for record in records} == {"V1", "V2"}
    error_failures = [
        check for check in checks if check.severity == "error" and not check.passed
    ]
    assert error_failures == []
    assert all(record.is_valid and record.is_closed for record in records)
    assert all(record.area_m2 > 0 for record in records)
    assert all(record.equivalent_pixels_10m > 0 for record in records)


def test_analyze_geometry_detects_no_shared_boundary(tmp_path: Path) -> None:
    kml = write_synthetic_kml(tmp_path / "separate.kml", shared_edge=False)
    _, checks = geo.analyze_geometry(kml, expected_utm_epsg=32631)
    shared = next(check for check in checks if check.name == "polygons_share_boundary")
    assert not shared.passed
    assert shared.severity == "warning"


def test_build_polygon_record_unclosed_ring() -> None:
    polygon = {
        "polygon_id": "polygon_1",
        "variant": "V1",
        "coordinates": [(0.0, 0.0), (0.001, 0.0), (0.001, 0.001)],
    }
    record, errors, _ = geo.build_polygon_record(polygon, expected_utm_epsg=32631)
    assert record.is_closed is False
    assert any("not closed" in message for message in errors)


def test_write_geometry_summary(tmp_path: Path) -> None:
    kml = write_synthetic_kml(tmp_path / "synthetic.kml")
    records, _ = geo.analyze_geometry(kml, expected_utm_epsg=32631)
    output = geo.write_geometry_summary(records, tmp_path / "summary.csv")
    assert output.exists()
    header = output.read_text(encoding="utf-8").splitlines()[0]
    assert "variant" in header
    assert "area_m2" in header


def test_plot_study_area_map(tmp_path: Path) -> None:
    kml = write_synthetic_kml(tmp_path / "synthetic.kml")
    output = geo.plot_study_area_map(
        kml, tmp_path / "map.png", epsg=32631
    )
    assert output.exists()
    assert output.stat().st_size > 0


@pytest.mark.skipif(not REAL_KML.exists(), reason="real KML not available")
def test_real_geometry_matches_expected_areas() -> None:
    records, checks = geo.analyze_geometry(REAL_KML)
    assert len(records) == 2
    error_failures = [
        check for check in checks if check.severity == "error" and not check.passed
    ]
    assert error_failures == []
    by_variant = {record.variant: record for record in records}
    assert by_variant["V1"].area_m2 == pytest.approx(677.1375, abs=0.5)
    assert by_variant["V2"].area_m2 == pytest.approx(640.0498, abs=0.5)
    total = sum(record.area_m2 for record in records)
    assert total == pytest.approx(1317.1873, abs=0.5)
