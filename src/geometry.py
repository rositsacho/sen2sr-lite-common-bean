"""Geometry parsing and validation for the experimental polygons.

The authoritative geometry is the private KML file in ``data/raw/``. This module:

* parses the KML locally (no network access),
* identifies polygons by their ``variants`` ExtendedData attribute,
* validates geometry type, ring closure, coordinate ranges and validity,
* computes WGS84 geodesic area and perimeter with :class:`pyproj.Geod`,
* transforms the geometry to WGS84 / UTM zone 35N (EPSG:32635) and compares
  projected against geodesic areas,
* computes equivalent pixel counts at 10 m, 20 m and 2.5 m,
* distinguishes the gross digitised area from a net cultivated area (the latter
  is not available and is never invented).

The exact coordinates are confidential. They are not written to public files and
the study-area figure uses relative coordinates only.
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from pyproj import Geod, Transformer
from shapely.geometry import Polygon

from .data_validation import Check

KML_NAMESPACE = "{http://www.opengis.net/kml/2.2}"
DEFAULT_KML = Path("data/raw/bean variants v1_v2.kml")
DEFAULT_OUTPUT_CSV = Path("data/processed/geometry_summary.csv")
DEFAULT_FIGURE = Path("figures/fig_study_area_map.png")

WGS84_EPSG = 4326
EXPECTED_UTM_EPSG = 32635
REPLICATIONS_PER_VARIANT = 4
PIXEL_RESOLUTIONS_M = (10.0, 20.0, 2.5)

EXPECTED_GROSS_AREAS_M2 = {"V1": 677.1375, "V2": 640.0498}
EXPECTED_TOTAL_AREA_M2 = 1317.1873
AREA_TOLERANCE_M2 = 0.5

GEOD = Geod(ellps="WGS84")


@dataclass
class PolygonRecord:
    polygon_id: str
    variant: str
    area_m2: float
    perimeter_m: float
    projected_area_m2: float
    projected_perimeter_m: float
    area_difference_m2: float
    area_difference_pct: float
    crs: str
    projected_crs: str
    geometry_type: str
    is_valid: bool
    is_closed: bool
    number_of_replications: int
    average_gross_replication_area_m2: float
    equivalent_pixels_10m: float
    equivalent_pixels_20m: float
    equivalent_pixels_2_5m: float


def parse_coordinates(text: str) -> list[tuple[float, float]]:
    """Parse a KML ``coordinates`` string into ``(lon, lat)`` tuples."""
    coordinates: list[tuple[float, float]] = []
    for token in text.split():
        parts = token.split(",")
        if len(parts) < 2:
            raise ValueError(f"Invalid coordinate token: {token!r}")
        lon = float(parts[0])
        lat = float(parts[1])
        coordinates.append((lon, lat))
    return coordinates


def parse_kml_polygons(kml_path: str | Path = DEFAULT_KML) -> list[dict[str, Any]]:
    """Parse polygons and their ``variants`` attributes from a KML file."""
    path = Path(kml_path)
    if not path.exists():
        raise FileNotFoundError(f"KML not found: {path}")
    root = ET.parse(path).getroot()
    polygons: list[dict[str, Any]] = []
    for index, placemark in enumerate(
        root.iter(KML_NAMESPACE + "Placemark"), start=1
    ):
        variant: str | None = None
        for simple_data in placemark.iter(KML_NAMESPACE + "SimpleData"):
            if simple_data.get("name") == "variants":
                variant = (simple_data.text or "").strip()
        polygon_element = placemark.find(KML_NAMESPACE + "Polygon")
        if polygon_element is None:
            geometry_tags = sorted(
                {
                    child.tag.replace(KML_NAMESPACE, "")
                    for child in placemark
                    if child.tag != KML_NAMESPACE + "ExtendedData"
                }
            )
            raise ValueError(
                f"Placemark {index} is not a Polygon (found {geometry_tags})"
            )
        coordinates_element = polygon_element.find(
            KML_NAMESPACE
            + "outerBoundaryIs/"
            + KML_NAMESPACE
            + "LinearRing/"
            + KML_NAMESPACE
            + "coordinates"
        )
        if coordinates_element is None or not coordinates_element.text:
            raise ValueError(f"Placemark {index} has no outer LinearRing coordinates")
        coordinates = parse_coordinates(coordinates_element.text)
        polygons.append(
            {
                "polygon_id": f"polygon_{index}",
                "variant": variant,
                "coordinates": coordinates,
            }
        )
    return polygons


def utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    """Return the UTM EPSG code for a longitude/latitude pair."""
    if not -180.0 <= lon <= 180.0 or not -90.0 <= lat <= 90.0:
        raise ValueError(f"Coordinates out of range: lon={lon}, lat={lat}")
    zone = int((lon + 180.0) / 6.0) + 1
    if lon == 180.0:
        zone = 60
    return (32600 if lat >= 0 else 32700) + zone


def is_ring_closed(coordinates: list[tuple[float, float]]) -> bool:
    """Return ``True`` if the first and last vertices coincide."""
    if len(coordinates) < 2:
        return False
    return coordinates[0] == coordinates[-1]


def validate_coordinate_ranges(
    coordinates: Iterable[tuple[float, float]],
) -> list[str]:
    """Return a list of coordinate-range problems."""
    issues: list[str] = []
    for lon, lat in coordinates:
        if not -180.0 <= lon <= 180.0:
            issues.append(f"Longitude out of range: {lon}")
        if not -90.0 <= lat <= 90.0:
            issues.append(f"Latitude out of range: {lat}")
    return issues


def geodesic_area_perimeter(coordinates: list[tuple[float, float]]) -> tuple[float, float]:
    """Return WGS84 geodesic area (m²) and perimeter (m) for a ring."""
    polygon = Polygon(coordinates)
    area, perimeter = GEOD.geometry_area_perimeter(polygon)
    return abs(area), abs(perimeter)


def project_ring(
    coordinates: list[tuple[float, float]], epsg: int = EXPECTED_UTM_EPSG
) -> Polygon:
    """Project a lon/lat ring to a metric CRS and return a shapely polygon."""
    transformer = Transformer.from_crs(
        f"EPSG:{WGS84_EPSG}", f"EPSG:{epsg}", always_xy=True
    )
    lons, lats = zip(*coordinates)
    xs, ys = transformer.transform(lons, lats)
    return Polygon(list(zip(xs, ys)))


def equivalent_pixels(area_m2: float, resolution_m: float) -> float:
    """Return the equivalent number of pixels for a given resolution."""
    return area_m2 / (resolution_m * resolution_m)


def build_polygon_record(
    polygon: dict[str, Any], expected_utm_epsg: int = EXPECTED_UTM_EPSG
) -> tuple[PolygonRecord, list[str], list[str]]:
    """Build a record for one polygon and return errors and warnings."""
    coordinates = polygon["coordinates"]
    variant = polygon["variant"]
    errors: list[str] = []
    warnings: list[str] = []

    if not is_ring_closed(coordinates):
        errors.append(f"{variant}: ring is not closed")
    errors.extend(validate_coordinate_ranges(coordinates))

    shapely_polygon = Polygon(coordinates)
    if not shapely_polygon.is_valid:
        errors.append(f"{variant}: invalid polygon geometry")

    area_m2, perimeter_m = geodesic_area_perimeter(coordinates)
    if area_m2 <= 0:
        errors.append(f"{variant}: non-positive geodesic area")

    centroid = shapely_polygon.centroid
    actual_utm_epsg = utm_epsg_from_lonlat(centroid.x, centroid.y)
    if actual_utm_epsg != expected_utm_epsg:
        warnings.append(
            f"{variant}: computed UTM EPSG {actual_utm_epsg} differs from "
            f"expected {expected_utm_epsg}"
        )

    projected_polygon = project_ring(coordinates, expected_utm_epsg)
    projected_area = abs(projected_polygon.area)
    projected_perimeter = projected_polygon.length
    difference = projected_area - area_m2
    difference_pct = 0.0 if area_m2 == 0 else 100.0 * difference / area_m2
    if abs(difference_pct) > 1.0:
        warnings.append(
            f"{variant}: projected vs geodesic area differs by "
            f"{difference_pct:.3f}%"
        )

    record = PolygonRecord(
        polygon_id=polygon["polygon_id"],
        variant=variant,
        area_m2=round(area_m2, 6),
        perimeter_m=round(perimeter_m, 6),
        projected_area_m2=round(projected_area, 6),
        projected_perimeter_m=round(projected_perimeter, 6),
        area_difference_m2=round(difference, 6),
        area_difference_pct=round(difference_pct, 6),
        crs=f"EPSG:{WGS84_EPSG}",
        projected_crs=f"EPSG:{expected_utm_epsg}",
        geometry_type=shapely_polygon.geom_type,
        is_valid=bool(shapely_polygon.is_valid),
        is_closed=is_ring_closed(coordinates),
        number_of_replications=REPLICATIONS_PER_VARIANT,
        average_gross_replication_area_m2=round(
            area_m2 / REPLICATIONS_PER_VARIANT, 6
        ),
        equivalent_pixels_10m=round(equivalent_pixels(area_m2, 10.0), 6),
        equivalent_pixels_20m=round(equivalent_pixels(area_m2, 20.0), 6),
        equivalent_pixels_2_5m=round(equivalent_pixels(area_m2, 2.5), 6),
    )
    return record, errors, warnings


def analyze_geometry(
    kml_path: str | Path = DEFAULT_KML,
    expected_utm_epsg: int = EXPECTED_UTM_EPSG,
) -> tuple[list[PolygonRecord], list[Check]]:
    """Parse, validate and summarise the experimental polygons."""
    polygons = parse_kml_polygons(kml_path)
    checks: list[Check] = []

    def add(name: str, passed: bool, detail: str = "", severity: str = "error") -> None:
        checks.append(Check(name, passed, detail, severity))

    add("polygon_count", len(polygons) == 2, f"got {len(polygons)}")

    variants = [p["variant"] for p in polygons]
    add(
        "variant_labels_present",
        all(v in {"V1", "V2"} for v in variants),
        f"got {variants}",
    )
    add(
        "variant_labels_unique",
        len(set(variants)) == len(variants),
        f"got {variants}",
    )

    records: list[PolygonRecord] = []
    for polygon in polygons:
        record, errors, warnings = build_polygon_record(polygon, expected_utm_epsg)
        records.append(record)
        for index, message in enumerate(errors):
            add(f"{record.variant}_geometry_error_{index + 1}", False, message)
        for index, message in enumerate(warnings):
            add(
                f"{record.variant}_geometry_warning_{index + 1}",
                False,
                message,
                severity="warning",
            )

    if len(records) == 2:
        projected = [
            project_ring(p["coordinates"], expected_utm_epsg) for p in polygons
        ]
        overlap_area = projected[0].intersection(projected[1]).area
        shared_length = projected[0].intersection(projected[1]).length
        add(
            "polygons_do_not_overlap",
            overlap_area < 1e-6,
            f"overlap area = {overlap_area:.6f} m2",
        )
        add(
            "polygons_share_boundary",
            shared_length > 0.0,
            f"shared boundary = {shared_length:.3f} m",
            severity="warning",
        )

    total_area = sum(record.area_m2 for record in records)
    add(
        "total_area_matches_expected",
        abs(total_area - EXPECTED_TOTAL_AREA_M2) <= AREA_TOLERANCE_M2,
        f"computed {total_area:.4f} m2 vs expected {EXPECTED_TOTAL_AREA_M2:.4f} m2",
        severity="warning",
    )
    for record in records:
        expected = EXPECTED_GROSS_AREAS_M2.get(record.variant)
        if expected is not None:
            add(
                f"{record.variant}_area_matches_expected",
                abs(record.area_m2 - expected) <= AREA_TOLERANCE_M2,
                f"computed {record.area_m2:.4f} m2 vs expected {expected:.4f} m2",
                severity="warning",
            )

    return records, checks


def write_geometry_summary(
    records: list[PolygonRecord], output_path: str | Path = DEFAULT_OUTPUT_CSV
) -> Path:
    """Write the geometry summary table as CSV."""
    import pandas as pd

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([asdict(record) for record in records])
    frame.to_csv(path, index=False, encoding="utf-8")
    return path


def plot_study_area_map(
    kml_path: str | Path = DEFAULT_KML,
    output_path: str | Path = DEFAULT_FIGURE,
    epsg: int = EXPECTED_UTM_EPSG,
) -> Path:
    """Plot the two polygons in relative UTM coordinates (location withheld)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    polygons = parse_kml_polygons(kml_path)
    projected = {
        polygon["variant"]: project_ring(polygon["coordinates"], epsg)
        for polygon in polygons
    }
    all_x = [x for poly in projected.values() for x, _ in poly.exterior.coords]
    all_y = [y for poly in projected.values() for _, y in poly.exterior.coords]
    x_min, y_min = min(all_x), min(all_y)

    colors = {"V1": "#1f77b4", "V2": "#ff7f0e"}
    figure, axis = plt.subplots(figsize=(7, 6))
    for variant, polygon in projected.items():
        xs = [x - x_min for x, _ in polygon.exterior.coords]
        ys = [y - y_min for _, y in polygon.exterior.coords]
        axis.fill(
            xs,
            ys,
            alpha=0.35,
            color=colors.get(variant, "gray"),
            edgecolor=colors.get(variant, "gray"),
            linewidth=1.5,
            label=variant,
        )
        centroid = polygon.centroid
        axis.text(
            centroid.x - x_min,
            centroid.y - y_min,
            variant,
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
        )
    axis.set_xlabel("Relative Easting (m, UTM 35N)")
    axis.set_ylabel("Relative Northing (m, UTM 35N)")
    axis.set_title("Experimental polygons (V1 and V2)")
    axis.set_aspect("equal")
    axis.legend(loc="best")
    axis.text(
        0.01,
        0.01,
        "Absolute coordinates withheld; axes are relative.",
        transform=axis.transAxes,
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return path


def format_checks(checks: Iterable[Check]) -> str:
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kml", default=str(DEFAULT_KML))
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT_CSV))
    parser.add_argument("--figure", default=str(DEFAULT_FIGURE))
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)

    records, checks = analyze_geometry(args.kml)
    print(format_checks(checks))
    for record in records:
        print(
            f"{record.variant}: area={record.area_m2:.4f} m2, "
            f"perimeter={record.perimeter_m:.4f} m, "
            f"projected_area={record.projected_area_m2:.4f} m2 "
            f"({record.area_difference_pct:+.4f}%)"
        )
    if any(check.severity == "error" and not check.passed for check in checks):
        print("ERROR: geometry validation failed; outputs were not written.")
        return 1
    path = write_geometry_summary(records, args.output_csv)
    print(f"Wrote geometry summary: {path}")
    if not args.no_figure:
        figure_path = plot_study_area_map(args.kml, args.figure)
        print(f"Wrote study-area figure: {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
