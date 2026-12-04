"""Synthetic unit tests for the Phase 6 mathematical analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import sympy as sp
from rasterio.transform import from_origin

from src import mathematical_analysis as ma


def test_symbolic_ndvi_derivatives() -> None:
    model = ma.build_symbolic_model()
    red = model["symbols"]["red"]
    nir = model["symbols"]["nir"]
    derivatives = ma.symbolic_derivatives()
    expected_red = -2 * nir / (nir + red) ** 2
    expected_nir = 2 * red / (nir + red) ** 2
    assert sp.simplify(derivatives["NDVI"]["red"] - expected_red) == 0
    assert sp.simplify(derivatives["NDVI"]["nir"] - expected_nir) == 0


def test_symbolic_savi_derivatives_including_l() -> None:
    model = ma.build_symbolic_model()
    red = model["symbols"]["red"]
    nir = model["symbols"]["nir"]
    L = model["symbols"]["L"]
    denominator = nir + red + L
    derivatives = ma.symbolic_derivatives()
    expected_red = -(1 + L) * (2 * nir + L) / denominator**2
    expected_nir = (1 + L) * (2 * red + L) / denominator**2
    expected_l = (nir - red) * (nir + red - 1) / denominator**2
    assert sp.simplify(derivatives["SAVI"]["red"] - expected_red) == 0
    assert sp.simplify(derivatives["SAVI"]["nir"] - expected_nir) == 0
    assert sp.simplify(derivatives["SAVI"]["L"] - expected_l) == 0


def test_symbolic_msavi2_derivatives() -> None:
    model = ma.build_symbolic_model()
    red = model["symbols"]["red"]
    nir = model["symbols"]["nir"]
    radicand = (2 * nir + 1) ** 2 - 8 * (nir - red)
    derivatives = ma.symbolic_derivatives()
    expected_red = -2 / sp.sqrt(radicand)
    expected_nir = 1 - (2 * nir - 1) / sp.sqrt(radicand)
    assert sp.simplify(derivatives["MSAVI2"]["red"] - expected_red) == 0
    assert sp.simplify(derivatives["MSAVI2"]["nir"] - expected_nir) == 0


def test_numeric_indices_known_values() -> None:
    assert float(ma.numeric_index("NDVI", 0.2, 0.4)) == pytest.approx(
        1.0 / 3.0
    )
    assert float(ma.numeric_index("SAVI", 0.2, 0.4, 0.5)) == pytest.approx(
        0.3 / 1.1
    )
    radicand = (2 * 0.5 + 1) ** 2 - 8 * (0.5 - 0.1)
    expected = (2 * 0.5 + 1 - np.sqrt(radicand)) / 2
    assert float(ma.numeric_index("MSAVI2", 0.1, 0.5)) == pytest.approx(
        expected
    )


def test_numeric_indices_safeguards() -> None:
    assert np.isnan(ma.numeric_index("NDVI", 0.0, 0.0))
    assert np.isnan(ma.numeric_index("SAVI", 0.2, -0.7, 0.5))
    assert np.isnan(ma.numeric_index("MSAVI2", -1.0, 0.0))


def test_gradient_vector_and_magnitude() -> None:
    gradient = ma.gradient("NDVI", 0.2, 0.4)
    assert gradient.shape == (2,)
    assert gradient[0] == pytest.approx(-2 * 0.4 / 0.6**2)
    assert gradient[1] == pytest.approx(2 * 0.2 / 0.6**2)
    magnitude = ma.gradient_magnitude("NDVI", 0.2, 0.4)
    assert magnitude == pytest.approx(
        np.hypot(gradient[0], gradient[1])
    )


def test_derivative_verification_passes() -> None:
    table = ma.derivative_verification_table()
    assert table["passed_1e_5"].all()
    assert table["max_abs_error"].max() < 1e-5
    assert set(table["variable"]) == {"red", "nir", "L"}
    savi_l_row = table[
        (table["index"] == "SAVI") & (table["variable"] == "L")
    ]
    assert len(savi_l_row) == 1
    assert savi_l_row.iloc[0]["max_abs_error"] < 1e-5


def test_taylor_exact_at_zero_perturbation() -> None:
    result = ma.taylor_approximation("NDVI", 0.12, 0.35, 0.0, 0.0)
    assert result["absolute_error"] == pytest.approx(0.0)
    assert result["taylor"] == pytest.approx(result["base"])


def test_taylor_error_small_for_small_perturbation_and_grows() -> None:
    small = ma.taylor_approximation("NDVI", 0.12, 0.35, 1e-4, 0.0)
    larger = ma.taylor_approximation("NDVI", 0.12, 0.35, 0.05, 0.0)
    assert small["absolute_error"] < 1e-6
    assert larger["absolute_error"] > small["absolute_error"]


def test_taylor_experiment_table_shape_and_provenance() -> None:
    table = ma.taylor_experiment_table()
    expected_rows = (
        len(ma.INDEX_NAMES)
        * len(ma.TAYLOR_DIRECTIONS)
        * len(ma.TAYLOR_DELTAS)
    )
    assert len(table) == expected_rows
    assert set(table["provenance"]) == {ma.SYNTHETIC_PROVENANCE}
    assert (table["absolute_error"] >= 0).all()


def test_mixed_reflectance_endpoints() -> None:
    alpha = np.array([0.0, 0.5, 1.0])
    red, nir = ma.mixed_reflectance(
        alpha, ma.VEGETATION_REFLECTANCE, ma.SOIL_SCENARIOS["Bright dry soil"]
    )
    soil = ma.SOIL_SCENARIOS["Bright dry soil"]
    vegetation = ma.VEGETATION_REFLECTANCE
    assert red[0] == pytest.approx(soil["red"])
    assert nir[0] == pytest.approx(soil["nir"])
    assert red[2] == pytest.approx(vegetation["red"])
    assert nir[2] == pytest.approx(vegetation["nir"])
    assert red[1] == pytest.approx(
        (soil["red"] + vegetation["red"]) / 2
    )


def test_mixed_pixel_experiment_endpoints_and_shape() -> None:
    table = ma.mixed_pixel_experiment()
    expected_rows = (
        len(ma.ALPHA_VALUES) * len(ma.SOIL_SCENARIOS) * len(ma.INDEX_NAMES)
    )
    assert len(table) == expected_rows
    assert set(table["provenance"]) == {ma.SYNTHETIC_PROVENANCE}
    for scenario, soil in ma.SOIL_SCENARIOS.items():
        for name in ma.INDEX_NAMES:
            subset = table[
                (table["soil_scenario"] == scenario)
                & (table["index"] == name)
            ].sort_values("alpha")
            expected_soil = float(ma.numeric_index(name, soil["red"], soil["nir"]))
            expected_vegetation = float(ma.numeric_index(name, ma.VEGETATION_REFLECTANCE["red"], ma.VEGETATION_REFLECTANCE["nir"]))
            assert subset.iloc[0]["index_value"] == pytest.approx(
                expected_soil
            )
            assert subset.iloc[-1]["index_value"] == pytest.approx(
                expected_vegetation
            )


def test_mixed_pixel_sensitivity_summary() -> None:
    table = ma.mixed_pixel_experiment()
    alpha_table = ma.mixed_pixel_alpha_sensitivity(table)
    summary = ma.mixed_pixel_sensitivity_summary(table, alpha_table)
    assert len(summary) == len(ma.INDEX_NAMES)
    assert (summary["mean_soil_scenario_range"] >= 0).all()
    assert (summary["max_soil_scenario_range"] >= 0).all()
    assert np.isfinite(summary["relative_soil_sensitivity"]).all()


def _temporal_frame() -> pd.DataFrame:
    acquisition_dates = [
        "2026-06-03",
        "2026-06-06",
        "2026-06-10",
        "2026-06-21",
        "2026-06-28",
    ]
    field_dates = [
        "2026-06-01",
        "2026-06-06",
        "2026-06-10",
        "2026-06-22",
        "2026-06-27",
    ]
    values = [0.20, 0.30, 0.40, 0.50, 0.60]
    return pd.DataFrame(
        [
            {
                "field_date": field_date,
                "acquisition_date": acquisition_date,
                "variant": "V1",
                "index": "NDVI",
                "area_weighted_mean": value,
                "mean": value,
                "n_valid_pixels": 4,
                "provenance_status": "unconfirmed",
            }
            for field_date, acquisition_date, value in zip(
                field_dates, acquisition_dates, values
            )
        ]
    )


def test_temporal_changes_use_true_acquisition_intervals() -> None:
    series = ma.load_temporal_series_from_frame(_temporal_frame())
    changes = ma.temporal_changes(series)
    assert changes["delta_days"].tolist() == [3, 4, 11, 7]
    assert changes["delta_index"].tolist() == pytest.approx(
        [0.10, 0.10, 0.10, 0.10]
    )
    assert changes["rate_per_day"].tolist() == pytest.approx(
        [0.10 / 3, 0.10 / 4, 0.10 / 11, 0.10 / 7]
    )


def test_temporal_gap_is_preserved() -> None:
    gaps = ma.temporal_gap_table()
    assert len(gaps) == 1
    assert gaps.iloc[0]["field_date"] == "2026-06-15"
    assert gaps.iloc[0]["status"] == "unresolved"
    assert "no interpolation" in gaps.iloc[0]["action"].lower()


def test_temporal_regression_exact_linear() -> None:
    frame = _temporal_frame()
    frame["area_weighted_mean"] = 2.0 + 0.1 * np.array(
        [0, 3, 7, 18, 25], dtype="float64"
    )
    series = ma.load_temporal_series_from_frame(frame)
    regression, residuals = ma.temporal_regression(series)
    row = regression.iloc[0]
    assert row["slope_per_day"] == pytest.approx(0.1)
    assert row["intercept"] == pytest.approx(2.0)
    assert row["r_squared"] == pytest.approx(1.0)
    assert row["rmse"] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(residuals["residual"], 0.0, atol=1e-12)
    assert "Five satellite dates" in row["limitation"]


def test_aggregate_pixels_fractional_weights() -> None:
    red = np.array([[0.1, 0.2], [0.3, 0.4]])
    nir = np.array([[0.5, 0.6], [0.7, 0.8]])
    weights = [
        (0, 0, 1.0),
        (0, 1, 1.0),
        (1, 0, 1.0),
        (1, 1, 1.0),
    ]
    valid = np.ones((2, 2), dtype=bool)
    result = ma.aggregate_pixels("NDVI", red, nir, weights, valid)
    assert result["fractional_weight_sum"] == pytest.approx(4.0)
    assert result["n_pixels_used"] == 4
    assert result["mean_red_reflectance"] == pytest.approx(0.25)
    assert result["mean_nir_reflectance"] == pytest.approx(0.65)
    expected_index_of_mean = (0.65 - 0.25) / (0.65 + 0.25)
    assert result["index_of_mean_reflectance"] == pytest.approx(
        expected_index_of_mean
    )
    expected_mean_of_indices = np.mean(
        [
            (0.5 - 0.1) / (0.5 + 0.1),
            (0.6 - 0.2) / (0.6 + 0.2),
            (0.7 - 0.3) / (0.7 + 0.3),
            (0.8 - 0.4) / (0.8 + 0.4),
        ]
    )
    assert result["mean_of_pixel_indices"] == pytest.approx(
        expected_mean_of_indices
    )
    assert result["difference"] > 0


def test_aggregate_pixels_partial_overlap_and_empty() -> None:
    red = np.array([[0.1]])
    nir = np.array([[0.5]])
    partial = ma.aggregate_pixels(
        "NDVI", red, nir, [(0, 0, 0.5)], np.ones((1, 1), dtype=bool)
    )
    assert partial["fractional_weight_sum"] == pytest.approx(0.5)
    assert partial["n_pixels_used"] == 1
    empty = ma.aggregate_pixels(
        "NDVI", red, nir, [(0, 0, 0.5)], np.zeros((1, 1), dtype=bool)
    )
    assert empty["fractional_weight_sum"] == pytest.approx(0.0)
    assert empty["n_pixels_used"] == 0
    assert np.isnan(empty["difference"])


def test_extreme_ndvi_metrics_preserve_raw_values() -> None:
    ndvi = np.array([0.5, 2.0, -5.0, np.nan])
    denominator = np.array([0.5, 0.01, 0.001, 0.2])
    mask = np.array([True, True, True, True])
    metrics = ma.extreme_ndvi_metrics(ndvi, denominator, mask)
    assert metrics["n_outside_valid_pixels"] == 3
    assert metrics["min_ndvi"] == pytest.approx(-5.0)
    assert metrics["max_ndvi"] == pytest.approx(2.0)
    assert metrics["fraction_abs_ndvi_gt_1"] == pytest.approx(2.0 / 3.0)
    assert metrics["fraction_abs_ndvi_gt_2"] == pytest.approx(1.0 / 3.0)
    assert metrics["fraction_abs_denominator_le_0_01"] == pytest.approx(
        2.0 / 3.0
    )
    empty = ma.extreme_ndvi_metrics(
        ndvi, denominator, np.zeros(4, dtype=bool)
    )
    assert empty["n_outside_valid_pixels"] == 0
    assert np.isnan(empty["max_ndvi"])


def test_latex_export_contains_formulas(tmp_path: Path) -> None:
    path = ma.export_latex_derivatives(tmp_path / "derivatives.tex")
    text = path.read_text(encoding="utf-8")
    assert "\\mathrm{NDVI}" in text
    assert "\\mathrm{SAVI}" in text
    assert "\\mathrm{MSAVI2}" in text
    assert "\\partial" in text


def _write_band(
    path: Path,
    data: np.ndarray,
    transform,
    scale: float | None = None,
    offset: float | None = None,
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
        crs="EPSG:4326",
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


def _synthetic_summary() -> pd.DataFrame:
    dates = [
        ("2026-06-01", "2026-06-03", "S2B_TEST"),
        ("2026-06-06", "2026-06-06", "S2B_TEST_2"),
        ("2026-06-10", "2026-06-10", "S2B_TEST_3"),
        ("2026-06-22", "2026-06-21", "S2B_TEST_4"),
        ("2026-06-27", "2026-06-28", "S2B_TEST_5"),
    ]
    first_values = {"NDVI": 1.0, "SAVI": 3.0 / 7.0, "MSAVI2": 0.4}
    rows = []
    for variant in ("V1", "V2"):
        for index_name in ma.INDEX_NAMES:
            for position, (field_date, acquisition_date, scene_id) in enumerate(
                dates
            ):
                value = (
                    first_values[index_name]
                    if position == 0
                    else 0.5 + 0.01 * position
                )
                rows.append(
                    {
                        "field_date": field_date,
                        "acquisition_date": acquisition_date,
                        "scene_id": scene_id,
                        "variant": variant,
                        "index": index_name,
                        "area_weighted_mean": value,
                        "mean": value,
                        "n_valid_pixels": 4,
                        "provenance_status": "unconfirmed",
                    }
                )
    return pd.DataFrame(rows)


def test_run_analysis_end_to_end_synthetic(tmp_path: Path) -> None:
    scene_id = "S2B_TEST"
    scene_dir = tmp_path / "sentinel2" / scene_id
    scene_dir.mkdir(parents=True)
    transform = from_origin(0, 6, 1, 1)
    red = np.full((6, 6), 1000, dtype="uint16")
    nir = np.full((6, 6), 3000, dtype="uint16")
    scl = np.full((3, 3), 4, dtype="uint8")
    _write_band(
        scene_dir / "B04.tif",
        red,
        transform,
        scale=1 / 10000,
        offset=-0.1,
    )
    _write_band(
        scene_dir / "B08.tif",
        nir,
        transform,
        scale=1 / 10000,
        offset=-0.1,
    )
    _write_band(
        scene_dir / "SCL.tif",
        scl,
        from_origin(0, 6, 2, 2),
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
    summary_csv = tmp_path / "summary.csv"
    _synthetic_summary().to_csv(summary_csv, index=False)
    kml_path = _write_kml(tmp_path / "polygons.kml")
    table_dir = tmp_path / "tables"
    metadata_path = tmp_path / "metadata.json"
    latex_path = tmp_path / "derivatives.tex"

    results = ma.run_analysis(
        summary_csv=summary_csv,
        selected_csv=selected_csv,
        raster_dir=tmp_path / "sentinel2",
        kml_path=kml_path,
        table_dir=table_dir,
        figure_dir=tmp_path / "figures",
        metadata_path=metadata_path,
        latex_path=latex_path,
        write_figures=False,
    )

    expected_tables = {
        "symbolic_derivatives.csv",
        "derivative_verification.csv",
        "taylor_approximation.csv",
        "mixed_pixel_experiment.csv",
        "mixed_pixel_alpha_sensitivity.csv",
        "mixed_pixel_sensitivity.csv",
        "temporal_changes.csv",
        "temporal_gaps.csv",
        "temporal_regression.csv",
        "temporal_regression_residuals.csv",
        "nonlinear_aggregation.csv",
        "extreme_ndvi_scene_stats.csv",
        "extreme_ndvi_threshold_sensitivity.csv",
    }
    written = {path.name for path in table_dir.glob("*.csv")}
    assert expected_tables.issubset(written)
    assert metadata_path.exists()
    assert latex_path.exists()
    assert results["metadata"]["synthetic_experiments"]["not_field_observations"]
    assert results["metadata"]["actual_temporal_analysis"][
        "unresolved_field_date"
    ] == "2026-06-15"
    assert len(results["nonlinear_aggregation"]) == 6
    assert (
        results["nonlinear_aggregation"]["fractional_weight_sum"]
        .round(6)
        .eq(4.0)
        .all()
    )
    assert results["nonlinear_aggregation"]["n_pixels_used"].eq(4).all()

