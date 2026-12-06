"""Mathematical analysis of NDVI, SAVI and MSAVI2.

This module combines:

* symbolic definitions and analytical derivatives (SymPy),
* numerical verification with central finite differences,
* first-order Taylor approximations,
* an illustrative synthetic mixed-pixel model,
* temporal finite differences and descriptive least-squares regression on the
  actual native-resolution area-weighted means,
* nonlinear aggregation diagnostics,
* an explicit investigation of extreme NDVI values outside the field polygons,
* publication-quality figures and LaTeX formulas.

The mixed-pixel experiments are synthetic mathematical experiments, not field
observations. The temporal analysis uses the actual five satellite acquisitions
and preserves the unresolved 2026-06-15 field-date match. No value is silently
clipped and no observation is fabricated. Field data are ``confirmed_empirical``;
synthetic experiments and satellite processing provenance are tracked separately.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import rasterio
import scipy.stats as stats
import sympy as sp

from . import vegetation_indices as vi
from .provenance import (
    SATELLITE_PROVENANCE_STATUS,
    SYNTHETIC_PROVENANCE_STATUS,
)

DEFAULT_SUMMARY_CSV = Path("outputs/tables/native_index_summary.csv")
DEFAULT_SELECTED_CSV = Path("outputs/tables/selected_acquisitions.csv")
DEFAULT_RASTER_DIR = Path("data/raw/sentinel2")
DEFAULT_INDEX_DIR = Path("data/processed/vegetation_indices")
DEFAULT_KML = Path("data/raw/bean variants v1_v2.kml")
DEFAULT_TABLE_DIR = Path("outputs/tables")
DEFAULT_FIGURE_DIR = Path("figures")
DEFAULT_METADATA = Path("outputs/mathematical_analysis_metadata.json")
DEFAULT_LATEX = Path("outputs/tables/mathematical_derivatives.tex")

SAVI_L = 0.5
ZERO_TOLERANCE = 1e-12
INDEX_NAMES: tuple[str, ...] = ("NDVI", "SAVI", "MSAVI2")
ALL_FIELD_DATES: tuple[str, ...] = (
    "2026-06-01",
    "2026-06-06",
    "2026-06-10",
    "2026-06-15",
    "2026-06-22",
    "2026-06-27",
)
UNRESOLVED_FIELD_DATE = "2026-06-15"
PROVENANCE_STATUS = SATELLITE_PROVENANCE_STATUS
SYNTHETIC_PROVENANCE = SYNTHETIC_PROVENANCE_STATUS

REFLECTANCE_MIN = 0.02
REFLECTANCE_MAX = 0.80
RESPONSE_GRID_POINTS = 161
DERIVATIVE_GRID_POINTS = 7
DERIVATIVE_STEP = 1e-6

TAYLOR_BASE = {"red": 0.12, "nir": 0.35}
TAYLOR_DELTAS = np.linspace(0.01, 0.10, 10)
TAYLOR_DIRECTIONS: dict[str, tuple[float, float]] = {
    "RED only": (1.0, 0.0),
    "NIR only": (0.0, 1.0),
    "RED = NIR": (1.0, 1.0),
    "RED = -NIR": (1.0, -1.0),
}

VEGETATION_REFLECTANCE = {"red": 0.05, "nir": 0.45}
SOIL_SCENARIOS: dict[str, dict[str, float]] = {
    "Dark moist soil": {"red": 0.08, "nir": 0.16},
    "Intermediate soil": {"red": 0.16, "nir": 0.26},
    "Bright dry soil": {"red": 0.26, "nir": 0.36},
}
ALPHA_VALUES = np.linspace(0.0, 1.0, 21)

EXTREME_THRESHOLDS: tuple[float, ...] = (
    0.0,
    0.001,
    0.005,
    0.01,
    0.02,
    0.05,
    0.10,
)

VARIANT_COLORS = {"V1": "#1f77b4", "V2": "#ff7f0e"}
SOIL_COLORS = {
    "Dark moist soil": "#2c7bb6",
    "Intermediate soil": "#fdae61",
    "Bright dry soil": "#d7191c",
}


# ---------------------------------------------------------------------------
# Symbolic model and derivatives
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def build_symbolic_model(savi_l: float = SAVI_L) -> dict[str, Any]:
    """Return SymPy symbols and index expressions in RED, NIR and L."""
    red, nir, L = sp.symbols("R_red R_nir L", real=True)
    expressions = {
        "NDVI": (nir - red) / (nir + red),
        "SAVI": (1 + L) * (nir - red) / (nir + red + L),
        "MSAVI2": (
            2 * nir + 1 - sp.sqrt((2 * nir + 1) ** 2 - 8 * (nir - red))
        )
        / 2,
    }
    return {
        "symbols": {"red": red, "nir": nir, "L": L},
        "expressions": expressions,
        "savi_l": float(savi_l),
    }


@lru_cache(maxsize=None)
def symbolic_derivatives(savi_l: float = SAVI_L) -> dict[str, dict[str, sp.Expr]]:
    """Return simplified analytical partial derivatives."""
    model = build_symbolic_model(savi_l)
    red = model["symbols"]["red"]
    nir = model["symbols"]["nir"]
    L = model["symbols"]["L"]
    expressions = model["expressions"]
    derivatives: dict[str, dict[str, sp.Expr]] = {}
    for name, expression in expressions.items():
        derivatives[name] = {
            "red": sp.simplify(sp.diff(expression, red)),
            "nir": sp.simplify(sp.diff(expression, nir)),
        }
        if name == "SAVI":
            derivatives[name]["L"] = sp.simplify(sp.diff(expression, L))
    return derivatives


@lru_cache(maxsize=None)
def symbolic_gradient_magnitude(savi_l: float = SAVI_L) -> dict[str, sp.Expr]:
    """Return symbolic reflectance-gradient magnitudes."""
    derivatives = symbolic_derivatives(savi_l)
    return {
        name: sp.simplify(
            sp.sqrt(parts["red"] ** 2 + parts["nir"] ** 2)
        )
        for name, parts in derivatives.items()
    }


def latex_derivatives(savi_l: float = SAVI_L) -> dict[str, Any]:
    """Return LaTeX strings for the indices and their derivatives."""
    model = build_symbolic_model(savi_l)
    derivatives = symbolic_derivatives(savi_l)
    gradients = symbolic_gradient_magnitude(savi_l)
    return {
        "indices": {
            name: sp.latex(expression)
            for name, expression in model["expressions"].items()
        },
        "derivatives": {
            name: {
                variable: sp.latex(expression)
                for variable, expression in parts.items()
            }
            for name, parts in derivatives.items()
        },
        "gradient_magnitudes": {
            name: sp.latex(expression)
            for name, expression in gradients.items()
        },
    }


def symbolic_derivatives_table(savi_l: float = SAVI_L) -> pd.DataFrame:
    """Return a tabular representation of expressions and derivatives."""
    model = build_symbolic_model(savi_l)
    derivatives = symbolic_derivatives(savi_l)
    gradients = symbolic_gradient_magnitude(savi_l)
    rows: list[dict[str, Any]] = []
    for name, expression in model["expressions"].items():
        rows.append(
            {
                "index": name,
                "quantity": "index",
                "variable": "RED, NIR, L",
                "expression": str(expression),
                "latex": sp.latex(expression),
                "savi_l": float(savi_l),
            }
        )
    for name, parts in derivatives.items():
        for variable, expression in parts.items():
            rows.append(
                {
                    "index": name,
                    "quantity": "partial_derivative",
                    "variable": variable,
                    "expression": str(expression),
                    "latex": sp.latex(expression),
                    "savi_l": float(savi_l),
                }
            )
    for name, expression in gradients.items():
        rows.append(
            {
                "index": name,
                "quantity": "gradient_magnitude",
                "variable": "RED, NIR",
                "expression": str(expression),
                "latex": sp.latex(expression),
                "savi_l": float(savi_l),
            }
        )
    return pd.DataFrame(rows)


def export_latex_derivatives(
    path: str | Path = DEFAULT_LATEX, savi_l: float = SAVI_L
) -> Path:
    """Write the symbolic model and derivatives as a LaTeX equation block."""
    model = build_symbolic_model(savi_l)
    derivatives = symbolic_derivatives(savi_l)
    gradients = symbolic_gradient_magnitude(savi_l)
    lines = [
        "% Generated by src.mathematical_analysis",
        "\\begin{align}",
    ]
    for name, expression in model["expressions"].items():
        lines.append(f"\\mathrm{{{name}}} &= {sp.latex(expression)} \\\\")
    lines.append("\\end{align}")
    lines.append("")
    lines.append("\\begin{align}")
    for name, parts in derivatives.items():
        for variable, expression in parts.items():
            symbol = {
                "red": "R_{\\mathrm{red}}",
                "nir": "R_{\\mathrm{nir}}",
                "L": "L",
            }[variable]
            lines.append(
                f"\\frac{{\\partial \\mathrm{{{name}}}}}{{\\partial {symbol}}}"
                f" &= {sp.latex(expression)} \\\\"
            )
    for name, expression in gradients.items():
        lines.append(
            f"\\left\\lVert \\nabla \\mathrm{{{name}}} \\right\\rVert"
            f" &= {sp.latex(expression)} \\\\"
        )
    lines.append("\\end{align}")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


# ---------------------------------------------------------------------------
# Numerical evaluation and finite differences
# ---------------------------------------------------------------------------
def numeric_index(
    name: str, red: np.ndarray, nir: np.ndarray, L: float = SAVI_L
) -> np.ndarray:
    """Evaluate an index in float64 with explicit numerical safeguards."""
    red = np.asarray(red, dtype="float64")
    nir = np.asarray(nir, dtype="float64")
    key = name.upper()
    if key == "NDVI":
        denominator = nir + red
        valid = (
            np.isfinite(denominator)
            & (np.abs(denominator) > ZERO_TOLERANCE)
            & np.isfinite(red)
            & np.isfinite(nir)
        )
        safe = np.where(valid, denominator, 1.0)
        return np.where(valid, (nir - red) / safe, np.nan)
    if key == "SAVI":
        denominator = nir + red + float(L)
        valid = (
            np.isfinite(denominator)
            & (np.abs(denominator) > ZERO_TOLERANCE)
            & np.isfinite(red)
            & np.isfinite(nir)
        )
        safe = np.where(valid, denominator, 1.0)
        return np.where(
            valid, (1.0 + float(L)) * (nir - red) / safe, np.nan
        )
    if key == "MSAVI2":
        radicand = (2.0 * nir + 1.0) ** 2 - 8.0 * (nir - red)
        valid = (
            np.isfinite(radicand)
            & (radicand >= -ZERO_TOLERANCE)
            & np.isfinite(red)
            & np.isfinite(nir)
        )
        safe = np.where(valid, np.maximum(radicand, 0.0), 0.0)
        return np.where(
            valid, (2.0 * nir + 1.0 - np.sqrt(safe)) / 2.0, np.nan
        )
    raise ValueError(f"Unsupported index: {name}")


def index_callable(name: str) -> Any:
    """Return a callable ``f(red, nir, L)`` for one index."""

    def _function(red: Any, nir: Any, L: float = SAVI_L) -> np.ndarray:
        return numeric_index(name, red, nir, L)

    return _function


def derivative_callable(
    name: str, variable: str, savi_l: float = SAVI_L
) -> Any:
    """Return a NumPy callable for an analytical partial derivative."""
    model = build_symbolic_model(savi_l)
    derivatives = symbolic_derivatives(savi_l)
    if variable not in derivatives[name]:
        raise ValueError(f"{name} has no derivative with respect to {variable}")
    red = model["symbols"]["red"]
    nir = model["symbols"]["nir"]
    L = model["symbols"]["L"]
    return sp.lambdify(
        (red, nir, L), derivatives[name][variable], modules="numpy"
    )


def numerical_derivatives(
    red: Any, nir: Any, L: float = SAVI_L
) -> dict[str, dict[str, np.ndarray]]:
    """Evaluate all analytical partial derivatives."""
    output: dict[str, dict[str, np.ndarray]] = {}
    for name in INDEX_NAMES:
        output[name] = {
            "red": derivative_callable(name, "red")(red, nir, L),
            "nir": derivative_callable(name, "nir")(red, nir, L),
        }
        if name == "SAVI":
            output[name]["L"] = derivative_callable(name, "L")(red, nir, L)
    return output


def gradient(
    name: str, red: Any, nir: Any, L: float = SAVI_L
) -> np.ndarray:
    """Return the reflectance gradient vector [d/dRED, d/dNIR]."""
    derivatives = numerical_derivatives(red, nir, L)[name]
    return np.stack([derivatives["red"], derivatives["nir"]], axis=-1)


def gradient_magnitude(
    name: str, red: Any, nir: Any, L: float = SAVI_L
) -> np.ndarray:
    """Return the Euclidean reflectance-gradient magnitude."""
    derivatives = numerical_derivatives(red, nir, L)[name]
    return np.hypot(derivatives["red"], derivatives["nir"])


def finite_difference_partial(
    name: str,
    variable: str,
    red: Any,
    nir: Any,
    L: float = SAVI_L,
    step: float = DERIVATIVE_STEP,
) -> np.ndarray:
    """Central finite-difference approximation of a partial derivative."""
    function = index_callable(name)
    if variable == "red":
        return (
            function(red + step, nir, L) - function(red - step, nir, L)
        ) / (2.0 * step)
    if variable == "nir":
        return (
            function(red, nir + step, L) - function(red, nir - step, L)
        ) / (2.0 * step)
    if variable == "L":
        return (
            function(red, nir, L + step) - function(red, nir, L - step)
        ) / (2.0 * step)
    raise ValueError(f"Unsupported variable: {variable}")


def valid_reflectance_grid(
    minimum: float = 0.05, maximum: float = 0.80, points: int = DERIVATIVE_GRID_POINTS
) -> tuple[np.ndarray, np.ndarray]:
    """Return a positive reflectance grid that avoids index singularities."""
    values = np.linspace(minimum, maximum, points)
    red, nir = np.meshgrid(values, values)
    return red, nir


def derivative_verification_table(
    L: float = SAVI_L,
    step: float = DERIVATIVE_STEP,
    points: int = DERIVATIVE_GRID_POINTS,
) -> pd.DataFrame:
    """Compare analytical derivatives with central finite differences."""
    red, nir = valid_reflectance_grid(points=points)
    rows: list[dict[str, Any]] = []
    for name in INDEX_NAMES:
        variables = ["red", "nir"]
        if name == "SAVI":
            variables.append("L")
        for variable in variables:
            analytical = derivative_callable(name, variable)(red, nir, L)
            finite = finite_difference_partial(
                name, variable, red, nir, L, step
            )
            absolute = np.abs(analytical - finite)
            relative = absolute / np.maximum(np.abs(analytical), 1e-12)
            rows.append(
                {
                    "index": name,
                    "variable": variable,
                    "n_points": int(red.size),
                    "step": step,
                    "savi_l": float(L),
                    "max_abs_error": float(np.nanmax(absolute)),
                    "mean_abs_error": float(np.nanmean(absolute)),
                    "max_relative_error": float(np.nanmax(relative)),
                    "passed_1e_5": bool(np.nanmax(absolute) < 1e-5),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Taylor approximation
# ---------------------------------------------------------------------------
def taylor_approximation(
    name: str,
    red0: float,
    nir0: float,
    delta_red: float,
    delta_nir: float,
    L: float = SAVI_L,
) -> dict[str, Any]:
    """First-order Taylor approximation for a reflectance perturbation."""
    base = numeric_index(name, red0, nir0, L)
    exact = numeric_index(name, red0 + delta_red, nir0 + delta_nir, L)
    grad = gradient(name, red0, nir0, L)
    gradient_red = grad[..., 0]
    gradient_nir = grad[..., 1]
    approximation = (
        base + gradient_red * delta_red + gradient_nir * delta_nir
    )
    absolute_error = np.abs(exact - approximation)
    relative_error = absolute_error / np.maximum(np.abs(exact), 1e-12)
    return {
        "base": base,
        "exact": exact,
        "taylor": approximation,
        "absolute_error": absolute_error,
        "relative_error": relative_error,
        "gradient_red": gradient_red,
        "gradient_nir": gradient_nir,
    }


def taylor_experiment_table(
    red0: float = TAYLOR_BASE["red"],
    nir0: float = TAYLOR_BASE["nir"],
    L: float = SAVI_L,
    deltas: Sequence[float] = TAYLOR_DELTAS,
) -> pd.DataFrame:
    """Build the synthetic Taylor-approximation error table."""
    rows: list[dict[str, Any]] = []
    for name in INDEX_NAMES:
        for direction, (red_sign, nir_sign) in TAYLOR_DIRECTIONS.items():
            for magnitude in deltas:
                delta_red = red_sign * float(magnitude)
                delta_nir = nir_sign * float(magnitude)
                result = taylor_approximation(
                    name, red0, nir0, delta_red, delta_nir, L
                )
                rows.append(
                    {
                        "index": name,
                        "direction": direction,
                        "base_red": red0,
                        "base_nir": nir0,
                        "delta_red": delta_red,
                        "delta_nir": delta_nir,
                        "perturbation_magnitude": float(magnitude),
                        "savi_l": float(L),
                        "exact": float(result["exact"]),
                        "taylor": float(result["taylor"]),
                        "absolute_error": float(result["absolute_error"]),
                        "relative_error": float(result["relative_error"]),
                        "gradient_red": float(result["gradient_red"]),
                        "gradient_nir": float(result["gradient_nir"]),
                        "provenance": SYNTHETIC_PROVENANCE,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Synthetic mixed-pixel model
# ---------------------------------------------------------------------------
def mixed_reflectance(
    alpha: Any,
    vegetation: Mapping[str, float],
    soil: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Linear mixed-pixel reflectance for RED and NIR separately."""
    alpha = np.asarray(alpha, dtype="float64")
    red = alpha * float(vegetation["red"]) + (1.0 - alpha) * float(
        soil["red"]
    )
    nir = alpha * float(vegetation["nir"]) + (1.0 - alpha) * float(
        soil["nir"]
    )
    return red, nir


def mixed_pixel_experiment(
    alpha_values: Sequence[float] = ALPHA_VALUES,
    vegetation: Mapping[str, float] = VEGETATION_REFLECTANCE,
    soil_scenarios: Mapping[str, Mapping[str, float]] = SOIL_SCENARIOS,
    L: float = SAVI_L,
) -> pd.DataFrame:
    """Evaluate the indices for synthetic vegetation-soil mixtures."""
    rows: list[dict[str, Any]] = []
    for scenario, soil in soil_scenarios.items():
        red, nir = mixed_reflectance(alpha_values, vegetation, soil)
        for name in INDEX_NAMES:
            values = numeric_index(name, red, nir, L)
            for alpha, red_value, nir_value, index_value in zip(
                alpha_values, red, nir, values
            ):
                rows.append(
                    {
                        "alpha": float(alpha),
                        "soil_scenario": scenario,
                        "soil_red": float(soil["red"]),
                        "soil_nir": float(soil["nir"]),
                        "vegetation_red": float(vegetation["red"]),
                        "vegetation_nir": float(vegetation["nir"]),
                        "red_reflectance": float(red_value),
                        "nir_reflectance": float(nir_value),
                        "index": name,
                        "index_value": float(index_value),
                        "savi_l": float(L),
                        "provenance": SYNTHETIC_PROVENANCE,
                    }
                )
    return pd.DataFrame(rows)


def mixed_pixel_alpha_sensitivity(table: pd.DataFrame) -> pd.DataFrame:
    """Return soil-scenario spread at each vegetation fraction and index."""
    grouped = (
        table.groupby(["index", "alpha"], sort=True)["index_value"]
        .agg(["min", "max", "mean"])
        .reset_index()
    )
    grouped["soil_range"] = grouped["max"] - grouped["min"]
    return grouped


def mixed_pixel_sensitivity_summary(
    table: pd.DataFrame, alpha_table: pd.DataFrame
) -> pd.DataFrame:
    """Summarise soil-brightness and vegetation-fraction sensitivity."""
    rows: list[dict[str, Any]] = []
    for name in INDEX_NAMES:
        alpha_subset = alpha_table[alpha_table["index"] == name]
        mean_soil_range = float(alpha_subset["soil_range"].mean())
        max_soil_range = float(alpha_subset["soil_range"].max())
        alpha_at_max = float(
            alpha_subset.loc[
                alpha_subset["soil_range"].idxmax(), "alpha"
            ]
        )
        closest_to_half = alpha_subset.iloc[
            (alpha_subset["alpha"] - 0.5).abs().argmin()
        ]
        scenario_subset = table[table["index"] == name]
        vegetation_responses: list[float] = []
        for _, group in scenario_subset.groupby("soil_scenario", sort=True):
            group = group.sort_values("alpha")
            vegetation_responses.append(
                float(group.iloc[-1]["index_value"])
                - float(group.iloc[0]["index_value"])
            )
        vegetation_response = float(np.mean(vegetation_responses))
        relative_soil_sensitivity = (
            mean_soil_range / abs(vegetation_response)
            if abs(vegetation_response) > ZERO_TOLERANCE
            else float("nan")
        )
        rows.append(
            {
                "index": name,
                "mean_soil_scenario_range": mean_soil_range,
                "max_soil_scenario_range": max_soil_range,
                "alpha_at_max_soil_range": alpha_at_max,
                "soil_range_at_alpha_0_5": float(
                    closest_to_half["soil_range"]
                ),
                "mean_vegetation_fraction_response": vegetation_response,
                "relative_soil_sensitivity": relative_soil_sensitivity,
                "provenance": SYNTHETIC_PROVENANCE,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Actual temporal analysis
# ---------------------------------------------------------------------------
def load_temporal_series_from_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise a summary frame for temporal analysis."""
    required = {
        "field_date",
        "acquisition_date",
        "variant",
        "index",
        "area_weighted_mean",
        "mean",
        "n_valid_pixels",
        "provenance_status",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing summary columns: {sorted(missing)}")
    frame = frame.copy()
    frame["acquisition_date"] = pd.to_datetime(frame["acquisition_date"])
    frame["field_date"] = pd.to_datetime(frame["field_date"])
    series = frame[
        [
            "variant",
            "index",
            "field_date",
            "acquisition_date",
            "area_weighted_mean",
            "mean",
            "n_valid_pixels",
            "provenance_status",
        ]
    ].copy()
    duplicates = series.duplicated(
        ["variant", "index", "acquisition_date"], keep=False
    )
    if duplicates.any():
        raise ValueError(
            "Duplicate variant/index/acquisition_date rows in summary"
        )
    return series.sort_values(
        ["variant", "index", "acquisition_date"]
    ).reset_index(drop=True)


def load_temporal_series(
    summary_csv: str | Path = DEFAULT_SUMMARY_CSV,
) -> pd.DataFrame:
    """Load area-weighted means and parse the actual acquisition dates."""
    return load_temporal_series_from_frame(pd.read_csv(summary_csv))


def temporal_changes(series: pd.DataFrame) -> pd.DataFrame:
    """Compute finite differences per day using actual acquisition intervals."""
    rows: list[dict[str, Any]] = []
    for (variant, index_name), group in series.groupby(
        ["variant", "index"], sort=True
    ):
        group = group.sort_values("acquisition_date").copy()
        group["previous_value"] = group["area_weighted_mean"].shift(1)
        group["previous_acquisition_date"] = group[
            "acquisition_date"
        ].shift(1)
        group["previous_field_date"] = group["field_date"].shift(1)
        group["delta_days"] = (
            group["acquisition_date"] - group["previous_acquisition_date"]
        ).dt.days
        group["delta_index"] = (
            group["area_weighted_mean"] - group["previous_value"]
        )
        group["rate_per_day"] = group["delta_index"] / group["delta_days"]
        for _, row in group.iterrows():
            if pd.isna(row["previous_value"]):
                continue
            rows.append(
                {
                    "variant": variant,
                    "index": index_name,
                    "from_field_date": row["previous_field_date"].date().isoformat(),
                    "to_field_date": row["field_date"].date().isoformat(),
                    "from_acquisition_date": row[
                        "previous_acquisition_date"
                    ].date().isoformat(),
                    "to_acquisition_date": row[
                        "acquisition_date"
                    ].date().isoformat(),
                    "delta_days": int(row["delta_days"]),
                    "from_area_weighted_mean": float(
                        row["previous_value"]
                    ),
                    "to_area_weighted_mean": float(
                        row["area_weighted_mean"]
                    ),
                    "delta_index": float(row["delta_index"]),
                    "rate_per_day": float(row["rate_per_day"]),
                    "provenance_status": PROVENANCE_STATUS,
                }
            )
    return pd.DataFrame(rows)


def temporal_gap_table() -> pd.DataFrame:
    """Record the unresolved 2026-06-15 field-date match without interpolation."""
    return pd.DataFrame(
        [
            {
                "field_date": UNRESOLVED_FIELD_DATE,
                "status": "unresolved",
                "reason": (
                    "No Sentinel-2 scene below the strict 30% cloud threshold "
                    "within the permitted search window"
                ),
                "action": "Preserved as missing; no interpolation or fabrication",
                "provenance_status": PROVENANCE_STATUS,
            }
        ]
    )


def temporal_regression(
    series: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptive least-squares regression of index on acquisition time."""
    regression_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    for (variant, index_name), group in series.groupby(
        ["variant", "index"], sort=True
    ):
        group = group.sort_values("acquisition_date")
        start = group["acquisition_date"].min()
        x = (
            group["acquisition_date"] - start
        ).dt.days.to_numpy(dtype="float64")
        y = group["area_weighted_mean"].to_numpy(dtype="float64")
        if len(group) >= 2 and np.ptp(x) > 0:
            result = stats.linregress(x, y)
            slope = float(result.slope)
            intercept = float(result.intercept)
            r_squared = float(result.rvalue**2)
            p_value = float(result.pvalue)
            slope_stderr = float(result.stderr)
            intercept_stderr = float(result.intercept_stderr)
        else:
            slope = intercept = r_squared = p_value = float("nan")
            slope_stderr = intercept_stderr = float("nan")
        predicted = intercept + slope * x
        residuals = y - predicted
        rmse = (
            float(np.sqrt(np.mean(residuals**2)))
            if len(residuals)
            else float("nan")
        )
        regression_rows.append(
            {
                "variant": variant,
                "index": index_name,
                "n_observations": int(len(group)),
                "start_acquisition_date": start.date().isoformat(),
                "end_acquisition_date": group[
                    "acquisition_date"
                ].max().date().isoformat(),
                "slope_per_day": slope,
                "intercept": intercept,
                "r_squared": r_squared,
                "rmse": rmse,
                "p_value": p_value,
                "slope_stderr": slope_stderr,
                "intercept_stderr": intercept_stderr,
                "provenance_status": PROVENANCE_STATUS,
                "limitation": (
                    "Five satellite dates; potential temporal dependence; "
                    "descriptive only"
                ),
            }
        )
        for date, field_date, xi, observed, fit, residual in zip(
            group["acquisition_date"],
            group["field_date"],
            x,
            y,
            predicted,
            residuals,
        ):
            residual_rows.append(
                {
                    "variant": variant,
                    "index": index_name,
                    "field_date": field_date.date().isoformat(),
                    "acquisition_date": date.date().isoformat(),
                    "days_since_first_acquisition": int(xi),
                    "observed_area_weighted_mean": float(observed),
                    "predicted_area_weighted_mean": float(fit),
                    "residual": float(residual),
                    "provenance_status": PROVENANCE_STATUS,
                }
            )
    return pd.DataFrame(regression_rows), pd.DataFrame(residual_rows)


# ---------------------------------------------------------------------------
# Nonlinear aggregation on actual pixels
# ---------------------------------------------------------------------------
def _read_scene_reflectance(
    scene_dir: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Any,
    Any,
    dict[str, Any],
]:
    """Read and convert RED/NIR reflectance and align the SCL mask."""
    red_path = scene_dir / "B04.tif"
    nir_path = scene_dir / "B08.tif"
    scl_path = scene_dir / "SCL.tif"
    for path in (red_path, nir_path, scl_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing raster: {path}")
    with rasterio.open(red_path) as source:
        red = source.read(1)
        crs = source.crs
        transform = source.transform
        red_nodata = source.nodata
    with rasterio.open(nir_path) as source:
        nir = source.read(1)
        nir_nodata = source.nodata
        if source.crs != crs or source.transform != transform:
            raise ValueError("Optical bands are not aligned")
    red_scaling = vi.verify_earth_search_scaling(red_path)
    nir_scaling = vi.verify_earth_search_scaling(nir_path)
    red_reflectance, red_valid = vi.to_reflectance(
        red, red_scaling["scale"], red_scaling["offset"], red_nodata
    )
    nir_reflectance, nir_valid = vi.to_reflectance(
        nir, nir_scaling["scale"], nir_scaling["offset"], nir_nodata
    )
    profile = {
        "height": int(red.shape[0]),
        "width": int(red.shape[1]),
        "transform": transform,
        "crs": crs,
    }
    scl = vi.align_scl_to_optical(scl_path, profile)
    scl_valid = np.isin(scl, vi.SCL_VALID_CLASSES)
    return (
        red_reflectance,
        nir_reflectance,
        red_valid,
        nir_valid,
        scl_valid,
        crs,
        transform,
    )


def aggregate_pixels(
    name: str,
    red: np.ndarray,
    nir: np.ndarray,
    weights: Sequence[tuple[int, int, float]],
    valid_mask: np.ndarray,
    L: float = SAVI_L,
) -> dict[str, float]:
    """Aggregate one index with fractional-area weights over valid pixels."""
    total_weight = 0.0
    red_weighted_sum = 0.0
    nir_weighted_sum = 0.0
    index_weighted_sum = 0.0
    index_weight_sum = 0.0
    n_pixels_used = 0
    for row_index, column_index, weight in weights:
        if not valid_mask[row_index, column_index]:
            continue
        red_value = float(red[row_index, column_index])
        nir_value = float(nir[row_index, column_index])
        if not (np.isfinite(red_value) and np.isfinite(nir_value)):
            continue
        total_weight += weight
        n_pixels_used += 1
        red_weighted_sum += weight * red_value
        nir_weighted_sum += weight * nir_value
        value = numeric_index(name, red_value, nir_value, L)
        if np.isfinite(value):
            index_weighted_sum += weight * float(value)
            index_weight_sum += weight
    if total_weight <= 0:
        return {
            "total_weight": 0.0,
            "fractional_weight_sum": 0.0,
            "n_pixels_used": 0,
            "mean_red_reflectance": float("nan"),
            "mean_nir_reflectance": float("nan"),
            "index_of_mean_reflectance": float("nan"),
            "mean_of_pixel_indices": float("nan"),
            "difference": float("nan"),
            "relative_difference": float("nan"),
        }
    mean_red = red_weighted_sum / total_weight
    mean_nir = nir_weighted_sum / total_weight
    index_of_mean = float(numeric_index(name, mean_red, mean_nir, L))
    mean_of_index = (
        index_weighted_sum / index_weight_sum
        if index_weight_sum > 0
        else float("nan")
    )
    difference = mean_of_index - index_of_mean
    relative_difference = (
        difference / abs(index_of_mean)
        if abs(index_of_mean) > ZERO_TOLERANCE
        else float("nan")
    )
    return {
        "total_weight": total_weight,
        "fractional_weight_sum": total_weight,
        "n_pixels_used": n_pixels_used,
        "mean_red_reflectance": mean_red,
        "mean_nir_reflectance": mean_nir,
        "index_of_mean_reflectance": index_of_mean,
        "mean_of_pixel_indices": mean_of_index,
        "difference": difference,
        "relative_difference": relative_difference,
    }


def nonlinear_aggregation(
    selected_csv: str | Path = DEFAULT_SELECTED_CSV,
    raster_dir: str | Path = DEFAULT_RASTER_DIR,
    summary_csv: str | Path = DEFAULT_SUMMARY_CSV,
    kml_path: str | Path = DEFAULT_KML,
    L: float = SAVI_L,
) -> pd.DataFrame:
    """Compare index(mean reflectance) with mean(index reflectance)."""
    selected = pd.read_csv(selected_csv)
    summary = pd.read_csv(summary_csv)
    geometries, _ = vi.load_geometries(kml_path)
    summary_lookup = {
        (
            str(row["field_date"]),
            str(row["scene_id"]),
            str(row["variant"]),
            str(row["index"]),
        ): float(row["area_weighted_mean"])
        for _, row in summary.iterrows()
    }
    rows: list[dict[str, Any]] = []
    for _, scene in selected.iterrows():
        scene_id = str(scene["scene_id"])
        field_date = str(scene["field_date"])
        (
            red_reflectance,
            nir_reflectance,
            red_valid,
            nir_valid,
            scl_valid,
            crs,
            transform,
        ) = _read_scene_reflectance(Path(raster_dir) / scene_id)
        valid_mask = scl_valid & red_valid & nir_valid
        for variant, geometry in geometries.items():
            raster_geometry = vi.reproject_geometry(
                geometry, "EPSG:4326", crs
            )
            weights = vi.fractional_pixel_weights(
                raster_geometry, transform, red_reflectance.shape
            )
            for name in INDEX_NAMES:
                result = aggregate_pixels(
                    name,
                    red_reflectance,
                    nir_reflectance,
                    weights,
                    valid_mask,
                    L,
                )
                if result["total_weight"] <= 0:
                    continue
                phase5_value = summary_lookup.get(
                    (field_date, scene_id, variant, name), float("nan")
                )
                rows.append(
                    {
                        "field_date": field_date,
                        "acquisition_date": str(scene["acquisition_date"]),
                        "scene_id": scene_id,
                        "variant": variant,
                        "index": name,
                        "fractional_weight_sum": result[
                            "fractional_weight_sum"
                        ],
                        "n_pixels_used": result["n_pixels_used"],
                        "mean_red_reflectance": result[
                            "mean_red_reflectance"
                        ],
                        "mean_nir_reflectance": result[
                            "mean_nir_reflectance"
                        ],
                        "index_of_mean_reflectance": result[
                            "index_of_mean_reflectance"
                        ],
                        "mean_of_pixel_indices": result[
                            "mean_of_pixel_indices"
                        ],
                        "difference": result["difference"],
                        "relative_difference": result[
                            "relative_difference"
                        ],
                        "phase5_area_weighted_mean": phase5_value,
                        "difference_vs_phase5": result[
                            "mean_of_pixel_indices"
                        ]
                        - phase5_value,
                        "savi_l": float(L),
                        "provenance_status": PROVENANCE_STATUS,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Extreme NDVI diagnostics outside the field polygons
# ---------------------------------------------------------------------------
def extreme_ndvi_metrics(
    ndvi: np.ndarray,
    denominator: np.ndarray,
    outside_mask: np.ndarray,
) -> dict[str, float]:
    """Summarise raw NDVI values in a mask without clipping them."""
    finite = np.isfinite(ndvi) & np.asarray(outside_mask, dtype=bool)
    values = np.asarray(ndvi, dtype="float64")[finite]
    absolute_values = np.abs(values)
    absolute_denominators = np.abs(
        np.asarray(denominator, dtype="float64")[finite]
    )
    if values.size == 0:
        return {
            "n_outside_valid_pixels": 0,
            "min_ndvi": float("nan"),
            "max_ndvi": float("nan"),
            "p99_ndvi": float("nan"),
            "p99_9_ndvi": float("nan"),
            "min_abs_denominator": float("nan"),
            "median_abs_denominator": float("nan"),
            "fraction_abs_ndvi_gt_1": float("nan"),
            "fraction_abs_ndvi_gt_2": float("nan"),
            "fraction_abs_ndvi_gt_5": float("nan"),
            "fraction_abs_denominator_le_0_01": float("nan"),
            "fraction_abs_denominator_le_0_05": float("nan"),
        }
    return {
        "n_outside_valid_pixels": int(values.size),
        "min_ndvi": float(np.min(values)),
        "max_ndvi": float(np.max(values)),
        "p99_ndvi": float(np.percentile(values, 99)),
        "p99_9_ndvi": float(np.percentile(values, 99.9)),
        "min_abs_denominator": float(np.min(absolute_denominators)),
        "median_abs_denominator": float(np.median(absolute_denominators)),
        "fraction_abs_ndvi_gt_1": float(np.mean(absolute_values > 1.0)),
        "fraction_abs_ndvi_gt_2": float(np.mean(absolute_values > 2.0)),
        "fraction_abs_ndvi_gt_5": float(np.mean(absolute_values > 5.0)),
        "fraction_abs_denominator_le_0_01": float(
            np.mean(absolute_denominators <= 0.01)
        ),
        "fraction_abs_denominator_le_0_05": float(
            np.mean(absolute_denominators <= 0.05)
        ),
    }


def extreme_ndvi_diagnostics(
    selected_csv: str | Path = DEFAULT_SELECTED_CSV,
    raster_dir: str | Path = DEFAULT_RASTER_DIR,
    summary_csv: str | Path = DEFAULT_SUMMARY_CSV,
    kml_path: str | Path = DEFAULT_KML,
    thresholds: Sequence[float] = EXTREME_THRESHOLDS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Quantify extreme NDVI outside the polygons without clipping raw values."""
    selected = pd.read_csv(selected_csv)
    summary = pd.read_csv(summary_csv)
    geometries, union = vi.load_geometries(kml_path)
    summary_lookup = {
        (
            str(row["field_date"]),
            str(row["scene_id"]),
            str(row["variant"]),
        ): float(row["area_weighted_mean"])
        for _, row in summary[summary["index"] == "NDVI"].iterrows()
    }
    scene_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    scatter_rows: list[dict[str, Any]] = []
    for _, scene in selected.iterrows():
        scene_id = str(scene["scene_id"])
        field_date = str(scene["field_date"])
        (
            red_reflectance,
            nir_reflectance,
            red_valid,
            nir_valid,
            scl_valid,
            crs,
            transform,
        ) = _read_scene_reflectance(Path(raster_dir) / scene_id)
        union_geometry = vi.reproject_geometry(union, "EPSG:4326", crs)
        union_mask = vi.rasterize_polygon(
            union_geometry, red_reflectance.shape, transform
        )
        outside = scl_valid & ~union_mask
        ndvi = numeric_index(
            "NDVI", red_reflectance, nir_reflectance
        )
        denominator = nir_reflectance + red_reflectance
        finite_outside = np.isfinite(ndvi) & outside
        metrics = extreme_ndvi_metrics(ndvi, denominator, outside)
        scene_rows.append(
            {
                "scene_id": scene_id,
                "field_date": field_date,
                "acquisition_date": str(scene["acquisition_date"]),
                **metrics,
                "raw_values_clipped": False,
                "provenance_status": PROVENANCE_STATUS,
            }
        )
        absolute_values = np.abs(ndvi[finite_outside])
        absolute_denominators = np.abs(denominator[finite_outside])
        for absolute_denominator, absolute_ndvi in zip(
            absolute_denominators, absolute_values
        ):
            scatter_rows.append(
                {
                    "scene_id": scene_id,
                    "field_date": field_date,
                    "abs_denominator": float(absolute_denominator),
                    "abs_ndvi": float(absolute_ndvi),
                }
            )
        variant_weights: dict[str, list[tuple[int, int, float]]] = {}
        for variant, geometry in geometries.items():
            raster_geometry = vi.reproject_geometry(
                geometry, "EPSG:4326", crs
            )
            variant_weights[variant] = vi.fractional_pixel_weights(
                raster_geometry, transform, red_reflectance.shape
            )
        for threshold in thresholds:
            keep = finite_outside & (
                np.abs(denominator) > float(threshold)
            )
            kept_values = ndvi[keep]
            kept_abs = np.abs(kept_values)
            variant_means: dict[str, float] = {}
            for variant, weights in variant_weights.items():
                weighted_sum = 0.0
                weight_sum = 0.0
                for row_index, column_index, weight in weights:
                    if not scl_valid[row_index, column_index]:
                        continue
                    if not (
                        red_valid[row_index, column_index]
                        and nir_valid[row_index, column_index]
                    ):
                        continue
                    if abs(float(denominator[row_index, column_index])) <= float(
                        threshold
                    ):
                        continue
                    value = ndvi[row_index, column_index]
                    if not np.isfinite(value):
                        continue
                    weighted_sum += weight * float(value)
                    weight_sum += weight
                variant_means[variant] = (
                    weighted_sum / weight_sum
                    if weight_sum > 0
                    else float("nan")
                )
            threshold_rows.append(
                {
                    "scene_id": scene_id,
                    "field_date": field_date,
                    "acquisition_date": str(scene["acquisition_date"]),
                    "abs_denominator_threshold": float(threshold),
                    "n_outside_retained": int(kept_values.size),
                    "max_abs_ndvi_outside": (
                        float(np.max(kept_abs))
                        if kept_abs.size
                        else float("nan")
                    ),
                    "p99_9_abs_ndvi_outside": (
                        float(np.percentile(kept_abs, 99.9))
                        if kept_abs.size
                        else float("nan")
                    ),
                    "v1_area_weighted_mean": variant_means.get(
                        "V1", float("nan")
                    ),
                    "v2_area_weighted_mean": variant_means.get(
                        "V2", float("nan")
                    ),
                    "phase5_v1_area_weighted_mean": summary_lookup.get(
                        (field_date, scene_id, "V1"), float("nan")
                    ),
                    "phase5_v2_area_weighted_mean": summary_lookup.get(
                        (field_date, scene_id, "V2"), float("nan")
                    ),
                    "note": (
                        "Threshold is a sensitivity diagnostic only; raw NDVI "
                        "GeoTIFFs are unchanged"
                    ),
                    "provenance_status": PROVENANCE_STATUS,
                }
            )
    return (
        pd.DataFrame(scene_rows),
        pd.DataFrame(threshold_rows),
        pd.DataFrame(scatter_rows),
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _prepare_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
        }
    )
    return plt


def _save_figure(figure: Any, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    return destination


def plot_response_surfaces(
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_index_response_surfaces.png",
    L: float = SAVI_L,
) -> Path:
    """Plot the three index response surfaces over plausible reflectance."""
    plt = _prepare_matplotlib()
    values = np.linspace(
        REFLECTANCE_MIN, REFLECTANCE_MAX, RESPONSE_GRID_POINTS
    )
    red, nir = np.meshgrid(values, values)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for axis, name in zip(axes, INDEX_NAMES):
        data = numeric_index(name, red, nir, L)
        if name == "NDVI":
            vmin, vmax = -1.0, 1.0
        else:
            vmin = float(np.nanmin(data))
            vmax = float(np.nanmax(data))
        image = axis.imshow(
            data,
            origin="lower",
            extent=[
                REFLECTANCE_MIN,
                REFLECTANCE_MAX,
                REFLECTANCE_MIN,
                REFLECTANCE_MAX,
            ],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        contours = axis.contour(
            red,
            nir,
            data,
            levels=8,
            colors="white",
            linewidths=0.5,
            alpha=0.6,
        )
        axis.clabel(contours, inline=True, fontsize=6, fmt="%.2f")
        axis.set_title(f"{name} response surface")
        axis.set_xlabel("RED reflectance")
        axis.set_ylabel("NIR reflectance")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(
        "Synthetic index response surfaces (SAVI L = 0.5)", fontsize=13
    )
    figure.text(
        0.5,
        0.005,
        "Reflectance domain 0.02-0.80; synthetic mathematical experiment, "
        "not field observations.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


def plot_partial_derivatives(
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_partial_derivative_sensitivity.png",
    L: float = SAVI_L,
) -> Path:
    """Plot partial derivatives and gradient magnitudes for all indices."""
    plt = _prepare_matplotlib()
    values = np.linspace(
        REFLECTANCE_MIN, REFLECTANCE_MAX, RESPONSE_GRID_POINTS
    )
    red, nir = np.meshgrid(values, values)
    figure, axes = plt.subplots(3, 3, figsize=(14, 12))
    for row, name in enumerate(INDEX_NAMES):
        derivatives = numerical_derivatives(red, nir, L)[name]
        for column, (label, data) in enumerate(
            [
                ("∂/∂RED", derivatives["red"]),
                ("∂/∂NIR", derivatives["nir"]),
                (
                    "Gradient magnitude",
                    np.hypot(derivatives["red"], derivatives["nir"]),
                ),
            ]
        ):
            axis = axes[row, column]
            if label == "Gradient magnitude":
                image = axis.imshow(
                    data,
                    origin="lower",
                    extent=[
                        REFLECTANCE_MIN,
                        REFLECTANCE_MAX,
                        REFLECTANCE_MIN,
                        REFLECTANCE_MAX,
                    ],
                    cmap="viridis",
                    vmin=0.0,
                    aspect="equal",
                )
            else:
                limit = float(np.nanmax(np.abs(data)))
                if limit == 0:
                    limit = 1.0
                image = axis.imshow(
                    data,
                    origin="lower",
                    extent=[
                        REFLECTANCE_MIN,
                        REFLECTANCE_MAX,
                        REFLECTANCE_MIN,
                        REFLECTANCE_MAX,
                    ],
                    cmap="RdBu_r",
                    vmin=-limit,
                    vmax=limit,
                    aspect="equal",
                )
            axis.set_title(f"{name}: {label}")
            axis.set_xlabel("RED reflectance")
            axis.set_ylabel("NIR reflectance")
            figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(
        "Analytical partial-derivative sensitivity (SAVI L = 0.5)",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.005,
        "Synthetic mathematical experiment; positive reflectance domain.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


def plot_savi_derivatives(
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_savi_derivatives.png",
    L: float = SAVI_L,
) -> Path:
    """Plot SAVI derivatives with respect to RED, NIR, L and gradient."""
    plt = _prepare_matplotlib()
    values = np.linspace(
        REFLECTANCE_MIN, REFLECTANCE_MAX, RESPONSE_GRID_POINTS
    )
    red, nir = np.meshgrid(values, values)
    derivatives = numerical_derivatives(red, nir, L)["SAVI"]
    panels = [
        ("∂SAVI/∂RED", derivatives["red"], True),
        ("∂SAVI/∂NIR", derivatives["nir"], True),
        ("∂SAVI/∂L", derivatives["L"], True),
        (
            "SAVI gradient magnitude",
            np.hypot(derivatives["red"], derivatives["nir"]),
            False,
        ),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11, 9))
    for axis, (title, data, diverging) in zip(axes.ravel(), panels):
        if diverging:
            limit = float(np.nanmax(np.abs(data)))
            if limit == 0:
                limit = 1.0
            image = axis.imshow(
                data,
                origin="lower",
                extent=[
                    REFLECTANCE_MIN,
                    REFLECTANCE_MAX,
                    REFLECTANCE_MIN,
                    REFLECTANCE_MAX,
                ],
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                aspect="equal",
            )
        else:
            image = axis.imshow(
                data,
                origin="lower",
                extent=[
                    REFLECTANCE_MIN,
                    REFLECTANCE_MAX,
                    REFLECTANCE_MIN,
                    REFLECTANCE_MAX,
                ],
                cmap="viridis",
                vmin=0.0,
                aspect="equal",
            )
        axis.set_title(title)
        axis.set_xlabel("RED reflectance")
        axis.set_ylabel("NIR reflectance")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(
        "SAVI derivatives, including the L derivative (L = 0.5)",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.005,
        "Synthetic mathematical experiment; positive reflectance domain.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


def plot_mixed_pixel(
    table: pd.DataFrame,
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_mixed_pixel_vegetation_fraction.png",
) -> Path:
    """Plot index response to vegetation fraction for synthetic soil scenarios."""
    plt = _prepare_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for axis, name in zip(axes, INDEX_NAMES):
        subset = table[table["index"] == name]
        for scenario, group in subset.groupby("soil_scenario", sort=True):
            group = group.sort_values("alpha")
            axis.plot(
                group["alpha"],
                group["index_value"],
                marker="o",
                markersize=3,
                linewidth=1.5,
                color=SOIL_COLORS.get(scenario),
                label=scenario,
            )
        axis.set_title(f"{name} vs vegetation fraction")
        axis.set_xlabel("Vegetation fraction α")
        axis.set_ylabel(name)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best")
    figure.suptitle(
        "Synthetic mixed-pixel model: vegetation fraction and soil brightness",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.005,
        "R_mix = α R_vegetation + (1-α) R_soil applied separately to RED and "
        "NIR; synthetic mathematical experiment, not field observations.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


def plot_soil_brightness_sensitivity(
    alpha_table: pd.DataFrame,
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_soil_brightness_sensitivity.png",
) -> Path:
    """Plot soil-scenario spread of each index as a function of α."""
    plt = _prepare_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for axis, name in zip(axes, INDEX_NAMES):
        subset = alpha_table[alpha_table["index"] == name].sort_values(
            "alpha"
        )
        axis.plot(
            subset["alpha"],
            subset["soil_range"],
            marker="o",
            markersize=3,
            color="#4c4c4c",
        )
        axis.set_title(f"{name}: soil-scenario range")
        axis.set_xlabel("Vegetation fraction α")
        axis.set_ylabel("max - min across soil scenarios")
        axis.grid(True, alpha=0.25)
    figure.suptitle(
        "Sensitivity to synthetic soil brightness scenarios", fontsize=13
    )
    figure.text(
        0.5,
        0.005,
        "Soil scenarios are plausible synthetic inputs, not field "
        "observations; larger range means greater sensitivity to soil brightness.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


def plot_taylor_error(
    table: pd.DataFrame,
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_taylor_approximation_error.png",
) -> Path:
    """Plot first-order Taylor absolute error versus perturbation magnitude."""
    plt = _prepare_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for axis, name in zip(axes, INDEX_NAMES):
        subset = table[table["index"] == name]
        for direction, group in subset.groupby("direction", sort=True):
            group = group.sort_values("perturbation_magnitude")
            axis.loglog(
                group["perturbation_magnitude"],
                np.maximum(group["absolute_error"], 1e-16),
                marker="o",
                markersize=3,
                linewidth=1.3,
                label=direction,
            )
        axis.set_title(f"{name}: Taylor approximation error")
        axis.set_xlabel("Perturbation magnitude |Δ|")
        axis.set_ylabel("Absolute error")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(loc="best")
    figure.suptitle(
        "First-order Taylor approximation error for reflectance perturbations",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.005,
        "Base RED = 0.12, NIR = 0.35; synthetic mathematical experiment.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


def plot_temporal_changes(
    series: pd.DataFrame,
    regression: pd.DataFrame,
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_temporal_index_changes.png",
) -> Path:
    """Plot actual area-weighted means against actual acquisition dates."""
    plt = _prepare_matplotlib()
    import matplotlib.dates as mdates

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, name in zip(axes, INDEX_NAMES):
        subset = series[series["index"] == name]
        for variant in ("V1", "V2"):
            group = subset[subset["variant"] == variant].sort_values(
                "acquisition_date"
            )
            if group.empty:
                continue
            axis.plot(
                group["acquisition_date"],
                group["area_weighted_mean"],
                marker="o",
                linewidth=1.8,
                color=VARIANT_COLORS[variant],
                label=variant,
            )
            regression_row = regression[
                (regression["index"] == name)
                & (regression["variant"] == variant)
            ]
            if not regression_row.empty:
                row = regression_row.iloc[0]
                start = group["acquisition_date"].min()
                days = (
                    group["acquisition_date"] - start
                ).dt.days.to_numpy(dtype="float64")
                fit = row["intercept"] + row["slope_per_day"] * days
                axis.plot(
                    group["acquisition_date"],
                    fit,
                    linestyle="--",
                    linewidth=1.1,
                    color=VARIANT_COLORS[variant],
                    alpha=0.7,
                )
        axis.axvline(
            pd.Timestamp(UNRESOLVED_FIELD_DATE),
            color="gray",
            linestyle=":",
            linewidth=1.4,
            alpha=0.8,
        )
        axis.text(
            pd.Timestamp(UNRESOLVED_FIELD_DATE),
            0.02,
            "field date 2026-06-15\nno satellite match",
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7,
            color="gray",
        )
        axis.set_title(f"{name}: actual area-weighted means")
        axis.set_xlabel("Actual satellite acquisition date")
        axis.set_ylabel(f"Area-weighted mean {name}")
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        axis.tick_params(axis="x", rotation=35)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best")
    figure.suptitle(
        "Temporal changes in native-resolution indices (five actual acquisitions)",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.005,
        "Dashed lines are descriptive least-squares fits. Five satellite dates; "
        "potential temporal dependence; indices are satellite_derived and model "
        "normalization remains unconfirmed.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


def plot_temporal_rates(
    changes: pd.DataFrame,
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_temporal_rates.png",
) -> Path:
    """Plot finite differences per day using true acquisition intervals."""
    plt = _prepare_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, name in zip(axes, INDEX_NAMES):
        subset = changes[changes["index"] == name].copy()
        subset["midpoint"] = pd.to_datetime(
            subset["from_acquisition_date"]
        ) + pd.to_timedelta(subset["delta_days"] / 2.0, unit="D")
        for variant in ("V1", "V2"):
            group = subset[subset["variant"] == variant].sort_values(
                "midpoint"
            )
            if group.empty:
                continue
            axis.plot(
                group["midpoint"],
                group["rate_per_day"],
                marker="o",
                linewidth=1.6,
                color=VARIANT_COLORS[variant],
                label=variant,
            )
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        axis.set_title(f"{name}: finite difference per day")
        axis.set_xlabel("Midpoint of actual acquisition interval")
        axis.set_ylabel(f"Δ{name} per day")
        axis.tick_params(axis="x", rotation=35)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best")
    figure.suptitle(
        "Finite differences per day using true satellite intervals",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.005,
        "Intervals are computed from actual acquisition dates, not nominal "
        "field dates; no interpolation across 2026-06-15.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


def plot_nonlinear_aggregation(
    table: pd.DataFrame,
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_nonlinear_aggregation.png",
) -> Path:
    """Plot mean(index) minus index(mean reflectance) for actual pixels."""
    plt = _prepare_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, name in zip(axes, INDEX_NAMES):
        subset = table[table["index"] == name]
        dates = sorted(subset["field_date"].unique())
        positions = np.arange(len(dates))
        width = 0.36
        for offset, variant in ((-width / 2, "V1"), (width / 2, "V2")):
            group = subset[subset["variant"] == variant]
            values = [
                float(
                    group[group["field_date"] == date]["difference"].iloc[0]
                )
                if not group[group["field_date"] == date].empty
                else np.nan
                for date in dates
            ]
            axis.bar(
                positions + offset,
                values,
                width=width,
                color=VARIANT_COLORS[variant],
                label=variant,
            )
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        axis.set_xticks(positions)
        axis.set_xticklabels(dates, rotation=35, ha="right")
        axis.set_title(f"{name}: nonlinear aggregation")
        axis.set_xlabel("Field date")
        axis.set_ylabel("mean(index) - index(mean reflectance)")
        axis.grid(True, axis="y", alpha=0.25)
        axis.legend(loc="best")
    figure.suptitle(
        "Nonlinear aggregation using consistent fractional-area weights",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.005,
        "Positive values mean the mean of pixel indices exceeds the index "
        "computed from mean reflectance; actual pixels are satellite_derived and "
        "model normalization remains unconfirmed.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


def plot_extreme_ndvi(
    scatter: pd.DataFrame,
    thresholds: pd.DataFrame,
    output_path: str | Path = DEFAULT_FIGURE_DIR
    / "fig_extreme_ndvi_instability.png",
) -> Path:
    """Plot extreme NDVI outside the polygons and threshold sensitivity."""
    plt = _prepare_matplotlib()
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axis = axes[0]
    for scene_id, group in scatter.groupby("scene_id", sort=True):
        axis.scatter(
            np.maximum(group["abs_denominator"], 1e-8),
            group["abs_ndvi"],
            s=5,
            alpha=0.25,
            label=scene_id,
        )
    for threshold in (0.01, 0.05, 0.10):
        axis.axvline(
            threshold, color="black", linestyle=":", linewidth=1.0, alpha=0.7
        )
    axis.set_xscale("log")
    axis.set_xlabel("|NIR + RED| reflectance denominator (log scale)")
    axis.set_ylabel("|NDVI| outside field polygons")
    axis.set_title("Extreme NDVI and near-zero denominators")
    axis.grid(True, which="both", alpha=0.2)
    axis.legend(fontsize=6, loc="upper right")
    axis = axes[1]
    for scene_id, group in thresholds.groupby("scene_id", sort=True):
        group = group.sort_values("abs_denominator_threshold")
        axis.plot(
            group["abs_denominator_threshold"],
            group["max_abs_ndvi_outside"],
            marker="o",
            linewidth=1.2,
            label=scene_id,
        )
    axis.set_xlabel("|NIR + RED| denominator threshold")
    axis.set_ylabel("Maximum |NDVI| outside polygons")
    axis.set_title("Explicit threshold sensitivity")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=6, loc="best")
    figure.suptitle(
        "Extreme NDVI diagnostics: raw values preserved, no silent clipping",
        fontsize=13,
    )
    figure.text(
        0.5,
        0.005,
        "Thresholds are sensitivity diagnostics only; raw NDVI GeoTIFFs are "
        "unchanged. Outside-polygon pixels are not field observations.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    return _save_figure(figure, output_path)


# ---------------------------------------------------------------------------
# Metadata and pipeline
# ---------------------------------------------------------------------------
def build_metadata(
    derivative_verification: pd.DataFrame,
    mixed_summary: pd.DataFrame,
    temporal_series: pd.DataFrame,
    regression: pd.DataFrame,
    aggregation: pd.DataFrame,
    extreme_scenes: pd.DataFrame,
) -> dict[str, Any]:
    """Build coordinate-free metadata for the mathematical analysis."""
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "symbolic_engine": {
            "sympy_version": sp.__version__,
            "savi_l": SAVI_L,
            "variables": ["RED reflectance", "NIR reflectance", "L"],
        },
        "derivative_verification": {
            "method": "central finite difference",
            "step": DERIVATIVE_STEP,
            "positive_reflectance_grid": [
                0.05,
                0.80,
            ],
            "max_absolute_error": float(
                derivative_verification["max_abs_error"].max()
            ),
            "all_passed_1e_5": bool(
                derivative_verification["passed_1e_5"].all()
            ),
        },
        "synthetic_experiments": {
            "provenance": SYNTHETIC_PROVENANCE,
            "reflectance_domain": [REFLECTANCE_MIN, REFLECTANCE_MAX],
            "vegetation_reflectance": dict(VEGETATION_REFLECTANCE),
            "soil_scenarios": {
                name: dict(values)
                for name, values in SOIL_SCENARIOS.items()
            },
            "taylor_base": dict(TAYLOR_BASE),
            "taylor_directions": {
                name: list(values)
                for name, values in TAYLOR_DIRECTIONS.items()
            },
            "mixed_pixel_model": (
                "R_mix = alpha * R_vegetation + (1 - alpha) * R_soil, "
                "applied separately to RED and NIR"
            ),
            "not_field_observations": True,
        },
        "actual_temporal_analysis": {
            "n_satellite_dates": int(
                temporal_series["acquisition_date"].nunique()
            ),
            "field_dates": [
                date.isoformat()
                for date in sorted(temporal_series["field_date"].unique())
            ],
            "unresolved_field_date": UNRESOLVED_FIELD_DATE,
            "missing_date_policy": (
                "Preserved as missing; no interpolation or fabricated observation"
            ),
            "regression": {
                "n_observations_per_series": int(
                    regression["n_observations"].max()
                ),
                "limitation": (
                    "Five satellite dates; potential temporal dependence; "
                    "descriptive only"
                ),
            },
            "provenance_status": PROVENANCE_STATUS,
        },
        "nonlinear_aggregation": {
            "comparison": (
                "index(mean reflectance) versus mean(index reflectance)"
            ),
            "weights": "consistent fractional polygon-pixel overlap",
            "max_absolute_difference": float(
                aggregation["difference"].abs().max()
            ),
            "max_phase5_consistency_difference": float(
                aggregation["difference_vs_phase5"].abs().max()
            ),
        },
        "extreme_ndvi": {
            "outside_polygons": True,
            "raw_values_clipped": False,
            "thresholds": list(EXTREME_THRESHOLDS),
            "max_abs_ndvi_outside": float(
                np.maximum(
                    extreme_scenes["max_ndvi"].abs(),
                    extreme_scenes["min_ndvi"].abs(),
                ).max()
            ),
            "n_scenes": int(len(extreme_scenes)),
            "note": (
                "Near-zero reflectance denominators can produce extreme NDVI; "
                "thresholds are sensitivity diagnostics, not silent clipping"
            ),
        },
        "mixed_pixel_sensitivity": {
            row["index"]: {
                "mean_soil_scenario_range": float(
                    row["mean_soil_scenario_range"]
                ),
                "max_soil_scenario_range": float(
                    row["max_soil_scenario_range"]
                ),
                "mean_vegetation_fraction_response": float(
                    row["mean_vegetation_fraction_response"]
                ),
                "relative_soil_sensitivity": float(
                    row["relative_soil_sensitivity"]
                ),
            }
            for _, row in mixed_summary.iterrows()
        },
        "provenance_status": PROVENANCE_STATUS,
        "limitations": [
            "Synthetic mixed-pixel experiments are not field observations.",
            "Five actual satellite dates; potential temporal dependence.",
            "Descriptive regression only; no causal interpretation.",
            "Extreme NDVI values are preserved; threshold analysis is diagnostic.",
            "No SEN2SR-Lite inference or model normalisation was applied.",
            "No physiological measurement or satellite observation was fabricated.",
        ],
    }


def run_analysis(
    summary_csv: str | Path = DEFAULT_SUMMARY_CSV,
    selected_csv: str | Path = DEFAULT_SELECTED_CSV,
    raster_dir: str | Path = DEFAULT_RASTER_DIR,
    kml_path: str | Path = DEFAULT_KML,
    table_dir: str | Path = DEFAULT_TABLE_DIR,
    figure_dir: str | Path = DEFAULT_FIGURE_DIR,
    metadata_path: str | Path = DEFAULT_METADATA,
    latex_path: str | Path = DEFAULT_LATEX,
    write_figures: bool = True,
    L: float = SAVI_L,
) -> dict[str, Any]:
    """Run the complete Phase 6 mathematical analysis."""
    table_directory = Path(table_dir)
    table_directory.mkdir(parents=True, exist_ok=True)

    symbolic_table = symbolic_derivatives_table(L)
    symbolic_table.to_csv(
        table_directory / "symbolic_derivatives.csv",
        index=False,
        encoding="utf-8",
    )
    export_latex_derivatives(latex_path, L)

    derivative_table = derivative_verification_table(L)
    derivative_table.to_csv(
        table_directory / "derivative_verification.csv",
        index=False,
        encoding="utf-8",
    )

    taylor_table = taylor_experiment_table(L=L)
    taylor_table.to_csv(
        table_directory / "taylor_approximation.csv",
        index=False,
        encoding="utf-8",
    )

    mixed_table = mixed_pixel_experiment(L=L)
    mixed_table.to_csv(
        table_directory / "mixed_pixel_experiment.csv",
        index=False,
        encoding="utf-8",
    )
    alpha_sensitivity = mixed_pixel_alpha_sensitivity(mixed_table)
    alpha_sensitivity.to_csv(
        table_directory / "mixed_pixel_alpha_sensitivity.csv",
        index=False,
        encoding="utf-8",
    )
    mixed_summary = mixed_pixel_sensitivity_summary(
        mixed_table, alpha_sensitivity
    )
    mixed_summary.to_csv(
        table_directory / "mixed_pixel_sensitivity.csv",
        index=False,
        encoding="utf-8",
    )

    series = load_temporal_series(summary_csv)
    changes = temporal_changes(series)
    changes.to_csv(
        table_directory / "temporal_changes.csv",
        index=False,
        encoding="utf-8",
    )
    gaps = temporal_gap_table()
    gaps.to_csv(
        table_directory / "temporal_gaps.csv",
        index=False,
        encoding="utf-8",
    )
    regression, residuals = temporal_regression(series)
    regression.to_csv(
        table_directory / "temporal_regression.csv",
        index=False,
        encoding="utf-8",
    )
    residuals.to_csv(
        table_directory / "temporal_regression_residuals.csv",
        index=False,
        encoding="utf-8",
    )

    aggregation = nonlinear_aggregation(
        selected_csv=selected_csv,
        raster_dir=raster_dir,
        summary_csv=summary_csv,
        kml_path=kml_path,
        L=L,
    )
    aggregation.to_csv(
        table_directory / "nonlinear_aggregation.csv",
        index=False,
        encoding="utf-8",
    )

    extreme_scenes, extreme_thresholds, extreme_scatter = (
        extreme_ndvi_diagnostics(
            selected_csv=selected_csv,
            raster_dir=raster_dir,
            summary_csv=summary_csv,
            kml_path=kml_path,
        )
    )
    extreme_scenes.to_csv(
        table_directory / "extreme_ndvi_scene_stats.csv",
        index=False,
        encoding="utf-8",
    )
    extreme_thresholds.to_csv(
        table_directory / "extreme_ndvi_threshold_sensitivity.csv",
        index=False,
        encoding="utf-8",
    )

    if write_figures:
        plot_response_surfaces(
            Path(figure_dir) / "fig_index_response_surfaces.png", L
        )
        plot_partial_derivatives(
            Path(figure_dir) / "fig_partial_derivative_sensitivity.png", L
        )
        plot_savi_derivatives(
            Path(figure_dir) / "fig_savi_derivatives.png", L
        )
        plot_mixed_pixel(
            mixed_table,
            Path(figure_dir) / "fig_mixed_pixel_vegetation_fraction.png",
        )
        plot_soil_brightness_sensitivity(
            alpha_sensitivity,
            Path(figure_dir) / "fig_soil_brightness_sensitivity.png",
        )
        plot_taylor_error(
            taylor_table,
            Path(figure_dir) / "fig_taylor_approximation_error.png",
        )
        plot_temporal_changes(
            series,
            regression,
            Path(figure_dir) / "fig_temporal_index_changes.png",
        )
        plot_temporal_rates(
            changes,
            Path(figure_dir) / "fig_temporal_rates.png",
        )
        plot_nonlinear_aggregation(
            aggregation,
            Path(figure_dir) / "fig_nonlinear_aggregation.png",
        )
        plot_extreme_ndvi(
            extreme_scatter,
            extreme_thresholds,
            Path(figure_dir) / "fig_extreme_ndvi_instability.png",
        )

    metadata = build_metadata(
        derivative_table,
        mixed_summary,
        series,
        regression,
        aggregation,
        extreme_scenes,
    )
    metadata["outputs"] = {
        "tables": sorted(
            path.name for path in table_directory.glob("*.csv")
        ),
        "figures": sorted(
            path.name
            for path in Path(figure_dir).glob("fig_*.png")
            if any(
                token in path.name
                for token in (
                    "response",
                    "derivative",
                    "mixed",
                    "soil",
                    "taylor",
                    "temporal",
                    "nonlinear",
                    "extreme",
                )
            )
        ),
        "latex": str(latex_path),
    }
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print(
        "Derivative verification: "
        f"max abs error = {derivative_table['max_abs_error'].max():.3e}; "
        f"passed = {bool(derivative_table['passed_1e_5'].all())}"
    )
    print(
        "Mixed-pixel sensitivity (mean soil-scenario range): "
        + ", ".join(
            f"{row['index']}={row['mean_soil_scenario_range']:.4f}"
            for _, row in mixed_summary.iterrows()
        )
    )
    print(
        "Temporal regression slopes per day: "
        + ", ".join(
            f"{row['variant']}-{row['index']}={row['slope_per_day']:+.5f}"
            for _, row in regression.iterrows()
        )
    )
    print(
        "Nonlinear aggregation: "
        f"max |mean(index) - index(mean)| = "
        f"{aggregation['difference'].abs().max():.5f}; "
        f"max Phase 5 consistency difference = "
        f"{aggregation['difference_vs_phase5'].abs().max():.3e}"
    )
    print(
        "Extreme NDVI outside polygons: "
        "max |NDVI| = "
        f"{np.maximum(extreme_scenes['max_ndvi'].abs(), extreme_scenes['min_ndvi'].abs()).max():.3f}; "
        f"scenes = {len(extreme_scenes)}"
    )
    return {
        "symbolic": symbolic_table,
        "derivative_verification": derivative_table,
        "taylor": taylor_table,
        "mixed_pixel": mixed_table,
        "mixed_alpha_sensitivity": alpha_sensitivity,
        "mixed_sensitivity": mixed_summary,
        "temporal_series": series,
        "temporal_changes": changes,
        "temporal_gaps": gaps,
        "temporal_regression": regression,
        "temporal_residuals": residuals,
        "nonlinear_aggregation": aggregation,
        "extreme_ndvi_scenes": extreme_scenes,
        "extreme_ndvi_thresholds": extreme_thresholds,
        "extreme_ndvi_scatter": extreme_scatter,
        "metadata": metadata,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", default=str(DEFAULT_SUMMARY_CSV))
    parser.add_argument("--selected-csv", default=str(DEFAULT_SELECTED_CSV))
    parser.add_argument("--raster-dir", default=str(DEFAULT_RASTER_DIR))
    parser.add_argument("--kml", default=str(DEFAULT_KML))
    parser.add_argument("--table-dir", default=str(DEFAULT_TABLE_DIR))
    parser.add_argument("--figure-dir", default=str(DEFAULT_FIGURE_DIR))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--latex", default=str(DEFAULT_LATEX))
    parser.add_argument("--savi-l", type=float, default=SAVI_L)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    run_analysis(
        summary_csv=args.summary_csv,
        selected_csv=args.selected_csv,
        raster_dir=args.raster_dir,
        kml_path=args.kml,
        table_dir=args.table_dir,
        figure_dir=args.figure_dir,
        metadata_path=args.metadata,
        latex_path=args.latex,
        write_figures=not args.no_figures,
        L=args.savi_l,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
