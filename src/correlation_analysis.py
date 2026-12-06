"""Exploratory correlations between thermal and spectral observations."""

from pathlib import Path

import numpy as np
import pandas as pd

from .provenance import (
    MODEL_NORMALIZATION_PROVENANCE_STATUS,
    unique_label,
)


TABLE_DIR = Path("outputs/tables")

INDEX_NAMES = ("NDVI", "SAVI", "MSAVI2")

RESOLUTIONS = ("10m", "2_5m")

THERMAL_VARIABLES = (
    "leaf_temperature_c_mean",
    "delta_temperature_c_mean",
    "air_temperature_12_14_c",
    "air_tmax_c",
)


def pearson_correlation(x, y):

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("Inputs must be paired one-dimensional arrays")

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan

    xc = x - x.mean()
    yc = y - y.mean()

    denominator = np.sqrt(
        np.sum(xc ** 2) * np.sum(yc ** 2)
    )

    if denominator == 0:
        return np.nan

    return float(
        np.clip(
            np.sum(xc * yc) / denominator,
            -1.0,
            1.0,
        )
    )


def spearman_correlation(x, y):

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("Inputs must be paired one-dimensional arrays")

    valid = np.isfinite(x) & np.isfinite(y)

    xr = pd.Series(x[valid]).rank(method="average")
    yr = pd.Series(y[valid]).rank(method="average")

    return pearson_correlation(xr, yr)


def calculate_correlations(df):

    records = []

    for variant, group in df.groupby("variant"):

        provenance = (
            unique_label(group["provenance_status"])
            if "provenance_status" in group.columns
            else MODEL_NORMALIZATION_PROVENANCE_STATUS
        )

        for index in INDEX_NAMES:

            for resolution in RESOLUTIONS:

                index_column = f"{index}_{resolution}"

                for thermal in THERMAL_VARIABLES:

                    pairs = group[
                        [thermal, index_column]
                    ].dropna()

                    x = pairs[thermal].to_numpy()
                    y = pairs[index_column].to_numpy()

                    pearson = pearson_correlation(x, y)
                    spearman = spearman_correlation(x, y)

                    records.append({
                        "variant": variant,
                        "index": index,
                        "resolution": resolution,
                        "thermal_variable": thermal,
                        "n_paired_dates": len(pairs),
                        "pearson_r": pearson,
                        "spearman_rho": spearman,
                        "provenance_status": provenance,
                        "interpretation": "exploratory_only",
                    })

    return pd.DataFrame(records)


def compare_correlations(results):

    keys = [
        "variant",
        "index",
        "thermal_variable",
    ]

    native = results[
        results["resolution"].eq("10m")
    ]

    reconstructed = results[
        results["resolution"].eq("2_5m")
    ]

    comparison = native.merge(
        reconstructed,
        on=keys,
        suffixes=("_10m", "_2_5m"),
        validate="one_to_one",
    )

    comparison["delta_pearson"] = (
        comparison["pearson_r_2_5m"]
        - comparison["pearson_r_10m"]
    )

    comparison["delta_spearman"] = (
        comparison["spearman_rho_2_5m"]
        - comparison["spearman_rho_10m"]
    )

    comparison["delta_absolute_pearson"] = (
        comparison["pearson_r_2_5m"].abs()
        - comparison["pearson_r_10m"].abs()
    )

    return comparison


def main():

    df = pd.read_csv(
        TABLE_DIR / "integrated_matched_observations.csv"
    )

    assert len(df) == 10

    assert not df.duplicated(
        ["field_date", "variant"]
    ).any()

    results = calculate_correlations(df)

    comparison = compare_correlations(results)

    assert len(results) == 48
    assert len(comparison) == 24

    assert results["n_paired_dates"].eq(5).all()

    results.to_csv(
        TABLE_DIR / "thermal_spectral_correlations.csv",
        index=False,
    )

    comparison.to_csv(
        TABLE_DIR / "correlation_resolution_comparison.csv",
        index=False,
    )

    print("\nTHERMAL-SPECTRAL CORRELATIONS")

    print(
        results[[
            "variant",
            "index",
            "resolution",
            "thermal_variable",
            "n_paired_dates",
            "pearson_r",
            "spearman_rho",
        ]].round(6).to_string(index=False)
    )

    print("\nRESOLUTION COMPARISON")

    print(
        comparison[[
            "variant",
            "index",
            "thermal_variable",
            "pearson_r_10m",
            "pearson_r_2_5m",
            "delta_pearson",
            "delta_spearman",
        ]].round(6).to_string(index=False)
    )

    print("\nCorrelation records:", len(results))
    print("Resolution comparisons:", len(comparison))
    print("Paired dates per correlation: 5")

    print("\nCORRELATION ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
