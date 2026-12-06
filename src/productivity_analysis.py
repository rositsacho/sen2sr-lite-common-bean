"""Descriptive analysis of common bean productivity."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.correlation_analysis import (
    pearson_correlation,
    spearman_correlation,
)

from src.provenance import UNCONFIRMED_PROVENANCE_STATUS


TABLE_DIR = Path("outputs/tables")
PROCESSED_DIR = Path("data/processed")

VARIABLES = (
    "pod_count",
    "yield_g",
    "mean_pod_weight_g",
)


def prepare_productivity(df):

    df = df.copy()

    assert set(df["variant"]) == {"V1", "V2"}

    assert not df.duplicated(
        ["variant", "plant_id"]
    ).any()

    assert df.groupby("variant").size().eq(20).all()

    values = df[
        ["pod_count", "yield_g"]
    ].to_numpy(dtype=float)

    assert np.isfinite(values).all()
    assert df["pod_count"].gt(0).all()
    assert df["yield_g"].ge(0).all()

    assert np.equal(
        df["pod_count"],
        np.floor(df["pod_count"]),
    ).all()

    df["mean_pod_weight_g"] = (
        df["yield_g"] / df["pod_count"]
    )

    return df


def summarize_productivity(df):

    records = []

    for variant, group in df.groupby("variant"):

        provenance = (
            group["provenance_status"].iloc[0]
            if "provenance_status" in group.columns
            else UNCONFIRMED_PROVENANCE_STATUS
        )

        for variable in VARIABLES:

            x = group[variable].to_numpy(dtype=float)

            mean = float(x.mean())
            std = float(x.std(ddof=1))

            records.append({
                "variant": variant,
                "variable": variable,
                "n_plants": len(x),
                "mean": mean,
                "median": float(np.median(x)),
                "std": std,
                "variance": float(x.var(ddof=1)),
                "min": float(x.min()),
                "max": float(x.max()),
                "q1": float(np.quantile(x, 0.25)),
                "q3": float(np.quantile(x, 0.75)),
                "cv_percent": (
                    100 * std / mean
                    if mean != 0
                    else np.nan
                ),
                "provenance_status": provenance,
                "interpretation": "descriptive_only",
            })

    return pd.DataFrame(records)


def compare_productivity(summary):

    v1 = summary[summary["variant"].eq("V1")]
    v2 = summary[summary["variant"].eq("V2")]

    result = v1.merge(
        v2,
        on="variable",
        suffixes=("_V1", "_V2"),
        validate="one_to_one",
    )

    result["absolute_difference_V2_minus_V1"] = (
        result["mean_V2"] - result["mean_V1"]
    )

    result["relative_difference_percent"] = (
        100
        * result["absolute_difference_V2_minus_V1"]
        / result["mean_V1"].replace(0, np.nan)
    )

    return result


def productivity_correlations(df):

    records = []

    for variant, group in df.groupby("variant"):

        x = group["pod_count"]
        y = group["yield_g"]

        provenance = (
            group["provenance_status"].iloc[0]
            if "provenance_status" in group.columns
            else UNCONFIRMED_PROVENANCE_STATUS
        )

        records.append({
            "variant": variant,
            "n_plants": len(group),
            "pearson_r": pearson_correlation(x, y),
            "spearman_rho": spearman_correlation(x, y),
            "provenance_status": provenance,
            "interpretation": "descriptive_only",
        })

    return pd.DataFrame(records)


def main():

    df = pd.read_csv(
        PROCESSED_DIR / "productivity.csv"
    )

    df = prepare_productivity(df)

    summary = summarize_productivity(df)

    comparison = compare_productivity(summary)

    correlations = productivity_correlations(df)

    assert len(df) == 40
    assert len(summary) == 6
    assert len(comparison) == 3
    assert len(correlations) == 2

    df.to_csv(
        TABLE_DIR / "productivity_derived.csv",
        index=False,
    )

    summary.to_csv(
        TABLE_DIR / "productivity_extended_summary.csv",
        index=False,
    )

    comparison.to_csv(
        TABLE_DIR / "productivity_comparison.csv",
        index=False,
    )

    correlations.to_csv(
        TABLE_DIR / "productivity_correlations.csv",
        index=False,
    )

    print("\nPRODUCTIVITY SUMMARY")

    print(
        summary[[
            "variant",
            "variable",
            "n_plants",
            "mean",
            "median",
            "std",
            "cv_percent",
        ]].round(6).to_string(index=False)
    )

    print("\nV2 MINUS V1 PRODUCTIVITY DIFFERENCES")

    print(
        comparison[[
            "variable",
            "mean_V1",
            "mean_V2",
            "absolute_difference_V2_minus_V1",
            "relative_difference_percent",
        ]].round(6).to_string(index=False)
    )

    print("\nPOD COUNT AND YIELD CORRELATIONS")

    print(
        correlations.round(6).to_string(index=False)
    )

    print("\nPlant records:", len(df))
    print("Summary records:", len(summary))
    print("Productivity comparisons:", len(comparison))

    print("\nPRODUCTIVITY ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
