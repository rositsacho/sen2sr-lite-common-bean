"""Comparison of native and reconstructed vegetation indices."""

from pathlib import Path

import numpy as np
import pandas as pd

TABLE_DIR = Path("outputs/tables")

KEYS = [
    "field_date",
    "acquisition_date",
    "scene_id",
    "index",
    "variant",
]


def compare_resolutions(native, reconstructed):
    """Match zone-date observations across spatial resolutions."""

    df = native.merge(
        reconstructed,
        on=KEYS,
        suffixes=("_10m", "_2_5m"),
        validate="one_to_one",
        how="outer",
        indicator=True,
    )

    if not df["_merge"].eq("both").all():
        raise ValueError("Unmatched resolution observations")

    df = df.drop(columns="_merge")

    df["delta_mean"] = (
        df["mean_2_5m"] - df["mean_10m"]
    )

    df["delta_weighted_mean"] = (
        df["area_weighted_mean_2_5m"]
        - df["area_weighted_mean_10m"]
    )

    df["delta_valid_area_m2"] = (
        df["valid_area_m2_2_5m"]
        - df["valid_area_m2_10m"]
    )

    df["delta_std"] = (
        df["std_2_5m"] - df["std_10m"]
    )

    df["pixel_count_ratio"] = (
        df["n_valid_pixels_2_5m"]
        / df["n_valid_pixels_10m"].replace(0, np.nan)
    )

    if not np.isfinite(df["delta_weighted_mean"]).all():
        raise ValueError("Non-finite zonal differences")

    records = []

    for name, group in df.groupby("index"):
        d = group["delta_weighted_mean"].to_numpy()

        records.append({
            "index": name,
            "comparisons": len(d),
            "MAE": np.mean(np.abs(d)),
            "RMSE": np.sqrt(np.mean(d**2)),
            "Bias": np.mean(d),
            "Max_abs_difference": np.max(np.abs(d)),
            "Max_abs_area_difference_m2": np.max(
                np.abs(group["delta_valid_area_m2"])
            ),
        })

    return df, pd.DataFrame(records)


def main():
    native = pd.read_csv(
        TABLE_DIR / "native_index_summary.csv"
    )

    reconstructed = pd.read_csv(
        TABLE_DIR / "reconstructed_index_summary.csv"
    )

    comparison, metrics = compare_resolutions(
        native, reconstructed
    )

    assert len(comparison) == 30
    assert len(metrics) == 3

    comparison.to_csv(
        TABLE_DIR / "resolution_comparison.csv",
        index=False,
    )

    metrics.to_csv(
        TABLE_DIR / "resolution_comparison_metrics.csv",
        index=False,
    )

    print(metrics.round(6).to_string(index=False))
    print("\nResolution comparison completed.")


if __name__ == "__main__":
    main()
