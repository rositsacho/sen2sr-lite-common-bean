"""Assess correlation sensitivity to individual observation dates."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.correlation_analysis import (
    calculate_correlations,
)


TABLE_DIR = Path("outputs/tables")

KEYS = [
    "variant",
    "index",
    "resolution",
    "thermal_variable",
]


def leave_one_date_out(df):

    dates = sorted(df["field_date"].unique())

    full = calculate_correlations(df)

    records = []

    for omitted_date in dates:

        subset = df[
            df["field_date"].ne(omitted_date)
        ]

        result = calculate_correlations(subset)

        result["omitted_date"] = omitted_date

        records.append(result)

    details = pd.concat(
        records,
        ignore_index=True,
    )

    details = details.merge(
        full[KEYS + [
            "pearson_r",
            "spearman_rho",
        ]],
        on=KEYS,
        suffixes=("_loo", "_full"),
        validate="many_to_one",
    )

    for method in ("pearson_r", "spearman_rho"):

        details[f"{method}_difference"] = (
            details[f"{method}_loo"]
            - details[f"{method}_full"]
        )

    return details


def summarize_sensitivity(details):

    records = []

    for keys, group in details.groupby(KEYS):

        for method in ("pearson_r", "spearman_rho"):

            values = group[
                f"{method}_loo"
            ].to_numpy(dtype=float)

            full = float(
                group[f"{method}_full"].iloc[0]
            )

            valid = np.isfinite(values)

            finite_values = values[valid]

            if len(finite_values) == 0:
                minimum = maximum = mean = std = np.nan
            else:
                minimum = float(finite_values.min())
                maximum = float(finite_values.max())
                mean = float(finite_values.mean())

                std = (
                    float(finite_values.std(ddof=1))
                    if len(finite_values) > 1
                    else np.nan
                )

            max_deviation = np.nan
            influential_date = None
            sign_changes = None

            if np.isfinite(full) and valid.any():

                differences = np.abs(
                    values - full
                )

                position = int(
                    np.nanargmax(differences)
                )

                max_deviation = float(
                    differences[position]
                )

                influential_date = group[
                    "omitted_date"
                ].iloc[position]

                sign_changes = int(
                    np.sum(
                        finite_values * full < 0
                    )
                )

            record = dict(zip(KEYS, keys))

            record.update({
                "method": method,
                "full_correlation": full,
                "n_loo_runs": len(values),
                "n_valid_loo_runs": int(valid.sum()),
                "loo_min": minimum,
                "loo_max": maximum,
                "loo_mean": mean,
                "loo_std": std,
                "loo_range": maximum - minimum,
                "max_absolute_deviation": max_deviation,
                "most_influential_date": influential_date,
                "sign_reversals": sign_changes,
                "provenance_status": group["provenance_status"].iloc[0],
                "interpretation": "exploratory_only",
            })

            records.append(record)

    return pd.DataFrame(records)


def main():

    df = pd.read_csv(
        TABLE_DIR / "integrated_matched_observations.csv"
    )

    assert df["field_date"].nunique() == 5

    details = leave_one_date_out(df)

    summary = summarize_sensitivity(details)

    assert len(details) == 240
    assert len(summary) == 96

    assert details["n_paired_dates"].eq(4).all()

    details.to_csv(
        TABLE_DIR / "correlation_loo_details.csv",
        index=False,
    )

    summary.to_csv(
        TABLE_DIR / "correlation_loo_summary.csv",
        index=False,
    )

    print("\nLEAVE-ONE-DATE-OUT SENSITIVITY")

    focus = summary[
        summary["thermal_variable"].isin([
            "leaf_temperature_c_mean",
            "delta_temperature_c_mean",
        ])
        & summary["method"].eq("pearson_r")
    ]

    columns = [
        "variant",
        "index",
        "resolution",
        "thermal_variable",
        "full_correlation",
        "loo_min",
        "loo_max",
        "loo_range",
        "max_absolute_deviation",
        "most_influential_date",
        "sign_reversals",
    ]

    print(
        focus[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nMOST SENSITIVE CORRELATIONS")

    print(
        summary.sort_values(
            "max_absolute_deviation",
            ascending=False,
        )[[
            "variant",
            "index",
            "resolution",
            "thermal_variable",
            "method",
            "max_absolute_deviation",
            "most_influential_date",
        ]].head(10).round(6).to_string(index=False)
    )

    print("\nDetailed LOO records:", len(details))
    print("Sensitivity summaries:", len(summary))
    print("Paired dates per LOO run: 4")

    print("\nCORRELATION SENSITIVITY COMPLETED")


if __name__ == "__main__":
    main()
