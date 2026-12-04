"""Evaluate sensitivity to satellite-field temporal alignment."""

from pathlib import Path

import pandas as pd

from src.correlation_analysis import calculate_correlations


TABLE_DIR = Path("outputs/tables")

KEYS = [
    "variant",
    "index",
    "resolution",
    "thermal_variable",
]


def evaluate_temporal_offsets(df):

    records = []

    for max_offset in (2, 1, 0):

        subset = df[
            df["signed_day_offset"].abs() <= max_offset
        ].copy()

        result = calculate_correlations(subset)

        result["max_allowed_offset_days"] = max_offset

        result["included_field_dates"] = ";".join(
            sorted(subset["field_date"].unique())
        )

        result["correlation_status"] = (
            result["n_paired_dates"].apply(
                lambda n: (
                    "exploratory"
                    if n >= 3
                    else "insufficient_observations"
                )
            )
        )

        records.append(result)

    return pd.concat(records, ignore_index=True)


def compare_offset_scenarios(results):

    full = results[
        results["max_allowed_offset_days"].eq(2)
    ]

    restricted = results[
        results["max_allowed_offset_days"].eq(1)
    ]

    comparison = full.merge(
        restricted,
        on=KEYS,
        suffixes=("_full", "_restricted"),
        validate="one_to_one",
    )

    comparison["delta_pearson"] = (
        comparison["pearson_r_restricted"]
        - comparison["pearson_r_full"]
    )

    comparison["delta_spearman"] = (
        comparison["spearman_rho_restricted"]
        - comparison["spearman_rho_full"]
    )

    return comparison


def main():

    df = pd.read_csv(
        TABLE_DIR / "integrated_matched_observations.csv"
    )

    results = evaluate_temporal_offsets(df)

    comparison = compare_offset_scenarios(results)

    assert len(results) == 144
    assert len(comparison) == 48

    same_day = results[
        results["max_allowed_offset_days"].eq(0)
    ]

    assert same_day["n_paired_dates"].eq(2).all()

    assert same_day[
        ["pearson_r", "spearman_rho"]
    ].isna().all().all()

    results.to_csv(
        TABLE_DIR / "temporal_offset_sensitivity.csv",
        index=False,
    )

    comparison.to_csv(
        TABLE_DIR / "temporal_offset_comparison.csv",
        index=False,
    )

    print("\nTEMPORAL ALIGNMENT SCENARIOS")

    print(
        results.groupby("max_allowed_offset_days")[
            "n_paired_dates"
        ].agg(["min", "max", "count"])
    )

    print("\nLEAF TEMPERATURE AND DELTA T")

    focus = comparison[
        comparison["thermal_variable"].isin([
            "leaf_temperature_c_mean",
            "delta_temperature_c_mean",
        ])
    ]

    print(
        focus[[
            "variant",
            "index",
            "resolution",
            "thermal_variable",
            "pearson_r_full",
            "pearson_r_restricted",
            "delta_pearson",
            "delta_spearman",
        ]].round(6).to_string(index=False)
    )

    print("\nScenario records:", len(results))
    print("Offset comparisons:", len(comparison))

    print("\nTEMPORAL OFFSET SENSITIVITY COMPLETED")


if __name__ == "__main__":
    main()
