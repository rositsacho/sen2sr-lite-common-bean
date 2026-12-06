"""Compare thermal and spectral differences between V1 and V2."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.correlation_analysis import (
    pearson_correlation,
    spearman_correlation,
)

from src.provenance import (
    MODEL_NORMALIZATION_PROVENANCE_STATUS,
    unique_label,
)


TABLE_DIR = Path("outputs/tables")

INDEX_NAMES = ("NDVI", "SAVI", "MSAVI2")
RESOLUTIONS = ("10m", "2_5m")


def compare_variants(df):

    assert not df.duplicated(
        ["field_date", "variant"]
    ).any()

    v1 = df[df["variant"].eq("V1")]
    v2 = df[df["variant"].eq("V2")]

    paired = v1.merge(
        v2,
        on="field_date",
        suffixes=("_V1", "_V2"),
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    assert paired["_merge"].eq("both").all()

    result = pd.DataFrame({
        "field_date": paired["field_date"],
        "phenological_stage":
            paired["phenological_stage_V1"],
        "acquisition_date":
            paired["acquisition_date_V1"],
        "signed_day_offset":
            paired["signed_day_offset_V1"],
        "air_temperature_12_14_c":
            paired["air_temperature_12_14_c_V1"],
        "air_tmax_c":
            paired["air_tmax_c_V1"],
        "satellite_available":
            paired["satellite_available_V1"],
    })

    np.testing.assert_allclose(
        paired["air_temperature_12_14_c_V1"],
        paired["air_temperature_12_14_c_V2"],
    )

    for variable in (
        "leaf_temperature_c_mean",
        "delta_temperature_c_mean",
    ):

        result[f"{variable}_difference"] = (
            paired[f"{variable}_V2"]
            - paired[f"{variable}_V1"]
        )

    np.testing.assert_allclose(
        result["leaf_temperature_c_mean_difference"],
        result["delta_temperature_c_mean_difference"],
        atol=1e-8,
        rtol=0,
    )

    for index in INDEX_NAMES:

        for resolution in RESOLUTIONS:

            column = f"{index}_{resolution}"

            result[f"{column}_difference"] = (
                paired[f"{column}_V2"]
                - paired[f"{column}_V1"]
            )

        result[f"{index}_contrast_change"] = (
            result[f"{index}_2_5m_difference"]
            - result[f"{index}_10m_difference"]
        )

    result["provenance_status"] = (
        unique_label(df["provenance_status"])
        if "provenance_status" in df.columns
        else MODEL_NORMALIZATION_PROVENANCE_STATUS
    )
    result["interpretation"] = "exploratory_only"

    return result.sort_values(
        "field_date"
    ).reset_index(drop=True)


def calculate_contrast_correlations(df):

    records = []

    provenance = (
        unique_label(df["provenance_status"])
        if "provenance_status" in df.columns
        else MODEL_NORMALIZATION_PROVENANCE_STATUS
    )

    thermal = "leaf_temperature_c_mean_difference"

    for index in INDEX_NAMES:

        for resolution in RESOLUTIONS:

            spectral = f"{index}_{resolution}_difference"

            pairs = df[
                [thermal, spectral]
            ].dropna()

            records.append({
                "index": index,
                "resolution": resolution,
                "n_paired_dates": len(pairs),
                "pearson_r": pearson_correlation(
                    pairs[thermal],
                    pairs[spectral],
                ),
                "spearman_rho": spearman_correlation(
                    pairs[thermal],
                    pairs[spectral],
                ),
                "provenance_status": provenance,
                "interpretation": "exploratory_only",
            })

    return pd.DataFrame(records)


def main():

    df = pd.read_csv(
        TABLE_DIR / "integrated_field_satellite.csv"
    )

    contrasts = compare_variants(df)

    correlations = calculate_contrast_correlations(
        contrasts
    )

    assert len(contrasts) == 6
    assert len(correlations) == 6
    assert correlations["n_paired_dates"].eq(5).all()

    contrasts.to_csv(
        TABLE_DIR / "variant_contrasts.csv",
        index=False,
    )

    correlations.to_csv(
        TABLE_DIR / "variant_contrast_correlations.csv",
        index=False,
    )

    print("\nV2 MINUS V1 CONTRASTS")

    print(
        contrasts.round(6).to_string(index=False)
    )

    print("\nTHERMAL CONTRAST SUMMARY")

    print(
        contrasts[
            "leaf_temperature_c_mean_difference"
        ].describe().round(6)
    )

    print("\nTHERMAL-SPECTRAL CONTRAST CORRELATIONS")

    print(
        correlations.round(6).to_string(index=False)
    )

    print("\nContrast dates:", len(contrasts))
    print("Correlation records:", len(correlations))

    print("\nVARIANT COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
