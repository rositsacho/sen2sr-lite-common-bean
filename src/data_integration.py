"""Integrate satellite, physiological and meteorological observations."""

from pathlib import Path

import numpy as np
import pandas as pd

from .provenance import (
    MODEL_NORMALIZATION_PROVENANCE_STATUS,
    integrated_status,
)


TABLE_DIR = Path("outputs/tables")
PROCESSED_DIR = Path("data/processed")

KEYS = ["field_date", "variant"]

INDEX_NAMES = ("NDVI", "SAVI", "MSAVI2")


def prepare_temperature(leaf):

    keys = KEYS + [
        "phenological_stage",
        "provenance_status",
    ]

    assert not leaf.duplicated(
        KEYS + ["variable"]
    ).any()

    wide = leaf.pivot(
        index=keys,
        columns="variable",
        values=["mean", "std", "n"],
    )

    wide.columns = [
        f"{variable}_{statistic}"
        for statistic, variable in wide.columns
    ]

    wide = wide.reset_index()

    return wide.rename(columns={
        "provenance_status": "leaf_provenance_status"
    })


def prepare_indices(df, suffix):

    assert not df.duplicated(
        KEYS + ["index"]
    ).any()

    assert set(df["index"]) == set(INDEX_NAMES)

    wide = df.pivot(
        index=KEYS,
        columns="index",
        values="area_weighted_mean",
    )

    wide.columns = [
        f"{name}_{suffix}"
        for name in wide.columns
    ]

    return wide.reset_index()


def integrate(leaf, weather, native, reconstructed, selected):

    temperature = prepare_temperature(leaf)

    weather = weather[[
        "field_date",
        "phenological_stage",
        "air_tmin_c",
        "air_tmax_c",
        "air_temperature_12_14_c",
        "provenance_status",
    ]].rename(columns={
        "provenance_status": "weather_provenance_status"
    })

    result = temperature.merge(
        weather,
        on=["field_date", "phenological_stage"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    assert result["_merge"].eq("both").all()

    result = result.drop(columns="_merge")

    expected_delta = (
        result["leaf_temperature_c_mean"]
        - result["air_temperature_12_14_c"]
    )

    np.testing.assert_allclose(
        result["delta_temperature_c_mean"],
        expected_delta,
        atol=1e-8,
        rtol=0,
    )

    acquisition_keys = [
        "field_date",
        "acquisition_date",
        "acquisition_datetime",
        "signed_day_offset",
        "scene_id",
    ]

    for df in (native, reconstructed):

        alignment = df[acquisition_keys].drop_duplicates()

        checked = alignment.merge(
            selected[acquisition_keys],
            on=acquisition_keys,
            how="outer",
            validate="one_to_one",
            indicator=True,
        )

        assert checked["_merge"].eq("both").all()

    result = result.merge(
        selected[acquisition_keys + [
            "scene_cloud_cover",
            "v1_valid_coverage",
            "v2_valid_coverage",
        ]],
        on="field_date",
        how="left",
        validate="many_to_one",
    )

    result = result.merge(
        prepare_indices(native, "10m"),
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    result = result.merge(
        prepare_indices(reconstructed, "2_5m"),
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    result["satellite_available"] = (
        result["scene_id"].notna()
    )

    result["satellite_status"] = np.where(
        result["satellite_available"],
        "matched",
        "missing_acquisition",
    )

    result["absolute_day_offset"] = (
        result["signed_day_offset"].abs()
    )

    result["local_scl_valid_coverage"] = np.where(
        result["variant"].eq("V1"),
        result["v1_valid_coverage"],
        result["v2_valid_coverage"],
    )

    for name in INDEX_NAMES:

        result[f"{name}_delta_resolution"] = (
            result[f"{name}_2_5m"]
            - result[f"{name}_10m"]
        )

    result["satellite_provenance_status"] = (
        MODEL_NORMALIZATION_PROVENANCE_STATUS
    )

    result["provenance_status"] = integrated_status(
        result["leaf_provenance_status"].iloc[0],
        result["weather_provenance_status"].iloc[0],
        MODEL_NORMALIZATION_PROVENANCE_STATUS,
    )

    result["analysis_status"] = (
        "exploratory_confirmed_field_data_unverified_model_normalization"
    )

    index_columns = [
        f"{name}_{suffix}"
        for name in INDEX_NAMES
        for suffix in ("10m", "2_5m")
    ]

    matched = result["satellite_available"]

    assert result.loc[
        matched, index_columns
    ].notna().all().all()

    assert result.loc[
        ~matched, index_columns
    ].isna().all().all()

    assert len(result) == 12
    assert matched.sum() == 10
    assert (~matched).sum() == 2

    assert not result.duplicated(KEYS).any()

    return result.sort_values(KEYS).reset_index(drop=True)


def main():

    leaf = pd.read_csv(
        TABLE_DIR / "leaf_temperature_summary.csv"
    )

    weather = pd.read_csv(
        PROCESSED_DIR / "weather_observations.csv"
    )

    native = pd.read_csv(
        TABLE_DIR / "native_index_summary.csv"
    )

    reconstructed = pd.read_csv(
        TABLE_DIR / "reconstructed_index_summary.csv"
    )

    selected = pd.read_csv(
        TABLE_DIR / "selected_acquisitions.csv"
    )

    result = integrate(
        leaf,
        weather,
        native,
        reconstructed,
        selected,
    )

    matched = result[
        result["satellite_available"]
    ].copy()

    result.to_csv(
        TABLE_DIR / "integrated_field_satellite.csv",
        index=False,
    )

    matched.to_csv(
        TABLE_DIR / "integrated_matched_observations.csv",
        index=False,
    )

    print("\nINTEGRATED DATASET")

    columns = [
        "field_date",
        "variant",
        "leaf_temperature_c_mean",
        "air_temperature_12_14_c",
        "delta_temperature_c_mean",
        "NDVI_10m",
        "NDVI_2_5m",
        "SAVI_10m",
        "SAVI_2_5m",
        "MSAVI2_10m",
        "MSAVI2_2_5m",
        "satellite_status",
    ]

    print(
        result[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nTotal field-date-zone records:", len(result))
    print("Matched satellite records:", len(matched))
    print("Missing satellite records:", len(result) - len(matched))

    print("\nMatched dates per variant:")

    print(
        matched.groupby("variant")[
            "field_date"
        ].nunique()
    )

    print("\nTemperature consistency: PASSED")
    print("Satellite alignment: PASSED")
    print("Duplicate key validation: PASSED")
    print("DATA INTEGRATION COMPLETED")


if __name__ == "__main__":
    main()
