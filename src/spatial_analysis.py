"""Vegetation indices on the SEN2SR-Lite reconstructed grid."""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from src.provenance import RECONSTRUCTED_PROVENANCE_STATUS

from src.vegetation_indices import (
    INDEX_NAMES,
    DEFAULT_SELECTED_CSV,
    DEFAULT_SAVI_L,
    SUMMARY_COLUMNS,
    compute_index,
    load_geometries,
    zonal_statistics,
    write_index_geotiff,
    align_scl_to_optical,
    SCL_VALID_CLASSES,
)

from src.super_resolution import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RASTER_DIR,
)

INDEX_DIR = Path("data/processed/reconstructed_indices")
TABLE_DIR = Path("outputs/tables")


def run_pipeline():
    selected = pd.read_csv(DEFAULT_SELECTED_CSV)
    geometries, _ = load_geometries()

    records = []
    raster_count = 0

    assert len(selected) == 5
    assert selected["scene_id"].is_unique
    assert set(geometries) == {"V1", "V2"}

    for _, row in selected.iterrows():
        scene = str(row["scene_id"])
        field_date = str(row["field_date"])

        path = (
            DEFAULT_OUTPUT_DIR
            / scene
            / "super_resolved_bands.tif"
        )

        with rasterio.open(path) as src:
            assert src.res == (2.5, 2.5)
            assert src.crs is not None

            red = src.read(
                src.descriptions.index("B04") + 1
            )
            nir = src.read(
                src.descriptions.index("B08") + 1
            )
            profile = src.profile.copy()

        scl = align_scl_to_optical(
            DEFAULT_RASTER_DIR / scene / "SCL.tif",
            profile,
        )

        scl_valid = np.isin(scl, SCL_VALID_CLASSES)

        valid = (
            np.isfinite(red)
            & np.isfinite(nir)
            & scl_valid
        )

        for name in INDEX_NAMES:
            array = compute_index(
                name, nir, red, DEFAULT_SAVI_L
            )

            array = np.where(
                valid, array, np.nan
            ).astype("float32")

            output = (
                INDEX_DIR
                / f"{field_date}_{scene}_{name}.tif"
            )

            write_index_geotiff(
                array,
                output,
                profile,
                {
                    "index": name,
                    "scene_id": scene,
                    "field_date": field_date,
                    "acquisition_date": row["acquisition_date"],
                    "resolution_m": 2.5,
                    "source": "SEN2SR-Lite",
                    "scale_factor": 4,
                    "savi_l": DEFAULT_SAVI_L,
                    "reflectance_rescaled": False,
                    "scl_valid_classes": "4,5",
                    "provenance_status": PROVENANCE_STATUS,
                },
            )

            raster_count += 1

            for variant, geometry in geometries.items():
                stats = zonal_statistics(
                    array,
                    geometry,
                    profile["transform"],
                    profile["crs"],
                    scl_valid_mask=scl_valid,
                )

                records.append({
                    "field_date": field_date,
                    "acquisition_date": row["acquisition_date"],
                    "acquisition_datetime": row["acquisition_datetime"],
                    "signed_day_offset": int(row["signed_day_offset"]),
                    "scene_id": scene,
                    "index": name,
                    "variant": variant,
                    "provenance_status": PROVENANCE_STATUS,
                    **stats,
                    "independent_observations": 1,
                })

        print("Processed:", scene)

    summary = pd.DataFrame(
        records, columns=SUMMARY_COLUMNS
    )

    assert raster_count == 15
    assert len(summary) == 30

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    output = TABLE_DIR / "reconstructed_index_summary.csv"
    summary.to_csv(output, index=False)

    print("\nReconstructed rasters:", raster_count)
    print("Summary records:", len(summary))
    print("Saved:", output)

    return summary


if __name__ == "__main__":
    run_pipeline()
