"""Assess zonal sensitivity to boundary pixels and index range flags."""

import numpy as np
import pandas as pd
import rasterio

from src.vegetation_indices import (
    DEFAULT_SELECTED_CSV,
    DEFAULT_INDEX_DIR,
    load_geometries,
    reproject_geometry,
    rasterize_polygon,
    fractional_pixel_weights,
)

from src.spatial_analysis import INDEX_DIR, TABLE_DIR


def weighted_mean(values, weights):
    if weights.sum() <= 0:
        return np.nan

    return float(np.sum(values * weights) / weights.sum())


def main():

    selected = pd.read_csv(DEFAULT_SELECTED_CSV)
    geometries, _ = load_geometries()
    records = []

    for _, row in selected.iterrows():

        scene = row["scene_id"]
        field_date = row["field_date"]

        for resolution, directory in [
            ("10m", DEFAULT_INDEX_DIR),
            ("2.5m", INDEX_DIR),
        ]:

            for index in ("NDVI", "SAVI", "MSAVI2"):

                path = directory / (
                    f"{field_date}_{scene}_{index}.tif"
                )

                with rasterio.open(path) as ds:

                    values = ds.read(1).astype(np.float64)

                    pixel_area = abs(
                        ds.transform.a * ds.transform.e
                        - ds.transform.b * ds.transform.d
                    )

                    for variant in ("V1", "V2"):

                        geometry = reproject_geometry(
                            geometries[variant],
                            "EPSG:4326",
                            ds.crs,
                        )

                        center = rasterize_polygon(
                            geometry,
                            values.shape,
                            ds.transform,
                        )

                        overlaps = fractional_pixel_weights(
                            geometry,
                            ds.transform,
                            values.shape,
                        )

                        weights = np.zeros(
                            values.shape,
                            dtype=np.float64,
                        )

                        for r, c, fraction in overlaps:
                            weights[r, c] = fraction

                        intersect = weights > 0
                        finite = np.isfinite(values)
                        valid = intersect & finite

                        flagged = valid & (
                            (values < 0) | (values > 1)
                        )

                        retained = valid & ~flagged

                        original_mean = weighted_mean(
                            values[valid],
                            weights[valid],
                        )

                        filtered_mean = weighted_mean(
                            values[retained],
                            weights[retained],
                        )

                        valid_area = (
                            weights[valid].sum() * pixel_area
                        )

                        flagged_area = (
                            weights[flagged].sum() * pixel_area
                        )

                        records.append({
                            "field_date": field_date,
                            "acquisition_date": row["acquisition_date"],
                            "scene_id": scene,
                            "resolution": resolution,
                            "variant": variant,
                            "index": index,
                            "center_pixels": int(center.sum()),
                            "intersecting_pixels": int(intersect.sum()),
                            "nonfinite_pixels": int(
                                (intersect & ~finite).sum()
                            ),
                            "flagged_pixels": int(flagged.sum()),
                            "flagged_center_pixels": int(
                                (flagged & center).sum()
                            ),
                            "valid_area_m2": valid_area,
                            "flagged_area_m2": flagged_area,
                            "flagged_area_percent": (
                                100 * flagged_area / valid_area
                                if valid_area > 0 else np.nan
                            ),
                            "original_weighted_mean": original_mean,
                            "diagnostic_filtered_mean": filtered_mean,
                            "delta_filtered_minus_original": (
                                filtered_mean - original_mean
                            ),
                        })

    result = pd.DataFrame(records)

    assert len(result) == 60

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        TABLE_DIR / "boundary_sensitivity.csv",
        index=False,
    )

    flagged = result[result["flagged_pixels"] > 0]

    print("\nFLAGGED ZONAL RECORDS")

    print(flagged[[
        "acquisition_date",
        "resolution",
        "variant",
        "index",
        "flagged_pixels",
        "flagged_area_percent",
        "original_weighted_mean",
        "diagnostic_filtered_mean",
        "delta_filtered_minus_original",
    ]].round(6).to_string(index=False))

    print("\nTotal records:", len(result))
    print("Flagged records:", len(flagged))
    print("BOUNDARY SENSITIVITY COMPLETED")


if __name__ == "__main__":
    main()
