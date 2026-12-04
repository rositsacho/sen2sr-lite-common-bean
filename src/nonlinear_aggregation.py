"""Nonlinear aggregation of reconstructed vegetation indices."""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine

from src.super_resolution import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RASTER_DIR,
    MODEL_BANDS,
    read_scene_stack,
    combined_scl_mask,
)

from src.vegetation_indices import (
    INDEX_NAMES,
    DEFAULT_SELECTED_CSV,
    compute_index,
    load_geometries,
    reproject_geometry,
    rasterize_polygon,
)


def aggregate_4x(array):
    """Aggregate complete 4 x 4 blocks to the native grid."""
    array = np.asarray(array, dtype=np.float64)
    h, w = array.shape

    if h % 4 or w % 4:
        raise ValueError("Array dimensions must be divisible by 4")

    return array.reshape(
        h // 4, 4, w // 4, 4
    ).mean(axis=(1, 3))


def decompose_index(name, native_nir, native_red, sr_nir, sr_red):
    """Separate radiometric and nonlinear aggregation components."""

    A = compute_index(
        name, native_nir, native_red
    ).astype(np.float64)

    B = compute_index(
        name,
        aggregate_4x(sr_nir),
        aggregate_4x(sr_red),
    ).astype(np.float64)

    C = aggregate_4x(
        compute_index(name, sr_nir, sr_red)
    )

    return A, B, C


def difference_metrics(values):
    values = np.asarray(values, dtype=np.float64)

    return {
        "MAE": float(np.mean(np.abs(values))),
        "RMSE": float(np.sqrt(np.mean(values**2))),
        "Bias": float(np.mean(values)),
        "Max_abs": float(np.max(np.abs(values))),
    }


def main():
    selected = pd.read_csv(DEFAULT_SELECTED_CSV)
    geometries, _ = load_geometries()

    records = []
    pixel_records = []

    assert len(selected) == 5
    assert selected["scene_id"].is_unique

    for _, row in selected.iterrows():
        scene = str(row["scene_id"])
        scene_dir = DEFAULT_RASTER_DIR / scene

        a, m, p, b = read_scene_stack(scene_dir)
        q = combined_scl_mask(scene_dir, m, p)

        h, w = m.shape

        native_red = (
            a[MODEL_BANDS.index("B04")].astype(np.float64)
            * b["B04"]["scale"]
            + b["B04"]["offset"]
        )

        native_nir = (
            a[MODEL_BANDS.index("B08")].astype(np.float64)
            * b["B08"]["scale"]
            + b["B08"]["offset"]
        )

        path = (
            DEFAULT_OUTPUT_DIR
            / scene
            / "super_resolved_bands.tif"
        )

        with rasterio.open(path) as d:
            assert d.shape == (h * 4, w * 4)
            assert d.crs == p["crs"]
            assert d.transform.almost_equals(
                p["transform"] * Affine.scale(0.25)
            )

            sr_red = d.read(
                d.descriptions.index("B04") + 1
            )

            sr_nir = d.read(
                d.descriptions.index("B08") + 1
            )

        for name in INDEX_NAMES:
            A, B, C = decompose_index(
                name,
                native_nir,
                native_red,
                sr_nir,
                sr_red,
            )

            common = (
                q
                & np.isfinite(A)
                & np.isfinite(B)
                & np.isfinite(C)
            )

            for variant, geometry in geometries.items():
                projected = reproject_geometry(
                    geometry, "EPSG:4326", p["crs"]
                )

                polygon = rasterize_polygon(
                    projected,
                    (h, w),
                    p["transform"],
                )

                valid = common & polygon

                assert valid.sum() > 0

                av = A[valid]
                bv = B[valid]
                cv = C[valid]

                radiometric = bv - av
                nonlinear = cv - bv
                total = cv - av

                residual = total - (
                    radiometric + nonlinear
                )

                assert np.allclose(
                    residual, 0.0, atol=1e-12
                )

                for component, values in (
                    ("radiometric", radiometric),
                    ("nonlinear", nonlinear),
                    ("total", total),
                ):
                    records.append({
                        "field_date": row["field_date"],
                        "acquisition_date": row["acquisition_date"],
                        "scene_id": scene,
                        "variant": variant,
                        "index": name,
                        "component": component,
                        "native_pixel_count": int(valid.sum()),
                        **difference_metrics(values),
                        "max_identity_residual": float(
                            np.max(np.abs(residual))
                        ),
                    })

                for i in range(len(av)):
                    pixel_records.append({
                        "acquisition_date": row["acquisition_date"],
                        "scene_id": scene,
                        "variant": variant,
                        "index": name,
                        "local_pixel_id": i + 1,
                        "A_native": av[i],
                        "B_index_of_mean": bv[i],
                        "C_mean_of_indices": cv[i],
                        "radiometric": radiometric[i],
                        "nonlinear": nonlinear[i],
                        "total": total[i],
                    })

        print("Processed:", scene)

    df = pd.DataFrame(records)
    pixels = pd.DataFrame(pixel_records)

    assert len(df) == 90

    out = Path("outputs/tables")
    out.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        out / "nonlinear_aggregation_summary.csv",
        index=False,
    )

    pixels.to_csv(
        out / "nonlinear_aggregation_pixels.csv",
        index=False,
    )

    pooled = []

    for name, group in pixels.groupby("index"):
        for component in (
            "radiometric", "nonlinear", "total"
        ):
            pooled.append({
                "index": name,
                "component": component,
                "pixel_date_pairs": len(group),
                **difference_metrics(group[component]),
            })

    pooled = pd.DataFrame(pooled)

    pooled.to_csv(
        out / "nonlinear_aggregation_metrics.csv",
        index=False,
    )

    print("\nSummary records:", len(df))
    print("Pixel-level records:", len(pixels))
    print("\nPooled descriptive metrics:")
    print(pooled.round(8).to_string(index=False))
    print("\nAll decomposition tables saved.")


if __name__ == "__main__":
    main()
