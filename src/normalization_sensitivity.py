"""Evaluate sensitivity to alternative SEN2SR-Lite input normalizations."""

import numpy as np
import pandas as pd

from src import super_resolution as sr
from src.vegetation_indices import compute_index


def difference_metrics(diff):
    diff = np.asarray(diff, dtype=np.float64)

    if diff.size == 0:
        raise ValueError("No valid observations")

    return {
        "MAE": float(np.mean(np.abs(diff))),
        "RMSE": float(np.sqrt(np.mean(diff**2))),
        "Bias": float(np.mean(diff)),
        "Max_abs_difference": float(np.max(np.abs(diff))),
    }


def main():
    selected = pd.read_csv(sr.DEFAULT_SELECTED_CSV)
    model = sr.load_pretrained_model(device="cpu")

    band_records = []
    index_records = []

    for scene_id in selected["scene_id"].unique():

        scene_dir = sr.DEFAULT_RASTER_DIR / scene_id

        dn, valid, profile, metadata = sr.read_scene_stack(
            scene_dir
        )

        scales = {
            b: metadata[b]["scale"]
            for b in sr.MODEL_BANDS
        }

        offsets = {
            b: metadata[b]["offset"]
            for b in sr.MODEL_BANDS
        }

        native = sr.to_physical_reflectance(
            dn, scales, offsets
        )

        input_a = sr.to_model_input(dn, scales, valid)

        offset_array = np.array(
            [offsets[b] for b in sr.MODEL_BANDS],
            dtype=np.float32,
        ).reshape(-1, 1, 1)

        input_b = np.where(
            valid[None, :, :],
            input_a + offset_array,
            input_a,
        ).astype(np.float32)

        out_a, scale_a, _, _ = sr.predict_large(
            model, input_a, device="cpu"
        )

        out_b, scale_b, _, _ = sr.predict_large(
            model, input_b, device="cpu"
        )

        assert scale_a == scale_b == 4

        physical_a = sr.model_output_to_physical(
            out_a, offsets
        )

        physical_b = out_b

        quality = sr.combined_scl_mask(
            scene_dir, valid, profile
        )

        field = sr.field_union_mask(profile) & quality

        fine_field = np.repeat(
            np.repeat(field, 4, axis=0),
            4, axis=1
        )

        h, w = field.shape

        for i in (0, 3):

            agg_a = physical_a[i].reshape(
                h, 4, w, 4
            ).mean(axis=(1, 3))

            agg_b = physical_b[i].reshape(
                h, 4, w, 4
            ).mean(axis=(1, 3))

            common = (
                field
                & np.isfinite(agg_a)
                & np.isfinite(agg_b)
                & np.isfinite(native[i])
            )

            for label, result, aggregated in [
                ("A", physical_a, agg_a),
                ("B", physical_b, agg_b),
            ]:

                diff = aggregated[common] - native[i][common]

                values = result[i][fine_field]

                band_records.append({
                    "scene_id": scene_id,
                    "approach": label,
                    "band": sr.MODEL_BANDS[i],
                    "native_pixel_count": int(common.sum()),
                    "fine_pixel_count": int(fine_field.sum()),
                    "negative_count": int((values < 0).sum()),
                    "nonfinite_count": int(
                        (~np.isfinite(values)).sum()
                    ),
                    **difference_metrics(diff),
                })

        for name in ("NDVI", "SAVI", "MSAVI2"):

            a = compute_index(
                name, physical_a[3], physical_a[0]
            )

            b = compute_index(
                name, physical_b[3], physical_b[0]
            )

            common = (
                fine_field
                & np.isfinite(a)
                & np.isfinite(b)
            )

            diff = b[common] - a[common]

            index_records.append({
                "scene_id": scene_id,
                "index": name,
                "comparison": "B_minus_A",
                "common_pixel_count": int(common.sum()),
                "invalid_A": int(
                    (~np.isfinite(a[fine_field])).sum()
                ),
                "invalid_B": int(
                    (~np.isfinite(b[fine_field])).sum()
                ),
                "outside_unit_interval_A": int(
                    ((a[fine_field] < 0)
                    | (a[fine_field] > 1)).sum()
                ),
                "outside_unit_interval_B": int(
                    ((b[fine_field] < 0)
                    | (b[fine_field] > 1)).sum()
                ),
                **difference_metrics(diff),
            })

        print("Completed:", scene_id)

    bands = pd.DataFrame(band_records)
    indices = pd.DataFrame(index_records)

    assert len(bands) == 20
    assert len(indices) == 15

    sr.DEFAULT_TABLE_DIR.mkdir(
        parents=True, exist_ok=True
    )

    bands.to_csv(
        sr.DEFAULT_TABLE_DIR
        / "normalization_band_sensitivity.csv",
        index=False,
    )

    indices.to_csv(
        sr.DEFAULT_TABLE_DIR
        / "normalization_index_sensitivity.csv",
        index=False,
    )

    print("\nMEAN BAND METRICS")
    print(
        bands.groupby(["band", "approach"])[
            ["MAE", "RMSE", "Bias"]
        ].mean().round(6)
    )

    print("\nMEAN INDEX SENSITIVITY")
    print(
        indices.groupby("index")[
            ["MAE", "RMSE", "Bias"]
        ].mean().round(6)
    )

    print("\nSaved band records:", len(bands))
    print("Saved index records:", len(indices))
    print("NORMALIZATION SENSITIVITY COMPLETED")


if __name__ == "__main__":
    main()
