"""Native-grid radiometric consistency assessment."""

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
    field_union_mask,
)


def main():
    records = []

    for path in sorted(
        DEFAULT_OUTPUT_DIR.rglob("super_resolved_bands.tif")
    ):
        scene = path.parent.name
        a, m, p, b = read_scene_stack(DEFAULT_RASTER_DIR / scene)
        q = combined_scl_mask(DEFAULT_RASTER_DIR / scene, m, p)
        f = field_union_mask(p) & q
        h, w = m.shape

        with rasterio.open(path) as d:
            assert d.shape == (h * 4, w * 4)
            assert d.crs == p["crs"]
            assert d.transform.almost_equals(
                p["transform"] * Affine.scale(0.25)
            )

            for band in ("B04", "B08"):
                i = MODEL_BANDS.index(band)
                native = a[i] * b[band]["scale"] + b[band]["offset"]
                sr = d.read(d.descriptions.index(band) + 1)

                aggregated = sr.reshape(
                    h, 4, w, 4
                ).mean(axis=(1, 3))

                valid = (
                    f
                    & np.isfinite(aggregated)
                    & np.isfinite(native)
                )

                diff = aggregated[valid] - native[valid]
                assert diff.size > 0

                records.append({
                    "scene_id": scene,
                    "band": band,
                    "native_pixel_count": int(diff.size),
                    "MAE": float(np.abs(diff).mean()),
                    "RMSE": float(np.sqrt(np.mean(diff**2))),
                    "Bias": float(diff.mean()),
                })

    assert len(records) == 10

    df = pd.DataFrame(records)
    out = Path("outputs/tables/phase7_radiometric_consistency.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(df.to_string(index=False))
    print("Saved:", out)


if __name__ == "__main__":
    main()
