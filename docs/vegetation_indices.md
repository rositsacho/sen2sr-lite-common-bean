# Native Vegetation Indices

This document describes the native-resolution NDVI, SAVI and MSAVI2 workflow
implemented in `src/vegetation_indices.py`. It uses the five selected Sentinel-2
acquisitions from Phase 4 and does **not** download data, install SEN2SR-Lite, or
run super-resolution inference.

## 1. Inputs

- Selected scenes: `outputs/tables/selected_acquisitions.csv` (5 rows).
- Rasters: `data/raw/sentinel2/<scene_id>/B04.tif`, `B08.tif`, `SCL.tif`.
- Polygons: private KML `data/raw/bean variants v1_v2.kml` (V1 and V2).
- Optical grid: 136 x 131 pixels at 10 m, EPSG:32635.
- SCL native grid: 68 x 65 pixels at 20 m, EPSG:32635.

The five field dates with a selected scene are 2026-06-01, 2026-06-06,
2026-06-10, 2026-06-22 and 2026-06-27. The 2026-06-15 field date remains
unresolved because no scene was below the 30% cloud threshold. The original
acquisition dates and temporal offsets are preserved in every output.

## 2. Reflectance conversion

Each optical band is converted exactly once:

```text
reflectance = DN * scale + offset
```

- Recorded Earth Search scale: `0.0001`.
- Recorded Earth Search offset: `-0.1`.
- The scale and offset are verified for every selected scene.
- Raw nodata (`0`) is masked **before** conversion.
- Negative reflectance values are preserved; they are not clipped.
- The SEN2SR-Lite README `/10000` input normalisation is a separate model-input
  step and is **not** applied here.

## 3. Index formulas

```text
NDVI   = (NIR - RED) / (NIR + RED)
SAVI   = (1 + L) * (NIR - RED) / (NIR + RED + L)      L = 0.5 (configurable)
MSAVI2 = (2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - RED))) / 2
```

Numerical handling:

- Zero or near-zero denominators (`|denominator| <= 1e-12`) produce `NaN`.
- MSAVI2 with an invalid square-root domain produces `NaN`; tiny negative
  radicands within `1e-12` are treated as zero to avoid floating-point artefacts.
- Index values are never clipped to a nominal range. NDVI/SAVI can therefore
  exceed `[-1, 1]` where reflectance denominators are very small. Statistics
  inside the field polygons are unaffected in practice.
- Index GeoTIFFs use `float32` with `NaN` nodata.

## 4. SCL quality mask

- SCL is aligned to the optical grid with nearest-neighbour resampling.
- Retained classes: `4` (vegetation) and `5` (bare soil / not vegetated).
- All other classes are masked to `NaN`.
- Both variants have 100% SCL-valid coverage for all five scenes: V1 has 6
  polygon pixels and V2 has 7 polygon pixels.

## 5. Zonal statistics

For each scene, index and variant the summary reports:

- polygon pixel count (pixel-centre rule),
- SCL-valid pixel count and coverage,
- valid index pixel count and coverage,
- mean, median, standard deviation (`ddof=1`), minimum, maximum,
- Q1, Q3 and IQR,
- area-weighted mean using fractional polygon-pixel overlap,
- valid area, polygon area, pixel area and equivalent pixel area,
- `independent_observations = 1` per acquisition.

Pixel counts and pixel areas are **not** independent observations. Each
acquisition date contributes one independent satellite observation, regardless
of how many pixels fall inside a polygon.

## 6. Outputs

- `data/processed/vegetation_indices/`: 15 GeoTIFFs named
  `<field_date>_<scene_id>_<INDEX>.tif` (5 scenes x 3 indices).
- `outputs/tables/native_index_summary.csv`: 30 rows (5 scenes x 3 indices x
  2 variants).
- `outputs/native_index_metadata.json`: coordinate-free metadata.
- `figures/fig_ndvi_temporal_profile.png`
- `figures/fig_savi_temporal_profile.png`
- `figures/fig_msavi2_temporal_profile.png`
- `figures/fig_native_index_maps.png`: comparative maps with a consistent
  colour scale per index and relative axes only.

All figures use English labels. Exact coordinates are withheld; maps use
relative easting/northing.

## 7. Descriptive snapshot

Mean pixel-centre index values from the current run:

| Field date | Variant | NDVI | SAVI | MSAVI2 |
|---|---|---|---:|---:|
| 2026-06-01 | V1 | 0.6252 | 0.2454 | 0.2053 |
| 2026-06-01 | V2 | 0.6809 | 0.2782 | 0.2381 |
| 2026-06-06 | V1 | 0.4058 | 0.2437 | 0.2170 |
| 2026-06-06 | V2 | 0.4250 | 0.2478 | 0.2196 |
| 2026-06-10 | V1 | 0.4236 | 0.2448 | 0.2177 |
| 2026-06-10 | V2 | 0.4290 | 0.2543 | 0.2271 |
| 2026-06-22 | V1 | 0.5565 | 0.3174 | 0.2879 |
| 2026-06-22 | V2 | 0.4385 | 0.2324 | 0.2021 |
| 2026-06-27 | V1 | 0.6168 | 0.3683 | 0.3429 |
| 2026-06-27 | V2 | 0.4284 | 0.2501 | 0.2222 |

These are descriptive values only. Field data provenance is
`confirmed_empirical` (confirmed by the data owner). The native index values are
derived from Sentinel-2 L2A reflectance and are **not** empirical field
measurements; their satellite-processing provenance is tracked separately. No
causal or yield claim is made.

## 8. Running and testing

```powershell
# Run the native index pipeline (uses existing Phase 4 rasters)
.\.venv\Scripts\python.exe -m src.vegetation_indices

# Run the full test suite
.\.venv\Scripts\python.exe -m pytest -q
```

The module can also be imported:

```python
from src.vegetation_indices import run_pipeline

summary, metadata = run_pipeline()
```

## 9. Deliberate exclusions

- No SEN2SR-Lite installation or inference.
- No model-input normalisation.
- No resampling of native indices to 2.5 m.
- No causal attribution of index differences to heat stress or genotype.
- No replacement of the unresolved 2026-06-15 observation.
