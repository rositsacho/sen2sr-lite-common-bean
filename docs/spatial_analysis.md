# Phase 8: Spatial and Sensitivity Analysis

## Objective

Evaluate the consistency of vegetation indices derived from
native Sentinel-2 imagery at 10 m and SEN2SR-Lite reconstructed
imagery at 2.5 m.

The analysis includes NDVI, SAVI and MSAVI2 for V1 and V2
across five selected satellite acquisitions.

## Reproducible workflow

python -m src.spatial_analysis
python -m src.resolution_comparison
python -m src.nonlinear_aggregation
python -m src.spatial_visualization
python -m src.spatial_maps
python -m src.normalization_sensitivity
python -m src.boundary_sensitivity

## Resolution agreement

Area-weighted zonal comparison:

| Index | MAE | RMSE | Bias |
|---|---:|---:|---:|
| NDVI | 0.003016 | 0.003529 | -0.000007 |
| SAVI | 0.001254 | 0.001538 | 0.000029 |
| MSAVI2 | 0.001199 | 0.001458 | -0.000080 |

These metrics describe agreement between resolutions,
not independently validated spatial accuracy.

## Nonlinear aggregation

The analysis separates radiometric and nonlinear effects:

A = index calculated from native reflectance
B = index calculated from aggregated reconstructed reflectance
C = aggregated index calculated at reconstructed resolution

C - A = (B - A) + (C - B)

| Index | Radiometric MAE | Nonlinear MAE | Total MAE |
|---|---:|---:|---:|
| NDVI | 0.005095 | 0.001116 | 0.005179 |
| SAVI | 0.002772 | 0.000185 | 0.002717 |
| MSAVI2 | 0.002715 | 0.000334 | 0.002855 |

The radiometric component had a larger absolute MAE
than the nonlinear component for all three indices.

Component MAEs are not additive.

## Normalization sensitivity

Approach A applies the reflectance offset after inference.
Approach B applies the reflectance offset before inference.

Mean scene-level RMSE:

| Band | Approach A | Approach B |
|---|---:|---:|
| B04 | 0.001182 | 0.003026 |
| B08 | 0.001364 | 0.001779 |

Approach A showed lower native-grid RMSE in all ten
scene-band comparisons.

Mean absolute index differences between approaches:

| Index | MAE |
|---|---:|
| NDVI | 0.036820 |
| SAVI | 0.017915 |
| MSAVI2 | 0.018109 |

Approach A was retained for the main analysis.

The original training normalization remains unconfirmed.
The experiment does not independently establish spatial accuracy.

## Boundary sensitivity

Fractional pixel overlap was used to calculate area-weighted
zonal statistics.

A diagnostic comparison excluded index values outside [0, 1]
without modifying the original raster products.

Of 60 zonal records, five contained flagged values.
All five concerned NDVI in V2.

Four flagged records occurred at 10 m and one at 2.5 m.

On 2026-06-03, the flagged area represented 0.924849 percent
at 10 m and 0.030734 percent at 2.5 m.

This represents a 96.68 percent relative reduction in the
flagged area proportion for this specific comparison.

The maximum absolute change in weighted NDVI after diagnostic
exclusion was 0.005540 at 10 m and 0.000105 at 2.5 m.

Original values were preserved.

Negative NDVI values are not automatically physically invalid.
The unit interval is used here as a diagnostic criterion.

## Scientific limitations

- Reconstructed pixels are model estimates.
- Increased pixel count does not increase independent sample size.
- Independent high-resolution reference imagery is unavailable.
- Agreement with native imagery is not proof of spatial accuracy.
- Index sensitivity depends on reflectance and normalization.
- Absolute index errors are not directly scale-normalized.
- Fractional overlap does not eliminate mixed-pixel effects.
- SCL masking is applied after model inference.
- No satellite observation was generated for 2026-06-15.
- Field data provenance is confirmed_empirical; native and reconstructed index
  provenance remains separate and is not an empirical field measurement.
- Model-normalization assumptions remain unconfirmed.
- Reconstructed 2.5 m resolution is not independently validated spatial accuracy.
- V1 and V2 are spatially grouped experimental zones.
- Results are exploratory and do not establish causal effects.
