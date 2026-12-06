# Integrated Field and Satellite Analysis

## 1. Objective

This phase integrates physiological observations,
meteorological measurements, productivity records,
native Sentinel-2 vegetation indices, and vegetation
indices reconstructed using SEN2SR-Lite.

The objective is to explore thermal and spectral
relationships and evaluate their sensitivity to
spatial resolution and temporal matching.

## 2. Dataset structure

- Two experimental zones: V1 and V2.
- Six physiological observation dates.
- Five matched Sentinel-2 acquisition dates.
- Twenty leaf-temperature records per zone and date.
- Forty plant productivity records.
- Three vegetation indices: NDVI, SAVI and MSAVI2.
- Two spatial resolutions: native 10 m and
  reconstructed 2.5 m.

The integrated dataset contains 12 zone-date records,
of which 10 have matched satellite observations.

The missing satellite observation on 15 June 2026
is preserved without interpolation.

## 3. Mathematical methods

The following methods were implemented:

- Pearson linear correlation.
- Spearman rank correlation with average tied ranks.
- Pairwise exclusion of missing observations.
- Native and reconstructed correlation comparison.
- Leave-one-date-out sensitivity analysis.
- Temporal matching sensitivity analysis.
- Between-zone mathematical contrasts.
- Descriptive productivity statistics.
- Coefficient of variation.
- Ordinary least-squares regression for pod count
  and yield visualization.

Correlations require at least three valid paired
observations. Constant inputs return undefined
correlation coefficients.

## 4. Thermal analysis

Leaf-to-air temperature difference is defined as:

Delta T = T_leaf - T_air

Between-zone contrasts are defined as:

Contrast = V2 - V1

The mean leaf-temperature contrast across the six
observation dates is approximately 0.633 degrees C.

The contrast ranges from 0.475 to 0.840 degrees C.

These results describe the supplied dataset and do
not independently establish physiological stress.

## 5. Spectral analysis

NDVI, SAVI and MSAVI2 were compared at native 10 m
and reconstructed 2.5 m spatial resolutions.

The direction of the between-zone spectral contrast
changes during the observation period.

V2 has higher index values during the first three
matched dates and lower values during the final
two matched dates.

Native and reconstructed zone-level index means
remain closely aligned.

This agreement represents internal consistency,
not independent spatial accuracy validation.

## 6. Correlation analysis

A total of 48 thermal-spectral correlation records
and 24 resolution comparisons were generated.

Each full correlation uses five matched dates.

The between-zone thermal and spectral contrasts
show strong negative descriptive correlations.

Pearson correlations for native and reconstructed
NDVI contrasts are approximately -0.986 and -0.981.

These relationships may reflect shared temporal
trends, phenological development or dependencies
in the supplied field dataset.

They must not be interpreted as causal evidence.

## 7. Sensitivity analysis

Leave-one-date-out analysis generated:

- 240 individual sensitivity records.
- 96 summarized sensitivity records.

Several V2 correlations change sign when individual
dates are excluded, demonstrating instability
associated with the small sample size.

Temporal matching scenarios:

- Maximum offset of 2 days: 5 paired dates.
- Maximum offset of 1 day: 4 paired dates.
- Same-day observations: 2 paired dates.

Same-day correlations are not calculated because
the minimum observation requirement is not met.

Leave-one-date-out ranges are sensitivity measures,
not statistical confidence intervals.

## 8. Productivity analysis

| Variable | V1 | V2 | Relative difference |
|---|---:|---:|---:|
| Mean pod count | 30.95 | 26.75 | -13.57% |
| Mean yield (g/plant) | 154.14 | 111.635 | -27.58% |
| Mean yield mass per pod (g) | 5.024 | 4.203 | -16.34% |
| Yield CV (%) | 24.82 | 40.36 | |

The derived yield-to-pod-count ratio represents
mean pod weight only if the recorded yield is
confirmed to represent total pod mass.

Pearson correlations between pod count and yield:

- V1: 0.891695.
- V2: 0.934596.

Plant-level productivity observations are not
independently linked to individual leaf-temperature
measurements or satellite pixels.

## 9. Scientific figures

Six PNG figures were generated at 300 dpi:

- fig_integrated_thermal_dynamics.png
- fig_integrated_variant_contrasts.png
- fig_integrated_correlation_heatmaps.png
- fig_integrated_loo_sensitivity.png
- fig_integrated_productivity.png
- fig_integrated_pod_yield.png

All six files passed technical integrity and
resolution checks.

The integrated variant contrast figure was
visually inspected.

## 10. Reproducibility

Execute from the repository root:

    python -m src.data_integration
    python -m src.correlation_analysis
    python -m src.correlation_sensitivity
    python -m src.temporal_offset_sensitivity
    python -m src.variant_comparison
    python -m src.productivity_analysis
    python -m src.integrated_visualization

Run automated tests:

    python -m pytest -q

Test results at the completion of statistical
module testing:

- 26 new tests passed.
- 180 total tests passed.
- Zero failed tests.
- One pending deprecation warning.

## 11. Scientific limitations

- Single-season exploratory pilot study.
- Spatially grouped experimental zones.
- No verified independent replication-level analysis.
- Only five matched satellite observation dates.
- Temporal differences between satellite acquisitions
  and physiological observations.
- No independent high-resolution reference imagery.
- Reconstructed pixels are not independent samples.
- Model training normalization remains unconfirmed.
- Field data provenance is confirmed_empirical: the data
  owner confirmed the empirical origin of the current
  authoritative field workbook.
- Synthetic mixed-pixel and Taylor experiments remain
  labelled synthetic and are never presented as empirical
  field measurements.
- Reconstructed spatial resolution is not independently
  validated spatial accuracy.
- Correlation does not establish causation.
- No independent plant-level thermal-productivity
  linkage is available.

## 12. Conclusion

The integrated workflow provides a reproducible
framework for exploratory mathematical analysis
of thermal, spectral and productivity relationships.

SEN2SR-Lite provides reconstructed spatial detail
while maintaining close agreement with native
zone-level vegetation index summaries.

Further independent validation of reconstructed spatial
detail is required before drawing empirical conclusions
about heat stress assessment. The field measurements
themselves are now confirmed, but the study design
remains exploratory and non-causal.
