# SEN2SR-Lite Super-Resolution

## Objective

Explore pretrained Sentinel-2 super-resolution for
small agricultural experimental plots of common bean
(Phaseolus vulgaris L.).

## Model configuration

- Model: SEN2SRLite_NonReference_RGBN_x4
- Package: sen2sr 0.8.5
- Processing device: CPU
- Input resolution: 10 m
- Reconstructed grid resolution: 2.5 m
- Upscaling factor: 4
- Spectral bands: B04, B03, B02, B08
- Number of processed acquisitions: 5

## Execution

Run from the repository root:

    python -m src.super_resolution --device cpu

## Quality control

Source validity masks are combined with Sentinel-2
SCL classes 4 and 5. Categorical masks are aligned
using nearest-neighbor resampling.

Invalid reconstructed pixels are assigned NaN.
The quality mask is applied to the reconstructed output.

## Mathematical assessment

Reconstructed reflectance is aggregated to the original
10 m grid using arithmetic means of 4 x 4 pixel blocks.

For each valid native pixel:

    e_i = reconstructed_mean_i - native_i

The following metrics are calculated:

    MAE = sum(abs(e_i)) / n
    RMSE = sqrt(sum(e_i ** 2) / n)
    Bias = sum(e_i) / n

Run the assessment:

    python -m src.radiometric_consistency

Results are saved to:

    outputs/tables/phase7_radiometric_consistency.csv

## Observed results

- Five acquisitions successfully reconstructed.
- Thirteen native field pixels per acquisition.
- Ten band-date comparisons.
- Red RMSE range: 0.000709 to 0.001871.
- NIR RMSE range: 0.000705 to 0.002107.

## Scientific limitations

- Native-grid consistency is not independent validation
  of reconstructed spatial detail.
- Reconstructed pixels are spatially dependent.
- No independent high-resolution reference is available.
- Negative and above-unity reflectance values require
  explicit quality assessment.
- Spectral values are not artificially clipped.
- Model-specific normalization requires independent
  verification against official model documentation.
- Clean-environment installation remains untested.
- Output masking does not eliminate potential influence
  of invalid neighboring pixels during model inference.
- Field data provenance is confirmed_empirical; the
  reconstructed products are model-derived and are not
  empirical field measurements.
- The 2.5 m grid is a reconstructed resolution, not an
  independently validated spatial accuracy.

## Next phase

NDVI, SAVI and MSAVI2 are calculated on the reconstructed
2.5 m grid and compared with the native 10 m results in
`docs/spatial_analysis.md`.
