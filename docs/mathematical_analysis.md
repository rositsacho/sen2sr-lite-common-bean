# Mathematical Analysis of NDVI, SAVI and MSAVI2

This document accompanies `src/mathematical_analysis.py`. It derives the
analytical derivatives of the three vegetation indices, verifies them against
finite differences, studies first-order Taylor errors, explores a synthetic
mixed-pixel model, analyses the actual native-resolution temporal series, and
investigates extreme NDVI values without clipping.

The mixed-pixel inputs are **synthetic mathematical experiments**, not field
observations. The temporal analysis uses the five actual satellite acquisitions
from Phase 4 and preserves the unresolved 2026-06-15 field-date match.

## 1. Definitions

Let \(R\) be RED reflectance, \(N\) be NIR reflectance and \(L\) the SAVI soil
adjustment factor (default \(L=0.5\)).

\[
\begin{aligned}
\mathrm{NDVI}(R,N) &= \frac{N-R}{N+R}, \\
\mathrm{SAVI}(R,N,L) &= (1+L)\frac{N-R}{N+R+L}, \\
\mathrm{MSAVI2}(R,N) &= \frac{2N+1-\sqrt{(2N+1)^2-8(N-R)}}{2}.
\end{aligned}
\]

For MSAVI2 define

\[
Q(R,N) = (2N+1)^2 - 8(N-R) = (2N-1)^2 + 8R.
\]

The valid mathematical domain excludes \(N+R=0\) for NDVI, \(N+R+L=0\) for
SAVI, and \(Q<0\) for MSAVI2. In the numerical implementation, denominators with
\(|N+R|\le 10^{-12}\) or \(|N+R+L|\le 10^{-12}\) and radicands below
\(-10^{-12}\) are returned as `NaN`; raw values are never silently clipped.

## 2. Analytical partial derivatives

### NDVI

\[
\frac{\partial \mathrm{NDVI}}{\partial R}
= -\frac{2N}{(N+R)^2},
\qquad
\frac{\partial \mathrm{NDVI}}{\partial N}
= \frac{2R}{(N+R)^2}.
\]

### SAVI

With \(D=N+R+L\),

\[
\frac{\partial \mathrm{SAVI}}{\partial R}
= -(1+L)\frac{2N+L}{D^2},
\qquad
\frac{\partial \mathrm{SAVI}}{\partial N}
= (1+L)\frac{2R+L}{D^2}.
\]

The derivative with respect to the SAVI parameter is

\[
\frac{\partial \mathrm{SAVI}}{\partial L}
= \frac{(N-R)(N+R-1)}{(N+R+L)^2}.
\]

This is not simply \((N-R)(N+R)/D^2\), because both the numerator factor
\((1+L)\) and the denominator \(D\) depend on \(L\).

### MSAVI2

\[
\frac{\partial \mathrm{MSAVI2}}{\partial R}
= -\frac{2}{\sqrt{Q}},
\qquad
\frac{\partial \mathrm{MSAVI2}}{\partial N}
= 1-\frac{2N-1}{\sqrt{Q}}.
\]

### Gradient vectors and magnitudes

The reflectance gradient is

\[
\nabla I =
\begin{bmatrix}
\partial I/\partial R \\
\partial I/\partial N
\end{bmatrix},
\qquad
\lVert \nabla I \rVert =
\sqrt{
\left(\frac{\partial I}{\partial R}\right)^2 +
\left(\frac{\partial I}{\partial N}\right)^2
}.
\]

For NDVI,

\[
\lVert \nabla \mathrm{NDVI} \rVert
= \frac{2\sqrt{R^2+N^2}}{(N+R)^2}.
\]

For SAVI,

\[
\lVert \nabla \mathrm{SAVI} \rVert
= \frac{(1+L)\sqrt{(2N+L)^2+(2R+L)^2}}{(N+R+L)^2}.
\]

For MSAVI2,

\[
\lVert \nabla \mathrm{MSAVI2} \rVert
=
\sqrt{
\left(1-\frac{2N-1}{\sqrt{Q}}\right)^2
+
\frac{4}{Q}
}.
\]

## 3. Finite-difference verification

Every analytical derivative is compared with a central finite-difference
approximation:

\[
\frac{\partial I}{\partial x}
\approx
\frac{I(x+h)-I(x-h)}{2h},
\qquad h = 10^{-6}.
\]

The comparison uses a positive reflectance grid from 0.05 to 0.80, which avoids
the index singularities. The maximum absolute error is required to be below
\(10^{-5}\). The SAVI derivative with respect to \(L\) is verified in the same
way.

## 4. First-order Taylor approximation

For a reflectance perturbation \((\Delta R,\Delta N)\),

\[
I(R+\Delta R, N+\Delta N)
\approx
I(R,N)
+
\frac{\partial I}{\partial R}\Delta R
+
\frac{\partial I}{\partial N}\Delta N.
\]

The implementation reports the exact value, the Taylor value, the absolute
error and the relative error. The synthetic experiment uses base reflectance
\(R=0.12\), \(N=0.35\), perturbation magnitudes from 0.01 to 0.10, and four
directions: RED only, NIR only, RED = NIR and RED = -NIR. The first-order error
grows approximately quadratically with perturbation magnitude.

## 5. Synthetic mixed-pixel model

The illustrative linear mixture is applied separately to RED and NIR:

\[
R_{\mathrm{mix}} = \alpha R_{\mathrm{vegetation}} + (1-\alpha) R_{\mathrm{soil}},
\]

\[
N_{\mathrm{mix}} = \alpha N_{\mathrm{vegetation}} + (1-\alpha) N_{\mathrm{soil}},
\]

where \(\alpha\in[0,1]\) is the vegetation fraction. The synthetic inputs are:

| Input | RED | NIR |
|---|---:|---:|
| Vegetation | 0.05 | 0.45 |
| Dark moist soil | 0.08 | 0.16 |
| Intermediate soil | 0.16 | 0.26 |
| Bright dry soil | 0.26 | 0.36 |

These values are plausible mathematical inputs only. They are **not** field
measurements. The experiment explores \(\alpha\) from 0 to 1 in steps of 0.05.

Sensitivity is quantified as the spread of each index across soil scenarios at
a fixed \(\alpha\):

\[
S_I(\alpha) =
\max_{\mathrm{soil}} I(\alpha)
-
\min_{\mathrm{soil}} I(\alpha).
\]

The vegetation-fraction response is the change between \(\alpha=0\) and
\(\alpha=1\), averaged over the soil scenarios. A relative soil-sensitivity
ratio is also reported as the mean soil-scenario range divided by the absolute
vegetation-fraction response. These are descriptive numerical comparisons; no
index is assumed to be superior before calculation.

## 6. Temporal analysis of actual native indices

The temporal analysis uses the actual area-weighted means in
`outputs/tables/native_index_summary.csv` and the actual acquisition dates:

| Field date | Acquisition date | Interval from previous acquisition |
|---|---|---:|
| 2026-06-01 | 2026-06-03 | — |
| 2026-06-06 | 2026-06-06 | 3 days |
| 2026-06-10 | 2026-06-10 | 4 days |
| 2026-06-22 | 2026-06-21 | 11 days |
| 2026-06-27 | 2026-06-28 | 7 days |

Finite differences use the true interval:

\[
\frac{\Delta I}{\Delta t}
=
\frac{I_{k+1}-I_k}{t_{k+1}-t_k},
\]

where \(t_k\) are actual satellite acquisition dates, not nominal field dates.
The 2026-06-15 field date has no satellite match below the 30% cloud threshold.
It is preserved as a gap; no interpolation or fabricated observation is used.

A descriptive least-squares regression is fitted for each variant and index:

\[
I(t) = a + bt,
\qquad
\hat{b} =
\frac{\sum_k (t_k-\bar{t})(I_k-\bar{I})}
{\sum_k (t_k-\bar{t})^2}.
\]

The output includes slope, intercept, residuals, RMSE and \(R^2\). There are only
five satellite dates, so temporal dependence is possible and the regression is
descriptive, not inferential or causal.

## 7. Nonlinear aggregation

For each actual scene and variant, the analysis compares:

\[
I\left(\bar{R},\bar{N}\right)
\quad\text{versus}\quad
\overline{I(R,N)},
\]

where the means use the same fractional polygon-pixel overlap weights as Phase 5.
Because the indices are nonlinear, these two quantities are not generally equal.
The difference

\[
\Delta_{\mathrm{agg}} = \overline{I(R,N)} - I(\bar{R},\bar{N})
\]

is reported for every scene, variant and index. The Phase 5 area-weighted means
are included as a consistency check; the maximum difference was below
\(10^{-8}\) in the current run.

## 8. Extreme NDVI outside the field polygons

Raw NDVI values outside V1 and V2 are retained without clipping. Near-zero
reflectance denominators can generate large absolute NDVI values. The analysis
reports the minimum and maximum, high percentiles, the fraction of
\(|\mathrm{NDVI}|>1,2,5\), and the fraction of pixels with small
\(|N+R|\). It then applies explicit denominator thresholds
\(0.001, 0.005, 0.01, 0.02, 0.05, 0.10\) as a **sensitivity diagnostic only**.
The raw NDVI GeoTIFFs from Phase 5 are unchanged.

## 9. Outputs

Tables in `outputs/tables/`:

- `symbolic_derivatives.csv`
- `derivative_verification.csv`
- `taylor_approximation.csv`
- `mixed_pixel_experiment.csv`
- `mixed_pixel_alpha_sensitivity.csv`
- `mixed_pixel_sensitivity.csv`
- `temporal_changes.csv`
- `temporal_gaps.csv`
- `temporal_regression.csv`
- `temporal_regression_residuals.csv`
- `nonlinear_aggregation.csv`
- `extreme_ndvi_scene_stats.csv`
- `extreme_ndvi_threshold_sensitivity.csv`
- `mathematical_derivatives.tex`

Metadata: `outputs/mathematical_analysis_metadata.json`.

Figures in `figures/`:

- `fig_index_response_surfaces.png`
- `fig_partial_derivative_sensitivity.png`
- `fig_savi_derivatives.png`
- `fig_mixed_pixel_vegetation_fraction.png`
- `fig_soil_brightness_sensitivity.png`
- `fig_taylor_approximation_error.png`
- `fig_temporal_index_changes.png`
- `fig_temporal_rates.png`
- `fig_nonlinear_aggregation.png`
- `fig_extreme_ndvi_instability.png`

All figures use English labels, 300 dpi output and relative or non-spatial axes.
Exact field coordinates are withheld.

## 10. Running and testing

```powershell
# Complete Phase 6 analysis
.\.venv\Scripts\python.exe -m src.mathematical_analysis

# Tables and metadata only
.\.venv\Scripts\python.exe -m src.mathematical_analysis --no-figures

# Full test suite
.\.venv\Scripts\python.exe -m pytest -q
```

## 11. LaTeX formulas for the notebook and examination

```latex
\begin{align}
\mathrm{NDVI}(R,N) &= \frac{N-R}{N+R}, \\
\mathrm{SAVI}(R,N,L) &= (1+L)\frac{N-R}{N+R+L}, \\
\mathrm{MSAVI2}(R,N) &= \frac{2N+1-\sqrt{(2N+1)^2-8(N-R)}}{2}.
\end{align}

\begin{align}
\frac{\partial \mathrm{NDVI}}{\partial R} &= -\frac{2N}{(N+R)^2}, &
\frac{\partial \mathrm{NDVI}}{\partial N} &= \frac{2R}{(N+R)^2}, \\
\frac{\partial \mathrm{SAVI}}{\partial R} &=
-(1+L)\frac{2N+L}{(N+R+L)^2}, &
\frac{\partial \mathrm{SAVI}}{\partial N} &=
(1+L)\frac{2R+L}{(N+R+L)^2}, \\
\frac{\partial \mathrm{SAVI}}{\partial L} &=
\frac{(N-R)(N+R-1)}{(N+R+L)^2}, &
\frac{\partial \mathrm{MSAVI2}}{\partial R} &= -\frac{2}{\sqrt{Q}}, \\
\frac{\partial \mathrm{MSAVI2}}{\partial N} &=
1-\frac{2N-1}{\sqrt{Q}}, &
Q &= (2N-1)^2+8R.
\end{align}
```

## 12. Limitations

- Synthetic mixed-pixel scenarios are not field observations.
- Five satellite dates are insufficient for strong temporal inference.
- Temporal dependence may affect the descriptive regression.
- Extreme NDVI values are preserved; threshold results are diagnostics, not
  preprocessing.
- No SEN2SR-Lite inference or model-input normalisation was applied.
- Field data provenance is `confirmed_empirical`; synthetic mixed-pixel and
  Taylor experiments remain separate `synthetic_mathematical_experiment` values.
- Satellite model-normalization assumptions remain `unconfirmed` and are
  reported separately from field provenance.
- No physiological measurement or satellite observation was fabricated.
