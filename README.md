# Toward Resilient Agricultural Research in Small Experimental Fields: Exploring SEN2SR-Lite for Monitoring Common Bean under Field Heat Exposure and Water-Saving Irrigation

*Common bean (*Phaseolus vulgaris* L.), cultivar Fiesta — exploratory pilot study, 2026.*

This repository contains a reproducible, exploratory pilot study that combines
field-based plant physiological measurements with Sentinel-2 satellite observations
and the pretrained SEN2SR-Lite super-resolution model. The study investigates the
mathematical behaviour of three vegetation indices (NDVI, SAVI, MSAVI2) over a small
common bean experimental area under field heat exposure and a water-saving irrigation
regime, and explores their relationship with leaf and air temperature observations
during reproductive development. The work focuses on research resilience and the
practical application of SEN2SR-Lite in small experimental fields. It is **not** a
validation of the SEN2SR-Lite model, and reconstructed imagery is treated as
model-derived rather than independently observed high-resolution data.

> **Status:** Final research workflow complete. Field data provenance has been
> confirmed by the data owner, analytical tables and figures have been
> regenerated, and the research notebook executes end-to-end. The study remains
> an exploratory methodological pilot; reconstructed spatial resolution is not
> independently validated spatial accuracy.

---

## 1. Scientific problem

Small agricultural experimental plots are difficult to monitor with satellite remote
sensing. Sentinel-2 provides free multispectral imagery, but its native 10 m / 20 m
resolution is coarse relative to small plots that contain cultivated rows, inter-row
spaces, exposed soil and access paths. Mixed pixels and soil background influence
vegetation index values and complicate physiological interpretation.

This project explores whether a pretrained super-resolution model (SEN2SR-Lite) can
provide additional spatial detail that is useful for exploratory agricultural research,
while explicitly acknowledging that reconstructed imagery is **model-derived** and must
not be treated as independently observed high-resolution data.

## 2. Objectives

- **A. Mathematical and computational project:** formulate the problem, integrate at
  least two independent data sources, derive and implement the mathematics of NDVI,
  SAVI and MSAVI2, analyse their sensitivity, and deliver an executable Jupyter Notebook
  and a documented GitHub repository.
- **B. Scientific article:** investigate the mathematical and practical behaviour of the
  three indices computed from original and super-resolved Sentinel-2 imagery and their
  exploratory relationships with physiological measurements.
- **C. MATE conference presentation:** communicate resilient, accessible, open-source
  agricultural remote-sensing methods and their limitations.

## 3. Research questions

- **RQ1** — How do NDVI, SAVI and MSAVI2 differ mathematically in their response to RED
  and NIR reflectance?
- **RQ2** — How do the indices respond to different vegetation fractions and soil-background
  reflectance conditions?
- **RQ3** — How does SEN2SR-Lite reconstruction influence the spatial distribution,
  variability and aggregated values of the indices?
- **RQ4** — What exploratory relationships can be observed between the indices,
  phenological development, leaf temperature and leaf-to-air temperature difference?
- **RQ5** — What practical and scientific limitations affect satellite super-resolution
  applied to small experimental areas?

No hypothesis assumes that SEN2SR-Lite necessarily improves accuracy. Negative or
inconclusive findings are acceptable.

## 4. Data sources

1. **Field observations** — the confirmed authoritative experimental workbook
   containing measured leaf temperatures, air temperatures, phenological stages and
   productivity records for two anonymous variants (V1, V2) of common bean
   (*Phaseolus vulgaris* L., cultivar Fiesta), Maritsa Vegetable Crops Research
   Institute, Bulgaria, 2026. The researcher confirmed the empirical origin of
   this authoritative workbook; the confirmation was researcher-provided and was
   not independently verified by this project. These records are labelled
   `confirmed_empirical`. Variant labels are anonymised and treatment definitions
   are confidential.
2. **Sentinel-2 Level-2A surface reflectance** — acquired through a documented automated
   workflow.

The field trial is described as operating under field heat exposure and a water-saving
irrigation regime. Irrigation scheduling, treatment definitions and any treatment-level
comparison remain confidential and are not used as analytical covariates in this pilot.
Supporting geometry is provided by a KML file with two experimental polygons. The
super-resolved imagery is derived from Sentinel-2 and is **not** an independent data
source. Raw experimental data and exact field coordinates are confidential and are
excluded from version control.

## 5. Methodology (planned)

1. Validate the workbook and KML; compute geodesic polygon areas (WGS84) and metric
   geometry in UTM 35N (EPSG:32635).
2. Compute descriptive physiological statistics and leaf-to-air temperature differences.
3. Acquire Sentinel-2 L2A imagery near six measurement dates, with scene cloud cover
   strictly below 30% and local SCL-based quality control (retaining vegetation and
   non-vegetated surfaces).
4. Implement vectorized NDVI, SAVI (L = 0.5) and MSAVI2 functions with unit tests.
5. Perform a mathematical investigation: analytical partial derivatives, gradient-based
   sensitivity, mixed-pixel modelling, SAVI parameter sensitivity and first-order
   reflectance perturbation analysis.
6. Run pretrained SEN2SR-Lite inference on an appropriate spatial context to obtain
   reconstructed RED and NIR at 2.5 m, then compute the same indices.
7. Assess spatial statistics, original-grid consistency and nonlinear aggregation effects.
8. Integrate satellite and physiological observations at the variant × date level without
   pseudoreplication, and generate exploratory analyses and figures.

## 6. Repository structure

```
MATE_SOFT_UNI_SEN2SR_LITE/
├── README.md
├── .gitignore
├── requirements.txt
├── config/            # research configuration
├── data/              # raw / interim / processed / satellite (private, git-ignored)
├── src/               # modular Python source
├── notebooks/         # Jupyter analysis notebook
├── tests/             # pytest unit tests
├── outputs/           # tables, rasters, logs (git-ignored)
├── figures/           # generated figures (git-ignored)
├── references/        # bibliography and literature notes
├── article/           # scientific manuscript
├── presentation/      # conference material
└── docs/              # methodology, data dictionary, provenance, limitations
```

## 7. Environment

- Windows 11, Python 3.12 (isolated `.venv`).
- Core: numpy, pandas, openpyxl, scipy, sympy, matplotlib, pyyaml, pytest.
- Geospatial: geopandas, shapely, pyproj, rasterio.
- Notebook: jupyter, ipykernel (kernel name `sen2sr-bean`).
- SEN2SR-Lite is installed and successfully executed
  using CPU-based pretrained model inference.
- Satellite acquisition uses the Earth Search STAC API.
- Model dependencies are included in requirements.txt.

### Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name sen2sr-bean --display-name "Python (sen2sr-bean)"
```

Select `.venv\Scripts\python.exe` as the VS Code interpreter and `Python (sen2sr-bean)`
as the notebook kernel.

## 8. Confidentiality and reproducibility

- Raw experimental data, exact coordinates, generated rasters and private outputs are
  excluded via `.gitignore`.
- No data are transmitted to external services without explicit permission.
- Reproduction by reviewers requires authorized access to the private inputs; the
  repository documents the workflow but does not redistribute confidential data.

## 9. Scientific limitations (summary)

Single growing season; small, spatially grouped, non-randomized variants; four adjacent
replications per variant without individual boundaries; few observation dates; mixed
vegetation/soil pixels; temporal mismatch between satellite overpasses and field
measurements; model-generated spatial detail without independent high-resolution
validation; limited statistical power. The study is exploratory and methodological, not
a causal agronomic trial. Sentinel-2 does not measure leaf temperature, and NDVI, SAVI
and MSAVI2 are not direct diagnostics of field heat exposure.


## 10. Implementation status

The following research components have been implemented:

- Experimental data processing and validation.
- Geospatial geometry and fractional pixel weighting.
- Automated Sentinel-2 acquisition and quality control.
- NDVI, SAVI and MSAVI2 calculation.
- Symbolic differentiation and finite-difference verification.
- Mixed-pixel and Taylor approximation experiments.
- Temporal analysis and least-squares regression.
- Pretrained SEN2SR-Lite CPU inference.
- Native 10 m and reconstructed 2.5 m index comparison.
- Radiometric and nonlinear aggregation analysis.
- Physiological and satellite data integration.
- Pearson and Spearman correlation analysis.
- Leave-one-date-out sensitivity analysis.
- Temporal matching sensitivity analysis.
- Descriptive productivity analysis.

## 11. Jupyter research notebook

Main notebook:

`notebooks/01_research_analysis.ipynb`

The notebook contains:

| Component | Count |
|---|---:|
| Total cells | 92 |
| Scientific sections | 38 |
| Markdown cells | 41 |
| Python code cells | 51 |
| Successfully executed code cells | 51 |
| Execution errors | 0 |

The notebook combines mathematical derivations,
Python implementations, statistical analysis,
scientific interpretation and methodological limitations.

## 12. Automated testing

Latest local verification:

- 181 tests passed.
- Zero failed tests.
- One pending deprecation warning.

Run the test suite:

    python -m pytest -q

## 13. Notebook execution

After preparing the required private inputs,
model assets and generated pipeline outputs:

    python -m jupyter nbconvert --to notebook --execute notebooks/01_research_analysis.ipynb --output 01_research_analysis_executed.ipynb --ExecutePreprocessor.timeout=600

The executed notebook is retained locally pending final
confidentiality review. Latest local verification: all 51 code
cells executed, zero execution errors, and no stored outputs were
present in the source notebook before execution.

## 14. Scientific validation status

Successful software execution does not establish
independent scientific validation.

Resolved:

- Field data provenance is `confirmed_empirical` for the authoritative workbook
  (researcher-provided confirmation, not independently verified). Other workbooks
  are not automatically classified as empirical.
- Native satellite indices are labelled `satellite_derived`; reconstructed 2.5 m
  products are labelled `model_reconstructed`. Neither is treated as a field
  measurement or an independent high-resolution observation.

The following issues remain open:

- Verification of source reflectance offsets.
- Confirmation of model training normalization (tracked separately from field
  provenance).
- Independent high-resolution spatial validation: the 2.5 m grid is a
  reconstructed resolution, not independently validated spatial accuracy.
- Final scientific bibliography verification.
- Reproduction in a clean Python environment.

Synthetic mixed-pixel and Taylor experiments are labelled
`synthetic_mathematical_experiment` and are never presented as independently
measured field observations. Model-normalization uncertainty is labelled
separately and does not downgrade the confirmed field provenance.

The study remains an exploratory methodological pilot.
