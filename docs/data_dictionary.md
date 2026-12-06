# Data Dictionary

This document describes the authoritative workbook and the three tidy datasets
produced by `src/data_validation.py`. All datasets are private and written to
`data/processed/` (git-ignored).

## 1. Source workbook

- **File:** `data/raw/Sen2sr_Lite_MATE.xlsx` (private, not version-controlled).
- **Sheet:** `Лист1` (the only worksheet).
- **Used range:** `A1:AU24`.
- **Header row:** row 3.
- **Merged cells:** `A4:A9` (V1 variant label), `A16:A21` (V2 variant label),
  `G2:Z2` (a header span; does not affect data cells).
- **Hidden rows/columns:** none.
- **Formulas/comments:** none.
- **Storage note:** many numbers are stored as text, sometimes with floating-point
  artefacts (e.g. `18.399999999999999`). The parser coerces them to floats and
  rounds to 6 decimal places.

### 1.1 Workbook layout

| Region | Columns | Rows | Meaning |
|---|---|---|---|
| Weather | `C` Date, `D` Air Tmin, `E` Air Tmax, `F` Air T 12–14h | 4–9 (V1), 16–21 (V2) | Shared meteorological values |
| Phenology | `B` | 4–9, 16–21 | Phenological stage |
| Leaf temperature | `G`–`Z` | 4–9 (V1), 16–21 (V2) | Plant columns `L1`–`L20` |
| Productivity | `AB`–`AU` | 10 (V1 pod count), 11 (V1 yield), 22 (V2 pod count), 23 (V2 yield) | Plant columns `P1`–`P20` |

`AA10`/`AA22` hold the label `Pod count`; `AA11`/`AA23` hold `Yield (g)`.
Harvest date is stored in `C10` and `C22`.

## 2. `field_leaf_temperature.csv`

One row per valid leaf-temperature observation (expected: 240 = 6 dates × 20 plants × 2 variants).

| Column | Type | Unit | Description |
|---|---|---|---|
| `variant` | string | – | Anonymous variant identifier (`V1` or `V2`), resolved from merged cells. |
| `field_date` | ISO date | – | Observation date (`YYYY-MM-DD`), parsed from `dd.mm.yyyy`. |
| `phenological_stage` | string | – | Stage text from column `B`. |
| `observation_id` | string | – | Leaf-temperature plant column label `L1`–`L20`. |
| `leaf_temperature_c` | float | °C | Leaf temperature value. |
| `air_tmin_c` | float | °C | Minimum air temperature for the date. |
| `air_tmax_c` | float | °C | Maximum air temperature for the date. |
| `air_temperature_12_14_c` | float | °C | Air temperature recorded 12:00–14:00. |
| `delta_temperature_c` | float | °C | Derived variable: `leaf_temperature_c − air_temperature_12_14_c`. |
| `provenance_status` | string | – | `confirmed_empirical` for the confirmed authoritative workbook; `unconfirmed` for other workbooks. |
| `source_sheet` | string | – | Source worksheet (`Лист1`). |
| `source_row` | int | – | Workbook row of the value. |
| `source_column` | string | – | Workbook column letter of the value. |

## 3. `weather_observations.csv`

One row per unique field date (expected: 6). V1 and V2 share the same weather
values; they are emitted **once** per date, not duplicated.

| Column | Type | Unit | Description |
|---|---|---|---|
| `field_date` | ISO date | – | Observation date. |
| `phenological_stage` | string | – | Stage text. |
| `air_tmin_c` | float | °C | Minimum air temperature. |
| `air_tmax_c` | float | °C | Maximum air temperature. |
| `air_temperature_12_14_c` | float | °C | Midday air temperature (12:00–14:00). |
| `provenance_status` | string | – | `confirmed_empirical` for the confirmed authoritative workbook; `unconfirmed` for other workbooks. |
| `source_sheet` | string | – | Source worksheet (`Лист1`). |
| `source_row` | int | – | Workbook row used (from the V1 block). |

## 4. `productivity.csv`

One row per plant-level harvest record (expected: 40 = 20 plants × 2 variants).

| Column | Type | Unit | Description |
|---|---|---|---|
| `variant` | string | – | Anonymous variant identifier (`V1` or `V2`). |
| `harvest_date` | ISO date | – | Harvest date (`2026-06-30`). |
| `plant_id` | string | – | Productivity plant column label `P1`–`P20`. |
| `pod_count` | float | count | Number of pods. |
| `yield_g` | float | g | Yield per plant in grams. |
| `provenance_status` | string | – | `confirmed_empirical` for the confirmed authoritative workbook; `unconfirmed` for other workbooks. |
| `source_sheet` | string | – | Source worksheet (`Лист1`). |
| `pod_count_source_row` | int | – | Workbook row of the pod count (10 for V1, 22 for V2). |
| `yield_source_row` | int | – | Workbook row of the yield (11 for V1, 23 for V2). |
| `source_column` | string | – | Workbook column letter of the value. |

## 5. Identifier semantics

- Leaf-temperature identifiers (`L1`–`L20`) and productivity identifiers
  (`P1`–`P20`) are **separate namespaces**. The project does not assume that
  `Lk` and `Pk` refer to the same physical plant.
- The two variants (`V1`, `V2`) are anonymous; no management practices are
  inferred from their labels. Treatment definitions remain confidential.

## 6. Data classes and derived values

- Direct field measurements: `leaf_temperature_c`, `air_tmin_c`, `air_tmax_c`,
  `air_temperature_12_14_c`, phenological stage, `pod_count` and `yield_g`.
  These carry `confirmed_empirical` provenance for the authoritative workbook.
- Derived variables: `delta_temperature_c` and the descriptive summary tables.
  They are computed from confirmed measurements and keep the
  `confirmed_empirical` source provenance, but they are not direct observations.
- Satellite-derived indices (native 10 m NDVI, SAVI, MSAVI2) are labelled
  `satellite_derived`; reconstructed 2.5 m products are labelled
  `model_reconstructed`. Neither is a field measurement.
- Synthetic mixed-pixel and Taylor experiments are labelled
  `synthetic_mathematical_experiment` and are never treated as field data.
