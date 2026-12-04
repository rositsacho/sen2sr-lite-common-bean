# Data Provenance

This document records how provenance is assigned to experimental records and how
that assignment can be changed. It is a living document; update it whenever the
provenance of an input changes.

## 1. Guiding principle

The absence of an annotation does **not** by itself make a record empirically
confirmed. Provenance is therefore kept **configurable** and defaults to
`unconfirmed` until the data owner explicitly confirms otherwise.

## 2. Provenance categories

| Status | Meaning |
|---|---|
| `confirmed_empirical` | Explicitly confirmed by the data owner as measured observations. |
| `unconfirmed` | Present in the authoritative workbook but not yet explicitly confirmed. **Default.** |
| `hypothetical` | Labelled as hypothetical or simulated; excluded from empirical analysis. |
| `derived` | Computed from other values (e.g. ΔT, later index values). |
| `missing` | Expected but absent; never fabricated. |

## 3. Current state of the data

- The authoritative input is the current single-sheet workbook in `data/raw/`
  (sheet `Лист1`).
- All parsed records are assigned `unconfirmed` by default. They must not be
  described as `confirmed_empirical` until the data owner explicitly confirms
  them.
- Counts currently parsed (all `unconfirmed`):
  - Leaf temperature: 240 (120 per variant).
  - Weather dates: 6 (shared by V1 and V2; emitted once per date).
  - Productivity: 40 (20 per variant).

## 4. How provenance is assigned

`src/data_validation.py` accepts a `provenance_status` argument
(default `DEFAULT_PROVENANCE_STATUS = "unconfirmed"`). All three datasets receive
the same label in a single run. Examples:

```powershell
# Default: unconfirmed
.\.venv\Scripts\python.exe -m src.data_validation

# Explicitly confirmed (only after the data owner approves)
.\.venv\Scripts\python.exe -m src.data_validation --provenance-status confirmed_empirical

# Any other label, e.g. pending review
.\.venv\Scripts\python.exe -m src.data_validation --provenance-status pending_review
```

The chosen label is stored in the `provenance_status` column of every dataset,
so downstream analyses can filter or stratify by provenance.

## 5. Traceability

Every parsed value keeps its original location:

- `field_leaf_temperature.csv`: `source_sheet`, `source_row`, `source_column`.
- `weather_observations.csv`: `source_sheet`, `source_row`.
- `productivity.csv`: `source_sheet`, `pod_count_source_row`,
  `yield_source_row`, `source_column`.

This allows any derived result to be traced back to a specific workbook cell.

## 6. Shared meteorological observations

The workbook stores the same air-temperature values in the V1 and V2 blocks. These
are **one** meteorological observation per date, not two independent observations.
The parser:

1. reads both blocks,
2. verifies that dates and values agree between V1 and V2,
3. emits exactly one weather row per date,
4. raises a validation failure if V1 and V2 disagree.

## 7. Identifier assumptions

- `L1`–`L20` (leaf temperature) and `P1`–`P20` (productivity) are treated as
  **unrelated identifiers**. No plant-level linkage is assumed.
- Repeated leaf measurements over dates are not assumed to follow the same
  individual plant unless this is explicitly confirmed.
- Reconstructed satellite pixels are never treated as independent observations.

## 8. Outstanding provenance questions

The following require explicit confirmation before records may be reclassified:

1. Are all leaf-temperature values in `Лист1` confirmed measured observations?
2. Are all productivity values (pod count, yield) confirmed measured observations?
3. Do the `L*` and `P*` identifiers refer to unrelated plants, or is a linkage
   intended?
4. Were leaf temperatures recorded during 12:00–14:00, matching the midday air
   temperature window?
