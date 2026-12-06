"""Canonical provenance labels shared across the analysis.

Only measurements parsed from the confirmed authoritative field workbook are
labelled :data:`FIELD_PROVENANCE_STATUS`.  Derived field variables inherit that
source provenance, while native satellite indices, model-reconstructed products,
synthetic mathematical experiments and the unverified model-normalization
assumption each carry distinct labels.  This keeps the four data classes
(direct field measurement, derived variable, satellite-derived index and
model-reconstructed product) visibly separate so that none is ever presented as
an independently measured field observation.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

FIELD_PROVENANCE_STATUS = "confirmed_empirical"
DERIVED_PROVENANCE_STATUS = "derived_from_confirmed_empirical"
SATELLITE_PROVENANCE_STATUS = "satellite_derived"
RECONSTRUCTED_PROVENANCE_STATUS = "model_reconstructed"
UNCONFIRMED_PROVENANCE_STATUS = "unconfirmed"
MODEL_NORMALIZATION_PROVENANCE_STATUS = "unconfirmed_model_normalization"
SYNTHETIC_PROVENANCE_STATUS = "synthetic_mathematical_experiment"


def unique_label(values: Iterable[Any]) -> str:
    """Return a single provenance label or a deterministic ``mixed(...)`` label."""
    labels = sorted(
        {
            str(value).strip()
            for value in values
            if value is not None
            and str(value).strip()
            and str(value).strip().lower() != "nan"
        }
    )
    if not labels:
        return "missing"
    if len(labels) == 1:
        return labels[0]
    return "mixed(" + ";".join(labels) + ")"


def integrated_status(*labels: str) -> str:
    """Combine provenance labels from integrated field/satellite records."""
    return unique_label(labels)
