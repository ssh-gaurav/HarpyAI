### responsible for preparing and validating network features before they are passed into the model ###

"""
Shared Feature Engineering and Input Validation for HarpyAI (CIC-IDS2017).

Ensures identical feature cleaning, invalid-value handling, and behavioral
ratio calculations across training (ml/improve_model.py) and inference
(ml/inference.py) to prevent training-serving skew.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

# Valid sentinel negative values (e.g., -1 indicates no TCP window / UDP)
SENTINEL_NEGATIVE_COLS = ("Init_Win_bytes_forward", "Init_Win_bytes_backward")

# Strictly non-negative features where negative values indicate invalid/corrupt flows
STRICTLY_NON_NEGATIVE_COLS = (
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
)

BEHAVIORAL_FEATURE_NAMES = (
    "fwd_bwd_pkt_ratio",
    "fwd_bwd_byte_ratio",
    "flow_iat_cv",
    "pkt_len_cv",
    "syn_ack_ratio",
    "psh_fin_ratio",
    "bytes_per_pkt_fwd",
    "bytes_per_pkt_bwd",
)

METADATA_COLS = ("Label", "Attack_Category", "Binary_Label", "Fwd Header Length.1")


@dataclass
class ValidationStats:
    """Tracks input validation and rejection counts for an inference batch."""

    total_rows: int
    nan_or_inf_rows: int
    invalid_negative_rows: int
    rejected_rows: int
    valid_rows: int

    def to_dict(self) -> dict[str, int]:
        return {
            "total_rows": self.total_rows,
            "nan_or_inf_rows": self.nan_or_inf_rows,
            "invalid_negative_rows": self.invalid_negative_rows,
            "rejected_rows": self.rejected_rows,
            "valid_rows": self.valid_rows,
        }


def add_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 8 port/OS-independent behavioral ratio features (exact training formulas)."""
    out = df.copy()
    eps = np.float32(1e-6)
    out["fwd_bwd_pkt_ratio"] = (
        out["Total Fwd Packets"] / (out["Total Backward Packets"] + np.float32(1.0))
    ).astype(np.float32)
    out["fwd_bwd_byte_ratio"] = (
        out["Total Length of Fwd Packets"] / (out["Total Length of Bwd Packets"] + np.float32(1.0))
    ).astype(np.float32)
    out["flow_iat_cv"] = (out["Flow IAT Std"] / (out["Flow IAT Mean"] + eps)).astype(np.float32)
    out["pkt_len_cv"] = (out["Packet Length Std"] / (out["Packet Length Mean"] + eps)).astype(np.float32)
    out["syn_ack_ratio"] = (out["SYN Flag Count"] / (out["ACK Flag Count"] + np.float32(1.0))).astype(np.float32)
    out["psh_fin_ratio"] = (out["PSH Flag Count"] / (out["FIN Flag Count"] + np.float32(1.0))).astype(np.float32)
    out["bytes_per_pkt_fwd"] = (
        out["Total Length of Fwd Packets"] / (out["Total Fwd Packets"] + np.float32(1.0))
    ).astype(np.float32)
    out["bytes_per_pkt_bwd"] = (
        out["Total Length of Bwd Packets"] / (out["Total Backward Packets"] + np.float32(1.0))
    ).astype(np.float32)
    return out


def clean_and_validate_inputs(
    df: pd.DataFrame,
    required_features: Iterable[str],
    on_invalid: str = "reject",
) -> tuple[pd.DataFrame, ValidationStats]:
    """
    Normalize column names, validate numeric inputs, engineer behavioral ratios
    if needed, and enforce exact feature order and float32 dtype.

    Preserves valid -1 sentinel values in Init_Win_bytes_forward / Init_Win_bytes_backward.
    """
    required = list(required_features)
    work = df.copy()
    work.columns = work.columns.str.strip()

    # Drop label/metadata columns if raw CSV includes them
    drop_cols = [c for c in METADATA_COLS if c in work.columns]
    if drop_cols:
        work = work.drop(columns=drop_cols)

    total_rows = int(len(work))

    # Determine raw columns needed before engineering behavioral features
    needs_behavioral = any(c in BEHAVIORAL_FEATURE_NAMES and c not in work.columns for c in required)

    # Convert all present feature columns to numeric
    for col in work.columns:
        if not pd.api.types.is_numeric_dtype(work[col]):
            work[col] = pd.to_numeric(work[col], errors="coerce")

    # Replace +/-inf with NaN
    work = work.replace([np.inf, -np.inf], np.nan)

    nan_mask = work.isna().any(axis=1)
    neg_mask = pd.Series(False, index=work.index)
    for col in STRICTLY_NON_NEGATIVE_COLS:
        if col in work.columns:
            neg_mask |= work[col] < 0

    invalid_mask = nan_mask | neg_mask
    nan_count = int(nan_mask.sum())
    neg_count = int(neg_mask.sum())
    rejected_count = int(invalid_mask.sum())

    if on_invalid == "reject":
        work = work.loc[~invalid_mask].copy()
    elif on_invalid == "raise":
        if rejected_count > 0:
            raise ValueError(
                f"Rejected {rejected_count} invalid rows "
                f"(nan_or_inf={nan_count}, invalid_negative={neg_count})."
            )
    else:
        raise ValueError(f"Unsupported on_invalid={on_invalid!r}; expected 'reject' or 'raise'.")

    if needs_behavioral and not work.empty:
        work = add_behavioral_features(work)
    elif needs_behavioral and work.empty:
        return pd.DataFrame(columns=required, dtype=np.float32), ValidationStats(
            total_rows=total_rows,
            nan_or_inf_rows=nan_count,
            invalid_negative_rows=neg_count,
            rejected_rows=rejected_count,
            valid_rows=0,
        )

    missing_cols = [c for c in required if c not in work.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols[:10]}")

    aligned = work[required].astype(np.float32)
    stats = ValidationStats(
        total_rows=total_rows,
        nan_or_inf_rows=nan_count,
        invalid_negative_rows=neg_count,
        rejected_rows=rejected_count,
        valid_rows=int(len(aligned)),
    )
    return aligned, stats
