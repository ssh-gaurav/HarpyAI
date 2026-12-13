"""
Phase 1 External Generalization Testing Adapter & Evaluator (CSE-CIC-IDS2018).

Adapts CSE-CIC-IDS2018 (CICFlowMeter-V3) CSV files to the CIC-IDS2017 schema
expected by HarpyPredictor without retraining, modifying saved models, or
tuning thresholds.

Key safety guarantees:
  - Detects and rejects embedded header rows, unknown labels, NaN, +/-inf,
    and invalid negative values (never silently zero-fills or maps unknown
    labels to BENIGN).
  - Preserves valid -1 sentinel values in Init_Win_bytes_forward/backward.
  - Reuses ml.features.clean_and_validate_inputs & add_behavioral_features.
  - Evaluates both the 69-feature baseline and 76-feature improved models on
    the exact same valid rows using chunked reading.
  - Computes feature distribution drift (KS statistic & PSI) vs. CIC-IDS2017
    training data (including Destination Port).
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from ml.features import add_behavioral_features, clean_and_validate_inputs
from ml.inference import DEFAULT_CONFIG_PATH, HarpyPredictor, PredictorConfig

logger = logging.getLogger("harpyai.external_2018")

EXTERNAL_DIR = Path("data/external/cicids2018")
OUT_DIR = Path("data/processed/external_validation")

# Non-feature metadata columns present in CSE-CIC-IDS2018 CSVs
METADATA_2018_COLS = (
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Protocol",
    "Timestamp",
    # Constant columns dropped in CIC-IDS2017 preprocessing
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Byts/b Avg",
    "Fwd Pkts/b Avg",
    "Fwd Blk Rate Avg",
    "Bwd Byts/b Avg",
    "Bwd Pkts/b Avg",
    "Bwd Blk Rate Avg",
)

# Exact 1-to-1 mapping from CSE-CIC-IDS2018 (CICFlowMeter-V3) to CIC-IDS2017
CICIDS2018_TO_2017_COLS: dict[str, str] = {
    "Dst Port": "Destination Port",
    "Flow Duration": "Flow Duration",
    "Tot Fwd Pkts": "Total Fwd Packets",
    "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets",
    "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s",
    "Flow IAT Mean": "Flow IAT Mean",
    "Flow IAT Std": "Flow IAT Std",
    "Flow IAT Max": "Flow IAT Max",
    "Flow IAT Min": "Flow IAT Min",
    "Fwd IAT Tot": "Fwd IAT Total",
    "Fwd IAT Mean": "Fwd IAT Mean",
    "Fwd IAT Std": "Fwd IAT Std",
    "Fwd IAT Max": "Fwd IAT Max",
    "Fwd IAT Min": "Fwd IAT Min",
    "Bwd IAT Tot": "Bwd IAT Total",
    "Bwd IAT Mean": "Bwd IAT Mean",
    "Bwd IAT Std": "Bwd IAT Std",
    "Bwd IAT Max": "Bwd IAT Max",
    "Bwd IAT Min": "Bwd IAT Min",
    "Fwd PSH Flags": "Fwd PSH Flags",
    "Fwd URG Flags": "Fwd URG Flags",
    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s",
    "Pkt Len Min": "Min Packet Length",
    "Pkt Len Max": "Max Packet Length",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    "FIN Flag Cnt": "FIN Flag Count",
    "SYN Flag Cnt": "SYN Flag Count",
    "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count",
    "ACK Flag Cnt": "ACK Flag Count",
    "URG Flag Cnt": "URG Flag Count",
    "CWE Flag Cnt": "CWE Flag Count",
    "CWR Flag Count": "CWE Flag Count",
    "ECE Flag Cnt": "ECE Flag Count",
    "Down/Up Ratio": "Down/Up Ratio",
    "Pkt Size Avg": "Average Packet Size",
    "Fwd Seg Size Avg": "Avg Fwd Segment Size",
    "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "Init_Win_bytes_forward",
    "Init Bwd Win Byts": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
    "Active Mean": "Active Mean",
    "Active Std": "Active Std",
    "Active Max": "Active Max",
    "Active Min": "Active Min",
    "Idle Mean": "Idle Mean",
    "Idle Std": "Idle Std",
    "Idle Max": "Idle Max",
    "Idle Min": "Idle Min",
    "Label": "Label",
}

# Mapping from CSE-CIC-IDS2018 labels to HarpyAI 9-class Attack_Category
CICIDS2018_LABEL_MAP: dict[str, str] = {
    "Benign": "BENIGN",
    "BENIGN": "BENIGN",
    "FTP-BruteForce": "BruteForce",
    "SSH-Bruteforce": "BruteForce",
    "DoS attacks-GoldenEye": "DoS",
    "DoS attacks-Slowloris": "DoS",
    "DoS attacks-SlowHTTPTest": "DoS",
    "DoS attacks-Hulk": "DoS",
    "DDOS attack-HOIC": "DDoS",
    "DDoS attacks-LOIC-HTTP": "DDoS",
    "DDOS attack-LOIC-UDP": "DDoS",
    "Brute Force -Web": "WebAttack",
    "Brute Force -XSS": "WebAttack",
    "SQL Injection": "WebAttack",
    "Bot": "Bot",
    "Infilteration": "Infiltration",
    "Infiltration": "Infiltration",
}


@dataclass
class ExternalCleaningStats:
    """Tracks all rejected and valid rows during CSE-CIC-IDS2018 ingestion."""

    total_rows: int = 0
    embedded_header_rows: int = 0
    unknown_label_rows: int = 0
    nan_or_inf_rows: int = 0
    invalid_negative_rows: int = 0
    valid_rows: int = 0

    def to_dict(self) -> dict[str, Any]:
        rejected_total = (
            self.embedded_header_rows
            + self.unknown_label_rows
            + self.nan_or_inf_rows
            + self.invalid_negative_rows
        )
        return {
            "total_rows": self.total_rows,
            "embedded_header_rows": self.embedded_header_rows,
            "unknown_label_rows": self.unknown_label_rows,
            "nan_or_inf_rows": self.nan_or_inf_rows,
            "invalid_negative_rows": self.invalid_negative_rows,
            "rejected_rows_approx": rejected_total,
            "valid_rows": self.valid_rows,
        }


def adapt_2018_chunk(
    chunk: pd.DataFrame,
    baseline_features: list[str],
) -> tuple[pd.DataFrame, pd.Series, ExternalCleaningStats, dict[str, int]]:
    """
    Adapt a raw CSE-CIC-IDS2018 chunk to CIC-IDS2017 schema and validate strictly.

    Returns:
        (valid_69_feature_df, mapped_category_series, stats, unknown_label_counts)
    """
    stats = ExternalCleaningStats(total_rows=int(len(chunk)))
    work = chunk.copy()
    work.columns = work.columns.str.strip()

    if "Label" not in work.columns:
        raise ValueError("Missing required 'Label' column in CSE-CIC-IDS2018 chunk.")

    # 1. Detect embedded header rows (e.g., Label == 'Label' or Dst Port == 'Dst Port')
    header_mask = work["Label"].astype(str).str.strip() == "Label"
    if "Dst Port" in work.columns:
        header_mask |= work["Dst Port"].astype(str).str.strip() == "Dst Port"
    stats.embedded_header_rows = int(header_mask.sum())
    if stats.embedded_header_rows > 0:
        work = work.loc[~header_mask].copy()

    # 2. Map labels strictly (never silently map unknown labels to BENIGN)
    raw_labels = work["Label"].astype(str).str.strip()
    mapped_labels = raw_labels.map(CICIDS2018_LABEL_MAP)
    unknown_mask = mapped_labels.isna()
    unknown_counts: dict[str, int] = {}
    if unknown_mask.any():
        unknown_counts = raw_labels.loc[unknown_mask].value_counts().to_dict()
        stats.unknown_label_rows = int(unknown_mask.sum())
        work = work.loc[~unknown_mask].copy()
        mapped_labels = mapped_labels.loc[~unknown_mask]

    # 3. Drop metadata columns and rename 2018 -> 2017 columns
    drop_meta = [c for c in METADATA_2018_COLS if c in work.columns]
    if drop_meta:
        work = work.drop(columns=drop_meta)

    work = work.rename(columns=CICIDS2018_TO_2017_COLS)
    # Remove duplicate columns if any synonym existed
    work = work.loc[:, ~work.columns.duplicated()]

    # Verify all 69 required baseline features exist (never silently zero-fill)
    missing = [c for c in baseline_features if c not in work.columns]
    if missing:
        raise ValueError(f"Missing required mapped features in 2018 CSV: {missing[:10]}")

    # 4. Run shared validation on all 69 base features so baseline & improved see identical rows
    valid_df, val_stats = clean_and_validate_inputs(
        work, required_features=baseline_features, on_invalid="reject"
    )
    stats.nan_or_inf_rows = val_stats.nan_or_inf_rows
    stats.invalid_negative_rows = val_stats.invalid_negative_rows
    stats.valid_rows = val_stats.valid_rows

    valid_labels = mapped_labels.loc[valid_df.index].reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)
    return valid_df, valid_labels, stats, unknown_counts


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using quantile bins from expected."""
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-6, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_drift_report(
    X_2017_train: pd.DataFrame,
    X_2018_sample: pd.DataFrame,
    features_to_check: list[str],
) -> list[dict[str, Any]]:
    """Compare feature distributions between CIC-IDS2017 train and CIC-IDS2018 valid flows."""
    drift_rows = []
    for feat in features_to_check:
        if feat not in X_2017_train.columns or feat not in X_2018_sample.columns:
            continue
        ref = X_2017_train[feat].to_numpy(dtype=np.float64)
        cur = X_2018_sample[feat].to_numpy(dtype=np.float64)
        ks_stat, ks_p = ks_2samp(ref, cur)
        psi = compute_psi(ref, cur)
        drift_rows.append(
            {
                "feature": feat,
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": float(ks_p),
                "psi": round(float(psi), 4),
                "train_2017_median": round(float(np.median(ref)), 4),
                "ext_2018_median": round(float(np.median(cur)), 4),
            }
        )
    return sorted(drift_rows, key=lambda r: r["psi"], reverse=True)


def evaluate_predictions(
    y_true_str: pd.Series,
    y_pred_str: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute binary, category, Bot recall, and confusion matrix metrics."""
    y_true_bin = (y_true_str != "BENIGN").astype(int).to_numpy()
    y_pred_bin = (y_pred_str != "BENIGN").astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    present_classes = sorted(set(y_true_str.unique()) | set(np.unique(y_pred_str)))
    macro_present = float(
        f1_score(y_true_str, y_pred_str, labels=sorted(y_true_str.unique()), average="macro", zero_division=0)
    )
    report = classification_report(
        y_true_str, y_pred_str, labels=present_classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true_str, y_pred_str, labels=class_names)

    bot_mask = (y_true_str == "Bot").to_numpy()
    bot_total = int(bot_mask.sum())
    bot_recall = float((y_pred_str[bot_mask] == "Bot").mean()) if bot_total > 0 else None
    bot_as_benign = int((y_pred_str[bot_mask] == "BENIGN").sum()) if bot_total > 0 else 0

    return {
        "accuracy": round(float(accuracy_score(y_true_str, y_pred_str)), 6),
        "macro_f1_present_classes": round(macro_present, 6),
        "weighted_f1": round(float(f1_score(y_true_str, y_pred_str, average="weighted", zero_division=0)), 6),
        "binary_precision": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 6),
        "binary_recall": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 6),
        "binary_f1": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 6),
        "binary_fpr": round(fpr, 6),
        "bot_total": bot_total,
        "bot_recall": round(bot_recall, 6) if bot_recall is not None else None,
        "bot_misclassified_as_benign": bot_as_benign,
        "per_class_report": report,
        "confusion_matrix_labels": class_names,
        "confusion_matrix": cm.tolist(),
    }


def run_external_evaluation(
    csv_paths: list[Path],
    chunk_size: int = 50_000,
    drift_sample_size: int = 100_000,
    output_name: str = "cicids2018_phase1_results.json",
) -> dict[str, Any]:
    """Run chunked external validation for both baseline (69) and improved (76) models."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline_pred = HarpyPredictor(PredictorConfig.for_baseline())
    improved_pred = HarpyPredictor(PredictorConfig.from_json(DEFAULT_CONFIG_PATH))
    baseline_cols = baseline_pred.feature_cols

    agg_stats = ExternalCleaningStats()
    unknown_labels_total: dict[str, int] = {}
    all_y_true: list[pd.Series] = []
    base_y_pred: list[np.ndarray] = []
    imp_y_pred: list[np.ndarray] = []
    drift_chunks: list[pd.DataFrame] = []
    drift_collected = 0

    for path in csv_paths:
        logger.info("Evaluating external file: %s", path)
        for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
            valid_df, valid_lbl, st, unk = adapt_2018_chunk(chunk, baseline_cols)
            agg_stats.total_rows += st.total_rows
            agg_stats.embedded_header_rows += st.embedded_header_rows
            agg_stats.unknown_label_rows += st.unknown_label_rows
            agg_stats.nan_or_inf_rows += st.nan_or_inf_rows
            agg_stats.invalid_negative_rows += st.invalid_negative_rows
            agg_stats.valid_rows += st.valid_rows
            for k, v in unk.items():
                unknown_labels_total[k] = unknown_labels_total.get(k, 0) + v

            if valid_df.empty:
                continue

            b_out, _, _ = baseline_pred.predict_batch(valid_df, return_probs=False)
            i_out, _, _ = improved_pred.predict_batch(valid_df, return_probs=False)

            all_y_true.append(valid_lbl)
            base_y_pred.append(b_out["predicted_label"].to_numpy())
            imp_y_pred.append(i_out["predicted_label"].to_numpy())

            if drift_collected < drift_sample_size:
                take = min(len(valid_df), drift_sample_size - drift_collected)
                drift_chunks.append(valid_df.iloc[:take])
                drift_collected += take

    if not all_y_true:
        raise RuntimeError("No valid rows remained after cleaning external CSV(s).")

    y_true_all = pd.concat(all_y_true, ignore_index=True)
    y_base_all = np.concatenate(base_y_pred)
    y_imp_all = np.concatenate(imp_y_pred)

    # Drift analysis against CIC-IDS2017 X_train
    X_train_2017 = pd.read_pickle("data/processed/splits/X_train.pkl").sample(
        n=min(drift_sample_size, 100_000), random_state=42
    )
    X_train_2017 = add_behavioral_features(X_train_2017)
    X_2018_sample = add_behavioral_features(pd.concat(drift_chunks, ignore_index=True))

    drift_features = [
        "Destination Port",
        "Init_Win_bytes_backward",
        "min_seg_size_forward",
        "Init_Win_bytes_forward",
        "Total Length of Fwd Packets",
        "Fwd Packet Length Max",
        "Flow Duration",
        "flow_iat_cv",
        "pkt_len_cv",
    ]
    drift_report = compute_drift_report(X_train_2017, X_2018_sample, drift_features)

    results = {
        "files_evaluated": [str(p) for p in csv_paths],
        "cleaning_stats": agg_stats.to_dict(),
        "unknown_labels_rejected": unknown_labels_total,
        "baseline_69_features": evaluate_predictions(y_true_all, y_base_all, baseline_pred.class_names),
        "improved_76_features": evaluate_predictions(y_true_all, y_imp_all, improved_pred.class_names),
        "feature_drift_vs_2017_train": drift_report,
    }
    out_file = OUT_DIR / output_name
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved Phase 1 external validation results to %s", out_file)
    return results


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="HarpyAI CSE-CIC-IDS2018 Phase 1 Validator")
    parser.add_argument(
        "--input",
        nargs="+",
        default=[str(EXTERNAL_DIR / "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv")],
        help="One or more CSE-CIC-IDS2018 CSV files",
    )
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument("--output-name", default="cicids2018_phase1_results.json")
    args = parser.parse_args()

    paths = [Path(p) for p in args.input]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(
                f"External CSV not found: {p}. Download CSE-CIC-IDS2018 CSVs to {EXTERNAL_DIR} first."
            )

    res = run_external_evaluation(paths, chunk_size=args.chunk_size, output_name=args.output_name)
    print(json.dumps(
        {
            "cleaning_stats": res["cleaning_stats"],
            "baseline_summary": {
                k: res["baseline_69_features"][k]
                for k in ("accuracy", "macro_f1_present_classes", "binary_precision", "binary_recall", "binary_fpr", "bot_recall")
            },
            "improved_summary": {
                k: res["improved_76_features"][k]
                for k in ("accuracy", "macro_f1_present_classes", "binary_precision", "binary_recall", "binary_fpr", "bot_recall")
            },
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
