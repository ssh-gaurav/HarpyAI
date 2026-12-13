"""
Comprehensive Root-Cause Diagnostics for HarpyAI Phase 1 External Validation
on CSE-CIC-IDS2018 (Friday-02-03-2018_TrafficForML_CICFlowMeter.csv).

Performs Tasks 1-5 without retraining, tuning thresholds, or modifying
any saved models or existing evaluation reports.

Saves all outputs to data/processed/external_validation/diagnostics/.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.stats import ks_2samp

from ml.external_2018 import adapt_2018_chunk, compute_psi
from ml.features import BEHAVIORAL_FEATURE_NAMES, add_behavioral_features
from ml.inference import DEFAULT_CONFIG_PATH, HarpyPredictor, PredictorConfig

DIAG_DIR = Path("data/processed/external_validation/diagnostics")
EXT_CSV = Path("data/external/cicids2018/Friday-02-03-2018_TrafficForML_CICFlowMeter.csv")
PHASE1_JSON = Path("data/processed/external_validation/cicids2018_phase1_results.json")


def task1_verify_phase1(phase1: dict, cat_enc) -> dict:
    """Verify confusion matrices, always-BENIGN baseline, and label/encoder alignment."""
    total_valid = phase1["cleaning_stats"]["valid_rows"]
    benign_support = int(phase1["baseline_69_features"]["per_class_report"]["BENIGN"]["support"])
    bot_support = int(phase1["baseline_69_features"]["per_class_report"]["Bot"]["support"])

    always_benign_acc = benign_support / total_valid
    always_benign_macro_f1_2cls = (2 * always_benign_acc / (1 + always_benign_acc)) / 2.0

    out = {
        "total_valid_rows": total_valid,
        "ground_truth_counts": {"BENIGN": benign_support, "Bot": bot_support},
        "always_benign_dummy": {
            "accuracy": round(always_benign_acc, 6),
            "binary_precision": 0.0,
            "binary_recall": 0.0,
            "binary_fpr": 0.0,
            "binary_fnr": 1.0,
            "macro_f1_present_2_classes": round(always_benign_macro_f1_2cls, 6),
        },
        "encoder_classes": list(cat_enc.classes_),
    }

    for key in ("baseline_69_features", "improved_76_features"):
        m = phase1[key]
        cm = np.array(m["confusion_matrix"])
        row_sums = cm.sum(axis=1).tolist()
        col_sums = cm.sum(axis=0).tolist()
        # Binary TN, FP, FN, TP
        tn = int(cm[0, 0])
        fp = int(cm[0, 1:].sum())
        fn = int(cm[1:, 0].sum())
        tp = int(cm[1:, 1:].sum())
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        out[key] = {
            "cm_total_sum": int(cm.sum()),
            "cm_row_sums": row_sums,
            "cm_pred_sums": dict(zip(m["confusion_matrix_labels"], col_sums)),
            "binary_counts": {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "FNR": round(fnr, 6)},
            "accuracy": m["accuracy"],
            "accuracy_vs_always_benign": round(m["accuracy"] - always_benign_acc, 6),
        }
    return out


def sample_2018_by_class(
    csv_path: Path, baseline_cols: list[str], n_per_class: int = 50_000
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect reproducible samples of 2018 Bot and BENIGN valid flows."""
    bot_chunks, ben_chunks = [], []
    bot_n, ben_n = 0, 0
    for chunk in pd.read_csv(csv_path, chunksize=50_000, low_memory=False):
        valid_df, labels, _, _ = adapt_2018_chunk(chunk, baseline_cols)
        if valid_df.empty:
            continue
        if bot_n < n_per_class:
            b_sub = valid_df.loc[labels == "Bot"]
            if not b_sub.empty:
                take = b_sub.iloc[: n_per_class - bot_n]
                bot_chunks.append(take)
                bot_n += len(take)
        if ben_n < n_per_class:
            n_sub = valid_df.loc[labels == "BENIGN"]
            if not n_sub.empty:
                take = n_sub.iloc[: n_per_class - ben_n]
                ben_chunks.append(take)
                ben_n += len(take)
        if bot_n >= n_per_class and ben_n >= n_per_class:
            break

    bot_df = add_behavioral_features(pd.concat(bot_chunks, ignore_index=True))
    ben_df = add_behavioral_features(pd.concat(ben_chunks, ignore_index=True))
    return bot_df, ben_df


def compute_class_drift_table(
    ref_df: pd.DataFrame, ext_df: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    """Compute PSI, KS, medians, quantiles, zero %, and out-of-range % for all features."""
    rows = []
    for feat in features:
        r = ref_df[feat].to_numpy(dtype=np.float64)
        e = ext_df[feat].to_numpy(dtype=np.float64)
        ks_stat, _ = ks_2samp(r, e)
        psi = compute_psi(r, e)
        r_min, r_max = float(np.min(r)), float(np.max(r))
        out_range_pct = float(np.mean((e < r_min) | (e > r_max)) * 100.0)
        rows.append(
            {
                "feature": feat,
                "psi": round(float(psi), 4),
                "ks_stat": round(float(ks_stat), 4),
                "train_2017_median": round(float(np.median(r)), 4),
                "ext_2018_median": round(float(np.median(e)), 4),
                "train_2017_q10": round(float(np.percentile(r, 10)), 4),
                "train_2017_q90": round(float(np.percentile(r, 90)), 4),
                "ext_2018_q10": round(float(np.percentile(e, 10)), 4),
                "ext_2018_q90": round(float(np.percentile(e, 90)), 4),
                "train_2017_zero_pct": round(float(np.mean(r == 0) * 100.0), 2),
                "ext_2018_zero_pct": round(float(np.mean(e == 0) * 100.0), 2),
                "ext_out_of_2017_range_pct": round(out_range_pct, 2),
            }
        )
    return pd.DataFrame(rows).sort_values(["psi", "ks_stat"], ascending=False).reset_index(drop=True)


def plot_drift_distributions(
    ref_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    features: list[str],
    title_prefix: str,
    out_path: Path,
) -> None:
    """Plot log1p/clipped KDE comparisons between 2017 and 2018 for a list of features."""
    ncols = 3
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.2 * nrows))
    axes_flat = axes.ravel()
    for ax, feat in zip(axes_flat, features):
        r = ref_df[feat].to_numpy(dtype=np.float64)
        e = ext_df[feat].to_numpy(dtype=np.float64)
        if np.min(r) >= 0 and np.min(e) >= 0 and np.percentile(r, 99) > 50:
            r_plot = np.log1p(r)
            e_plot = np.log1p(e)
            xlabel = f"log1p({feat})"
        else:
            hi = max(np.percentile(r, 99), np.percentile(e, 99))
            lo = min(np.percentile(r, 1), np.percentile(e, 1))
            r_plot = np.clip(r, lo, hi)
            e_plot = np.clip(e, lo, hi)
            xlabel = feat
        sns.kdeplot(r_plot, label="2017 Train", fill=True, alpha=0.35, ax=ax, warn_singular=False)
        sns.kdeplot(e_plot, label="2018 Ext", fill=True, alpha=0.35, ax=ax, warn_singular=False)
        ax.set_title(f"{title_prefix}: {feat}")
        ax.set_xlabel(xlabel)
        ax.legend(fontsize=8)
    for ax in axes_flat[len(features) :]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def task4_probability_analysis(
    bot_2018_df: pd.DataFrame,
    base_pred: HarpyPredictor,
    imp_pred: HarpyPredictor,
    out_dir: Path,
) -> dict:
    """Analyze P(BENIGN) and P(Bot) quantiles on actual 2018 Bot samples."""
    b_out, _, _ = base_pred.predict_batch(bot_2018_df, return_probs=True)
    i_out, _, _ = imp_pred.predict_batch(bot_2018_df, return_probs=True)

    def summarize_probs(df: pd.DataFrame) -> dict:
        p_ben = df["prob_BENIGN"].to_numpy()
        p_bot = df["prob_Bot"].to_numpy()
        qs = [0, 10, 25, 50, 75, 90, 99, 100]
        return {
            "p_benign_quantiles": {f"p{q}": round(float(np.percentile(p_ben, q)), 6) for q in qs},
            "p_bot_quantiles": {f"p{q}": round(float(np.percentile(p_bot, q)), 6) for q in qs},
            "pct_high_conf_benign_gt_0.90": round(float(np.mean(p_ben > 0.90) * 100.0), 2),
            "pct_high_conf_benign_gt_0.99": round(float(np.mean(p_ben > 0.99) * 100.0), 2),
            "pct_near_boundary_0.40_to_0.60": round(
                float(np.mean((p_ben >= 0.40) & (p_ben <= 0.60)) * 100.0), 2
            ),
        }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(b_out["prob_BENIGN"], bins=40, alpha=0.6, label="Baseline (69)")
    axes[0].hist(i_out["prob_BENIGN"], bins=40, alpha=0.6, label="Improved (76)")
    axes[0].set_title("P(BENIGN) on Actual 2018 Bot Flows")
    axes[0].set_xlabel("P(BENIGN)")
    axes[0].legend()

    axes[1].hist(b_out["prob_Bot"], bins=40, alpha=0.6, label="Baseline (69)")
    axes[1].hist(i_out["prob_Bot"], bins=40, alpha=0.6, label="Improved (76)")
    axes[1].set_title("P(Bot) on Actual 2018 Bot Flows")
    axes[1].set_xlabel("P(Bot)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_dir / "bot_probability_distributions.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "sample_size": len(bot_2018_df),
        "baseline_69": summarize_probs(b_out),
        "improved_76": summarize_probs(i_out),
    }


def task5_external_shap(
    bot_2018_df: pd.DataFrame,
    ben_2018_df: pd.DataFrame,
    base_pred: HarpyPredictor,
    imp_pred: HarpyPredictor,
    out_dir: Path,
) -> dict:
    """Compute SHAP values on 500 2018 Bot + 500 2018 BENIGN flows for both models."""
    bot_500 = bot_2018_df.sample(n=min(500, len(bot_2018_df)), random_state=42)
    ben_500 = ben_2018_df.sample(n=min(500, len(ben_2018_df)), random_state=42)
    benign_idx = imp_pred.benign_idx
    bot_idx = imp_pred.bot_idx

    results = {}
    for name, pred in [("baseline_69", base_pred), ("improved_76", imp_pred)]:
        exp = shap.TreeExplainer(pred.model)
        sv_bot = exp.shap_values(bot_500[pred.feature_cols])
        sv_ben = exp.shap_values(ben_500[pred.feature_cols])
        if isinstance(sv_bot, list):
            sv_bot = np.stack(sv_bot, axis=-1)
            sv_ben = np.stack(sv_ben, axis=-1)

        # Mean SHAP pushing 2018 Bot flows TOWARD BENIGN (+values) and AWAY from Bot (-values)
        mean_bot_to_benign = sv_bot[:, :, benign_idx].mean(axis=0)
        mean_bot_on_bot = sv_bot[:, :, bot_idx].mean(axis=0)
        mean_abs_global = (np.abs(sv_bot).mean(axis=(0, 2)) + np.abs(sv_ben).mean(axis=(0, 2))) / 2.0

        df_shap = pd.DataFrame(
            {
                "feature": pred.feature_cols,
                "mean_shap_toward_benign_on_2018_bot": np.round(mean_bot_to_benign, 4),
                "mean_shap_on_bot_class_on_2018_bot": np.round(mean_bot_on_bot, 4),
                "mean_abs_shap_external": np.round(mean_abs_global, 4),
            }
        ).sort_values("mean_shap_toward_benign_on_2018_bot", ascending=False)

        top12 = df_shap.head(12)
        plt.figure(figsize=(10, 6))
        plt.barh(top12["feature"][::-1], top12["mean_shap_toward_benign_on_2018_bot"][::-1], color="#d62728")
        plt.xlabel("Mean SHAP Contribution Toward BENIGN on 2018 Bot Flows")
        plt.title(f"Top Features Pushing 2018 Bot -> BENIGN ({name})")
        plt.tight_layout()
        plt.savefig(out_dir / f"external_shap_bot_to_benign_{name}.png", dpi=140, bbox_inches="tight")
        plt.close()

        results[name] = {
            "top_features_pushing_2018_bot_to_benign": df_shap.head(15).to_dict(orient="records"),
            "top_global_external_features": df_shap.sort_values("mean_abs_shap_external", ascending=False)
            .head(15)[["feature", "mean_abs_shap_external"]]
            .to_dict(orient="records"),
        }
    return results


def main() -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    with open(PHASE1_JSON, "r", encoding="utf-8") as f:
        phase1 = json.load(f)

    base_pred = HarpyPredictor(PredictorConfig.for_baseline())
    imp_pred = HarpyPredictor(PredictorConfig.from_json(DEFAULT_CONFIG_PATH))

    print("Task 1: Verifying Phase 1 evaluation correctness...")
    t1 = task1_verify_phase1(phase1, base_pred.encoder)

    print("Sampling 2017 train Bot & BENIGN and 2018 external Bot & BENIGN...")
    X_tr = pd.read_pickle("data/processed/splits/X_train.pkl")
    y_tr = np.load("data/processed/splits/scaled_splits.npz")["y_train_cat"]
    bot_2017 = add_behavioral_features(X_tr.loc[y_tr == base_pred.bot_idx])
    ben_2017 = add_behavioral_features(
        X_tr.loc[y_tr == base_pred.benign_idx].sample(n=50_000, random_state=42)
    )
    bot_2018, ben_2018 = sample_2018_by_class(EXT_CSV, base_pred.feature_cols, n_per_class=50_000)

    all_77 = list(bot_2017.columns)
    print(f"Task 2 & 3: Computing drift tables (2017 Bot={len(bot_2017)}, 2018 Bot={len(bot_2018)})...")
    bot_drift = compute_class_drift_table(bot_2017, bot_2018, all_77)
    ben_drift = compute_class_drift_table(ben_2017, ben_2018, all_77)

    bot_drift.to_csv(DIAG_DIR / "bot_feature_drift.csv", index=False)
    ben_drift.to_csv(DIAG_DIR / "benign_feature_drift.csv", index=False)

    top_shap_feats = [
        "Destination Port",
        "Init_Win_bytes_backward",
        "min_seg_size_forward",
        "Init_Win_bytes_forward",
        "Total Length of Fwd Packets",
        "Fwd Packet Length Max",
    ]
    plot_drift_distributions(
        bot_2017, bot_2018, top_shap_feats, "Bot", DIAG_DIR / "bot_drift_top_shap.png"
    )
    plot_drift_distributions(
        bot_2017,
        bot_2018,
        list(BEHAVIORAL_FEATURE_NAMES),
        "Bot",
        DIAG_DIR / "bot_drift_behavioral_8.png",
    )
    plot_drift_distributions(
        ben_2017, ben_2018, top_shap_feats, "BENIGN", DIAG_DIR / "benign_drift_top_shap.png"
    )

    print("Task 4: Analyzing prediction probabilities on 2018 Bot flows...")
    t4 = task4_probability_analysis(bot_2018, base_pred, imp_pred, DIAG_DIR)

    print("Task 5: Running external SHAP analysis...")
    t5 = task5_external_shap(bot_2018, ben_2018, base_pred, imp_pred, DIAG_DIR)

    report = {
        "task1_verification": t1,
        "task3_top15_bot_drift": bot_drift.head(15).to_dict(orient="records"),
        "task3_top15_benign_drift": ben_drift.head(15).to_dict(orient="records"),
        "task3_behavioral_bot_drift": bot_drift[
            bot_drift["feature"].isin(BEHAVIORAL_FEATURE_NAMES)
        ].to_dict(orient="records"),
        "task4_probability_analysis": t4,
        "task5_external_shap": t5,
    }
    with open(DIAG_DIR / "root_cause_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Done! Diagnostics saved to", DIAG_DIR)


if __name__ == "__main__":
    main()
