"""
Modular, Reusable Inference Pipeline for HarpyAI (CIC-IDS2017).

Supports:
  - Default: Improved 76-feature port-agnostic behavioral XGBoost model
  - Optional: Baseline 69-feature XGBoost model (PredictorConfig.for_baseline())
  - Nine-class Attack_Category prediction + derived Binary (is_attack) prediction
  - Full class probabilities, confidence, and inference latency (ms)
  - Strict validation of feature names, order, count, dtype, NaN/Inf, and invalid negatives
  - Isolation Forest anomaly audit disabled by default (anomaly_audit=False)
  - Single-flow (predict_one), batch DataFrame (predict_batch), and chunked CSV (predict_csv)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.features import ValidationStats, clean_and_validate_inputs

logger = logging.getLogger("harpyai.inference")

DEFAULT_CONFIG_PATH = Path("model/improved/inference_config.json")


@dataclass
class PredictorConfig:
    """Configuration for loading and running a HarpyAI intrusion detection model."""

    model_name: str = "improved_xgb_port_agnostic_behavioral"
    model_path: Path = Path("model/improved/improved_xgb_model.joblib")
    features_path: Path = Path("model/improved/improved_feature_columns.joblib")
    encoder_path: Path = Path("model/category_encoder.joblib")
    isolation_forest_path: Path | None = Path("model/improved/benign_isolation_forest.joblib")
    bot_threshold: float = 0.50
    anomaly_audit: bool = False
    on_invalid: str = "reject"

    @classmethod
    def from_json(cls, config_path: Path | str = DEFAULT_CONFIG_PATH) -> PredictorConfig:
        """Load PredictorConfig from JSON file."""
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            model_name=data.get("model_name", cls.model_name),
            model_path=Path(data["model_path"]),
            features_path=Path(data["features_path"]),
            encoder_path=Path(data["encoder_path"]),
            isolation_forest_path=(
                Path(data["isolation_forest_path"]) if data.get("isolation_forest_path") else None
            ),
            bot_threshold=float(data.get("bot_threshold", 0.50)),
            anomaly_audit=bool(data.get("anomaly_audit", False)),
            on_invalid=str(data.get("on_invalid", "reject")),
        )

    @classmethod
    def for_baseline(cls, on_invalid: str = "reject") -> PredictorConfig:
        """Return PredictorConfig for the original 69-feature baseline XGBoost model."""
        return cls(
            model_name="baseline_xgb_69_features",
            model_path=Path("model/best_model.joblib"),
            features_path=Path("model/feature_columns.joblib"),
            encoder_path=Path("model/category_encoder.joblib"),
            isolation_forest_path=None,
            bot_threshold=0.50,
            anomaly_audit=False,
            on_invalid=on_invalid,
        )


class HarpyPredictor:
    """Reusable, schema-validated intrusion detection predictor."""

    def __init__(self, config: PredictorConfig | None = None) -> None:
        if config is None:
            config = (
                PredictorConfig.from_json(DEFAULT_CONFIG_PATH)
                if DEFAULT_CONFIG_PATH.exists()
                else PredictorConfig()
            )
        self.config = config

        for p in (config.model_path, config.features_path, config.encoder_path):
            if not Path(p).exists():
                raise FileNotFoundError(f"Required model artifact not found: {p}")

        self.model = joblib.load(config.model_path)
        self.feature_cols: list[str] = list(joblib.load(config.features_path))
        self.encoder = joblib.load(config.encoder_path)
        self.class_names: list[str] = list(self.encoder.classes_)
        self.benign_idx: int = int(self.encoder.transform(["BENIGN"])[0])
        self.bot_idx: int = int(self.encoder.transform(["Bot"])[0])

        # Validate feature count & names against trained XGBoost model
        expected_n = getattr(self.model, "n_features_in_", None)
        if expected_n is not None and int(expected_n) != len(self.feature_cols):
            raise ValueError(
                f"Feature count mismatch: model expects {expected_n}, "
                f"but features file has {len(self.feature_cols)}."
            )

        model_feature_names = getattr(self.model, "feature_names_in_", None)
        if model_feature_names is not None and list(model_feature_names) != self.feature_cols:
            raise ValueError("Feature names or order mismatch between model and feature_columns.")

        self.isolation_forest = None
        if config.anomaly_audit:
            if config.isolation_forest_path is None or not Path(config.isolation_forest_path).exists():
                raise FileNotFoundError(
                    f"anomaly_audit=True but IsolationForest not found: {config.isolation_forest_path}"
                )
            self.isolation_forest = joblib.load(config.isolation_forest_path)

        logger.info(
            "Loaded %s (%d features, %d classes, anomaly_audit=%s)",
            config.model_name,
            len(self.feature_cols),
            len(self.class_names),
            config.anomaly_audit,
        )

    def prepare_features(
        self, df: pd.DataFrame, on_invalid: str | None = None
    ) -> tuple[pd.DataFrame, ValidationStats]:
        """Validate, clean, engineer behavioral features (if required), and align schema."""
        policy = on_invalid or self.config.on_invalid
        aligned, stats = clean_and_validate_inputs(
            df, required_features=self.feature_cols, on_invalid=policy
        )
        if stats.rejected_rows > 0:
            logger.warning(
                "Rejected %d/%d invalid rows (nan_or_inf=%d, invalid_negative=%d)",
                stats.rejected_rows,
                stats.total_rows,
                stats.nan_or_inf_rows,
                stats.invalid_negative_rows,
            )
        return aligned, stats

    def predict_batch(
        self,
        df: pd.DataFrame,
        return_probs: bool = True,
        on_invalid: str | None = None,
    ) -> tuple[pd.DataFrame, ValidationStats, float]:
        """
        Run batch inference on a DataFrame.

        Returns:
            (predictions_df, validation_stats, latency_ms)
        """
        t0 = time.perf_counter()
        X, stats = self.prepare_features(df, on_invalid=on_invalid)

        if X.empty:
            empty_cols = ["predicted_label", "is_attack", "confidence"]
            if return_probs:
                empty_cols += [f"prob_{c}" for c in self.class_names]
            return pd.DataFrame(columns=empty_cols), stats, (time.perf_counter() - t0) * 1000.0

        proba = self.model.predict_proba(X)
        pred_ids = np.argmax(proba, axis=1)

        override = (pred_ids == self.benign_idx) & (proba[:, self.bot_idx] >= self.config.bot_threshold)
        pred_ids[override] = self.bot_idx

        labels = self.encoder.inverse_transform(pred_ids)
        out_data: dict[str, Any] = {
            "predicted_label": labels,
            "is_attack": pred_ids != self.benign_idx,
            "confidence": np.round(proba[np.arange(len(pred_ids)), pred_ids], 6),
        }
        if return_probs:
            for idx, cls_name in enumerate(self.class_names):
                out_data[f"prob_{cls_name}"] = np.round(proba[:, idx], 6)

        if self.isolation_forest is not None:
            iso_flags = np.zeros(len(X), dtype=bool)
            benign_mask = pred_ids == self.benign_idx
            if benign_mask.any():
                iso_flags[benign_mask] = self.isolation_forest.predict(X.loc[benign_mask]) == -1
            out_data["anomaly_flag"] = iso_flags

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return pd.DataFrame(out_data, index=X.index), stats, latency_ms

    def predict_one(self, flow: dict[str, Any]) -> dict[str, Any]:
        """Predict a single network flow dictionary with full probabilities and latency."""
        preds_df, stats, latency_ms = self.predict_batch(
            pd.DataFrame([flow]), return_probs=True, on_invalid="raise"
        )
        row = preds_df.iloc[0]
        probs = {cls: float(row[f"prob_{cls}"]) for cls in self.class_names}
        result: dict[str, Any] = {
            "is_attack": bool(row["is_attack"]),
            "predicted_label": str(row["predicted_label"]),
            "confidence": float(row["confidence"]),
            "probabilities": probs,
            "latency_ms": latency_ms,
            "validation": stats.to_dict(),
        }
        if "anomaly_flag" in row:
            result["anomaly_flag"] = bool(row["anomaly_flag"])
        return result

    def predict_csv(
        self,
        csv_path: Path | str,
        output_path: Path | str | None = None,
        chunk_size: int = 50_000,
        return_probs: bool = False,
    ) -> tuple[pd.DataFrame, ValidationStats, float]:
        """Run memory-safe chunked inference on a CSV file."""
        t0 = time.perf_counter()
        chunks: list[pd.DataFrame] = []
        agg = ValidationStats(0, 0, 0, 0, 0)

        for chunk in pd.read_csv(
            csv_path, chunksize=chunk_size, low_memory=False, encoding="latin1"
        ):
            preds, st, _ = self.predict_batch(chunk, return_probs=return_probs)
            chunks.append(preds)
            agg.total_rows += st.total_rows
            agg.nan_or_inf_rows += st.nan_or_inf_rows
            agg.invalid_negative_rows += st.invalid_negative_rows
            agg.rejected_rows += st.rejected_rows
            agg.valid_rows += st.valid_rows

        result = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(out_p, index=False)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return result, agg, total_ms


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="HarpyAI Modular Inference CLI")
    parser.add_argument("--input", required=True, help="Path to input flow CSV file")
    parser.add_argument("--output", default=None, help="Optional path to save predictions CSV")
    parser.add_argument(
        "--model",
        choices=["improved", "baseline"],
        default="improved",
        help="Which saved model pipeline to use",
    )
    parser.add_argument("--chunk-size", type=int, default=50_000, help="CSV chunk size")
    parser.add_argument("--include-probs", action="store_true", help="Include per-class probabilities")
    args = parser.parse_args()

    cfg = (
        PredictorConfig.from_json(DEFAULT_CONFIG_PATH)
        if args.model == "improved"
        else PredictorConfig.for_baseline()
    )
    predictor = HarpyPredictor(cfg)
    preds, stats, elapsed_ms = predictor.predict_csv(
        args.input,
        output_path=args.output,
        chunk_size=args.chunk_size,
        return_probs=args.include_probs,
    )
    print(f"Model: {cfg.model_name} | Elapsed: {elapsed_ms} ms")
    print(f"Validation stats: {stats.to_dict()}")
    print("Predicted distribution:")
    print(preds["predicted_label"].value_counts())
    if args.output:
        print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
