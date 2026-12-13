"""Automated unit tests for HarpyAI modular inference pipeline."""

from __future__ import annotations

import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.features import add_behavioral_features, clean_and_validate_inputs
from ml.inference import DEFAULT_CONFIG_PATH, HarpyPredictor, PredictorConfig


class TestHarpyInferencePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sample_df = pd.read_pickle("data/processed/splits/X_test.pkl").iloc[:20].copy()
        cls.improved = HarpyPredictor(PredictorConfig.from_json(DEFAULT_CONFIG_PATH))
        cls.baseline = HarpyPredictor(PredictorConfig.for_baseline())

    def test_default_loads_improved_76_features_and_no_isolation_forest(self) -> None:
        self.assertEqual(len(self.improved.feature_cols), 76)
        self.assertIsNone(self.improved.isolation_forest)
        self.assertFalse(self.improved.config.anomaly_audit)

    def test_baseline_loads_69_features(self) -> None:
        self.assertEqual(len(self.baseline.feature_cols), 69)

    def test_predict_one_matches_predict_batch(self) -> None:
        row_dict = self.sample_df.iloc[0].to_dict()
        one = self.improved.predict_one(row_dict)
        batch, stats, _ = self.improved.predict_batch(self.sample_df.iloc[[0]])

        self.assertEqual(stats.valid_rows, 1)
        self.assertEqual(one["predicted_label"], batch.iloc[0]["predicted_label"])
        self.assertEqual(one["is_attack"], bool(batch.iloc[0]["is_attack"]))
        self.assertAlmostEqual(one["confidence"], float(batch.iloc[0]["confidence"]), places=5)
        self.assertAlmostEqual(sum(one["probabilities"].values()), 1.0, places=3)

    def test_preserves_valid_sentinel_negative_init_win_bytes(self) -> None:
        df = self.sample_df.iloc[[0]].copy()
        df["Init_Win_bytes_forward"] = -1
        df["Init_Win_bytes_backward"] = -1
        aligned, stats = clean_and_validate_inputs(df, self.improved.feature_cols, on_invalid="reject")
        self.assertEqual(stats.valid_rows, 1)
        self.assertEqual(stats.rejected_rows, 0)
        self.assertEqual(float(aligned["Init_Win_bytes_forward"].iloc[0]), -1.0)

    def test_rejects_nan_inf_and_invalid_negatives(self) -> None:
        df = self.sample_df.iloc[:4].copy()
        df.iloc[0, df.columns.get_loc("Flow Duration")] = -5.0  # invalid negative
        df.iloc[1, df.columns.get_loc("Flow Bytes/s")] = np.inf  # infinity
        df.iloc[2, df.columns.get_loc("Flow Packets/s")] = np.nan  # NaN
        # row 3 stays valid

        preds, stats, _ = self.improved.predict_batch(df, on_invalid="reject")
        self.assertEqual(stats.total_rows, 4)
        self.assertEqual(stats.rejected_rows, 3)
        self.assertEqual(stats.valid_rows, 1)
        self.assertEqual(len(preds), 1)

    def test_predict_one_raises_on_invalid_input(self) -> None:
        bad_flow = self.sample_df.iloc[0].to_dict()
        bad_flow["Flow Duration"] = -10.0
        with self.assertRaises(ValueError):
            self.improved.predict_one(bad_flow)

    def test_missing_required_column_raises(self) -> None:
        bad_df = self.sample_df.drop(columns=["Flow Duration"])
        with self.assertRaises(ValueError):
            self.improved.prepare_features(bad_df)

    def test_behavioral_features_match_exact_formulas(self) -> None:
        out = add_behavioral_features(self.sample_df.iloc[:3])
        r0 = self.sample_df.iloc[0]
        expected_ratio = np.float32(r0["Total Fwd Packets"] / (r0["Total Backward Packets"] + np.float32(1.0)))
        self.assertAlmostEqual(float(out["fwd_bwd_pkt_ratio"].iloc[0]), float(expected_ratio), places=5)

    def test_schema_mismatch_raises(self) -> None:
        bad_cfg = PredictorConfig(
            model_name="bad",
            model_path=Path("model/improved/improved_xgb_model.joblib"),
            features_path=Path("model/feature_columns.joblib"),  # 69 != 76
            encoder_path=Path("model/category_encoder.joblib"),
        )
        with self.assertRaises(ValueError):
            HarpyPredictor(bad_cfg)


if __name__ == "__main__":
    unittest.main()
