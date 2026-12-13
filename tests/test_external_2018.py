"""Automated unit tests for CSE-CIC-IDS2018 schema adapter and Phase 1 validator."""

from __future__ import annotations

import unittest

import joblib
import numpy as np
import pandas as pd

from ml.external_2018 import (
    CICIDS2018_TO_2017_COLS,
    adapt_2018_chunk,
    evaluate_predictions,
)
from ml.features import add_behavioral_features
from ml.inference import DEFAULT_CONFIG_PATH, HarpyPredictor, PredictorConfig


def make_synthetic_2018_df(X_2017_sample: pd.DataFrame) -> pd.DataFrame:
    """Build a synthetic CSE-CIC-IDS2018 DataFrame from a 2017 sample using reverse mapping."""
    rev_map = {}
    for k, v in CICIDS2018_TO_2017_COLS.items():
        if v not in rev_map and k != "CWR Flag Count":
            rev_map[v] = k

    df_2018 = X_2017_sample.rename(columns=rev_map).copy()
    df_2018["Protocol"] = 6
    df_2018["Timestamp"] = "02/03/2018 10:00:00"
    df_2018["Label"] = "Benign"
    return df_2018


class TestExternal2018Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline_cols = list(joblib.load("model/feature_columns.joblib"))
        cls.X_sample = pd.read_pickle("data/processed/splits/X_test.pkl").iloc[:10][cls.baseline_cols].copy()
        cls.base_pred = HarpyPredictor(PredictorConfig.for_baseline())
        cls.imp_pred = HarpyPredictor(PredictorConfig.from_json(DEFAULT_CONFIG_PATH))

    def test_all_69_features_mapped_and_aligned(self) -> None:
        df_2018 = make_synthetic_2018_df(self.X_sample)
        valid_df, labels, stats, unk = adapt_2018_chunk(df_2018, self.baseline_cols)

        self.assertEqual(list(valid_df.columns), self.baseline_cols)
        self.assertEqual(stats.valid_rows, 10)
        self.assertEqual(unk, {})
        self.assertTrue((labels == "BENIGN").all())

    def test_missing_column_raises_no_silent_zero_fill(self) -> None:
        df_2018 = make_synthetic_2018_df(self.X_sample).drop(columns=["Flow Duration"])
        with self.assertRaises(ValueError):
            adapt_2018_chunk(df_2018, self.baseline_cols)

    def test_embedded_header_unknown_label_nan_inf_negative_and_sentinel(self) -> None:
        df_2018 = make_synthetic_2018_df(self.X_sample.iloc[:6]).reset_index(drop=True)
        # Row 0: embedded header row (raw CSV with header string has object dtype)
        df_2018["Dst Port"] = df_2018["Dst Port"].astype(object)
        df_2018.loc[0, "Dst Port"] = "Dst Port"
        df_2018.loc[0, "Label"] = "Label"
        # Row 1: unknown label (must NOT become BENIGN)
        df_2018.loc[1, "Label"] = "ZeroDay-Unknown"
        # Row 2: Infinity
        df_2018.loc[2, "Flow Byts/s"] = np.inf
        # Row 3: Invalid negative Flow Duration
        df_2018.loc[3, "Flow Duration"] = -100
        # Row 4: Valid -1 sentinel in Init Fwd Win Byts + Infilteration spelling
        df_2018.loc[4, "Init Fwd Win Byts"] = -1
        df_2018.loc[4, "Label"] = "Infilteration"
        # Row 5: Valid Bot
        df_2018.loc[5, "Label"] = "Bot"

        valid_df, labels, stats, unk = adapt_2018_chunk(df_2018, self.baseline_cols)
        self.assertEqual(stats.total_rows, 6)
        self.assertEqual(stats.embedded_header_rows, 1)
        self.assertEqual(stats.unknown_label_rows, 1)
        self.assertEqual(unk, {"ZeroDay-Unknown": 1})
        self.assertEqual(stats.nan_or_inf_rows, 1)
        self.assertEqual(stats.invalid_negative_rows, 1)
        self.assertEqual(stats.valid_rows, 2)
        self.assertEqual(list(labels), ["Infiltration", "Bot"])
        self.assertEqual(float(valid_df.loc[0, "Init_Win_bytes_forward"]), -1.0)

    def test_both_models_evaluate_exact_same_valid_rows(self) -> None:
        df_2018 = make_synthetic_2018_df(self.X_sample)
        valid_df, labels, _, _ = adapt_2018_chunk(df_2018, self.baseline_cols)

        b_out, b_st, _ = self.base_pred.predict_batch(valid_df, return_probs=False)
        i_out, i_st, _ = self.imp_pred.predict_batch(valid_df, return_probs=False)

        self.assertEqual(b_st.valid_rows, len(valid_df))
        self.assertEqual(i_st.valid_rows, len(valid_df))
        self.assertEqual(len(b_out), len(i_out))

        res = evaluate_predictions(labels, i_out["predicted_label"].to_numpy(), self.imp_pred.class_names)
        self.assertIn("accuracy", res)
        self.assertIn("confusion_matrix", res)

    def test_behavioral_feature_consistency(self) -> None:
        df_2018 = make_synthetic_2018_df(self.X_sample.iloc[:3])
        valid_df, _, _, _ = adapt_2018_chunk(df_2018, self.baseline_cols)
        behav_direct = add_behavioral_features(self.X_sample.iloc[:3].reset_index(drop=True))
        behav_adapter = add_behavioral_features(valid_df)
        from ml.features import BEHAVIORAL_FEATURE_NAMES
        behav_cols = list(BEHAVIORAL_FEATURE_NAMES)
        pd.testing.assert_frame_equal(behav_direct[behav_cols], behav_adapter[behav_cols], rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
