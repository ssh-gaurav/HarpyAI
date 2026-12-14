"""Unit tests for Phase 2 FlowBuilder and CICFlowMeter-compatible feature extraction."""

from __future__ import annotations

import math
import unittest

import joblib
import pandas as pd

from capture.flow_builder import (
    ACK_FLAG,
    FIN_FLAG,
    PSH_FLAG,
    SYN_FLAG,
    FlowBuilder,
)
from capture.sniffer import PacketMetadata
from ml.flow_extractor import extract_flow_features
from ml.inference import DEFAULT_CONFIG_PATH, HarpyPredictor, PredictorConfig


def _pkt(
    ts_us: int,
    src_ip: str,
    dst_ip: str,
    sport: int,
    dport: int,
    proto: int = 6,
    hdr: int = 40,
    payload: int = 0,
    flags: int = 0,
    win: int = 64240,
) -> PacketMetadata:
    return PacketMetadata(
        timestamp_us=ts_us,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=sport,
        dst_port=dport,
        protocol=proto,
        packet_length=14 + hdr + payload,
        header_length=hdr,
        payload_length=payload,
        tcp_flags=flags,
        tcp_window=win,
    )


class TestFlowBuilderAndExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.expected_69 = list(joblib.load("model/feature_columns.joblib"))
        cls.imp_pred = HarpyPredictor(PredictorConfig.from_json(DEFAULT_CONFIG_PATH))
        cls.base_pred = HarpyPredictor(PredictorConfig.for_baseline())

    def test_bidirectional_tcp_flow_and_fin_flush(self) -> None:
        fb = FlowBuilder(idle_timeout_s=15.0, max_duration_s=120.0)
        # 1. SYN (FWD)
        self.assertIsNone(fb.process_packet(_pkt(1_000_000, "10.0.0.1", "10.0.0.2", 50000, 443, flags=SYN_FLAG, win=64240)))
        # 2. SYN-ACK (BWD)
        self.assertIsNone(fb.process_packet(_pkt(1_010_000, "10.0.0.2", "10.0.0.1", 443, 50000, flags=SYN_FLAG | ACK_FLAG, win=29200)))
        # 3. PSH-ACK with 120B payload (FWD)
        self.assertIsNone(fb.process_packet(_pkt(1_050_000, "10.0.0.1", "10.0.0.2", 50000, 443, payload=120, flags=PSH_FLAG | ACK_FLAG, win=64240)))
        # 4. BWD response with 300B payload
        self.assertIsNone(fb.process_packet(_pkt(1_080_000, "10.0.0.2", "10.0.0.1", 443, 50000, payload=300, flags=PSH_FLAG | ACK_FLAG, win=29200)))
        # 5. FIN-ACK (FWD) -> flushes immediately
        flushed = fb.process_packet(_pkt(1_100_000, "10.0.0.1", "10.0.0.2", 50000, 443, flags=FIN_FLAG | ACK_FLAG, win=64240))

        self.assertIsNotNone(flushed)
        self.assertEqual(fb.active_flow_count, 0)

        feats = extract_flow_features(flushed)
        self.assertEqual(set(feats.keys()), set(self.expected_69))
        self.assertEqual(feats["Destination Port"], 443)
        self.assertEqual(feats["Flow Duration"], 100_000)
        self.assertEqual(feats["Total Fwd Packets"], 3)
        self.assertEqual(feats["Total Backward Packets"], 2)
        self.assertEqual(feats["Total Length of Fwd Packets"], 120)
        self.assertEqual(feats["Total Length of Bwd Packets"], 300)
        self.assertEqual(feats["Init_Win_bytes_forward"], 64240)
        self.assertEqual(feats["Init_Win_bytes_backward"], 29200)
        self.assertEqual(feats["act_data_pkt_fwd"], 1)
        self.assertEqual(feats["FIN Flag Count"], 1)
        self.assertEqual(feats["SYN Flag Count"], 2)

        # End-to-end compatibility with both predictors
        res_imp = self.imp_pred.predict_one(feats)
        res_base = self.base_pred.predict_one(feats)
        self.assertIn("predicted_label", res_imp)
        self.assertIn("predicted_label", res_base)

    def test_udp_idle_timeout_and_minus_one_sentinels(self) -> None:
        fb = FlowBuilder(idle_timeout_s=5.0)
        fb.process_packet(_pkt(10_000_000, "192.168.1.5", "8.8.8.8", 55555, 53, proto=17, hdr=28, payload=32, flags=0, win=-1))
        fb.process_packet(_pkt(10_020_000, "8.8.8.8", "192.168.1.5", 53, 55555, proto=17, hdr=28, payload=64, flags=0, win=-1))
        self.assertEqual(fb.active_flow_count, 1)

        # Not expired at +2s
        self.assertEqual(len(fb.flush_expired(12_020_000)), 0)
        # Expired at +5s
        expired = fb.flush_expired(15_020_000)
        self.assertEqual(len(expired), 1)

        feats = extract_flow_features(expired[0])
        self.assertEqual(feats["Init_Win_bytes_forward"], -1)
        self.assertEqual(feats["Init_Win_bytes_backward"], -1)
        self.assertEqual(feats["Flow Duration"], 20_000)
        res = self.imp_pred.predict_one(feats)
        self.assertIn("predicted_label", res)

    def test_max_duration_flush(self) -> None:
        fb = FlowBuilder(max_duration_s=10.0)
        self.assertIsNone(fb.process_packet(_pkt(0, "1.1.1.1", "2.2.2.2", 1234, 80, flags=ACK_FLAG)))
        flushed = fb.process_packet(_pkt(10_000_000, "1.1.1.1", "2.2.2.2", 1234, 80, flags=ACK_FLAG))
        self.assertIsNotNone(flushed)
        self.assertEqual(fb.active_flow_count, 0)

    def test_zero_duration_flow_rejected_consistently_with_training(self) -> None:
        fb = FlowBuilder()
        fb.process_packet(_pkt(1_000_000, "10.0.0.1", "10.0.0.2", 12345, 80, hdr=20, payload=50, flags=SYN_FLAG))
        flushed = fb.flush_all()
        self.assertEqual(len(flushed), 1)
        feats = extract_flow_features(flushed[0])
        self.assertEqual(feats["Flow Duration"], 0)
        self.assertTrue(math.isinf(feats["Flow Packets/s"]))
        self.assertTrue(math.isinf(feats["Flow Bytes/s"]))

        # Both models must reject zero-duration Inf flow consistently with training
        preds_imp, st_imp, _ = self.imp_pred.predict_batch(pd.DataFrame([feats]))
        preds_base, st_base, _ = self.base_pred.predict_batch(pd.DataFrame([feats]))
        self.assertEqual(st_imp.rejected_rows, 1)
        self.assertEqual(st_base.rejected_rows, 1)
        self.assertTrue(preds_imp.empty)
        self.assertTrue(preds_base.empty)

    def test_active_idle_and_subflow_calculations(self) -> None:
        fb = FlowBuilder(idle_timeout_s=30.0, activity_timeout_s=5.0)
        fb.process_packet(_pkt(0, "10.0.0.1", "10.0.0.2", 5000, 443, hdr=20, payload=10, flags=ACK_FLAG))
        fb.process_packet(_pkt(500_000, "10.0.0.1", "10.0.0.2", 5000, 443, hdr=20, payload=10, flags=ACK_FLAG))
        # >5s idle gap -> triggers both new subflow (>1s) and idle/active window (>5s)
        fb.process_packet(_pkt(7_000_000, "10.0.0.1", "10.0.0.2", 5000, 443, hdr=20, payload=10, flags=ACK_FLAG))
        flushed = fb.flush_all()[0]
        feats = extract_flow_features(flushed)
        self.assertEqual(feats["min_seg_size_forward"], 20)
        self.assertEqual(feats["Fwd Header Length"], 60)
        self.assertEqual(feats["Subflow Fwd Packets"], 1)  # 3 // 2 subflows
        self.assertEqual(feats["Idle Min"], 6_500_000.0)
        self.assertEqual(feats["Active Min"], 500_000.0)


if __name__ == "__main__":
    unittest.main()
