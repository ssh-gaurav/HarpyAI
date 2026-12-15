"""Automated API tests for the HarpyAI FastAPI backend."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.service import IDSService


class _MockSniffer:
    def __init__(self, iface, filter, prn, store):
        self.iface = iface
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def join(self, timeout=None) -> None:
        pass


class TestHarpyFastAPIBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.alerts_file = Path(cls.tmp_dir.name) / "alerts.jsonl"
        cls.db_file = Path(cls.tmp_dir.name) / "test_harpy.db"
        cls.sample_df = pd.read_pickle("data/processed/splits/X_test.pkl").iloc[:5].copy()

        # Restrict allow-list to a test interface and use mock sniffer
        cls.service = IDSService(
            alerts_path=cls.alerts_file,
            db_path=cls.db_file,
            allowed_interfaces={"Wi-Fi"},
            sniffer_factory=_MockSniffer,
        )
        cls.app = create_app(cls.service)
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.service.stop_capture()
        cls.tmp_dir.cleanup()

    def test_health_interfaces_and_model_info(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")
        self.assertTrue(r_health.json()["model_loaded"])

        r_ifaces = self.client.get("/api/interfaces")
        self.assertEqual(r_ifaces.status_code, 200)
        self.assertIsInstance(r_ifaces.json(), list)

        r_model = self.client.get("/api/model")
        self.assertEqual(r_model.status_code, 200)
        self.assertEqual(r_model.json()["num_features"], 76)

    def test_single_flow_prediction_valid_and_invalid(self) -> None:
        valid_flow = {k: float(v) for k, v in self.sample_df.iloc[0].to_dict().items()}
        r_ok = self.client.post("/api/predict/flow", json={"flow": valid_flow})
        self.assertEqual(r_ok.status_code, 200)
        body = r_ok.json()
        self.assertIn("predicted_label", body)
        self.assertIn("is_attack", body)
        self.assertIn("probabilities", body)
        self.assertIn("latency_ms", body)

        bad_flow = dict(valid_flow)
        bad_flow["Flow Duration"] = -10.0
        r_bad = self.client.post("/api/predict/flow", json={"flow": bad_flow})
        self.assertEqual(r_bad.status_code, 400)

    def test_csv_prediction_and_extension_validation(self) -> None:
        csv_buf = io.BytesIO(self.sample_df.to_csv(index=False).encode("utf-8"))
        r_ok = self.client.post(
            "/api/predict/csv",
            files={"file": ("sample.csv", csv_buf, "text/csv")},
        )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["validation_stats"]["valid_rows"], 5)

        r_bad = self.client.post(
            "/api/predict/csv",
            files={"file": ("bad.txt", b"hello", "text/plain")},
        )
        self.assertEqual(r_bad.status_code, 400)

    def test_capture_authorization_duplicate_prevention_and_stop(self) -> None:
        # Unauthorized interface -> 400
        r_unauth = self.client.post("/api/capture/start", json={"interface": "UnauthorizedNIC"})
        self.assertEqual(r_unauth.status_code, 400)

        # Start authorized capture
        r_start = self.client.post("/api/capture/start", json={"interface": "Wi-Fi", "duration_s": 10})
        self.assertEqual(r_start.status_code, 200)
        self.assertTrue(r_start.json()["running"])

        # Duplicate session -> 409 Conflict
        r_dup = self.client.post("/api/capture/start", json={"interface": "Wi-Fi"})
        self.assertEqual(r_dup.status_code, 409)

        # Stats & alerts endpoints while/after running
        self.assertEqual(self.client.get("/api/stats").status_code, 200)
        self.assertEqual(self.client.get("/api/alerts").status_code, 200)

        # Stop gracefully
        r_stop = self.client.post("/api/capture/stop")
        self.assertEqual(r_stop.status_code, 200)
        self.assertFalse(r_stop.json()["running"])

    def test_model_switch_when_idle(self) -> None:
        r_base = self.client.post("/api/model/select", json={"model": "baseline"})
        self.assertEqual(r_base.status_code, 200)
        self.assertEqual(r_base.json()["num_features"], 69)

        r_imp = self.client.post("/api/model/select", json={"model": "improved"})
        self.assertEqual(r_imp.status_code, 200)
        self.assertEqual(r_imp.json()["num_features"], 76)

    def test_websocket_live_stream(self) -> None:
        with self.client.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
            self.assertIn("status", msg)
            self.assertIn("stats", msg)
            self.assertIn("new_alerts", msg)

    def test_database_session_and_alert_persistence(self) -> None:
        # Insert synthetic alert records into SQLite via DatabaseManager
        self.service.db.insert_alerts(
            [
                {
                    "predicted_at_utc": "2026-12-15T05:00:00+00:00",
                    "flow_start_us": 1000,
                    "flow_end_us": 2000,
                    "flow_duration_us": 1000,
                    "src_ip": "10.0.0.1",
                    "dst_ip": "10.0.0.2",
                    "src_port": 12345,
                    "dst_port": 80,
                    "protocol": 6,
                    "model_name": "improved_xgb_port_agnostic_behavioral",
                    "is_attack": True,
                    "predicted_label": "DDoS",
                    "confidence": 0.99,
                    "processing_latency_ms": 1.2,
                    "probabilities": {"DDoS": 0.99, "BENIGN": 0.01},
                }
            ]
        )
        r_alerts = self.client.get("/api/alerts?attacks_only=true&label=DDoS")
        self.assertEqual(r_alerts.status_code, 200)
        self.assertGreaterEqual(len(r_alerts.json()), 1)
        self.assertEqual(r_alerts.json()[-1]["predicted_label"], "DDoS")

        r_sessions = self.client.get("/api/sessions")
        self.assertEqual(r_sessions.status_code, 200)
        self.assertIsInstance(r_sessions.json(), list)


if __name__ == "__main__":
    unittest.main()
