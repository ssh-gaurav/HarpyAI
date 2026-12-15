"""
Isolated End-to-End Verification Runner for HarpyAI.

Tests:
  1. Live loopback capture (127.0.0.1) via FastAPI + LocalTestServer + bounded scan
  2. Offline labeled PCAP replay -> FlowBuilder -> extract_flow_features -> HarpyPredictor
     -> SQLite (data/harpyai_test.db) -> FastAPI (/api/alerts, /api/sessions, /ws/live)
  3. Ground-truth precision, recall, F1, FP, FN for both Improved (76) and Baseline (69)
  4. CPU %, RAM (psutil RSS), dropped packets, and inference latency

Strictly isolated from production data/harpyai.db and logs/alerts.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
from fastapi.testclient import TestClient
from sklearn.metrics import f1_score, precision_score, recall_score

from backend.app import create_app
from backend.service import IDSService
from capture.live_ids import LiveIDSRunner
from ml.inference import DEFAULT_CONFIG_PATH, HarpyPredictor, PredictorConfig
from testing.test_server import LocalTestServer
from testing.traffic_gen import (
    build_labeled_e2e_pcap,
    generate_bounded_port_scan,
    generate_normal_traffic,
)

TEST_DB = Path("data/harpyai_test.db")
TEST_ALERTS = Path("logs/test_alerts.jsonl")
TEST_PCAP = Path("testing/fixtures/e2e_labeled.pcap")
REPORT_OUT = Path("data/processed/e2e_test_report.json")


def cleanup_test_artifacts() -> None:
    for p in (TEST_DB, Path(f"{TEST_DB}-wal"), Path(f"{TEST_DB}-shm"), TEST_ALERTS, TEST_PCAP):
        if p.exists():
            p.unlink()


def run_loopback_e2e() -> dict:
    """Test FastAPI live capture on Loopback Pseudo-Interface 1 with local server & scan."""
    service = IDSService(
        alerts_path=TEST_ALERTS,
        db_path=TEST_DB,
        allowed_interfaces={"Loopback Pseudo-Interface 1"},
    )
    app = create_app(service)
    client = TestClient(app)

    with LocalTestServer(http_port=18080, tcp_port=18081):
        r_start = client.post(
            "/api/capture/start",
            json={
                "interface": "Loopback Pseudo-Interface 1",
                "duration_s": 4.0,
                "batch_size": 16,
                "log_benign": True,
            },
        )
        start_ok = r_start.status_code == 200

        time.sleep(0.4)
        norm_stats = generate_normal_traffic("127.0.0.1", 18080, 18081, count=6)
        scan_stats = generate_bounded_port_scan("127.0.0.1", 18085, 18098, delay_s=0.01)

        with client.websocket_connect("/ws/live") as ws:
            ws_frame = ws.receive_json()

        time.sleep(3.8)
        client.post("/api/capture/stop")

    stats = client.get("/api/stats").json()
    sessions = client.get("/api/sessions").json()
    return {
        "capture_start_ok": start_ok,
        "traffic_generated": {**norm_stats, **scan_stats},
        "ws_frame_keys": sorted(ws_frame.keys()),
        "loopback_stats": stats,
        "loopback_packets_captured": stats.get("captured_packets", 0),
        "npcap_loopback_supported": stats.get("captured_packets", 0) > 0,
        "sessions_recorded": len(sessions),
    }


def run_labeled_pcap_e2e(pcap_path: Path, ground_truth: list[dict[str, str]]) -> dict:
    """Evaluate both Improved (76) and Baseline (69) through LiveIDSRunner + SQLite + FastAPI."""
    expected_map = {item["flow"]: item["expected"] for item in ground_truth}
    eval_results = {}

    for model_key, cfg in [
        ("improved_76", PredictorConfig.from_json(DEFAULT_CONFIG_PATH)),
        ("baseline_69", PredictorConfig.for_baseline()),
    ]:
        # Fresh test alerts per model evaluation
        if TEST_ALERTS.exists():
            TEST_ALERTS.unlink()

        runner = LiveIDSRunner(
            predictor=HarpyPredictor(cfg),
            alerts_path=TEST_ALERTS,
            batch_size=16,
            log_benign=True,
        )
        summary = runner.run_pcap(pcap_path)

        records = [
            json.loads(line)
            for line in TEST_ALERTS.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        # Persist into isolated SQLite test DB & verify via FastAPI
        service = IDSService(alerts_path=TEST_ALERTS, db_path=TEST_DB)
        sid = service.db.create_session("pcap_replay", cfg.model_name, datetime.now(timezone.utc).isoformat())
        service.db.insert_alerts(records, session_id=sid)
        service.db.finish_session(sid, datetime.now(timezone.utc).isoformat(), "completed", summary.to_dict())

        client = TestClient(create_app(service))
        api_alerts = client.get("/api/alerts?attacks_only=false&limit=100").json()

        y_true_bin, y_pred_bin = [], []
        y_true_multi, y_pred_multi = [], []
        per_flow_details = []
        for rec in records:
            fkey = f"{rec['src_ip']}:{rec['src_port']}->{rec['dst_ip']}:{rec['dst_port']}"
            exp = expected_map.get(fkey)
            if exp is None:
                continue
            y_true_multi.append(exp)
            y_pred_multi.append(rec["predicted_label"])
            y_true_bin.append(0 if exp == "BENIGN" else 1)
            y_pred_bin.append(1 if rec["is_attack"] else 0)
            per_flow_details.append(
                {
                    "flow": fkey,
                    "expected": exp,
                    "predicted": rec["predicted_label"],
                    "is_attack": rec["is_attack"],
                    "confidence": round(rec["confidence"], 4),
                    "latency_ms": rec["processing_latency_ms"],
                }
            )

        fp = sum(1 for t, p in zip(y_true_bin, y_pred_bin) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(y_true_bin, y_pred_bin) if t == 1 and p == 0)
        tp = sum(1 for t, p in zip(y_true_bin, y_pred_bin) if t == 1 and p == 1)
        tn = sum(1 for t, p in zip(y_true_bin, y_pred_bin) if t == 0 and p == 0)

        eval_results[model_key] = {
            "summary": summary.to_dict(),
            "db_alerts_returned_by_api": len(api_alerts),
            "binary_metrics": {
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "precision": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
            },
            "multiclass_macro_f1": round(
                float(f1_score(y_true_multi, y_pred_multi, average="macro", zero_division=0)), 4
            ),
            "per_flow_predictions": per_flow_details,
        }

    return eval_results


def main() -> None:
    parser = argparse.ArgumentParser(description="HarpyAI Isolated End-to-End Verification")
    parser.add_argument("--pcap", default=None, help="Optional external CIC-IDS2017 PCAP to replay")
    parser.add_argument("--cleanup", action="store_true", help="Clean up test DB, logs, and fixtures")
    args = parser.parse_args()

    if args.cleanup:
        cleanup_test_artifacts()
        print("Cleaned up test DB, test alerts, and fixture PCAP.")
        return

    cleanup_test_artifacts()
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    rss_start = proc.memory_info().rss / (1024 * 1024)

    print("1. Running isolated loopback capture E2E test (127.0.0.1)...")
    loopback_res = run_loopback_e2e()

    print("2. Building labeled E2E PCAP & evaluating full pipeline (both models)...")
    ground_truth = build_labeled_e2e_pcap(TEST_PCAP)
    pcap_res = run_labeled_pcap_e2e(TEST_PCAP, ground_truth)

    external_pcap_res = None
    if args.pcap:
        print(f"3. Replaying user-supplied PCAP: {args.pcap}...")
        runner = LiveIDSRunner(
            predictor=HarpyPredictor(PredictorConfig.from_json(DEFAULT_CONFIG_PATH)),
            alerts_path=TEST_ALERTS,
            log_benign=False,
        )
        external_pcap_res = runner.run_pcap(Path(args.pcap)).to_dict()

    cpu_pct = proc.cpu_percent(interval=0.2)
    rss_end = proc.memory_info().rss / (1024 * 1024)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "system_metrics": {
            "rss_start_mb": round(rss_start, 2),
            "rss_end_mb": round(rss_end, 2),
            "cpu_percent": round(cpu_pct, 2),
        },
        "loopback_e2e": loopback_res,
        "labeled_pcap_e2e": pcap_res,
        "external_pcap_replay": external_pcap_res,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== E2E Verification Summary ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
