"""Integration tests for Phase 3 LiveIDSRunner (offline PCAP replay & alert logging)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scapy.all import ARP, IP, TCP, UDP, Ether, Raw, wrpcap

from capture.live_ids import LiveIDSRunner
from ml.inference import DEFAULT_CONFIG_PATH, HarpyPredictor, PredictorConfig


def _build_synthetic_pcap(path: Path) -> None:
    """Create a synthetic PCAP with 1 closed TCP flow, 1 open UDP flow, and 1 ARP packet."""
    pkts = []
    # TCP flow (10.0.0.1:50000 -> 10.0.0.2:443)
    p1 = Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=50000, dport=443, flags="S", window=64240)
    p1.time = 1700000000.000
    p2 = Ether() / IP(src="10.0.0.2", dst="10.0.0.1") / TCP(sport=443, dport=50000, flags="SA", window=29200)
    p2.time = 1700000000.010
    p3 = Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=50000, dport=443, flags="PA", window=64240) / Raw(b"GET / HTTP/1.1\r\n\r\n")
    p3.time = 1700000000.050
    p4 = Ether() / IP(src="10.0.0.1", dst="10.0.0.2") / TCP(sport=50000, dport=443, flags="FA", window=64240)
    p4.time = 1700000000.100

    # UDP flow (192.168.1.5:55555 -> 8.8.8.8:53)
    u1 = Ether() / IP(src="192.168.1.5", dst="8.8.8.8") / UDP(sport=55555, dport=53) / Raw(b"query123")
    u1.time = 1700000001.000
    u2 = Ether() / IP(src="8.8.8.8", dst="192.168.1.5") / UDP(sport=53, dport=55555) / Raw(b"resp123456")
    u2.time = 1700000001.020

    # Non-IP ARP packet (should be ignored)
    a1 = Ether() / ARP(pdst="10.0.0.1")
    a1.time = 1700000002.000

    pkts.extend([p1, p2, p3, p4, u1, u2, a1])
    wrpcap(str(path), pkts)


class TestLiveIDSIntegration(unittest.TestCase):
    def test_pcap_replay_improved_and_baseline_with_jsonl_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pcap_path = tmp_dir / "synthetic.pcap"
            _build_synthetic_pcap(pcap_path)

            for model_name, cfg in [
                ("improved", PredictorConfig.from_json(DEFAULT_CONFIG_PATH)),
                ("baseline", PredictorConfig.for_baseline()),
            ]:
                alerts_path = tmp_dir / f"alerts_{model_name}.jsonl"
                runner = LiveIDSRunner(
                    predictor=HarpyPredictor(cfg),
                    alerts_path=alerts_path,
                    batch_size=1,
                    log_benign=True,
                )
                summary = runner.run_pcap(pcap_path)

                self.assertEqual(summary.captured_packets, 7)
                self.assertEqual(summary.ignored_packets, 1)
                self.assertEqual(summary.enqueued_packets, 6)
                self.assertEqual(summary.completed_flows, 2)
                self.assertEqual(summary.valid_flows, 2)
                self.assertEqual(summary.rejected_flows, 0)
                self.assertEqual(summary.benign_predictions + summary.attack_predictions, 2)

                self.assertTrue(alerts_path.exists())
                lines = [json.loads(line) for line in alerts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                self.assertEqual(len(lines), 2)
                for rec in lines:
                    self.assertIn("predicted_at_utc", rec)
                    self.assertIn("flow_start_us", rec)
                    self.assertIn("flow_end_us", rec)
                    self.assertIn("processing_latency_ms", rec)
                    self.assertIn("probabilities", rec)
                    self.assertEqual(rec["model_name"], cfg.model_name)


if __name__ == "__main__":
    unittest.main()
