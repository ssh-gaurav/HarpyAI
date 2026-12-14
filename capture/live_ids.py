"""
Phase 3 Live IDS Runner, Offline PCAP Replay, and Structured Alert Logging for HarpyAI.

Integrates:
  1. Packet capture (PacketSniffer) or offline PCAP replay (PcapReader)
  2. Bidirectional flow aggregation (FlowBuilder)
  3. CICFlowMeter-compatible feature extraction (extract_flow_features)
  4. Modular ML inference (HarpyPredictor — improved 76-feature default or 69-feature baseline)
  5. Structured JSONL alert logging (logs/alerts.jsonl)

Note: Live predictions are experimental because cross-dataset generalization
to external networks remains unresolved.
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scapy.all import PcapReader

from capture.flow_builder import FlowBuilder, FlowRecord
from capture.sniffer import PacketMetadata, PacketSniffer, extract_packet_metadata
from ml.flow_extractor import extract_flow_features
from ml.inference import DEFAULT_CONFIG_PATH, HarpyPredictor, PredictorConfig

logger = logging.getLogger("harpyai.live_ids")

DEFAULT_ALERTS_PATH = Path("logs/alerts.jsonl")


@dataclass
class LiveIDSSummary:
    """End-of-run telemetry for live capture or offline PCAP replay."""

    mode: str
    model_name: str
    captured_packets: int = 0
    enqueued_packets: int = 0
    dropped_packets: int = 0
    ignored_packets: int = 0
    completed_flows: int = 0
    valid_flows: int = 0
    rejected_flows: int = 0
    benign_predictions: int = 0
    attack_predictions: int = 0
    total_inference_ms: float = 0.0
    inference_batches: int = 0
    elapsed_seconds: float = 0.0

    @property
    def mean_batch_latency_ms(self) -> float:
        return round(self.total_inference_ms / self.inference_batches, 3) if self.inference_batches else 0.0

    @property
    def packets_per_sec(self) -> float:
        return round(self.captured_packets / self.elapsed_seconds, 2) if self.elapsed_seconds > 0 else 0.0

    @property
    def flows_per_sec(self) -> float:
        return round(self.completed_flows / self.elapsed_seconds, 2) if self.elapsed_seconds > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "model_name": self.model_name,
            "captured_packets": self.captured_packets,
            "enqueued_packets": self.enqueued_packets,
            "dropped_packets": self.dropped_packets,
            "ignored_packets": self.ignored_packets,
            "completed_flows": self.completed_flows,
            "valid_flows": self.valid_flows,
            "rejected_flows": self.rejected_flows,
            "benign_predictions": self.benign_predictions,
            "attack_predictions": self.attack_predictions,
            "mean_batch_latency_ms": self.mean_batch_latency_ms,
            "packets_per_sec": self.packets_per_sec,
            "flows_per_sec": self.flows_per_sec,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


class LiveIDSRunner:
    """Orchestrates flow construction, feature extraction, batch/single inference, and JSONL alerts."""

    def __init__(
        self,
        predictor: HarpyPredictor | None = None,
        flow_builder: FlowBuilder | None = None,
        alerts_path: Path | str = DEFAULT_ALERTS_PATH,
        batch_size: int = 32,
        log_benign: bool = False,
    ) -> None:
        self.predictor = predictor or HarpyPredictor(PredictorConfig.from_json(DEFAULT_CONFIG_PATH))
        self.flow_builder = flow_builder or FlowBuilder()
        self.alerts_path = Path(alerts_path)
        self.batch_size = max(1, int(batch_size))
        self.log_benign = bool(log_benign)

        self._pending_flows: list[tuple[FlowRecord, dict[str, Any]]] = []

    def _write_alert_records(
        self,
        flows: list[FlowRecord],
        preds_df,
        latency_ms: float,
    ) -> tuple[int, int]:
        """Write attack (and optionally benign) JSONL records; return (benign_cnt, attack_cnt)."""
        self.alerts_path.parent.mkdir(parents=True, exist_ok=True)
        predicted_at_utc = datetime.now(timezone.utc).isoformat()
        per_flow_ms = round(latency_ms / max(len(flows), 1), 3)

        benign_cnt = 0
        attack_cnt = 0
        lines: list[str] = []

        for flow, (_, row) in zip(flows, preds_df.iterrows()):
            is_attack = bool(row["is_attack"])
            if is_attack:
                attack_cnt += 1
            else:
                benign_cnt += 1

            if is_attack or self.log_benign:
                probs = {
                    cls: float(row[f"prob_{cls}"])
                    for cls in self.predictor.class_names
                    if f"prob_{cls}" in row
                }
                record = {
                    "predicted_at_utc": predicted_at_utc,
                    "flow_start_us": flow.start_time_us,
                    "flow_end_us": flow.last_seen_us,
                    "flow_duration_us": max(0, flow.last_seen_us - flow.start_time_us),
                    "src_ip": flow.src_ip,
                    "dst_ip": flow.dst_ip,
                    "src_port": flow.src_port,
                    "dst_port": flow.dst_port,
                    "protocol": flow.protocol,
                    "model_name": self.predictor.config.model_name,
                    "is_attack": is_attack,
                    "predicted_label": str(row["predicted_label"]),
                    "confidence": float(row["confidence"]),
                    "processing_latency_ms": per_flow_ms,
                    "probabilities": probs,
                }
                lines.append(json.dumps(record))

        if lines:
            with open(self.alerts_path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

        return benign_cnt, attack_cnt

    def _flush_inference_batch(self, summary: LiveIDSSummary) -> None:
        """Run HarpyPredictor on accumulated flows and record results."""
        if not self._pending_flows:
            return
        flows = [f for f, _ in self._pending_flows]
        feat_dicts = [d for _, d in self._pending_flows]
        self._pending_flows.clear()

        import pandas as pd

        batch_df = pd.DataFrame(feat_dicts)
        preds_df, stats, latency_ms = self.predictor.predict_batch(batch_df, return_probs=True)

        summary.valid_flows += stats.valid_rows
        summary.rejected_flows += stats.rejected_rows
        summary.total_inference_ms += latency_ms
        summary.inference_batches += 1

        if not preds_df.empty:
            valid_flows = [flows[i] for i in preds_df.index]
            ben_cnt, atk_cnt = self._write_alert_records(valid_flows, preds_df, latency_ms)
            summary.benign_predictions += ben_cnt
            summary.attack_predictions += atk_cnt

    def _ingest_packet(self, meta: PacketMetadata, summary: LiveIDSSummary) -> None:
        """Pass one PacketMetadata into FlowBuilder and enqueue any flushed flow."""
        flushed = self.flow_builder.process_packet(meta)
        if flushed is not None:
            summary.completed_flows += 1
            self._pending_flows.append((flushed, extract_flow_features(flushed)))
            if len(self._pending_flows) >= self.batch_size:
                self._flush_inference_batch(summary)

    def run_pcap(self, pcap_path: Path | str, expire_interval_packets: int = 1000) -> LiveIDSSummary:
        """Replay an offline PCAP/PCAPNG file using original packet timestamps."""
        t0 = time.perf_counter()
        summary = LiveIDSSummary(mode="pcap_replay", model_name=self.predictor.config.model_name)
        last_ts_us = 0

        with PcapReader(str(pcap_path)) as reader:
            for idx, pkt in enumerate(reader, start=1):
                summary.captured_packets += 1
                meta = extract_packet_metadata(pkt)
                if meta is None:
                    summary.ignored_packets += 1
                    continue

                summary.enqueued_packets += 1
                last_ts_us = max(last_ts_us, meta.timestamp_us)
                self._ingest_packet(meta, summary)

                if idx % expire_interval_packets == 0 and last_ts_us > 0:
                    for exp_flow in self.flow_builder.flush_expired(last_ts_us):
                        summary.completed_flows += 1
                        self._pending_flows.append((exp_flow, extract_flow_features(exp_flow)))
                    if len(self._pending_flows) >= self.batch_size:
                        self._flush_inference_batch(summary)

        # Flush remaining active flows at end of PCAP
        for rem_flow in self.flow_builder.flush_all():
            summary.completed_flows += 1
            self._pending_flows.append((rem_flow, extract_flow_features(rem_flow)))
        self._flush_inference_batch(summary)

        summary.elapsed_seconds = time.perf_counter() - t0
        return summary

    def run_live(
        self,
        interface: str,
        duration_s: float = 30.0,
        max_queue_size: int = 10_000,
        expire_poll_s: float = 1.0,
    ) -> LiveIDSSummary:
        """Capture and classify live traffic on an authorized interface."""
        t0 = time.perf_counter()
        summary = LiveIDSSummary(mode="live_capture", model_name=self.predictor.config.model_name)
        last_expire_check = time.perf_counter()

        with PacketSniffer(interface=interface, max_queue_size=max_queue_size) as sniffer:
            try:
                while (time.perf_counter() - t0) < duration_s:
                    try:
                        meta = sniffer.packet_queue.get(timeout=0.25)
                        self._ingest_packet(meta, summary)
                    except queue.Empty:
                        pass

                    now = time.perf_counter()
                    if (now - last_expire_check) >= expire_poll_s:
                        now_us = int(time.time() * 1_000_000)
                        for exp_flow in self.flow_builder.flush_expired(now_us):
                            summary.completed_flows += 1
                            self._pending_flows.append((exp_flow, extract_flow_features(exp_flow)))
                        self._flush_inference_batch(summary)
                        last_expire_check = now
            except KeyboardInterrupt:
                logger.info("Interrupted by user; flushing remaining flows...")

            # Drain remaining queued packets after sniffer stops
            while True:
                try:
                    meta = sniffer.packet_queue.get_nowait()
                    self._ingest_packet(meta, summary)
                except queue.Empty:
                    break

            cap_stats = sniffer.get_stats()
            summary.captured_packets = cap_stats.captured_packets
            summary.enqueued_packets = cap_stats.enqueued_packets
            summary.dropped_packets = cap_stats.dropped_packets
            summary.ignored_packets = cap_stats.ignored_packets

        for rem_flow in self.flow_builder.flush_all():
            summary.completed_flows += 1
            self._pending_flows.append((rem_flow, extract_flow_features(rem_flow)))
        self._flush_inference_batch(summary)

        summary.elapsed_seconds = time.perf_counter() - t0
        return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="HarpyAI Phase 3 Live IDS & PCAP Replay")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--interface", help="Authorized network interface for live capture")
    group.add_argument("--pcap", help="Path to offline .pcap / .pcapng file for replay")

    parser.add_argument("--duration", type=float, default=15.0, help="Live capture duration (seconds)")
    parser.add_argument("--model", choices=["improved", "baseline"], default="improved")
    parser.add_argument("--batch-size", type=int, default=32, help="Flow batch size for inference")
    parser.add_argument("--alerts-path", default=str(DEFAULT_ALERTS_PATH), help="JSONL alerts output")
    parser.add_argument("--log-benign", action="store_true", help="Also log BENIGN predictions to JSONL")
    parser.add_argument("--max-queue-size", type=int, default=10_000, help="Bounded packet queue size")
    args = parser.parse_args()

    cfg = (
        PredictorConfig.from_json(DEFAULT_CONFIG_PATH)
        if args.model == "improved"
        else PredictorConfig.for_baseline()
    )
    runner = LiveIDSRunner(
        predictor=HarpyPredictor(cfg),
        alerts_path=args.alerts_path,
        batch_size=args.batch_size,
        log_benign=args.log_benign,
    )

    if args.pcap:
        summary = runner.run_pcap(args.pcap)
    else:
        summary = runner.run_live(
            interface=args.interface,
            duration_s=args.duration,
            max_queue_size=args.max_queue_size,
        )

    print("\n=== HarpyAI IDS Run Summary (Experimental) ===")
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()
