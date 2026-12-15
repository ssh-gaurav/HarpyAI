"""
Thread-safe IDS Service Manager for the HarpyAI FastAPI Backend.

Wraps HarpyPredictor, PacketSniffer, FlowBuilder, and extract_flow_features
without modifying any ML code or retraining models.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from scapy.all import AsyncSniffer

from backend.db import DEFAULT_DB_PATH, DatabaseManager
from capture.flow_builder import FlowBuilder, FlowRecord
from capture.live_ids import DEFAULT_ALERTS_PATH, LiveIDSSummary
from capture.sniffer import PacketSniffer, list_interfaces
from ml.flow_extractor import extract_flow_features
from ml.inference import DEFAULT_CONFIG_PATH, HarpyPredictor, PredictorConfig

logger = logging.getLogger("harpyai.backend.service")


class CaptureAlreadyRunningError(RuntimeError):
    """Raised when attempting to start capture while a session is already active."""


class UnauthorizedInterfaceError(ValueError):
    """Raised when the requested interface is missing or not in the authorized allow-list."""


class IDSService:
    """Central thread-safe coordinator for inference, live capture, stats, and alerts."""

    def __init__(
        self,
        predictor: HarpyPredictor | None = None,
        alerts_path: Path | str = DEFAULT_ALERTS_PATH,
        db_path: Path | str = DEFAULT_DB_PATH,
        allowed_interfaces: set[str] | None = None,
        sniffer_factory: Callable[..., Any] = AsyncSniffer,
    ) -> None:
        self.predictor = predictor or HarpyPredictor(PredictorConfig.from_json(DEFAULT_CONFIG_PATH))
        self.alerts_path = Path(alerts_path)
        self.db = DatabaseManager(db_path)
        self.allowed_interfaces = allowed_interfaces
        self._sniffer_factory = sniffer_factory

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._running = False
        self._session_id: int | None = None
        self._interface: str | None = None
        self._started_at_utc: str | None = None
        self._last_error: str | None = None
        self._stats = LiveIDSSummary(
            mode="live_capture", model_name=self.predictor.config.model_name
        )
        self._recent_alerts: deque[dict[str, Any]] = deque(maxlen=500)

    def get_model_info(self) -> dict[str, Any]:
        with self._lock:
            cfg = self.predictor.config
            return {
                "model_name": cfg.model_name,
                "num_features": len(self.predictor.feature_cols),
                "classes": list(self.predictor.class_names),
                "bot_threshold": cfg.bot_threshold,
                "anomaly_audit": cfg.anomaly_audit,
            }

    def switch_model(self, model_key: str) -> dict[str, Any]:
        with self._lock:
            if self._running:
                raise CaptureAlreadyRunningError("Stop live capture before switching models.")
            cfg = (
                PredictorConfig.from_json(DEFAULT_CONFIG_PATH)
                if model_key == "improved"
                else PredictorConfig.for_baseline()
            )
            self.predictor = HarpyPredictor(cfg)
            self._stats.model_name = cfg.model_name
            return {
                "model_name": cfg.model_name,
                "num_features": len(self.predictor.feature_cols),
                "classes": list(self.predictor.class_names),
                "bot_threshold": cfg.bot_threshold,
                "anomaly_audit": cfg.anomaly_audit,
            }

    def get_authorized_interfaces(self) -> list[dict[str, str]]:
        ifaces = list_interfaces()
        if self.allowed_interfaces is not None:
            ifaces = [i for i in ifaces if i["name"] in self.allowed_interfaces]
        return ifaces

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "interface": self._interface,
                "model_name": self.predictor.config.model_name,
                "started_at_utc": self._started_at_utc,
                "last_error": self._last_error,
            }

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return self._stats.to_dict()

    def get_alerts(
        self,
        limit: int = 100,
        attacks_only: bool = True,
        label: str | None = None,
    ) -> list[dict[str, Any]]:
        return self.db.query_alerts(limit=limit, attacks_only=attacks_only, label=label)

    def get_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.db.list_sessions(limit=limit)

    def start_capture(
        self,
        interface: str,
        duration_s: float | None = None,
        batch_size: int = 32,
        max_queue_size: int = 10_000,
        log_benign: bool = False,
        validate_interface: bool = True,
    ) -> dict[str, Any]:
        iface = interface.strip()
        if not iface:
            raise UnauthorizedInterfaceError("Interface name must not be empty.")
        if self.allowed_interfaces is not None and iface not in self.allowed_interfaces:
            raise UnauthorizedInterfaceError(
                f"Interface {iface!r} is not in the authorized allow-list."
            )
        if validate_interface:
            available = {i["name"] for i in list_interfaces()}
            if iface not in available:
                raise UnauthorizedInterfaceError(f"Interface {iface!r} not found on host.")

        with self._lock:
            if self._running:
                raise CaptureAlreadyRunningError(
                    f"Capture already running on interface {self._interface!r}."
                )
            self._stop_event.clear()
            self._running = True
            self._interface = iface
            self._started_at_utc = datetime.now(timezone.utc).isoformat()
            self._last_error = None
            self._session_id = self.db.create_session(
                iface, self.predictor.config.model_name, self._started_at_utc
            )
            self._stats = LiveIDSSummary(
                mode="live_capture", model_name=self.predictor.config.model_name
            )

            self._worker_thread = threading.Thread(
                target=self._capture_worker,
                args=(iface, duration_s, batch_size, max_queue_size, log_benign, validate_interface),
                daemon=True,
                name="harpyai-capture-worker",
            )
            self._worker_thread.start()

        return self.get_status()

    def stop_capture(self, timeout: float = 5.0) -> dict[str, Any]:
        self._stop_event.set()
        thread = None
        with self._lock:
            thread = self._worker_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        return self.get_status()

    def _record_predictions(
        self,
        flows: list[FlowRecord],
        preds_df: pd.DataFrame,
        latency_ms: float,
        log_benign: bool,
    ) -> None:
        predicted_at_utc = datetime.now(timezone.utc).isoformat()
        per_flow_ms = round(latency_ms / max(len(flows), 1), 3)
        lines: list[str] = []
        ben_cnt = 0
        atk_cnt = 0
        new_records: list[dict[str, Any]] = []

        for flow, (_, row) in zip(flows, preds_df.iterrows()):
            is_attack = bool(row["is_attack"])
            if is_attack:
                atk_cnt += 1
            else:
                ben_cnt += 1

            if is_attack or log_benign:
                probs = {
                    cls: float(row[f"prob_{cls}"])
                    for cls in self.predictor.class_names
                    if f"prob_{cls}" in row
                }
                rec = {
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
                new_records.append(rec)
                lines.append(json.dumps(rec))

        if lines:
            self.alerts_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.alerts_path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

        with self._lock:
            session_id = self._session_id
            self._stats.benign_predictions += ben_cnt
            self._stats.attack_predictions += atk_cnt
            for rec in new_records:
                self._recent_alerts.append(rec)

        if new_records:
            self.db.insert_alerts(new_records, session_id=session_id)

    def _flush_batch(
        self,
        pending: list[tuple[FlowRecord, dict[str, Any]]],
        log_benign: bool,
    ) -> None:
        if not pending:
            return
        flows = [f for f, _ in pending]
        feat_dicts = [d for _, d in pending]
        pending.clear()

        preds_df, st, latency_ms = self.predictor.predict_batch(
            pd.DataFrame(feat_dicts), return_probs=True
        )
        with self._lock:
            self._stats.valid_flows += st.valid_rows
            self._stats.rejected_flows += st.rejected_rows
            self._stats.total_inference_ms += latency_ms
            self._stats.inference_batches += 1

        if not preds_df.empty:
            valid_flows = [flows[i] for i in preds_df.index]
            self._record_predictions(valid_flows, preds_df, latency_ms, log_benign)

    def _capture_worker(
        self,
        interface: str,
        duration_s: float | None,
        batch_size: int,
        max_queue_size: int,
        log_benign: bool,
        validate_interface: bool,
    ) -> None:
        t0 = time.perf_counter()
        flow_builder = FlowBuilder()
        pending: list[tuple[FlowRecord, dict[str, Any]]] = []
        last_expire = t0

        try:
            with PacketSniffer(
                interface=interface,
                max_queue_size=max_queue_size,
                validate_interface=validate_interface,
                sniffer_factory=self._sniffer_factory,
            ) as sniffer:
                while not self._stop_event.is_set():
                    if duration_s is not None and (time.perf_counter() - t0) >= duration_s:
                        break
                    try:
                        meta = sniffer.packet_queue.get(timeout=0.25)
                        flushed = flow_builder.process_packet(meta)
                        if flushed is not None:
                            with self._lock:
                                self._stats.completed_flows += 1
                            pending.append((flushed, extract_flow_features(flushed)))
                            if len(pending) >= batch_size:
                                self._flush_batch(pending, log_benign)
                    except queue.Empty:
                        pass

                    now = time.perf_counter()
                    if (now - last_expire) >= 1.0:
                        now_us = int(time.time() * 1_000_000)
                        for exp_flow in flow_builder.flush_expired(now_us):
                            with self._lock:
                                self._stats.completed_flows += 1
                            pending.append((exp_flow, extract_flow_features(exp_flow)))
                        self._flush_batch(pending, log_benign)
                        cap = sniffer.get_stats()
                        with self._lock:
                            self._stats.captured_packets = cap.captured_packets
                            self._stats.enqueued_packets = cap.enqueued_packets
                            self._stats.dropped_packets = cap.dropped_packets
                            self._stats.ignored_packets = cap.ignored_packets
                            self._stats.elapsed_seconds = now - t0
                        last_expire = now

                # Drain remaining packets & flush active flows on shutdown
                while True:
                    try:
                        meta = sniffer.packet_queue.get_nowait()
                        flushed = flow_builder.process_packet(meta)
                        if flushed is not None:
                            with self._lock:
                                self._stats.completed_flows += 1
                            pending.append((flushed, extract_flow_features(flushed)))
                    except queue.Empty:
                        break

                cap = sniffer.get_stats()
                for rem_flow in flow_builder.flush_all():
                    with self._lock:
                        self._stats.completed_flows += 1
                    pending.append((rem_flow, extract_flow_features(rem_flow)))
                self._flush_batch(pending, log_benign)

                with self._lock:
                    self._stats.captured_packets = cap.captured_packets
                    self._stats.enqueued_packets = cap.enqueued_packets
                    self._stats.dropped_packets = cap.dropped_packets
                    self._stats.ignored_packets = cap.ignored_packets
                    self._stats.elapsed_seconds = time.perf_counter() - t0
        except Exception as exc:
            logger.exception("Capture worker failed: %s", exc)
            with self._lock:
                self._last_error = str(exc)
        finally:
            ended_at = datetime.now(timezone.utc).isoformat()
            with self._lock:
                session_id = self._session_id
                final_status = "error" if self._last_error else "completed"
                final_stats = self._stats.to_dict()
                last_err = self._last_error
                self._running = False
                self._worker_thread = None
            if session_id is not None:
                self.db.finish_session(session_id, ended_at, final_status, final_stats, last_err)
