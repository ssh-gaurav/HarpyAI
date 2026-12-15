"""
SQLite Database Layer for HarpyAI.

Provides thread-safe persistence for capture sessions and alert/prediction
records using Python's built-in sqlite3 in WAL mode.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/harpyai.db")


class DatabaseManager:
    """Thread-safe SQLite repository for capture sessions and alerts."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS capture_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    interface TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    ended_at_utc TEXT,
                    status TEXT NOT NULL,
                    captured_packets INTEGER DEFAULT 0,
                    dropped_packets INTEGER DEFAULT 0,
                    completed_flows INTEGER DEFAULT 0,
                    valid_flows INTEGER DEFAULT 0,
                    rejected_flows INTEGER DEFAULT 0,
                    benign_predictions INTEGER DEFAULT 0,
                    attack_predictions INTEGER DEFAULT 0,
                    last_error TEXT
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    predicted_at_utc TEXT NOT NULL,
                    flow_start_us INTEGER NOT NULL,
                    flow_end_us INTEGER NOT NULL,
                    flow_duration_us INTEGER NOT NULL,
                    src_ip TEXT NOT NULL,
                    dst_ip TEXT NOT NULL,
                    src_port INTEGER NOT NULL,
                    dst_port INTEGER NOT NULL,
                    protocol INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    is_attack INTEGER NOT NULL,
                    predicted_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    processing_latency_ms REAL NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES capture_sessions(id)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_attack_id ON alerts (is_attack, id DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_label ON alerts (predicted_label);"
            )
            conn.commit()

    def create_session(self, interface: str, model_name: str, started_at_utc: str) -> int:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO capture_sessions (interface, model_name, started_at_utc, status)
                VALUES (?, ?, ?, 'running')
                """,
                (interface, model_name, started_at_utc),
            )
            conn.commit()
            return int(cur.lastrowid)

    def finish_session(
        self,
        session_id: int,
        ended_at_utc: str,
        status: str,
        stats: dict[str, Any],
        last_error: str | None = None,
    ) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE capture_sessions
                SET ended_at_utc = ?,
                    status = ?,
                    captured_packets = ?,
                    dropped_packets = ?,
                    completed_flows = ?,
                    valid_flows = ?,
                    rejected_flows = ?,
                    benign_predictions = ?,
                    attack_predictions = ?,
                    last_error = ?
                WHERE id = ?
                """,
                (
                    ended_at_utc,
                    status,
                    int(stats.get("captured_packets", 0)),
                    int(stats.get("dropped_packets", 0)),
                    int(stats.get("completed_flows", 0)),
                    int(stats.get("valid_flows", 0)),
                    int(stats.get("rejected_flows", 0)),
                    int(stats.get("benign_predictions", 0)),
                    int(stats.get("attack_predictions", 0)),
                    last_error,
                    session_id,
                ),
            )
            conn.commit()

    def insert_alerts(self, records: list[dict[str, Any]], session_id: int | None = None) -> None:
        if not records:
            return
        rows = [
            (
                session_id,
                r["predicted_at_utc"],
                int(r["flow_start_us"]),
                int(r["flow_end_us"]),
                int(r["flow_duration_us"]),
                r["src_ip"],
                r["dst_ip"],
                int(r["src_port"]),
                int(r["dst_port"]),
                int(r["protocol"]),
                r["model_name"],
                1 if r["is_attack"] else 0,
                r["predicted_label"],
                float(r["confidence"]),
                float(r["processing_latency_ms"]),
                json.dumps(r.get("probabilities", {})),
            )
            for r in records
        ]
        with self._lock, closing(self._connect()) as conn:
            conn.executemany(
                """
                INSERT INTO alerts (
                    session_id, predicted_at_utc, flow_start_us, flow_end_us, flow_duration_us,
                    src_ip, dst_ip, src_port, dst_port, protocol, model_name,
                    is_attack, predicted_label, confidence, processing_latency_ms, probabilities_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def query_alerts(
        self,
        limit: int = 100,
        attacks_only: bool = True,
        label: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if attacks_only:
            clauses.append("is_attack = 1")
        if label:
            clauses.append("predicted_label = ?")
            params.append(label)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM alerts {where_sql} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()

        results = []
        for row in reversed(rows):  # chronological order
            item = dict(row)
            item["is_attack"] = bool(item["is_attack"])
            item["probabilities"] = json.loads(item.pop("probabilities_json"))
            results.append(item)
        return results

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM capture_sessions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
