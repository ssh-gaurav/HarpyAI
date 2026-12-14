"""
Phase 2 CICFlowMeter-Compatible Feature Extractor for HarpyAI.

Converts a flushed FlowRecord into the exact 69 base feature dictionary
expected by ml/inference.py (HarpyPredictor), which then computes the
8 behavioral ratio features via ml/features.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from capture.flow_builder import FlowRecord


def _stats(values: list[int]) -> tuple[float, float, float, float]:
    """Return (min, max, mean, std) for a list of ints (0.0 if empty)."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return float(np.min(arr)), float(np.max(arr)), float(np.mean(arr)), std


def extract_flow_features(flow: FlowRecord) -> dict[str, Any]:
    """Extract all 69 CIC-IDS2017 base features from a FlowRecord."""
    duration_us = max(0, flow.last_seen_us - flow.start_time_us)
    duration_s = duration_us / 1_000_000.0

    total_pkts = flow.fwd_packets + flow.bwd_packets
    total_bytes = flow.fwd_bytes + flow.bwd_bytes

    fwd_min, fwd_max, fwd_mean, fwd_std = _stats(flow.fwd_pkt_lens)
    bwd_min, bwd_max, bwd_mean, bwd_std = _stats(flow.bwd_pkt_lens)
    pkt_min, pkt_max, pkt_mean, pkt_std = _stats(flow.all_pkt_lens)
    pkt_var = float(np.var(np.asarray(flow.all_pkt_lens, dtype=np.float64), ddof=1)) if len(flow.all_pkt_lens) > 1 else 0.0

    fiat_min, fiat_max, fiat_mean, fiat_std = _stats(flow.flow_iats_us)
    fwd_iat_min, fwd_iat_max, fwd_iat_mean, fwd_iat_std = _stats(flow.fwd_iats_us)
    bwd_iat_min, bwd_iat_max, bwd_iat_mean, bwd_iat_std = _stats(flow.bwd_iats_us)

    # Finalize trailing active window if any
    active_list = list(flow.active_durations_us)
    if flow._active_end_us > flow._active_start_us:
        active_list.append(flow._active_end_us - flow._active_start_us)
    act_min, act_max, act_mean, act_std = _stats(active_list)
    idle_min, idle_max, idle_mean, idle_std = _stats(flow.idle_durations_us)

    def _rate(numerator: int) -> float:
        if duration_s > 0.0:
            return float(numerator / duration_s)
        return float("inf") if numerator > 0 else float("nan")

    flow_bytes_s = _rate(total_bytes)
    flow_pkts_s = _rate(total_pkts)
    fwd_pkts_s = _rate(flow.fwd_packets)
    bwd_pkts_s = _rate(flow.bwd_packets)

    down_up_ratio = float(flow.bwd_packets // flow.fwd_packets) if flow.fwd_packets > 0 else 0.0
    avg_pkt_size = float(total_bytes / total_pkts) if total_pkts > 0 else 0.0

    subflow_cnt = max(1, flow.subflow_count)

    return {
        "Destination Port": flow.dst_port,
        "Flow Duration": duration_us,
        "Total Fwd Packets": flow.fwd_packets,
        "Total Backward Packets": flow.bwd_packets,
        "Total Length of Fwd Packets": flow.fwd_bytes,
        "Total Length of Bwd Packets": flow.bwd_bytes,
        "Fwd Packet Length Max": fwd_max,
        "Fwd Packet Length Min": fwd_min,
        "Fwd Packet Length Mean": fwd_mean,
        "Fwd Packet Length Std": fwd_std,
        "Bwd Packet Length Max": bwd_max,
        "Bwd Packet Length Min": bwd_min,
        "Bwd Packet Length Mean": bwd_mean,
        "Bwd Packet Length Std": bwd_std,
        "Flow Bytes/s": flow_bytes_s,
        "Flow Packets/s": flow_pkts_s,
        "Flow IAT Mean": fiat_mean,
        "Flow IAT Std": fiat_std,
        "Flow IAT Max": fiat_max,
        "Flow IAT Min": fiat_min,
        "Fwd IAT Total": int(sum(flow.fwd_iats_us)),
        "Fwd IAT Mean": fwd_iat_mean,
        "Fwd IAT Std": fwd_iat_std,
        "Fwd IAT Max": fwd_iat_max,
        "Fwd IAT Min": fwd_iat_min,
        "Bwd IAT Total": int(sum(flow.bwd_iats_us)),
        "Bwd IAT Mean": bwd_iat_mean,
        "Bwd IAT Std": bwd_iat_std,
        "Bwd IAT Max": bwd_iat_max,
        "Bwd IAT Min": bwd_iat_min,
        "Fwd PSH Flags": flow.fwd_psh_flags,
        "Fwd URG Flags": flow.fwd_urg_flags,
        "Fwd Header Length": flow.fwd_header_bytes,
        "Bwd Header Length": flow.bwd_header_bytes,
        "Fwd Packets/s": fwd_pkts_s,
        "Bwd Packets/s": bwd_pkts_s,
        "Min Packet Length": pkt_min,
        "Max Packet Length": pkt_max,
        "Packet Length Mean": pkt_mean,
        "Packet Length Std": pkt_std,
        "Packet Length Variance": pkt_var,
        "FIN Flag Count": flow.fin_count,
        "SYN Flag Count": flow.syn_count,
        "RST Flag Count": flow.rst_count,
        "PSH Flag Count": flow.psh_count,
        "ACK Flag Count": flow.ack_count,
        "URG Flag Count": flow.urg_count,
        "CWE Flag Count": flow.cwe_count,
        "ECE Flag Count": flow.ece_count,
        "Down/Up Ratio": down_up_ratio,
        "Average Packet Size": avg_pkt_size,
        "Avg Fwd Segment Size": fwd_mean,
        "Avg Bwd Segment Size": bwd_mean,
        "Subflow Fwd Packets": int(flow.fwd_packets // subflow_cnt),
        "Subflow Fwd Bytes": int(flow.fwd_bytes // subflow_cnt),
        "Subflow Bwd Packets": int(flow.bwd_packets // subflow_cnt),
        "Subflow Bwd Bytes": int(flow.bwd_bytes // subflow_cnt),
        "Init_Win_bytes_forward": flow.init_win_fwd,
        "Init_Win_bytes_backward": flow.init_win_bwd,
        "act_data_pkt_fwd": flow.act_data_pkt_fwd,
        "min_seg_size_forward": flow.min_seg_size_fwd,
        "Active Mean": act_mean,
        "Active Std": act_std,
        "Active Max": act_max,
        "Active Min": act_min,
        "Idle Mean": idle_mean,
        "Idle Std": idle_std,
        "Idle Max": idle_max,
        "Idle Min": idle_min,
    }
