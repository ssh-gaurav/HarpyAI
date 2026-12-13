"""
Phase 2 Bidirectional Flow Aggregator for HarpyAI.

Groups PacketMetadata records into bidirectional 5-tuple flows, tracks
forward/backward packet lengths, inter-arrival times (IATs), TCP flags,
subflows, and active/idle periods, and flushes completed or timed-out flows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable

from capture.sniffer import PacketMetadata

FIN_FLAG = 0x01
SYN_FLAG = 0x02
RST_FLAG = 0x04
PSH_FLAG = 0x08
ACK_FLAG = 0x10
URG_FLAG = 0x20
ECE_FLAG = 0x40
CWR_FLAG = 0x80


def make_flow_key(pkt: PacketMetadata) -> tuple[frozenset[tuple[str, int]], int]:
    """Return a canonical bidirectional 5-tuple key."""
    endpoints = frozenset({(pkt.src_ip, pkt.src_port), (pkt.dst_ip, pkt.dst_port)})
    return (endpoints, pkt.protocol)


@dataclass
class FlowRecord:
    """Mutable state for a single bidirectional network flow."""

    flow_key: Hashable
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    start_time_us: int
    last_seen_us: int

    fwd_last_us: int = 0
    bwd_last_us: int = 0

    fwd_packets: int = 0
    bwd_packets: int = 0
    fwd_bytes: int = 0
    bwd_bytes: int = 0
    fwd_header_bytes: int = 0
    bwd_header_bytes: int = 0

    fwd_pkt_lens: list[int] = field(default_factory=list)
    bwd_pkt_lens: list[int] = field(default_factory=list)
    all_pkt_lens: list[int] = field(default_factory=list)

    flow_iats_us: list[int] = field(default_factory=list)
    fwd_iats_us: list[int] = field(default_factory=list)
    bwd_iats_us: list[int] = field(default_factory=list)

    fwd_psh_flags: int = 0
    fwd_urg_flags: int = 0
    fin_count: int = 0
    syn_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    ack_count: int = 0
    urg_count: int = 0
    cwe_count: int = 0
    ece_count: int = 0

    init_win_fwd: int = -1
    init_win_bwd: int = -1
    act_data_pkt_fwd: int = 0
    min_seg_size_fwd: int = 0

    subflow_count: int = 1
    _subflow_last_us: int = 0

    _active_start_us: int = 0
    _active_end_us: int = 0
    active_durations_us: list[int] = field(default_factory=list)
    idle_durations_us: list[int] = field(default_factory=list)

    def add_packet(
        self,
        pkt: PacketMetadata,
        activity_timeout_us: int = 5_000_000,
        subflow_timeout_us: int = 1_000_000,
    ) -> None:
        """Update flow statistics with a new packet."""
        ts = pkt.timestamp_us
        is_fwd = pkt.src_ip == self.src_ip and pkt.src_port == self.src_port

        # Flow-level IAT & active/idle windows (after first packet)
        if self.fwd_packets + self.bwd_packets > 0:
            iat = max(0, ts - self.last_seen_us)
            self.flow_iats_us.append(iat)

            if ts - self._subflow_last_us > subflow_timeout_us:
                self.subflow_count += 1
            self._subflow_last_us = ts

            gap = ts - self._active_end_us
            if gap > activity_timeout_us:
                active_len = self._active_end_us - self._active_start_us
                if active_len > 0:
                    self.active_durations_us.append(active_len)
                self.idle_durations_us.append(gap)
                self._active_start_us = ts
            self._active_end_us = ts
        else:
            self._subflow_last_us = ts
            self._active_start_us = ts
            self._active_end_us = ts

        self.last_seen_us = max(self.last_seen_us, ts)
        plen = pkt.payload_length
        self.all_pkt_lens.append(plen)

        if is_fwd:
            if self.fwd_packets > 0:
                self.fwd_iats_us.append(max(0, ts - self.fwd_last_us))
            self.fwd_last_us = ts
            self.fwd_packets += 1
            self.fwd_bytes += plen
            self.fwd_header_bytes += pkt.header_length
            self.fwd_pkt_lens.append(plen)
            if plen > 0:
                self.act_data_pkt_fwd += 1
            if self.min_seg_size_fwd == 0 or pkt.header_length < self.min_seg_size_fwd:
                self.min_seg_size_fwd = pkt.header_length
            if self.init_win_fwd == -1 and pkt.tcp_window >= 0:
                self.init_win_fwd = pkt.tcp_window
            if pkt.tcp_flags & PSH_FLAG:
                self.fwd_psh_flags += 1
            if pkt.tcp_flags & URG_FLAG:
                self.fwd_urg_flags += 1
        else:
            if self.bwd_packets > 0:
                self.bwd_iats_us.append(max(0, ts - self.bwd_last_us))
            self.bwd_last_us = ts
            self.bwd_packets += 1
            self.bwd_bytes += plen
            self.bwd_header_bytes += pkt.header_length
            self.bwd_pkt_lens.append(plen)
            if self.init_win_bwd == -1 and pkt.tcp_window >= 0:
                self.init_win_bwd = pkt.tcp_window

        # Bidirectional TCP flags
        flags = pkt.tcp_flags
        if flags:
            if flags & FIN_FLAG:
                self.fin_count += 1
            if flags & SYN_FLAG:
                self.syn_count += 1
            if flags & RST_FLAG:
                self.rst_count += 1
            if flags & PSH_FLAG:
                self.psh_count += 1
            if flags & ACK_FLAG:
                self.ack_count += 1
            if flags & URG_FLAG:
                self.urg_count += 1
            if flags & CWR_FLAG:
                self.cwe_count += 1
            if flags & ECE_FLAG:
                self.ece_count += 1


class FlowBuilder:
    """Maintains active bidirectional flows and flushes completed/expired ones."""

    def __init__(
        self,
        idle_timeout_s: float = 15.0,
        max_duration_s: float = 120.0,
        activity_timeout_s: float = 5.0,
    ) -> None:
        self.idle_timeout_us = int(idle_timeout_s * 1_000_000)
        self.max_duration_us = int(max_duration_s * 1_000_000)
        self.activity_timeout_us = int(activity_timeout_s * 1_000_000)
        self._active_flows: dict[Hashable, FlowRecord] = {}

    @property
    def active_flow_count(self) -> int:
        return len(self._active_flows)

    def process_packet(self, pkt: PacketMetadata) -> FlowRecord | None:
        """
        Add a packet to its bidirectional flow.
        Returns a flushed FlowRecord if TCP FIN/RST or max duration is reached.
        """
        key = make_flow_key(pkt)
        flow = self._active_flows.get(key)
        if flow is None:
            flow = FlowRecord(
                flow_key=key,
                src_ip=pkt.src_ip,
                dst_ip=pkt.dst_ip,
                src_port=pkt.src_port,
                dst_port=pkt.dst_port,
                protocol=pkt.protocol,
                start_time_us=pkt.timestamp_us,
                last_seen_us=pkt.timestamp_us,
            )
            self._active_flows[key] = flow

        flow.add_packet(pkt, activity_timeout_us=self.activity_timeout_us)

        # Flush on TCP FIN/RST or max flow duration
        is_tcp_close = bool(pkt.tcp_flags & (FIN_FLAG | RST_FLAG))
        exceeded_max = (pkt.timestamp_us - flow.start_time_us) >= self.max_duration_us
        if is_tcp_close or exceeded_max:
            return self._active_flows.pop(key)
        return None

    def flush_expired(self, current_time_us: int) -> list[FlowRecord]:
        """Flush all flows that have been idle longer than idle_timeout_us."""
        expired_keys = [
            k
            for k, f in self._active_flows.items()
            if (current_time_us - f.last_seen_us) >= self.idle_timeout_us
        ]
        return [self._active_flows.pop(k) for k in expired_keys]

    def flush_all(self) -> list[FlowRecord]:
        """Flush all remaining active flows (e.g., on shutdown)."""
        flows = list(self._active_flows.values())
        self._active_flows.clear()
        return flows
