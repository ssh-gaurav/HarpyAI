"""
Phase 1 Live Packet Capture Layer for HarpyAI.

Uses Scapy AsyncSniffer to capture packets on an authorized network interface,
extract lightweight header metadata (without storing packet payloads), and push
records into a bounded thread-safe queue with dropped-packet monitoring.
"""

from __future__ import annotations

import argparse
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from scapy.all import IP, TCP, UDP, AsyncSniffer, IPv6, get_working_ifaces

logger = logging.getLogger("harpyai.capture")


@dataclass(frozen=True, slots=True)
class PacketMetadata:
    """Lightweight packet metadata (no raw payload bytes stored)."""

    timestamp_us: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    packet_length: int
    header_length: int
    payload_length: int
    tcp_flags: int
    tcp_window: int


@dataclass
class CaptureStats:
    """Thread-safe packet capture counters."""

    captured_packets: int = 0
    enqueued_packets: int = 0
    dropped_packets: int = 0
    ignored_packets: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "captured_packets": self.captured_packets,
            "enqueued_packets": self.enqueued_packets,
            "dropped_packets": self.dropped_packets,
            "ignored_packets": self.ignored_packets,
        }


def list_interfaces() -> list[dict[str, str]]:
    """Return available Scapy network interfaces on the host."""
    interfaces: list[dict[str, str]] = []
    for iface in get_working_ifaces():
        interfaces.append(
            {
                "name": str(getattr(iface, "name", "")),
                "description": str(getattr(iface, "description", "")),
                "ip": str(getattr(iface, "ip", "") or ""),
            }
        )
    return interfaces


def extract_packet_metadata(pkt: Any) -> PacketMetadata | None:
    """
    Extract header metadata from an IP/IPv6 Scapy packet without storing payloads.
    Returns None for non-IP packets (e.g., ARP, STP).
    """
    if pkt.haslayer(IP):
        ip_layer = pkt[IP]
        ip_hdr_len = int(getattr(ip_layer, "ihl", 5) or 5) * 4
        proto = int(ip_layer.proto)
        src_ip = str(ip_layer.src)
        dst_ip = str(ip_layer.dst)
    elif pkt.haslayer(IPv6):
        ip_layer = pkt[IPv6]
        ip_hdr_len = 40
        proto = int(ip_layer.nh)
        src_ip = str(ip_layer.src)
        dst_ip = str(ip_layer.dst)
    else:
        return None

    pkt_len = int(len(pkt))
    timestamp_us = int(float(getattr(pkt, "time", time.time())) * 1_000_000)

    if pkt.haslayer(TCP):
        tcp = pkt[TCP]
        src_port = int(tcp.sport)
        dst_port = int(tcp.dport)
        l4_hdr_len = int(getattr(tcp, "dataofs", 5) or 5) * 4
        tcp_flags = int(tcp.flags)
        tcp_window = int(tcp.window)
        payload_len = max(0, len(tcp.payload)) if tcp.payload else 0
    elif pkt.haslayer(UDP):
        udp = pkt[UDP]
        src_port = int(udp.sport)
        dst_port = int(udp.dport)
        l4_hdr_len = 8
        tcp_flags = 0
        tcp_window = -1
        payload_len = max(0, len(udp.payload)) if udp.payload else 0
    else:
        src_port = 0
        dst_port = 0
        l4_hdr_len = 0
        tcp_flags = 0
        tcp_window = -1
        payload_len = max(0, len(ip_layer.payload)) if ip_layer.payload else 0

    return PacketMetadata(
        timestamp_us=timestamp_us,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        protocol=proto,
        packet_length=pkt_len,
        header_length=ip_hdr_len + l4_hdr_len,
        payload_length=payload_len,
        tcp_flags=tcp_flags,
        tcp_window=tcp_window,
    )


class PacketSniffer:
    """Bounded, thread-safe Scapy AsyncSniffer wrapper for authorized interfaces."""

    def __init__(
        self,
        interface: str,
        max_queue_size: int = 10_000,
        bpf_filter: str = "ip or ip6",
        validate_interface: bool = True,
        sniffer_factory: Callable[..., Any] = AsyncSniffer,
    ) -> None:
        if not interface or not interface.strip():
            raise ValueError("An explicit authorized network interface name is required.")
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive.")

        self.interface = interface.strip()
        if validate_interface:
            available = {i["name"] for i in list_interfaces()}
            if self.interface not in available:
                raise ValueError(
                    f"Interface {self.interface!r} not found in available interfaces: {sorted(available)}"
                )

        self.bpf_filter = bpf_filter
        self.packet_queue: queue.Queue[PacketMetadata] = queue.Queue(maxsize=max_queue_size)
        self._sniffer_factory = sniffer_factory
        self._sniffer: Any = None
        self._lock = threading.Lock()
        self._stats = CaptureStats()
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def get_stats(self) -> CaptureStats:
        with self._lock:
            return CaptureStats(
                captured_packets=self._stats.captured_packets,
                enqueued_packets=self._stats.enqueued_packets,
                dropped_packets=self._stats.dropped_packets,
                ignored_packets=self._stats.ignored_packets,
            )

    def _handle_packet(self, pkt: Any) -> None:
        """Callback invoked by AsyncSniffer for each captured packet."""
        meta = extract_packet_metadata(pkt)
        with self._lock:
            self._stats.captured_packets += 1
            if meta is None:
                self._stats.ignored_packets += 1
                return

        try:
            self.packet_queue.put_nowait(meta)
            with self._lock:
                self._stats.enqueued_packets += 1
        except queue.Full:
            with self._lock:
                self._stats.dropped_packets += 1
                drops = self._stats.dropped_packets
            if drops == 1 or drops % 1000 == 0:
                logger.warning("Packet queue full; dropped_packets=%d", drops)

    def start(self) -> None:
        """Start asynchronous packet capture."""
        if self._running:
            return
        self._sniffer = self._sniffer_factory(
            iface=self.interface,
            filter=self.bpf_filter,
            prn=self._handle_packet,
            store=False,
        )
        self._sniffer.start()
        self._running = True
        logger.info("Started packet capture on interface=%s", self.interface)

    def stop(self, timeout: float = 5.0) -> CaptureStats:
        """Gracefully stop packet capture and return final capture statistics."""
        if not self._running or self._sniffer is None:
            return self.get_stats()
        try:
            self._sniffer.stop()
            if hasattr(self._sniffer, "join"):
                self._sniffer.join(timeout=timeout)
        finally:
            self._running = False
            logger.info("Stopped packet capture on interface=%s | stats=%s", self.interface, self.get_stats().to_dict())
        return self.get_stats()

    def __enter__(self) -> PacketSniffer:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="HarpyAI Phase 1 Packet Capture")
    parser.add_argument("--list-interfaces", action="store_true", help="List available network interfaces")
    parser.add_argument("--interface", default=None, help="Authorized network interface name")
    parser.add_argument("--duration", type=int, default=5, help="Capture duration in seconds")
    parser.add_argument("--max-queue-size", type=int, default=10_000, help="Bounded queue capacity")
    args = parser.parse_args()

    if args.list_interfaces:
        for iface in list_interfaces():
            print(f"{iface['name']} | {iface['ip']} | {iface['description']}")
        return

    if not args.interface:
        parser.error("Provide --interface <name> or --list-interfaces.")

    with PacketSniffer(interface=args.interface, max_queue_size=args.max_queue_size) as sniffer:
        time.sleep(args.duration)
    print("Capture summary:", sniffer.get_stats().to_dict())


if __name__ == "__main__":
    main()
