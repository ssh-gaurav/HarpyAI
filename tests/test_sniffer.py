"""Unit tests for capture/sniffer.py using synthetic Scapy packets (no live network needed)."""

from __future__ import annotations

import unittest

from scapy.all import ARP, IP, TCP, UDP, Ether, Raw

from capture.sniffer import PacketMetadata, PacketSniffer, extract_packet_metadata


class _MockAsyncSniffer:
    """Mock AsyncSniffer for testing start/stop and callback wiring offline."""

    def __init__(self, iface, filter, prn, store):
        self.iface = iface
        self.filter = filter
        self.prn = prn
        self.store = store
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def join(self, timeout=None) -> None:
        pass


class TestPacketSniffer(unittest.TestCase):
    def test_extract_tcp_metadata_without_storing_payload(self) -> None:
        pkt = (
            Ether()
            / IP(src="192.168.1.10", dst="10.0.0.5")
            / TCP(sport=54321, dport=443, flags="SA", window=64240)
            / Raw(load=b"SECRET_PAYLOAD")
        )
        pkt.time = 1700000000.123456

        meta = extract_packet_metadata(pkt)
        self.assertIsInstance(meta, PacketMetadata)
        self.assertEqual(meta.src_ip, "192.168.1.10")
        self.assertEqual(meta.dst_ip, "10.0.0.5")
        self.assertEqual(meta.src_port, 54321)
        self.assertEqual(meta.dst_port, 443)
        self.assertEqual(meta.protocol, 6)
        self.assertEqual(meta.tcp_window, 64240)
        self.assertEqual(meta.tcp_flags, 0x12)  # SYN + ACK
        self.assertEqual(meta.payload_length, len(b"SECRET_PAYLOAD"))
        self.assertEqual(meta.header_length, 20)
        self.assertEqual(meta.timestamp_us, 1700000000123456)
        self.assertFalse(hasattr(meta, "payload"))

    def test_extract_udp_metadata_uses_minus_one_tcp_window(self) -> None:
        pkt = Ether() / IP(src="192.168.1.20", dst="8.8.8.8") / UDP(sport=12345, dport=53) / Raw(load=b"dns")
        meta = extract_packet_metadata(pkt)
        self.assertIsNotNone(meta)
        self.assertEqual(meta.protocol, 17)
        self.assertEqual(meta.tcp_flags, 0)
        self.assertEqual(meta.tcp_window, -1)
        self.assertEqual(meta.header_length, 8)
        self.assertEqual(meta.payload_length, 3)

    def test_non_ip_packet_ignored(self) -> None:
        pkt = Ether() / ARP(pdst="192.168.1.1")
        self.assertIsNone(extract_packet_metadata(pkt))

    def test_bounded_queue_tracks_dropped_packets(self) -> None:
        sniffer = PacketSniffer(
            interface="eth0",
            max_queue_size=2,
            validate_interface=False,
            sniffer_factory=_MockAsyncSniffer,
        )
        tcp_pkt = Ether() / IP(src="1.1.1.1", dst="2.2.2.2") / TCP(sport=1000, dport=80, flags="S")
        arp_pkt = Ether() / ARP(pdst="1.1.1.1")

        sniffer._handle_packet(tcp_pkt)
        sniffer._handle_packet(tcp_pkt)
        sniffer._handle_packet(tcp_pkt)  # should drop (queue maxsize=2)
        sniffer._handle_packet(arp_pkt)  # ignored

        stats = sniffer.get_stats()
        self.assertEqual(stats.captured_packets, 4)
        self.assertEqual(stats.enqueued_packets, 2)
        self.assertEqual(stats.dropped_packets, 1)
        self.assertEqual(stats.ignored_packets, 1)

    def test_requires_explicit_interface_and_graceful_context_shutdown(self) -> None:
        with self.assertRaises(ValueError):
            PacketSniffer(interface="", validate_interface=False)

        with PacketSniffer(
            interface="eth0",
            validate_interface=False,
            sniffer_factory=_MockAsyncSniffer,
        ) as sniffer:
            self.assertTrue(sniffer.is_running)
            self.assertTrue(sniffer._sniffer.started)
        self.assertFalse(sniffer.is_running)
        self.assertTrue(sniffer._sniffer.stopped)


if __name__ == "__main__":
    unittest.main()
