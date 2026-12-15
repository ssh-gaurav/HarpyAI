"""
Bounded, Isolated Traffic & Port-Scan Generator for HarpyAI E2E Testing.

Safety guard: strictly refuses any target host other than 127.0.0.1.
"""

from __future__ import annotations

import socket
import time
import urllib.request
from pathlib import Path

from scapy.all import IP, TCP, UDP, Ether, Raw, wrpcap


def _assert_loopback(host: str) -> None:
    if host != "127.0.0.1":
        raise ValueError(f"Refusing non-loopback target {host!r}; only 127.0.0.1 is allowed.")


def generate_normal_traffic(
    host: str = "127.0.0.1",
    http_port: int = 18080,
    tcp_port: int = 18081,
    count: int = 10,
) -> dict[str, int]:
    """Generate normal HTTP GET and TCP echo flows against the local test server."""
    _assert_loopback(host)
    http_ok = 0
    tcp_ok = 0

    for i in range(count):
        with urllib.request.urlopen(f"http://{host}:{http_port}/", timeout=2.0) as resp:
            if resp.status == 200:
                http_ok += 1

        with socket.create_connection((host, tcp_port), timeout=2.0) as sock:
            msg = f"harpy-echo-{i}".encode("utf-8")
            sock.sendall(msg)
            if sock.recv(1024) == msg:
                tcp_ok += 1

    return {"http_requests_ok": http_ok, "tcp_echos_ok": tcp_ok}


def generate_bounded_port_scan(
    host: str = "127.0.0.1",
    start_port: int = 18075,
    end_port: int = 18095,
    delay_s: float = 0.01,
) -> dict[str, int]:
    """Perform a bounded, rate-limited TCP connect scan strictly on 127.0.0.1."""
    _assert_loopback(host)
    if (end_port - start_port) > 50:
        raise ValueError("Bounded port scan limited to at most 50 ports.")

    open_ports = 0
    closed_ports = 0
    for port in range(start_port, end_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.15)
            if s.connect_ex((host, port)) == 0:
                open_ports += 1
            else:
                closed_ports += 1
        time.sleep(delay_s)

    return {"ports_scanned": end_port - start_port + 1, "open": open_ports, "closed": closed_ports}


def build_labeled_e2e_pcap(pcap_path: Path) -> list[dict[str, str]]:
    """
    Create a deterministic labeled PCAP containing BENIGN HTTP/UDP flows and
    PortScan probe flows for end-to-end ground-truth verification.
    """
    pkts = []
    ground_truth: list[dict[str, str]] = []
    base_ts = 1700000100.0

    # 1. 4 BENIGN bidirectional TCP/HTTP flows
    for idx in range(4):
        sport = 51000 + idx
        t = base_ts + idx * 0.5
        p1 = Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / TCP(sport=sport, dport=18080, flags="S", window=64240)
        p1.time = t
        p2 = Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / TCP(sport=18080, dport=sport, flags="SA", window=65535)
        p2.time = t + 0.005
        p3 = Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / TCP(sport=sport, dport=18080, flags="PA", window=64240) / Raw(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        p3.time = t + 0.015
        p4 = Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / TCP(sport=18080, dport=sport, flags="PA", window=65535) / Raw(b"HTTP/1.1 200 OK\r\nContent-Length: 42\r\n\r\n{}")
        p4.time = t + 0.025
        p5 = Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / TCP(sport=sport, dport=18080, flags="FA", window=64240)
        p5.time = t + 0.040
        pkts.extend([p1, p2, p3, p4, p5])
        ground_truth.append({"flow": f"127.0.0.1:{sport}->127.0.0.1:18080", "expected": "BENIGN"})

    # 2. 4 PortScan SYN + RST-ACK flows (typical Nmap/connect scan signature)
    for idx in range(4):
        sport = 52000 + idx
        dport = 18090 + idx
        t = base_ts + 5.0 + idx * 0.05
        s1 = Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / TCP(sport=sport, dport=dport, flags="S", window=1024)
        s1.time = t
        s2 = Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / TCP(sport=dport, dport=sport, flags="RA", window=0)
        s2.time = t + 0.001
        pkts.extend([s1, s2])
        ground_truth.append({"flow": f"127.0.0.1:{sport}->127.0.0.1:{dport}", "expected": "PortScan"})

    # 3. 2 BENIGN UDP DNS-style flows
    for idx in range(2):
        sport = 53000 + idx
        t = base_ts + 8.0 + idx * 0.3
        u1 = Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / UDP(sport=sport, dport=5353) / Raw(b"dns-query-payload")
        u1.time = t
        u2 = Ether() / IP(src="127.0.0.1", dst="127.0.0.1") / UDP(sport=5353, dport=sport) / Raw(b"dns-response-payload-ok")
        u2.time = t + 0.012
        pkts.extend([u1, u2])
        ground_truth.append({"flow": f"127.0.0.1:{sport}->127.0.0.1:5353", "expected": "BENIGN"})

    pcap_path.parent.mkdir(parents=True, exist_ok=True)
    wrpcap(str(pcap_path), pkts)
    return ground_truth
