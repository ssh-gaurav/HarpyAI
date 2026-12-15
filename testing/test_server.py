"""
Controlled Local Test Server for HarpyAI E2E Testing.

Binds strictly to 127.0.0.1 (loopback only) so no traffic can ever
reach external networks or unrelated devices.
"""

from __future__ import annotations

import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _QuietHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        body = b'{"status":"ok","service":"harpyai-test-server"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass  # suppress console noise


class LocalTestServer:
    """Runs an HTTP server and a TCP echo server strictly on 127.0.0.1."""

    def __init__(self, http_port: int = 18080, tcp_port: int = 18081) -> None:
        self.host = "127.0.0.1"
        self.http_port = http_port
        self.tcp_port = tcp_port
        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._tcp_sock: socket.socket | None = None
        self._tcp_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def _tcp_loop(self) -> None:
        assert self._tcp_sock is not None
        self._tcp_sock.settimeout(0.25)
        while not self._stop_event.is_set():
            try:
                conn, _ = self._tcp_sock.accept()
                with conn:
                    data = conn.recv(4096)
                    if data:
                        conn.sendall(data)
            except TimeoutError:
                continue
            except OSError:
                break

    def start(self) -> None:
        self._stop_event.clear()
        self._http_server = ThreadingHTTPServer((self.host, self.http_port), _QuietHandler)
        self._http_thread = threading.Thread(
            target=self._http_server.serve_forever, daemon=True
        )
        self._http_thread.start()

        self._tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tcp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._tcp_sock.bind((self.host, self.tcp_port))
        self._tcp_sock.listen(16)
        self._tcp_thread = threading.Thread(target=self._tcp_loop, daemon=True)
        self._tcp_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
        if self._tcp_sock is not None:
            self._tcp_sock.close()
        if self._http_thread is not None:
            self._http_thread.join(timeout=2.0)
        if self._tcp_thread is not None:
            self._tcp_thread.join(timeout=2.0)

    def __enter__(self) -> LocalTestServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
