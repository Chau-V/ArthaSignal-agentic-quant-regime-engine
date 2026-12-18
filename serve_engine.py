#!/usr/bin/env python3
"""ArthaSignal — Tier-1 Live Inference Server (port 8765).

Serves the Interactive Quantitative Report on http://127.0.0.1:8765 using stdlib
ThreadingHTTPServer + threading.Lock() and exposes structured JSON contracts:
  - GET  /            -> Interactive Quantitative Report HTML
  - GET  /api/data    -> Latest cached momentum report JSON
  - POST /api/refresh -> Re-fetches yfinance quotes, re-runs kernels, returns JSON
  - GET  /healthz     -> Health check endpoint
"""
from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import run_pipeline

PROJECT_DIR = Path(__file__).resolve().parent
REPORT_PATH = PROJECT_DIR / "output" / "momentum_report.json"

_STATE_LOCK = threading.Lock()
_REFRESH_LOCK = threading.Lock()
_LATEST_PAYLOAD: dict | None = None
_LATEST_MTIME_NS: int | None = None


def _load_or_build_initial(refresh_on_start: bool) -> dict:
    """Load cached momentum_report.json on startup or run a fresh scan if missing."""
    global _LATEST_PAYLOAD, _LATEST_MTIME_NS
    if not refresh_on_start and REPORT_PATH.exists():
        data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        mtime = REPORT_PATH.stat().st_mtime_ns
    else:
        data = run_pipeline.generate_report()
        mtime = REPORT_PATH.stat().st_mtime_ns if REPORT_PATH.exists() else None
    with _STATE_LOCK:
        _LATEST_PAYLOAD = data
        _LATEST_MTIME_NS = mtime
    return data


def _get_latest() -> dict:
    """Return latest payload, reloading automatically if momentum_report.json changed on disk."""
    global _LATEST_PAYLOAD, _LATEST_MTIME_NS
    with _STATE_LOCK:
        disk_mtime = REPORT_PATH.stat().st_mtime_ns if REPORT_PATH.exists() else None
        if _LATEST_PAYLOAD is not None and disk_mtime == _LATEST_MTIME_NS:
            return _LATEST_PAYLOAD
    return _load_or_build_initial(refresh_on_start=False)


def _refresh_now() -> dict:
    """Thread-safe refresh: fetches fresh yfinance data and updates cached payload."""
    global _LATEST_PAYLOAD, _LATEST_MTIME_NS
    with _REFRESH_LOCK:
        data = run_pipeline.generate_report()
        mtime = REPORT_PATH.stat().st_mtime_ns if REPORT_PATH.exists() else None
        with _STATE_LOCK:
            _LATEST_PAYLOAD = data
            _LATEST_MTIME_NS = mtime
        return data


class EngineHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving Interactive Quantitative Report HTML and JSON refresh endpoints."""

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/arthasignal_report.html"):
            html = run_pipeline.build_report_html(_get_latest(), live_server=True).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html)
            return
        if path == "/api/data":
            self._send_json(HTTPStatus.OK, {"ok": True, "data": _get_latest()})
            return
        if path == "/healthz":
            self._send_json(HTTPStatus.OK, {"ok": True})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/refresh":
            try:
                data = _refresh_now()
                self._send_json(HTTPStatus.OK, {"ok": True, "data": data})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        print(f"[{self.log_date_time_string()}] {format % args}")


class ExclusiveHTTPServer(ThreadingHTTPServer):
    """Prevent duplicate listeners on the same Windows port."""

    allow_reuse_address = False


def main() -> int:
    parser = argparse.ArgumentParser(description="ArthaSignal Live Inference Server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically.")
    parser.add_argument("--refresh-on-start", action="store_true", help="Run a fresh scan before starting server.")
    args = parser.parse_args()

    _load_or_build_initial(refresh_on_start=args.refresh_on_start)

    try:
        server = ExclusiveHTTPServer((args.host, args.port), EngineHandler)
    except OSError as exc:
        print(f"Port {args.port} is already in use ({exc}). Stop the existing server before starting a new one.")
        return 1
    url = f"http://{args.host}:{args.port}/"
    print(f"ArthaSignal Live Inference Server running at {url} (Press Ctrl+C to stop)")

    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ArthaSignal Live Inference Server...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
