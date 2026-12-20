#!/usr/bin/env python3
"""ArthaSignal — Async ASGI Live Inference Server (Starlette + Uvicorn, port 8765).

Serves the Interactive Quantitative Report on http://127.0.0.1:8765 using an async
ASGI event loop with single-flight request coalescing and thread-pool offloading:
  - GET  /            -> Interactive Quantitative Report HTML
  - GET  /api/data    -> Latest cached momentum report JSON
  - POST /api/refresh -> Single-flight coalesced refresh across concurrent callers
  - GET  /healthz     -> Async health check endpoint
"""
from __future__ import annotations

import argparse
import asyncio
import json
import socket
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

import run_pipeline

PROJECT_DIR = Path(__file__).resolve().parent
REPORT_PATH = PROJECT_DIR / "output" / "momentum_report.json"
NO_STORE_HEADERS = {"Cache-Control": "no-store"}
REFRESH_COOLDOWN_SECS = 15.0

_STATE_LOCK = threading.Lock()
_LATEST_PAYLOAD: dict | None = None
_LATEST_MTIME_NS: int | None = None
_CACHED_HTML: str | None = None
_CACHED_HTML_MTIME_NS: int | None = None
_LAST_REFRESH_MONO: float = 0.0

_FLIGHT_LOCK: asyncio.Lock | None = None
_INFLIGHT_TASK: asyncio.Task[dict] | None = None
_REFRESH_ON_START = False


def _get_flight_lock() -> asyncio.Lock:
    """Lazily bind the single-flight asyncio.Lock to the active event loop."""
    global _FLIGHT_LOCK
    if _FLIGHT_LOCK is None:
        _FLIGHT_LOCK = asyncio.Lock()
    return _FLIGHT_LOCK


def _reset_async_state() -> None:
    """Reset event-loop-bound state (used when starting a fresh loop or test suite)."""
    global _FLIGHT_LOCK, _INFLIGHT_TASK, _LAST_REFRESH_MONO
    _FLIGHT_LOCK = None
    _INFLIGHT_TASK = None
    _LAST_REFRESH_MONO = 0.0


def _load_or_build_initial(refresh_on_start: bool) -> dict:
    """Load cached momentum_report.json on startup or run a fresh scan if missing."""
    global _LATEST_PAYLOAD, _LATEST_MTIME_NS, _CACHED_HTML, _CACHED_HTML_MTIME_NS
    if not refresh_on_start and REPORT_PATH.exists():
        data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        mtime = REPORT_PATH.stat().st_mtime_ns
    else:
        data = run_pipeline.generate_report()
        mtime = REPORT_PATH.stat().st_mtime_ns if REPORT_PATH.exists() else None
    with _STATE_LOCK:
        _LATEST_PAYLOAD = data
        _LATEST_MTIME_NS = mtime
        _CACHED_HTML = None
        _CACHED_HTML_MTIME_NS = None
    return data


def _get_latest() -> dict:
    """Return latest payload, reloading automatically if momentum_report.json changed on disk."""
    global _LATEST_PAYLOAD, _LATEST_MTIME_NS
    with _STATE_LOCK:
        disk_mtime = REPORT_PATH.stat().st_mtime_ns if REPORT_PATH.exists() else None
        if _LATEST_PAYLOAD is not None and disk_mtime == _LATEST_MTIME_NS:
            return _LATEST_PAYLOAD
    return _load_or_build_initial(refresh_on_start=False)


def _get_latest_html() -> str:
    """Return cached live-server HTML keyed by payload mtime to avoid re-rendering on every GET."""
    global _CACHED_HTML, _CACHED_HTML_MTIME_NS
    payload = _get_latest()
    with _STATE_LOCK:
        if _CACHED_HTML is not None and _CACHED_HTML_MTIME_NS == _LATEST_MTIME_NS:
            return _CACHED_HTML
    html_out = run_pipeline.build_report_html(payload, True, False)
    with _STATE_LOCK:
        _CACHED_HTML = html_out
        _CACHED_HTML_MTIME_NS = _LATEST_MTIME_NS
    return html_out


def _run_refresh_blocking() -> dict:
    """Run synchronous pipeline in a worker thread and update in-memory cache."""
    global _LATEST_PAYLOAD, _LATEST_MTIME_NS, _CACHED_HTML, _CACHED_HTML_MTIME_NS, _LAST_REFRESH_MONO
    data = run_pipeline.generate_report()
    mtime = REPORT_PATH.stat().st_mtime_ns if REPORT_PATH.exists() else None
    with _STATE_LOCK:
        _LATEST_PAYLOAD = data
        _LATEST_MTIME_NS = mtime
        _CACHED_HTML = None
        _CACHED_HTML_MTIME_NS = None
        _LAST_REFRESH_MONO = time.monotonic()
    return data


async def _refresh_single_flight(cooldown_secs: float = 0.0) -> dict:
    """Coalesce concurrent /api/refresh requests into a single in-flight pipeline execution."""
    global _INFLIGHT_TASK
    if cooldown_secs > 0:
        with _STATE_LOCK:
            if _LATEST_PAYLOAD is not None and _LAST_REFRESH_MONO > 0 and (time.monotonic() - _LAST_REFRESH_MONO) < cooldown_secs:
                return _LATEST_PAYLOAD

    lock = _get_flight_lock()
    async with lock:
        if _INFLIGHT_TASK is None or _INFLIGHT_TASK.done():
            _INFLIGHT_TASK = asyncio.create_task(asyncio.to_thread(_run_refresh_blocking))
        task = _INFLIGHT_TASK

    try:
        return await asyncio.shield(task)
    finally:
        if task.done():
            async with lock:
                if _INFLIGHT_TASK is task:
                    _INFLIGHT_TASK = None


@asynccontextmanager
async def lifespan(_app: Starlette):
    """Warm up cached payload before accepting requests and reset loop-bound state on shutdown."""
    _reset_async_state()
    await asyncio.to_thread(_load_or_build_initial, _REFRESH_ON_START)
    try:
        yield
    finally:
        _reset_async_state()


async def home_page(_request: Request) -> HTMLResponse:
    html = await asyncio.to_thread(_get_latest_html)
    return HTMLResponse(html, headers=NO_STORE_HEADERS)


async def api_data(_request: Request) -> JSONResponse:
    payload = await asyncio.to_thread(_get_latest)
    return JSONResponse({"ok": True, "data": payload}, headers=NO_STORE_HEADERS)


async def api_refresh(_request: Request) -> JSONResponse:
    try:
        data = await _refresh_single_flight(cooldown_secs=REFRESH_COOLDOWN_SECS)
        return JSONResponse({"ok": True, "data": data}, headers=NO_STORE_HEADERS)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500, headers=NO_STORE_HEADERS)


async def healthz(_request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "mode": "async-asgi"}, headers=NO_STORE_HEADERS)


app = Starlette(
    debug=False,
    routes=[
        Route("/", home_page, methods=["GET"]),
        Route("/index.html", home_page, methods=["GET"]),
        Route("/arthasignal_report.html", home_page, methods=["GET"]),
        Route("/api/data", api_data, methods=["GET"]),
        Route("/api/refresh", api_refresh, methods=["POST"]),
        Route("/healthz", healthz, methods=["GET"]),
    ],
    lifespan=lifespan,
)


def _check_port_available(host: str, port: int) -> None:
    """Verify target host/port is free before launching Uvicorn."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, port))


def main() -> int:
    global _REFRESH_ON_START
    parser = argparse.ArgumentParser(description="ArthaSignal Async ASGI Live Inference Server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically.")
    parser.add_argument("--refresh-on-start", action="store_true", help="Run a fresh scan before starting server.")
    args = parser.parse_args()

    _REFRESH_ON_START = bool(args.refresh_on_start)

    try:
        _check_port_available(args.host, args.port)
    except OSError as exc:
        print(f"Port {args.port} is already in use ({exc}). Stop the existing server before starting a new one.")
        return 1

    url = f"http://{args.host}:{args.port}/"
    print(f"ArthaSignal Async Live Inference Server running at {url} (Press Ctrl+C to stop)")

    if not args.no_open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
