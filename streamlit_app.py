#!/usr/bin/env python3
"""ArthaSignal — Streamlit Community Cloud & local Live Signal Console.

Maintains full visual and functional parity with output/arthasignal_report.html and
serve_engine.py while running thread-safe live yfinance refreshes.
"""
from __future__ import annotations

import html as _html
import threading
import time
from concurrent.futures import Future
from datetime import timedelta
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

import run_pipeline

PROJECT_DIR = Path(__file__).resolve().parent
_SCAN_LOCK = threading.Lock()
_FLIGHT_LOCK = threading.Lock()
_INFLIGHT_FUTURE: Future | None = None
_LAST_SHARED_SCAN_TS: float = 0.0

st.set_page_config(
    page_title="ArthaSignal — Agentic Quantitative & Regime-Gated Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      header[data-testid="stHeader"] { background: transparent; height: 2rem; }
      .stApp { background-color: #020617; color: #f1f5f9; }
      .block-container {
        max-width: 1280px;
        padding-top: 0.75rem;
        padding-bottom: 0.5rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
      }
      @keyframes pulseDot {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.45); opacity: 0.55; }
      }
      .pulse-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 9999px;
        background: #34d399;
        animation: pulseDot 1.8s infinite ease-in-out;
      }
      /* Kill hidden anchor element height & gaps */
      div[data-testid="stElementContainer"]:has(.refresh-bar-anchor),
      div[data-testid="stElementContainer"]:has(.replay-btn-anchor),
      div[data-testid="stElementContainer"]:has(.apply-btn-anchor),
      div[data-testid="stElementContainer"]:has(.refresh-btn-anchor),
      .element-container:has(.refresh-bar-anchor),
      .element-container:has(.replay-btn-anchor),
      .element-container:has(.apply-btn-anchor),
      .element-container:has(.refresh-btn-anchor) {
        display: none !important;
        margin: 0 !important;
        padding: 0 !important;
        height: 0 !important;
      }
      /* Uniform 24px gap matching Tailwind space-y-6 */
      section.main div[data-testid="stVerticalBlock"],
      div[data-testid="stMainBlockContainer"] div[data-testid="stVerticalBlock"] {
        gap: 1.25rem !important;
      }
      /* Header row bottom border & zero stray bottom margin on markdown blocks */
      div[data-testid="stHorizontalBlock"]:has(.replay-btn-anchor) {
        border-bottom: 1px solid #1e293b;
        padding-bottom: 1.25rem;
        margin-bottom: 0 !important;
      }
      div[data-testid="stHorizontalBlock"]:has(.replay-btn-anchor) div[data-testid="stMarkdownContainer"] p:last-child {
        margin-bottom: 0 !important;
      }
      /* Header Replay button (indigo, right-aligned above Market Regime badge) */
      div[data-testid="stColumn"]:has(.replay-btn-anchor) div[data-testid="stVerticalBlock"] {
        gap: 0.65rem !important;
        align-items: flex-end !important;
      }
      div[data-testid="stColumn"]:has(.replay-btn-anchor) div[data-testid="stButton"] {
        width: auto !important;
        display: flex !important;
        justify-content: flex-end !important;
      }
      div[data-testid="stColumn"]:has(.replay-btn-anchor) button {
        background-color: #4f46e5 !important;
        border: 1px solid #4f46e5 !important;
        color: #ffffff !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        border-radius: 0.5rem !important;
        padding: 0 0.85rem !important;
        height: 2.15rem !important;
        min-height: 2.15rem !important;
        line-height: 1 !important;
        display: inline-flex !important;
        align-items: center !important;
        white-space: nowrap !important;
        width: auto !important;
      }
      div[data-testid="stColumn"]:has(.replay-btn-anchor) button:hover {
        background-color: #6366f1 !important;
        border-color: #6366f1 !important;
      }
      /* Compact Data Refresh bar matching report header card */
      div[data-testid="stVerticalBlockBorderWrapper"]:has(.refresh-bar-anchor),
      div[data-testid="stVerticalBlock"]:has(.refresh-bar-anchor) {
        background: rgba(15, 23, 42, 0.8) !important;
        border: 1px solid #1e293b !important;
        border-radius: 0.75rem !important;
        padding: 0.65rem 1rem !important;
        gap: 0 !important;
        margin: 0 !important;
      }
      div[data-testid="stVerticalBlockBorderWrapper"]:has(.refresh-bar-anchor) > div,
      div[data-testid="stVerticalBlockBorderWrapper"]:has(.refresh-bar-anchor) div[data-testid="stVerticalBlock"] {
        gap: 0 !important;
        padding: 0 !important;
      }
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) {
        align-items: center !important;
        gap: 0.55rem !important;
      }
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) > div[data-testid="stColumn"] {
        display: flex !important;
        align-items: center !important;
      }
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stElementContainer"],
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stMarkdownContainer"],
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stMarkdownContainer"] p,
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stRadio"],
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stNumberInput"],
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stSelectbox"],
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stButton"] {
        margin: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
      }
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stRadio"] > div {
        min-height: 2.25rem !important;
        display: flex !important;
        align-items: center !important;
      }
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stNumberInput"] > div,
      div[data-testid="stHorizontalBlock"]:has(.refresh-btn-anchor) div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
        min-height: 2.25rem !important;
        height: 2.25rem !important;
      }
      /* Apply button (slate, matching serve_engine.py) */
      div[data-testid="stColumn"]:has(.apply-btn-anchor) button {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        color: #e2e8f0 !important;
        font-size: 0.75rem !important;
        font-weight: 500 !important;
        border-radius: 0.5rem !important;
        padding: 0 0.75rem !important;
        height: 2.25rem !important;
        min-height: 2.25rem !important;
        line-height: 1 !important;
        white-space: nowrap !important;
      }
      div[data-testid="stColumn"]:has(.apply-btn-anchor) button:hover {
        background-color: #334155 !important;
        border-color: #475569 !important;
        color: #ffffff !important;
      }
      /* Refresh Now button (emerald) */
      div[data-testid="stColumn"]:has(.refresh-btn-anchor) button {
        background-color: #059669 !important;
        border: 1px solid #059669 !important;
        color: #ffffff !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        border-radius: 0.5rem !important;
        padding: 0 0.9rem !important;
        height: 2.25rem !important;
        min-height: 2.25rem !important;
        line-height: 1 !important;
        white-space: nowrap !important;
      }
      div[data-testid="stColumn"]:has(.refresh-btn-anchor) button:hover {
        background-color: #10b981 !important;
        border-color: #10b981 !important;
      }
      iframe[title="st.iframe"],
      iframe[title="streamlit.components.v1.html"] {
        border: none !important;
        width: 100% !important;
        display: block !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=180, show_spinner=False)
def run_cached_scan() -> dict:
    """Thread-safe scan cached for 180s so concurrent sessions share fresh results."""
    with _SCAN_LOCK:
        return run_pipeline.generate_report()


def get_initial_payload() -> dict:
    """Run an initial live scan on first visit."""
    global _LAST_SHARED_SCAN_TS
    if "payload" not in st.session_state:
        with st.spinner("Fetching live NIFTY 50 factor & regime data via yfinance..."):
            st.session_state["payload"] = run_cached_scan()
            now_ts = time.time()
            st.session_state["last_scan_ts"] = now_ts
            _LAST_SHARED_SCAN_TS = max(_LAST_SHARED_SCAN_TS, now_ts)
    if "replay_nonce" not in st.session_state:
        st.session_state["replay_nonce"] = 0
    return st.session_state["payload"]


def refresh_payload(force: bool = True, min_fresh_secs: float = 15.0) -> dict:
    """Single-flight coalesced refresh: concurrent sessions share one in-flight scan."""
    global _INFLIGHT_FUTURE, _LAST_SHARED_SCAN_TS
    if not force and (time.time() - _LAST_SHARED_SCAN_TS) < min_fresh_secs:
        data = run_cached_scan()
        st.session_state["payload"] = data
        st.session_state["last_scan_ts"] = time.time()
        return data

    leader = False
    with _FLIGHT_LOCK:
        if _INFLIGHT_FUTURE is None or _INFLIGHT_FUTURE.done():
            _INFLIGHT_FUTURE = Future()
            leader = True
        fut = _INFLIGHT_FUTURE

    if leader:
        try:
            run_cached_scan.clear()
            data = run_cached_scan()
            _LAST_SHARED_SCAN_TS = time.time()
            fut.set_result(data)
        except Exception as exc:
            fut.set_exception(exc)
            raise
        finally:
            with _FLIGHT_LOCK:
                if _INFLIGHT_FUTURE is fut:
                    _INFLIGHT_FUTURE = None
    else:
        data = fut.result()

    st.session_state["payload"] = data
    st.session_state["last_scan_ts"] = time.time()
    return data


def render_top_header(payload: dict) -> None:
    """Render the top header matching output/arthasignal_report.html fonts, sizes, and actions."""
    regime_label = str(payload.get("regime_label", "confirmed")).upper()
    vix = payload.get("india_vix")
    vix_text = f" · VIX {vix}" if vix is not None else ""
    badge_styles = {
        "CONFIRMED": "background:rgba(16,185,129,0.15); border:1px solid rgba(16,185,129,0.4); color:#6ee7b7;",
        "PRESSURE": "background:rgba(245,158,11,0.15); border:1px solid rgba(245,158,11,0.4); color:#fcd34d;",
        "RALLY": "background:rgba(14,165,233,0.15); border:1px solid rgba(14,165,233,0.4); color:#7dd3fc;",
        "CORRECTION": "background:rgba(244,63,94,0.15); border:1px solid rgba(244,63,94,0.4); color:#fda4af;",
    }.get(regime_label, "background:rgba(16,185,129,0.15); border:1px solid rgba(16,185,129,0.4); color:#6ee7b7;")

    h_left, h_right = st.columns([6.1, 2.2], vertical_alignment="bottom")
    with h_left:
        st.markdown(
            f"""
            <div>
              <div role="heading" aria-level="1" style="font-size:1.875rem; line-height:2.25rem; font-weight:700; letter-spacing:-0.025em; margin:0; padding:0; color:#f1f5f9;">
                ArthaSignal — Agentic Quantitative &amp; Regime-Gated Engine
              </div>
              <p style="font-size:0.875rem; line-height:1.25rem; color:#cbd5e1; margin:0.375rem 0 0 0; padding:0;">
                Tool-grounded Agentic AI, regime-conditioned non-stationary time-series inference &amp; cross-sectional factor engine
              </p>
              <p style="font-size:0.75rem; line-height:1; color:#94a3b8; margin:0.75rem 0 0 0; padding:0;">
                As of {_html.escape(str(payload.get('as_of', '—')))} · Benchmark: NIFTY ({_html.escape(str(payload.get('bench_rating', '—')))} RS) · Generated {_html.escape(str(payload.get('generated_at_ist', '—')))}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_right:
        st.markdown('<span class="replay-btn-anchor"></span>', unsafe_allow_html=True)
        if st.button("Replay Scan Animation", key="replay_header_btn"):
            st.session_state["replay_nonce"] = st.session_state.get("replay_nonce", 0) + 1
        st.markdown(
            f"<div style='text-align:right; width:100%; margin:0; padding:0; line-height:1;'>"
            f"<span style='{badge_styles} box-sizing:border-box; height:2.15rem; padding:0 0.75rem; border-radius:0.5rem; font-size:0.75rem; line-height:1; font-weight:600; display:inline-flex; align-items:center; white-space:nowrap;'>"
            f"Market Regime: {_html.escape(regime_label)}{_html.escape(vix_text)}</span></div>",
            unsafe_allow_html=True,
        )


def _compute_interval_seconds(val: int | float, unit: str) -> int:
    """Convert UI interval value + unit into seconds (enforcing 15s floor)."""
    raw = int(val)
    return max(15, raw * 60) if unit == "minutes" else max(15, raw)


def main() -> None:
    get_initial_payload()
    if "applied_secs" not in st.session_state:
        st.session_state["applied_secs"] = 900
    if "refresh_mode_radio" not in st.session_state:
        st.session_state["refresh_mode_radio"] = "Auto"
    if st.session_state.pop("_pending_auto_mode", False):
        st.session_state["refresh_mode_radio"] = "Auto"

    render_top_header(st.session_state["payload"])

    # Compact single-row Data Refresh Bar aligned with serve_engine.py
    with st.container(border=True):
        st.markdown('<span class="refresh-bar-anchor"></span>', unsafe_allow_html=True)
        lbl_col, mode_col, ev_lbl, int_col, unit_col, apply_col, status_col, btn_col = st.columns(
            [0.82, 1.12, 0.34, 0.56, 0.88, 0.58, 3.18, 0.96],
            vertical_alignment="center",
        )
        with lbl_col:
            st.markdown(
                "<div style='height:2.25rem; display:flex; align-items:center; font-size:0.75rem; font-weight:600; letter-spacing:0.05em; color:#94a3b8; text-transform:uppercase; white-space:nowrap; line-height:1;'>DATA REFRESH:</div>",
                unsafe_allow_html=True,
            )
        with mode_col:
            mode = st.radio(
                "Mode",
                ["Manual", "Auto"],
                horizontal=True,
                key="refresh_mode_radio",
                label_visibility="collapsed",
            )
        with ev_lbl:
            st.markdown(
                "<div style='height:2.25rem; display:flex; align-items:center; font-size:0.75rem; color:#94a3b8; line-height:1;'>Every</div>",
                unsafe_allow_html=True,
            )
        with int_col:
            interval_val = st.number_input(
                "Interval",
                min_value=1,
                max_value=1440,
                value=15,
                step=1,
                key="interval_value_input",
                label_visibility="collapsed",
            )
        with unit_col:
            interval_unit = st.selectbox(
                "Unit",
                ["minutes", "seconds (min 15s)"],
                index=0,
                key="interval_unit_select",
                label_visibility="collapsed",
            )
        with apply_col:
            st.markdown('<span class="apply-btn-anchor"></span>', unsafe_allow_html=True)
            if st.button("Apply", key="apply_interval_btn", use_container_width=True):
                st.session_state["applied_secs"] = _compute_interval_seconds(interval_val, interval_unit)
                st.session_state["_pending_auto_mode"] = True
                st.rerun()

        secs = int(st.session_state["applied_secs"])
        interval_label = f"{secs // 60}m" if secs % 60 == 0 and secs >= 60 else f"{secs}s"
        status_text = (
            f"Auto Live Scan every {interval_label} · Last Scan: {st.session_state['payload'].get('generated_at_ist', '—')}"
            if mode == "Auto"
            else f"Manual mode · Last Scan: {st.session_state['payload'].get('generated_at_ist', '—')}"
        )
        with status_col:
            st.markdown(
                f"<div style='width:100%; max-width:100%; overflow:hidden; text-overflow:ellipsis; height:2.25rem; line-height:2.25rem; text-align:right; font-family:ui-monospace,monospace; font-size:0.72rem; color:#cbd5e1; white-space:nowrap;'>{_html.escape(status_text)}</div>",
                unsafe_allow_html=True,
            )
        with btn_col:
            st.markdown('<span class="refresh-btn-anchor"></span>', unsafe_allow_html=True)
            if st.button("Refresh Now", type="primary", use_container_width=True):
                with st.spinner("Fetching live yfinance quotes & rescanning..."):
                    refresh_payload()
                st.rerun()

    run_every = timedelta(seconds=secs) if mode == "Auto" else None

    @st.fragment(run_every=run_every)
    def live_section() -> None:
        if mode == "Auto" and (time.time() - st.session_state.get("last_scan_ts", 0)) >= max(15, secs - 1):
            refresh_payload(force=False, min_fresh_secs=min(15.0, float(secs) * 0.5))

        html = run_pipeline.build_report_html(
            st.session_state["payload"],
            live_server=False,
            embed_streamlit=True,
        )
        nonce = st.session_state.get("replay_nonce", 0)
        html = html.replace("</body>", f"<!-- replay:{nonce} -->\n</body>")
        if hasattr(st, "iframe"):
            st.iframe(html, width="stretch", height="content")
        else:
            components.html(html, height=3840, scrolling=False)

    live_section()


if __name__ == "__main__":
    main()
