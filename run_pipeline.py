#!/usr/bin/env python3
"""ArthaSignal — Tier-1 Deterministic Quantitative Pipeline & Report Builder.

Fetches NSE OHLCV market data via yfinance and orchestrates deterministic domain
kernels (`regime.py`, `momentum.py`, `ta.py`) from the Tier-2 modular skill library
(`.agents/skills/`) over structured `--json` contracts.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))

PROJECT_DIR = Path(__file__).resolve().parent
SKILLS_DIR = PROJECT_DIR / ".agents" / "skills"
DATA_DIR = PROJECT_DIR / "data"
NIFTY_DIR = DATA_DIR / "nifty50"
OUTPUT_DIR = PROJECT_DIR / "output"
REPORT_HTML_PATH = OUTPUT_DIR / "arthasignal_report.html"

MOMENTUM_SCRIPT = SKILLS_DIR / "momentum-scanner" / "scripts" / "momentum.py"
REGIME_SCRIPT = SKILLS_DIR / "market-regime" / "scripts" / "regime.py"
TA_SCRIPT = SKILLS_DIR / "technical-analysis" / "scripts" / "ta.py"

_PIPELINE_LOCK = threading.Lock()
_TA_MOD_LOCK = threading.Lock()
_TA_MODULE = None
_MAD_NORMAL_CONSISTENCY = 0.6744897501960817  # Phi^-1(0.75) for Gaussian-scaled MAD z-scores


def causal_mad_zscore(values: list[float], window: int = 60, min_obs: int = 20) -> float | None:
    """Compute strictly causal MAD z-score of values[-1] vs. prior values[-1-window:-1].

    Excludes the current observation from median/MAD estimation (zero look-ahead).
    Returns 0.0 when MAD is zero and current value equals median; None if undefined.
    """
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(clean) < min_obs + 1:
        return None
    curr = clean[-1]
    ref = clean[-(window + 1):-1]
    med = statistics.median(ref)
    mad = statistics.median(abs(x - med) for x in ref)
    if mad <= 1e-12:
        return 0.0 if abs(curr - med) <= 1e-12 else None
    return _MAD_NORMAL_CONSISTENCY * (curr - med) / mad


def classify_shock_flag(ret_mad_z: float | None, vol_mad_z: float | None) -> str | None:
    """Classify latest bar shock intensity from causal return & log-volume MAD z-scores."""
    if ret_mad_z is None and vol_mad_z is None:
        return None
    r_abs = abs(ret_mad_z) if ret_mad_z is not None else 0.0
    v_pos = vol_mad_z if (vol_mad_z is not None and vol_mad_z > 0) else 0.0
    peak = max(r_abs, v_pos)
    if peak >= 3.5:
        return "EXTREME"
    if peak >= 2.5:
        return "ELEVATED"
    return "NORMAL"


def _is_nse_intraday_partial_bar(session_date: str, now_ist: datetime | None = None) -> bool:
    """True when session_date is today (IST) on a weekday during live NSE market hours."""
    now = now_ist or datetime.now(IST)
    if now.weekday() >= 5 or session_date != now.strftime("%Y-%m-%d"):
        return False
    mins = now.hour * 60 + now.minute
    return (9 * 60 + 15) <= mins < (15 * 60 + 35)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via a same-directory temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=path.suffix,
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame CSV atomically so concurrent readers never observe partial files."""
    _atomic_write_text(path, df.to_csv(index=False))


def _load_ta_module():
    """Load technical-analysis/scripts/ta.py once in-process (thread-safe)."""
    global _TA_MODULE
    if _TA_MODULE is not None:
        return _TA_MODULE
    with _TA_MOD_LOCK:
        if _TA_MODULE is not None:
            return _TA_MODULE
        spec = importlib.util.spec_from_file_location("arthasignal_ta_kernel", TA_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TA_MODULE = mod
        return mod

# Current NIFTY 50 constituents (NSE symbols) mapped to sector groups
NIFTY50_SECTORS = {
    "ADANIENT": "Metals & Diversified",
    "ADANIPORTS": "Infrastructure",
    "APOLLOHOSP": "Healthcare",
    "ASIANPAINT": "Consumer Durables",
    "AXISBANK": "Banking & Finance",
    "BAJAJ-AUTO": "Automobile",
    "BAJFINANCE": "Banking & Finance",
    "BAJAJFINSV": "Banking & Finance",
    "BEL": "Defence & Capital Goods",
    "BHARTIARTL": "Telecom",
    "BSE": "Capital Markets",
    "CIPLA": "Healthcare",
    "COALINDIA": "Energy & Mining",
    "DRREDDY": "Healthcare",
    "EICHERMOT": "Automobile",
    "ETERNAL": "Consumer Services",
    "GRASIM": "Cement & Materials",
    "HCLTECH": "IT Services",
    "HDFCBANK": "Banking & Finance",
    "HDFCLIFE": "Insurance",
    "HINDALCO": "Metals & Mining",
    "HINDUNILVR": "FMCG",
    "ICICIBANK": "Banking & Finance",
    "INDIGO": "Aviation",
    "INFY": "IT Services",
    "ITC": "FMCG",
    "JIOFIN": "Banking & Finance",
    "JSWSTEEL": "Metals & Mining",
    "KOTAKBANK": "Banking & Finance",
    "LT": "Infrastructure",
    "M&M": "Automobile",
    "MARUTI": "Automobile",
    "MAXHEALTH": "Healthcare",
    "NESTLEIND": "FMCG",
    "NTPC": "Power & Utilities",
    "ONGC": "Oil & Gas",
    "POWERGRID": "Power & Utilities",
    "RELIANCE": "Energy & Conglomerate",
    "SBILIFE": "Insurance",
    "SBIN": "Banking & Finance",
    "SHRIRAMFIN": "Banking & Finance",
    "SUNPHARMA": "Healthcare",
    "TATACONSUM": "FMCG",
    "TATASTEEL": "Metals & Mining",
    "TCS": "IT Services",
    "TECHM": "IT Services",
    "TITAN": "Consumer Durables",
    "TMPV": "Automobile",
    "TRENT": "Retail",
    "ULTRACEMCO": "Cement & Materials",
}


def _save_ohlcv_csv(df: pd.DataFrame, out_path: Path) -> bool:
    """Normalize a yfinance OHLCV DataFrame and write Date,Open,High,Low,Close,Volume CSV."""
    if df is None or df.empty:
        return False
    clean = df.copy()
    if isinstance(clean.columns, pd.MultiIndex):
        clean.columns = clean.columns.get_level_values(0)
    cols_needed = ["Open", "High", "Low", "Close", "Volume"]
    for col in cols_needed:
        if col not in clean.columns:
            return False
    clean = clean[cols_needed].dropna(subset=["Open", "High", "Low", "Close"])
    if len(clean) < 10:
        return False
    clean = clean.reset_index()
    date_col = clean.columns[0]
    clean["Date"] = pd.to_datetime(clean[date_col]).dt.strftime("%Y-%m-%d")
    clean = clean[["Date", "Open", "High", "Low", "Close", "Volume"]]
    clean["Volume"] = clean["Volume"].fillna(0).astype(float)
    _atomic_write_csv(clean, out_path)
    return True


def fetch_nifty50_data(period: str = "2y") -> dict:
    """Batch-download NIFTY 50 stocks, NIFTY benchmark (^NSEI), and India VIX (^INDIAVIX)."""
    NIFTY_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    symbols = sorted(NIFTY50_SECTORS.keys())
    yf_tickers = [f"{sym}.NS" for sym in symbols]

    print(f"Downloading {len(yf_tickers)} NIFTY 50 stocks ({period}) via yfinance...")
    raw = yf.download(
        tickers=yf_tickers,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    saved, failed = [], []
    for sym, ticker in zip(symbols, yf_tickers):
        try:
            sub = raw[ticker] if len(yf_tickers) > 1 else raw
            if _save_ohlcv_csv(sub, NIFTY_DIR / f"{sym}.csv"):
                saved.append(sym)
            else:
                failed.append(sym)
        except Exception:
            failed.append(sym)

    # Benchmark: NIFTY 50 (^NSEI)
    nifty_df = yf.download("^NSEI", period=period, interval="1d", auto_adjust=False, progress=False)
    nifty_ok = _save_ohlcv_csv(nifty_df, DATA_DIR / "NIFTY.csv")

    nifty_index = None
    nifty_as_of = None
    if nifty_ok:
        try:
            ncsv = pd.read_csv(DATA_DIR / "NIFTY.csv")
            last_row = ncsv.iloc[-1]
            prev_row = ncsv.iloc[-2] if len(ncsv) >= 2 else last_row
            prev_close = float(prev_row["Close"])
            eod_open = float(last_row["Open"])
            eod_high = float(last_row["High"])
            eod_low = float(last_row["Low"])
            eod_close = float(last_row["Close"])
            session_date = str(last_row["Date"])
            nifty_as_of = session_date

            # Keep primary OHLC aligned with data/NIFTY.csv used by regime.py & momentum.py
            live_open, live_high, live_low, live_px = eod_open, eod_high, eod_low, eod_close
            quote_time_ist = f"{session_date} EOD"
            open_time_ist = session_date
            high_time_ist = session_date
            low_time_ist = session_date
            has_intraday_override = False
            try:
                fi = yf.Ticker("^NSEI").fast_info
                if fi.get("lastPrice"):
                    live_px = float(fi["lastPrice"])
                    has_intraday_override = has_intraday_override or (abs(live_px - eod_close) > 0.05)
                if fi.get("open"):
                    live_open = float(fi["open"])
                if fi.get("dayHigh"):
                    live_high = float(fi["dayHigh"])
                if fi.get("dayLow"):
                    live_low = float(fi["dayLow"])
            except Exception:
                pass
            try:
                intra = yf.download("^NSEI", period="5d", interval="1m", auto_adjust=False, progress=False)
                if not intra.empty:
                    if isinstance(intra.columns, pd.MultiIndex):
                        intra.columns = intra.columns.get_level_values(0)
                    idx = intra.index
                    if idx.tz is None:
                        idx = idx.tz_localize("UTC")
                    intra = intra.copy()
                    intra.index = idx.tz_convert(IST)
                    today_intra = intra[intra.index.strftime("%Y-%m-%d") == session_date]
                    if not today_intra.empty:
                        quote_time_ist = today_intra.index[-1].strftime("%Y-%m-%d %H:%M IST")
                        open_time_ist = today_intra.index[0].strftime("%H:%M IST")
                        hi_ts = today_intra["High"].idxmax()
                        lo_ts = today_intra["Low"].idxmin()
                        hi_1m = float(today_intra.loc[hi_ts, "High"])
                        lo_1m = float(today_intra.loc[lo_ts, "Low"])
                        if hi_1m >= live_high:
                            live_high = hi_1m
                        high_time_ist = hi_ts.strftime("%H:%M IST")
                        if lo_1m <= live_low:
                            live_low = lo_1m
                        low_time_ist = lo_ts.strftime("%H:%M IST")
                        if float(today_intra["Close"].iloc[-1]) > 0 and live_px == eod_close:
                            live_px = float(today_intra["Close"].iloc[-1])
                            has_intraday_override = has_intraday_override or (abs(live_px - eod_close) > 0.05)
            except Exception:
                pass
            chg = eod_close - prev_close
            chg_pct = (chg / prev_close * 100.0) if prev_close else 0.0
            cutoff_52w = (pd.to_datetime(session_date) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
            w52 = ncsv[ncsv["Date"].astype(str) >= cutoff_52w]
            if w52.empty:
                w52 = ncsv.tail(252)
            hi_52_idx = w52["High"].astype(float).idxmax()
            lo_52_idx = w52["Low"].astype(float).idxmin()
            high_52w = float(w52.loc[hi_52_idx, "High"])
            high_52w_date = str(w52.loc[hi_52_idx, "Date"])
            low_52w = float(w52.loc[lo_52_idx, "Low"])
            low_52w_date = str(w52.loc[lo_52_idx, "Date"])
            intraday_snapshot = None
            if has_intraday_override or abs(live_open - eod_open) > 0.05 or abs(live_high - eod_high) > 0.05 or abs(live_low - eod_low) > 0.05:
                live_chg = live_px - prev_close
                live_chg_pct = (live_chg / prev_close * 100.0) if prev_close else 0.0
                intraday_snapshot = {
                    "quote_time_ist": quote_time_ist,
                    "open": round(live_open, 2),
                    "high": round(live_high, 2),
                    "low": round(live_low, 2),
                    "current": round(live_px, 2),
                    "change": round(live_chg, 2),
                    "change_pct": round(live_chg_pct, 2),
                    "source": "yfinance fast_info + 1m",
                }
            nifty_index = {
                "session_date": session_date,
                "quote_time_ist": f"{session_date} EOD",
                "open_time_ist": open_time_ist,
                "high_time_ist": high_time_ist,
                "low_time_ist": low_time_ist,
                "prev_close_date": str(prev_row["Date"]),
                "prev_close": round(prev_close, 2),
                "open": round(eod_open, 2),
                "high": round(eod_high, 2),
                "low": round(eod_low, 2),
                "high_52w": round(high_52w, 2),
                "high_52w_date": high_52w_date,
                "low_52w": round(low_52w, 2),
                "low_52w_date": low_52w_date,
                "current": round(eod_close, 2),
                "change": round(chg, 2),
                "change_pct": round(chg_pct, 2),
                "intraday_snapshot": intraday_snapshot,
            }
        except Exception:
            nifty_index = None

    # India VIX (^INDIAVIX) latest close for regime context
    vix_close = None
    try:
        vix_df = yf.download("^INDIAVIX", period="1mo", interval="1d", auto_adjust=False, progress=False)
        if not vix_df.empty:
            if isinstance(vix_df.columns, pd.MultiIndex):
                vix_df.columns = vix_df.columns.get_level_values(0)
            vix_close = round(float(vix_df["Close"].dropna().iloc[-1]), 2)
    except Exception:
        vix_close = None

    print(f"Saved {len(saved)}/{len(symbols)} stock CSVs (failed: {failed}). NIFTY benchmark: {nifty_ok}, India VIX: {vix_close}")
    return {
        "saved": saved,
        "failed": failed,
        "nifty_ok": nifty_ok,
        "nifty_as_of": nifty_as_of,
        "nifty_index": nifty_index,
        "vix": vix_close,
    }


def run_skill_json(script: Path, args: list[str], timeout_secs: float = 60.0) -> dict:
    """Execute a modular quantitative skill script with UTF-8 I/O and timeout protection."""
    cmd = [sys.executable, str(script), *args, "--json"]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_secs,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{script.name} timed out after {timeout_secs:g}s") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"{script.name} failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    return json.loads(proc.stdout)


def detect_regime_label(regime_data: dict) -> str:
    """Map regime.py status output to momentum.py --regime choices."""
    regime_obj = regime_data.get("regime")
    if isinstance(regime_obj, dict):
        raw = str(regime_obj.get("label") or "").lower()
    else:
        raw = str(regime_obj or regime_data.get("status") or "").lower()
    if "correction" in raw or "bear" in raw or "defensive" in raw:
        return "correction"
    if "pressure" in raw or "uptrend under" in raw:
        return "pressure"
    if "rally" in raw or "attempt" in raw:
        return "rally"
    return "confirmed"


def _sanitize_rel_path(value: str | None) -> str | None:
    """Normalize any local path reference into a clean project-relative POSIX string."""
    if not value:
        return value
    root_posix = PROJECT_DIR.as_posix().rstrip("/")
    root_win = str(PROJECT_DIR).rstrip("\\/")
    cleaned = value.replace(root_win, "").replace(root_posix, "").replace("\\", "/")
    return cleaned.lstrip("/") if value != cleaned else value.replace("\\", "/")


def _sanitize_watchlist(watchlist: list[dict]) -> list[dict]:
    """Ensure watchlist entries never leak absolute local machine paths."""
    sanitized = []
    for item in watchlist:
        row = dict(item)
        if "source" in row and isinstance(row["source"], str):
            row["source"] = _sanitize_rel_path(row["source"])
        if "handoff" in row and isinstance(row["handoff"], str):
            row["handoff"] = _sanitize_rel_path(row["handoff"])
        sanitized.append(row)
    return sanitized


def _enrich_single_row(row: dict, ta_mod) -> dict:
    """Compute sector, Wilder RSI-14, SMA-50/200 status, turnover, and sparkline for one row."""
    sym = row["symbol"]
    csv_path = NIFTY_DIR / f"{sym}.csv"
    spark = []
    rsi14 = None
    above_sma50 = None
    above_sma200 = None
    last_close = None
    day_chg_pct = None
    ret_mad_z = None
    vol_mad_z = None
    shock_flag = None
    turnover_cr = row.get("liquidity", {}).get("avg_turnover_cr")

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if len(df) >= 2:
            closes = df["Close"].astype(float)
            last_close = round(float(closes.iloc[-1]), 2)
            prev_close = float(closes.iloc[-2])
            day_chg_pct = round(((last_close - prev_close) / prev_close) * 100, 2) if prev_close else None
            spark = [round(float(x), 2) for x in closes.tail(60).tolist()]

            # Causal MAD Z-score on daily returns (excludes latest bar from median/MAD)
            daily_rets = (closes.pct_change() * 100.0).dropna().tolist()
            rz = causal_mad_zscore(daily_rets, window=60, min_obs=20)
            if rz is not None and math.isfinite(rz):
                ret_mad_z = round(float(rz), 2)

            # SMA 50, SMA 200, 20-day avg traded value (₹ crore), & causal log-volume MAD Z-score
            if len(closes) >= 50:
                above_sma50 = bool(closes.iloc[-1] > closes.tail(50).mean())
            if len(closes) >= 200:
                above_sma200 = bool(closes.iloc[-1] > closes.tail(200).mean())
            if "Volume" in df.columns:
                vols = df["Volume"].astype(float).clip(lower=0.0)
                if len(df) >= 20:
                    tv = (closes * vols).tail(20).mean() / 1e7
                    if math.isfinite(float(tv)):
                        turnover_cr = round(float(tv), 1)
                log_vols = [math.log1p(float(v)) for v in vols.tolist()]
                vz = causal_mad_zscore(log_vols, window=60, min_obs=20)
                if vz is not None and math.isfinite(vz):
                    vol_mad_z = round(float(vz), 2)

            shock_flag = classify_shock_flag(ret_mad_z, vol_mad_z)

            # In-process Wilder RSI-14 via ta.py (avoids 50x subprocess startup overhead)
            try:
                rsi_series = ta_mod.rsi(closes.tolist(), 14)
                rsi_val = rsi_series[-1] if rsi_series else None
                if rsi_val is not None and math.isfinite(float(rsi_val)):
                    rsi14 = round(float(rsi_val), 1)
            except Exception:
                rsi14 = None

    return {
        "symbol": sym,
        "sector": NIFTY50_SECTORS.get(sym, "Other"),
        "close": last_close,
        "day_chg_pct": day_chg_pct,
        "rs_rating": row.get("rating"),
        "returns": row.get("returns", {}),
        "from_high_pct": row.get("from_high_pct"),
        "rs_line_state": (row.get("rs_line") or {}).get("state"),
        "rs_new_high": str((row.get("rs_line") or {}).get("state", "")).startswith("new high"),
        "rsi14": rsi14,
        "above_sma50": above_sma50,
        "above_sma200": above_sma200,
        "avg_turnover_cr": turnover_cr,
        "ret_mad_z": ret_mad_z,
        "vol_mad_z": vol_mad_z,
        "shock_flag": shock_flag,
        "sparkline": spark,
    }


def enrich_with_ta(rows: list[dict]) -> list[dict]:
    """Attach sector, RSI-14, SMA-50/200 status, and 60-day sparkline closes in parallel."""
    if not rows:
        return []
    ta_mod = _load_ta_module()
    workers = min(8, len(rows))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda r: _enrich_single_row(r, ta_mod), rows))


def _escape_script_json(raw_json: str) -> str:
    """Prevent premature </script> termination when embedding JSON inside HTML."""
    return raw_json.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def build_report_html(payload: dict, live_server: bool = False, embed_streamlit: bool = False) -> str:
    """Build the standalone, animated Interactive Quantitative Report HTML embedding the scan JSON."""
    data_json = _escape_script_json(json.dumps(payload, ensure_ascii=False))
    live_flag = "true" if live_server else "false"
    embed_flag = "true" if embed_streamlit else "false"
    body_cls = (
        "bg-slate-950 text-slate-100 antialiased selection:bg-indigo-500 selection:text-white"
        if embed_streamlit
        else "bg-slate-950 text-slate-100 min-h-screen antialiased selection:bg-indigo-500 selection:text-white"
    )
    wrap_cls = (
        "w-full px-0 pt-0 pb-2 space-y-6 flow-root"
        if embed_streamlit
        else "max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-6"
    )
    footer_cls = (
        "text-[11px] text-slate-500 flex flex-wrap lg:flex-nowrap justify-between items-center gap-2 pb-2"
        if embed_streamlit
        else "text-xs text-slate-500 flex flex-wrap lg:flex-nowrap justify-between items-center gap-2 pb-6"
    )
    hidden_attr = " hidden" if embed_streamlit else ""
    header_cls = (
        "hidden"
        if embed_streamlit
        else "flex flex-col md:flex-row md:items-stretch md:justify-between gap-4 border-b border-slate-800 pb-5"
    )
    refresh_cls = (
        "hidden"
        if embed_streamlit
        else "bg-slate-900/80 border border-slate-800 rounded-xl p-4 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3"
    )
    header_replay = (
        ""
        if embed_streamlit
        else '<button id="replayBtn" class="h-8 inline-flex items-center px-3.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold transition cursor-pointer">Replay Scan Animation</button>'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ArthaSignal — Agentic Quantitative &amp; Regime-Gated Engine</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @keyframes fadeSlideUp {{
      from {{ opacity: 0; transform: translateY(12px); }}
      to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes pulseDot {{
      0%, 100% {{ transform: scale(1); opacity: 1; }}
      50% {{ transform: scale(1.45); opacity: 0.55; }}
    }}
    @keyframes drawLine {{
      from {{ stroke-dashoffset: 1000; }}
      to {{ stroke-dashoffset: 0; }}
    }}
    .animate-card {{ animation: fadeSlideUp 0.5s ease-out both; }}
    .pulse-dot {{ animation: pulseDot 1.8s infinite ease-in-out; }}
    .spark-path {{ stroke-dasharray: 1000; animation: drawLine 1.1s ease-out forwards; }}
  </style>
</head>
<body class="{body_cls}">
  <div id="appWrap" class="{wrap_cls}">
    <!-- Header -->
    <header{hidden_attr} class="{header_cls}">
      <div class="min-w-0 flex flex-col justify-between">
        <div>
          <h1 class="text-2xl sm:text-3xl font-bold tracking-tight">ArthaSignal — Agentic Quantitative &amp; Regime-Gated Engine</h1>
          <p class="text-sm text-slate-300 mt-1.5">Tool-grounded Agentic AI, regime-conditioned non-stationary time-series inference &amp; cross-sectional factor engine</p>
        </div>
        <p id="metaSubtitle" class="text-xs text-slate-400 mt-3 leading-none"></p>
      </div>
      <div class="flex flex-col justify-between items-start md:items-end gap-2 shrink-0">
        {header_replay}
        <span id="regimeBadge" class="h-8 inline-flex items-center px-3 rounded-lg border text-xs font-semibold whitespace-nowrap"></span>
      </div>
    </header>

    <!-- Live Refresh Controls -->
    <section{hidden_attr} class="{refresh_cls}">
      <div class="flex flex-wrap lg:flex-nowrap items-center gap-2.5 shrink-0">
        <span class="text-xs font-semibold uppercase tracking-wider text-slate-400 whitespace-nowrap">Data Refresh:</span>
        <div class="inline-flex rounded-lg bg-slate-950 border border-slate-700 p-0.5 text-xs shrink-0">
          <button id="modeManualBtn" type="button" class="px-3 py-1.5 rounded-md font-semibold transition cursor-pointer bg-indigo-600 text-white">Manual</button>
          <button id="modeAutoBtn" type="button" class="px-3 py-1.5 rounded-md font-semibold transition cursor-pointer text-slate-300 hover:text-white">Auto</button>
        </div>

        <div id="autoConfigGroup" class="flex items-center gap-2 text-xs shrink-0">
          <label for="intervalValue" class="text-slate-400">Every</label>
          <input id="intervalValue" type="number" min="1" max="1440" value="5" class="w-16 bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono text-white focus:outline-none focus:border-indigo-500" />
          <select id="intervalUnit" class="bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-indigo-500">
            <option value="min" selected>minutes</option>
            <option value="sec">seconds (min 15s)</option>
          </select>
          <button id="applyIntervalBtn" type="button" class="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-slate-200 transition cursor-pointer">Apply</button>
        </div>
      </div>

      <div class="flex flex-wrap lg:flex-nowrap items-center justify-end gap-3 min-w-0">
        <span id="refreshStatus" class="text-xs font-mono text-slate-300 truncate"></span>
        <button id="refreshNowBtn" type="button" class="shrink-0 whitespace-nowrap px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 disabled:cursor-not-allowed text-xs font-semibold text-white transition cursor-pointer">
          Refresh Now
        </button>
      </div>
    </section>

    <!-- NIFTY 50 Index Snapshot -->
    <section id="niftyStrip" class="bg-slate-900/80 border border-slate-800 rounded-xl p-4"></section>

    <!-- KPI Cards -->
    <section id="kpiGrid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4"></section>

    <!-- Agent Pipeline Walkthrough Bar -->
    <section class="bg-slate-900/80 border border-slate-800 rounded-xl p-4">
      <div class="flex items-center justify-between mb-3">
        <h2 class="text-sm font-semibold text-slate-200">Agentic Skill Pipeline Execution</h2>
        <span id="pipelineTimer" class="text-xs font-mono text-indigo-400"></span>
      </div>
      <div id="pipelineSteps" class="grid grid-cols-1 sm:grid-cols-4 gap-3"></div>
    </section>

    <!-- Main Visuals: Sector Momentum + Top Watchlist Signals -->
    <section class="grid grid-cols-1 lg:grid-cols-3 gap-5">
      <div class="bg-slate-900/80 border border-slate-800 rounded-xl p-5">
        <h2 class="text-base font-semibold">Sector Average RS Rating</h2>
        <p class="text-xs text-slate-400 mb-4">Animated 40/20/20/20 weighted momentum by NSE sector</p>
        <div id="sectorBars" class="space-y-3"></div>
      </div>

      <div class="lg:col-span-2 bg-slate-900/80 border border-slate-800 rounded-xl p-5">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h2 class="text-base font-semibold">Momentum Signals &amp; Leaders <code class="text-xs font-mono px-1.5 py-0.5 rounded bg-slate-800 text-indigo-300 font-normal ml-1">momentum.py scan</code></h2>
            <p class="text-xs text-slate-400">Bursts, episodic pivots, and RS ≥ 85 leaders near 52-week highs</p>
          </div>
          <div class="flex items-center gap-2 shrink-0">
            <span id="gateBadge" class="text-[11px] font-mono font-semibold px-2.5 py-1 rounded border whitespace-nowrap"></span>
            <span id="candidateCount" class="text-xs font-mono px-2.5 py-1 rounded bg-slate-800 text-slate-300 whitespace-nowrap"></span>
          </div>
        </div>
        <div id="watchlistCards" class="grid grid-cols-1 md:grid-cols-2 gap-3"></div>
      </div>
    </section>

    <!-- Full Filterable NIFTY 50 Momentum Table -->
    <section class="bg-slate-900/80 border border-slate-800 rounded-xl p-5 space-y-4">
      <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h2 class="text-base font-semibold">Complete NIFTY 50 Relative Strength Screener</h2>
          <p class="text-xs text-slate-400">Click column headers to sort · MAD Z (causal 60D): |z| ≥ 2.5 <span class="text-amber-300">Elevated</span>, ≥ 3.5 <span class="text-rose-300">Extreme !</span> · Educational analysis only</p>
        </div>
        <div class="flex flex-wrap items-center gap-2">
          <input id="searchInput" type="text" placeholder="Search symbol..." class="bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs focus:outline-none focus:border-indigo-500" />
          <select id="sectorFilter" class="bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs focus:outline-none focus:border-indigo-500">
            <option value="ALL">All Sectors</option>
          </select>
          <select id="trendFilter" class="bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs focus:outline-none focus:border-indigo-500">
            <option value="ALL">All Trends</option>
            <option value="RS80">RS ≥ 80</option>
            <option value="SMA50">Above 50 DMA</option>
            <option value="RSHIGH">RS Line New High</option>
          </select>
        </div>
      </div>

      <div class="overflow-x-auto">
        <table class="w-full text-left border-collapse text-xs">
          <thead>
            <tr class="border-b border-slate-800 text-slate-400 uppercase tracking-wider">
              <th class="py-2.5 px-2 cursor-pointer" data-sort="rs_rating">RS</th>
              <th class="py-2.5 px-2 cursor-pointer" data-sort="symbol">Symbol</th>
              <th class="py-2.5 px-2">Sector</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="close">Close (₹)</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="day_chg_pct">1D %</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="r3m">3M %</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="r6m">6M %</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="r12m">12M %</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="from_high_pct">vs 52wH</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="rsi14">RSI(14)</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="ret_mad_z">MAD Z</th>
              <th class="py-2.5 px-2 text-center">60D Trend</th>
            </tr>
          </thead>
          <tbody id="screenerBody" class="divide-y divide-slate-800/70"></tbody>
        </table>
      </div>
    </section>

    <footer class="{footer_cls}">
      <span>Built by Chau using Python, Pandas, yfinance, Tailwind CSS &amp; JavaScript. Served via Starlette/Uvicorn, GitHub Actions/Pages &amp; Streamlit</span>
      <span>Delayed Market Data · Educational analysis only — not SEBI-registered investment advice</span>
    </footer>
  </div>

  <script>
    let DATA = {data_json};
    const IS_LIVE_SERVER = {live_flag};
    const IS_EMBED = {embed_flag};

    let sortKey = "rs_rating";
    let sortAsc = false;

    function esc(v) {{
      return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
    }}

    function fmtNum(v, d = 2) {{
      return v === null || v === undefined ? "—" : Number(v).toLocaleString("en-IN", {{ minimumFractionDigits: d, maximumFractionDigits: d }});
    }}

    function fmtPct(v) {{
      if (v === null || v === undefined) return "—";
      const n = Number(v);
      const sign = n > 0 ? "+" : "";
      return `${{sign}}${{n.toFixed(1)}}%`;
    }}

    function pctClass(v) {{
      if (v === null || v === undefined) return "text-slate-400";
      return Number(v) >= 0 ? "text-emerald-400" : "text-rose-400";
    }}

    function sparkSvg(vals) {{
      if (!vals || vals.length < 2) return "";
      const w = 88, h = 24;
      const min = Math.min(...vals), max = Math.max(...vals);
      const span = max - min || 1;
      const pts = vals.map((v, i) => `${{((i / (vals.length - 1)) * w).toFixed(1)}},${{(h - ((v - min) / span) * (h - 4) - 2).toFixed(1)}}`).join(" ");
      const up = vals[vals.length - 1] >= vals[0];
      const stroke = up ? "#34d399" : "#fb7185";
      return `<svg width="${{w}}" height="${{h}}" viewBox="0 0 ${{w}} ${{h}}" class="inline-block"><polyline class="spark-path" fill="none" stroke="${{stroke}}" stroke-width="1.75" points="${{pts}}"/></svg>`;
    }}

    function animateCounter(el, target, suffix = "") {{
      const start = 0;
      const duration = 650;
      const t0 = performance.now();
      function step(now) {{
        const p = Math.min(1, (now - t0) / duration);
        const eased = 1 - Math.pow(1 - p, 3);
        const val = start + (target - start) * eased;
        el.textContent = (Number.isInteger(target) ? Math.round(val) : val.toFixed(1)) + suffix;
        if (p < 1) requestAnimationFrame(step);
      }}
      requestAnimationFrame(step);
    }}

    function renderNiftyStrip() {{
      const el = document.getElementById("niftyStrip");
      const n = DATA.nifty_index;
      if (!n) {{
        el.classList.add("hidden");
        return;
      }}
      el.classList.remove("hidden");
      const up = Number(n.change) >= 0;
      const chgCls = up ? "text-emerald-400 bg-emerald-500/15 border-emerald-500/30" : "text-rose-400 bg-rose-500/15 border-rose-500/30";
      const sign = up ? "+" : "";
      const intra = n.intraday_snapshot;
      const intraNote = intra
        ? `<div class="mt-1.5"><span class="inline-flex items-center px-2 py-0.5 rounded border border-amber-500/30 bg-amber-500/10 text-[11px] font-mono text-amber-300 whitespace-nowrap">Intraday (${{esc(intra.quote_time_ist)}}): ${{fmtNum(intra.current)}} (${{Number(intra.change) >= 0 ? "+" : ""}}${{Number(intra.change_pct).toFixed(2)}}%)</span></div>`
        : "";
      el.innerHTML = `
        <div class="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
          <div class="shrink-0">
            <div class="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">NIFTY 50 Index (${{esc(n.quote_time_ist || n.session_date || DATA.as_of)}})</div>
            <div class="flex items-center gap-2 mt-0.5">
              <span class="text-xl xl:text-2xl font-bold font-mono text-white">${{fmtNum(n.current)}}</span>
              <span class="text-[11px] font-mono font-semibold px-2 py-0.5 rounded border ${{chgCls}}">
                ${{sign}}${{fmtNum(n.change)}} (${{sign}}${{Number(n.change_pct).toFixed(2)}}%)
              </span>
            </div>
            ${{intraNote}}
          </div>
          <div class="flex-1 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-xs">
            <div class="bg-slate-950/70 border border-slate-800 rounded-lg px-2.5 py-2 min-w-0">
              <div class="text-[11px] leading-tight text-slate-400">Prev Close <span class="text-[10px] text-slate-500 whitespace-nowrap">(${{n.prev_close_date || "—"}})</span></div>
              <div class="font-mono font-semibold text-slate-100 text-sm mt-0.5">${{fmtNum(n.prev_close)}}</div>
            </div>
            <div class="bg-slate-950/70 border border-slate-800 rounded-lg px-2.5 py-2 min-w-0">
              <div class="text-[11px] leading-tight text-slate-400">Open <span class="text-[10px] text-slate-500 whitespace-nowrap">(${{n.open_time_ist || n.session_date || "—"}})</span></div>
              <div class="font-mono font-semibold text-slate-100 text-sm mt-0.5">${{fmtNum(n.open)}}</div>
            </div>
            <div class="bg-slate-950/70 border border-slate-800 rounded-lg px-2.5 py-2 min-w-0">
              <div class="text-[11px] leading-tight text-slate-400">Day High <span class="text-[10px] text-slate-500 whitespace-nowrap">(${{n.high_time_ist || n.session_date || "—"}})</span></div>
              <div class="font-mono font-semibold text-emerald-300 text-sm mt-0.5">${{fmtNum(n.high)}}</div>
            </div>
            <div class="bg-slate-950/70 border border-slate-800 rounded-lg px-2.5 py-2 min-w-0">
              <div class="text-[11px] leading-tight text-slate-400">Day Low <span class="text-[10px] text-slate-500 whitespace-nowrap">(${{n.low_time_ist || n.session_date || "—"}})</span></div>
              <div class="font-mono font-semibold text-rose-300 text-sm mt-0.5">${{fmtNum(n.low)}}</div>
            </div>
            <div class="bg-slate-950/70 border border-slate-800 rounded-lg px-2.5 py-2 min-w-0">
              <div class="text-[11px] leading-tight text-slate-400">52W High <span class="text-[10px] text-slate-500 whitespace-nowrap">(${{n.high_52w_date || "—"}})</span></div>
              <div class="font-mono font-semibold text-emerald-300 text-sm mt-0.5">${{fmtNum(n.high_52w)}}</div>
            </div>
            <div class="bg-slate-950/70 border border-slate-800 rounded-lg px-2.5 py-2 min-w-0">
              <div class="text-[11px] leading-tight text-slate-400">52W Low <span class="text-[10px] text-slate-500 whitespace-nowrap">(${{n.low_52w_date || "—"}})</span></div>
              <div class="font-mono font-semibold text-rose-300 text-sm mt-0.5">${{fmtNum(n.low_52w)}}</div>
            </div>
          </div>
        </div>
      `;
    }}

    function renderHeaderAndKpis() {{
      renderNiftyStrip();
      document.getElementById("metaSubtitle").textContent =
        `As of ${{DATA.as_of}} · Benchmark: NIFTY (${{DATA.bench_rating ?? "—"}} RS) · Generated ${{DATA.generated_at_ist}}`;

      const regimeLabel = (DATA.regime_label || "confirmed").toUpperCase();
      const badge = document.getElementById("regimeBadge");
      const badgeColors = {{
        CONFIRMED: "bg-emerald-500/15 border-emerald-500/40 text-emerald-300",
        PRESSURE: "bg-amber-500/15 border-amber-500/40 text-amber-300",
        RALLY: "bg-sky-500/15 border-sky-500/40 text-sky-300",
        CORRECTION: "bg-rose-500/15 border-rose-500/40 text-rose-300"
      }};
      badge.className = "h-8 inline-flex items-center px-3 rounded-lg border text-xs font-semibold whitespace-nowrap " + (badgeColors[regimeLabel] || badgeColors.CONFIRMED);
      badge.textContent = `Market Regime: ${{regimeLabel}}` + (DATA.india_vix ? ` · VIX ${{DATA.india_vix}}` : "");

      const stocks = DATA.stocks || [];
      const above50 = stocks.filter(s => s.above_sma50).length;
      const rsNewHighs = stocks.filter(s => s.rs_new_high).length;
      const topStock = stocks[0] || {{}};

      const kpis = [
        {{ label: "Universe Scanned", val: stocks.length, suffix: " stocks", sub: "NIFTY 50 NSE constituents" }},
        {{ label: "Top RS Leader", text: `${{topStock.symbol || "—"}} (RS ${{topStock.rs_rating ?? "—"}})`, sub: `3M ${{fmtPct(topStock.returns?.["3m"])}} · ${{topStock.sector || ""}}` }},
        {{ label: "Above 50 DMA", val: above50, suffix: ` / ${{stocks.length}}`, sub: `${{stocks.length ? Math.round((above50 / stocks.length) * 100) : 0}}% short-term uptrend` }},
        {{ label: "RS Line 52w Highs", val: rsNewHighs, suffix: " stocks", sub: `Watchlist signals: ${{(DATA.watchlist || []).length}}` }},
      ];

      const grid = document.getElementById("kpiGrid");
      grid.innerHTML = "";
      kpis.forEach((k, idx) => {{
        const card = document.createElement("div");
        card.className = "animate-card bg-slate-900/80 border border-slate-800 rounded-xl p-4";
        card.style.animationDelay = `${{idx * 70}}ms`;
        card.innerHTML = `
          <div class="text-xs text-slate-400">${{k.label}}</div>
          <div class="text-2xl font-bold mt-1 text-slate-50" data-kpi="${{idx}}">${{k.text || "0"}}</div>
          <div class="text-xs text-slate-400 mt-1">${{k.sub}}</div>
        `;
        grid.appendChild(card);
        if (k.val !== undefined) {{
          animateCounter(card.querySelector("[data-kpi]"), k.val, k.suffix || "");
        }}
      }});
    }}

    function runPipelineAnimation() {{
      const stages = [
        {{ name: "1. Time-Series Ingest", detail: `${{DATA.stocks.length}} equities + benchmark via yfinance` }},
        {{ name: "2. Regime Inference", detail: `regime.py → ${{(DATA.regime_label || "confirmed").toUpperCase()}}` }},
        {{ name: "3. Factor Gating", detail: `momentum.py → 40/20/20/20 RS & signals` }},
        {{ name: "4. Feature Enrich", detail: `ta.py RSI(14)/DMAs + interactive report` }}
      ];
      const box = document.getElementById("pipelineSteps");
      const timer = document.getElementById("pipelineTimer");
      box.innerHTML = stages.map((s, i) => `
        <div id="pstep-${{i}}" class="rounded-lg border border-slate-800 bg-slate-950/70 p-3 transition-all duration-300 opacity-50">
          <div class="flex items-center justify-between">
            <span class="text-xs font-semibold text-slate-200">${{s.name}}</span>
            <span id="pbadge-${{i}}" class="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">QUEUED</span>
          </div>
          <div class="text-xs text-slate-400 mt-1">${{s.detail}}</div>
        </div>
      `).join("");

      stages.forEach((_, i) => {{
        setTimeout(() => {{
          const card = document.getElementById(`pstep-${{i}}`);
          const b = document.getElementById(`pbadge-${{i}}`);
          card.classList.remove("opacity-50", "border-slate-800");
          card.classList.add("border-indigo-500/60", "bg-indigo-950/30");
          b.className = "text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300";
          b.textContent = "DONE";
          timer.textContent = i === stages.length - 1 ? "Pipeline Complete ✓" : `Running step ${{i + 1}}/${{stages.length}}...`;
        }}, 250 * (i + 1));
      }});
    }}

    function renderSectors() {{
      const bySec = {{}};
      (DATA.stocks || []).forEach(s => {{
        if (s.rs_rating == null) return;
        bySec[s.sector] = bySec[s.sector] || [];
        bySec[s.sector].push(s.rs_rating);
      }});
      const rows = Object.entries(bySec)
        .map(([sec, vals]) => ({{ sec, avg: vals.reduce((a, b) => a + b, 0) / vals.length, count: vals.length }}))
        .sort((a, b) => b.avg - a.avg);

      const container = document.getElementById("sectorBars");
      container.innerHTML = rows.map(r => `
        <div>
          <div class="flex justify-between text-xs mb-1">
            <span class="text-slate-300">${{r.sec}} <span class="text-slate-500">(${{r.count}})</span></span>
            <span class="font-mono font-semibold text-indigo-300">${{r.avg.toFixed(1)}}</span>
          </div>
          <div class="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
            <div class="sector-fill h-full rounded-full bg-gradient-to-r from-indigo-500 to-emerald-400 transition-all duration-700" style="width: 0%" data-width="${{Math.min(100, r.avg).toFixed(1)}}%"></div>
          </div>
        </div>
      `).join("");

      requestAnimationFrame(() => {{
        document.querySelectorAll(".sector-fill").forEach(el => {{
          el.style.width = el.getAttribute("data-width");
        }});
      }});
    }}

    function renderWatchlist() {{
      const wl = DATA.watchlist || [];
      const gatedOut = Number(DATA.gated_out_count || 0);
      const preview = DATA.advisory_preview || [];
      const fallbackMax = {{ confirmed: 5, pressure: 2, rally: 1, correction: 0 }};
      const maxNewRaw = DATA.regime_detail?.regime?.max_new_positions;
      const maxNew = Number.isFinite(Number(maxNewRaw)) ? Number(maxNewRaw) : (fallbackMax[DATA.regime_label] ?? 5);
      const gateEl = document.getElementById("gateBadge");
      if (gateEl) {{
        const degraded = Boolean(DATA.regime_degraded);
        const gateCls = (degraded || maxNew === 0)
          ? "bg-rose-500/15 border-rose-500/40 text-rose-300"
          : (gatedOut > 0)
            ? "bg-amber-500/15 border-amber-500/40 text-amber-300"
            : "bg-emerald-500/15 border-emerald-500/40 text-emerald-300";
        gateEl.className = "text-[11px] font-mono font-semibold px-2.5 py-1 rounded border whitespace-nowrap " + gateCls;
        gateEl.textContent = degraded
          ? `Gate: FAIL-CLOSED (0/${{maxNew}})`
          : `Gate: ${{DATA.regime_enforced ? "ENFORCED" : "ADVISORY"}} (${{wl.length}}/${{maxNew}})`;
      }}
      const enforcedTag = DATA.regime_enforced && gatedOut > 0 ? ` · ${{gatedOut}} gated` : "";
      document.getElementById("candidateCount").textContent = `${{DATA.candidates ?? wl.length}} candidates${{enforcedTag}}`;
      const box = document.getElementById("watchlistCards");
      if (!wl.length) {{
        const msg = (DATA.regime_enforced && gatedOut > 0)
          ? `Regime gate (${{esc((DATA.regime_label || "correction").toUpperCase())}}) blocked all ${{gatedOut}} candidate(s) from admission.${{preview.length ? " Preview: " + preview.slice(0, 5).map(p => esc(p.symbol)).join(", ") : ""}}`
          : "No strict burst, pivot, or ≥85 RS breakout candidates passed all filters today. See the full NIFTY 50 Relative Strength table below for top-ranked stocks.";
        box.innerHTML = `<div class="col-span-2 text-xs text-slate-400 bg-slate-950/70 border border-slate-800 rounded-lg p-4">${{msg}}</div>`;
        return;
      }}
      box.innerHTML = wl.map((item, idx) => `
        <div class="animate-card rounded-lg border border-slate-800 bg-slate-950/80 p-3.5 space-y-2" style="animation-delay:${{idx * 60}}ms">
          <div class="flex items-center justify-between">
            <div class="flex items-center gap-2">
              <span class="font-bold text-sm text-white">${{esc(item.symbol)}}</span>
              <span class="text-[11px] font-mono px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300">RS ${{esc(item.rs_rating ?? "—")}}</span>
            </div>
            <span class="text-xs font-mono text-emerald-300">Score ${{esc(item.score)}}</span>
          </div>
          <div class="flex flex-wrap gap-1.5">
            ${{(item.signals || []).map(sig => `<span class="text-[11px] px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">${{esc(sig)}}</span>`).join("")}}
            ${{(item.flags || []).map(flg => `<span class="text-[11px] px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">${{esc(flg)}}</span>`).join("")}}
          </div>
          <p class="text-xs text-slate-400 leading-relaxed">${{esc(item.reason)}}</p>
        </div>
      `).join("");
    }}

    function populateFilters() {{
      const sel = document.getElementById("sectorFilter");
      const current = sel.value || "ALL";
      sel.innerHTML = '<option value="ALL">All Sectors</option>';
      const sectors = [...new Set((DATA.stocks || []).map(s => s.sector))].sort();
      sectors.forEach(sec => {{
        const opt = document.createElement("option");
        opt.value = sec;
        opt.textContent = sec;
        sel.appendChild(opt);
      }});
      if ([...sel.options].some(o => o.value === current)) sel.value = current;
    }}

    function getSortVal(s, key) {{
      if (key === "r3m") return s.returns?.["3m"] ?? -9999;
      if (key === "r6m") return s.returns?.["6m"] ?? -9999;
      if (key === "r12m") return s.returns?.["12m"] ?? -9999;
      return s[key] ?? (typeof s[key] === "string" ? "" : -9999);
    }}

    function renderTable() {{
      const q = document.getElementById("searchInput").value.trim().toUpperCase();
      const sec = document.getElementById("sectorFilter").value;
      const tr = document.getElementById("trendFilter").value;

      let rows = (DATA.stocks || []).filter(s => {{
        if (q && !s.symbol.includes(q)) return false;
        if (sec !== "ALL" && s.sector !== sec) return false;
        if (tr === "RS80" && (s.rs_rating ?? 0) < 80) return false;
        if (tr === "SMA50" && !s.above_sma50) return false;
        if (tr === "RSHIGH" && !s.rs_new_high) return false;
        return true;
      }});

      rows.sort((a, b) => {{
        const va = getSortVal(a, sortKey);
        const vb = getSortVal(b, sortKey);
        if (va < vb) return sortAsc ? -1 : 1;
        if (va > vb) return sortAsc ? 1 : -1;
        return 0;
      }});

      document.getElementById("screenerBody").innerHTML = rows.map(s => {{
        const rsColor = (s.rs_rating ?? 0) >= 80 ? "bg-emerald-500/20 text-emerald-300" : (s.rs_rating ?? 0) >= 50 ? "bg-indigo-500/20 text-indigo-300" : "bg-slate-800 text-slate-400";
        const shockCls = s.shock_flag === "EXTREME" ? "text-rose-300" : s.shock_flag === "ELEVATED" ? "text-amber-300" : "text-slate-400";
        const madLabel = s.ret_mad_z == null ? "—" : `${{Number(s.ret_mad_z) > 0 ? "+" : ""}}${{Number(s.ret_mad_z).toFixed(2)}}`;
        return `
          <tr class="hover:bg-slate-800/40 transition-colors">
            <td class="py-2.5 px-2"><span class="font-mono font-semibold px-2 py-0.5 rounded ${{rsColor}}">${{esc(s.rs_rating ?? "—")}}</span></td>
            <td class="py-2.5 px-2 font-semibold text-white">
              ${{esc(s.symbol)}}
              ${{s.rs_new_high ? '<span class="ml-1 text-[10px] px-1 py-0.5 rounded bg-sky-500/20 text-sky-300">RS Hi</span>' : ''}}
            </td>
            <td class="py-2.5 px-2 text-slate-400">${{esc(s.sector)}}</td>
            <td class="py-2.5 px-2 text-right font-mono">${{fmtNum(s.close)}}</td>
            <td class="py-2.5 px-2 text-right font-mono ${{pctClass(s.day_chg_pct)}}">${{fmtPct(s.day_chg_pct)}}</td>
            <td class="py-2.5 px-2 text-right font-mono ${{pctClass(s.returns?.["3m"])}}">${{fmtPct(s.returns?.["3m"])}}</td>
            <td class="py-2.5 px-2 text-right font-mono ${{pctClass(s.returns?.["6m"])}}">${{fmtPct(s.returns?.["6m"])}}</td>
            <td class="py-2.5 px-2 text-right font-mono ${{pctClass(s.returns?.["12m"])}}">${{fmtPct(s.returns?.["12m"])}}</td>
            <td class="py-2.5 px-2 text-right font-mono text-slate-300">${{fmtPct(s.from_high_pct)}}</td>
            <td class="py-2.5 px-2 text-right font-mono text-slate-300">${{esc(s.rsi14 ?? "—")}}</td>
            <td class="py-2.5 px-2 text-right font-mono ${{shockCls}}" title="Causal return MAD Z-score">${{madLabel}}${{s.shock_flag === "EXTREME" ? " !" : ""}}</td>
            <td class="py-2.5 px-2 text-center">${{sparkSvg(s.sparkline)}}</td>
          </tr>
        `;
      }}).join("");
    }}

    document.querySelectorAll("th[data-sort]").forEach(th => {{
      th.addEventListener("click", () => {{
        const key = th.getAttribute("data-sort");
        if (sortKey === key) sortAsc = !sortAsc;
        else {{ sortKey = key; sortAsc = key === "symbol"; }}
        renderTable();
      }});
    }});

    ["searchInput", "sectorFilter", "trendFilter"].forEach(id => {{
      document.getElementById(id).addEventListener("input", renderTable);
      document.getElementById(id).addEventListener("change", renderTable);
    }});

    const replayBtn = document.getElementById("replayBtn");
    if (replayBtn) {{
      replayBtn.addEventListener("click", () => {{
        renderHeaderAndKpis();
        runPipelineAnimation();
        renderSectors();
        renderWatchlist();
      }});
    }}

    // Live refresh controller (Manual / Auto with custom interval)
    const IS_CLOUD_PAGES = !IS_LIVE_SERVER && window.location.protocol.startsWith("http");
    const CAN_REFRESH = !IS_EMBED && (IS_LIVE_SERVER || IS_CLOUD_PAGES);
    const MODE_KEY = IS_CLOUD_PAGES ? "arthasignal_cloud_refresh_mode" : "arthasignal_local_refresh_mode";
    const SEC_KEY = IS_CLOUD_PAGES ? "arthasignal_cloud_auto_seconds" : "arthasignal_local_auto_seconds";
    let refreshMode = localStorage.getItem(MODE_KEY) || (IS_CLOUD_PAGES ? "auto" : "manual");
    let autoSeconds = Number(localStorage.getItem(SEC_KEY) || (IS_CLOUD_PAGES ? 900 : 300));
    let countdown = autoSeconds;
    let isRefreshing = false;
    let tickTimer = null;

    const modeManualBtn = document.getElementById("modeManualBtn");
    const modeAutoBtn = document.getElementById("modeAutoBtn");
    const autoConfigGroup = document.getElementById("autoConfigGroup");
    const intervalValueInput = document.getElementById("intervalValue");
    const intervalUnitSelect = document.getElementById("intervalUnit");
    const applyIntervalBtn = document.getElementById("applyIntervalBtn");
    const refreshNowBtn = document.getElementById("refreshNowBtn");
    const refreshStatus = document.getElementById("refreshStatus");

    function syncIntervalInputsFromSeconds() {{
      if (autoSeconds % 60 === 0 && autoSeconds >= 60) {{
        intervalUnitSelect.value = "min";
        intervalValueInput.value = String(autoSeconds / 60);
      }} else {{
        intervalUnitSelect.value = "sec";
        intervalValueInput.value = String(autoSeconds);
      }}
    }}

    function fmtCountdown(sec) {{
      const m = Math.floor(sec / 60);
      const s = sec % 60;
      return `${{String(m).padStart(2, "0")}}:${{String(s).padStart(2, "0")}}`;
    }}

    function updateRefreshUI() {{
      const isAuto = refreshMode === "auto";
      modeManualBtn.className = "px-3 py-1.5 rounded-md font-semibold transition cursor-pointer " + (!isAuto ? "bg-indigo-600 text-white" : "text-slate-300 hover:text-white");
      modeAutoBtn.className = "px-3 py-1.5 rounded-md font-semibold transition cursor-pointer " + (isAuto ? "bg-indigo-600 text-white" : "text-slate-300 hover:text-white");
      autoConfigGroup.style.opacity = isAuto ? "1" : "0.55";

      if (!CAN_REFRESH) {{
        refreshNowBtn.disabled = true;
        refreshStatus.textContent = "Static file mode — run python serve_engine.py for live refresh";
        return;
      }}
      refreshNowBtn.disabled = isRefreshing;
      const intervalLabel = autoSeconds >= 60 && autoSeconds % 60 === 0 ? `${{autoSeconds / 60}}m` : `${{autoSeconds}}s`;
      if (isRefreshing) {{
        refreshStatus.textContent = IS_CLOUD_PAGES
          ? "Checking latest cloud snapshot..."
          : "Fetching live yfinance quotes & rescanning...";
      }} else if (isAuto) {{
        const prefix = IS_CLOUD_PAGES ? "Cloud auto-sync" : "Auto Live Scan";
        refreshStatus.textContent = `${{prefix}} every ${{intervalLabel}} · Next in ${{fmtCountdown(countdown)}} · Last Scan: ${{DATA.generated_at_ist || "—"}}`;
      }} else {{
        const prefix = IS_CLOUD_PAGES ? "Cloud manual mode" : "Manual mode";
        refreshStatus.textContent = `${{prefix}} · Last Scan: ${{DATA.generated_at_ist || "—"}}`;
      }}
    }}

    async function triggerRefresh() {{
      if (!CAN_REFRESH || isRefreshing) return;
      isRefreshing = true;
      refreshNowBtn.textContent = "Refreshing...";
      updateRefreshUI();
      try {{
        let nextData;
        if (IS_LIVE_SERVER) {{
          const resp = await fetch("/api/refresh", {{ method: "POST" }});
          const result = await resp.json();
          if (!resp.ok || !result.ok) {{
            throw new Error(result.error || `HTTP ${{resp.status}}`);
          }}
          nextData = result.data;
        }} else {{
          const resp = await fetch(`./momentum_report.json?t=${{Date.now()}}`, {{ cache: "no-store" }});
          if (!resp.ok) {{
            throw new Error(`HTTP ${{resp.status}}`);
          }}
          nextData = await resp.json();
        }}
        DATA = nextData;
        populateFilters();
        renderHeaderAndKpis();
        runPipelineAnimation();
        renderSectors();
        renderWatchlist();
        renderTable();
        countdown = autoSeconds;
      }} catch (err) {{
        refreshStatus.textContent = `Refresh failed: ${{err.message}}`;
      }} finally {{
        isRefreshing = false;
        refreshNowBtn.textContent = "Refresh Now";
        updateRefreshUI();
      }}
    }}

    function startTickLoop() {{
      if (tickTimer) clearInterval(tickTimer);
      tickTimer = setInterval(() => {{
        if (!CAN_REFRESH || refreshMode !== "auto" || isRefreshing) return;
        countdown -= 1;
        if (countdown <= 0) {{
          triggerRefresh();
        }} else {{
          updateRefreshUI();
        }}
      }}, 1000);
    }}

    function applyUserInterval() {{
      let raw = Number(intervalValueInput.value);
      if (!Number.isFinite(raw) || raw < 1) raw = 1;
      const unit = intervalUnitSelect.value;
      let secs = unit === "min" ? Math.round(raw * 60) : Math.round(raw);
      if (secs < 15) {{
        secs = 15;
        if (unit === "sec") intervalValueInput.value = "15";
      }}
      autoSeconds = secs;
      countdown = autoSeconds;
      localStorage.setItem(SEC_KEY, String(autoSeconds));
      updateRefreshUI();
    }}

    modeManualBtn.addEventListener("click", () => {{
      refreshMode = "manual";
      localStorage.setItem(MODE_KEY, refreshMode);
      updateRefreshUI();
    }});

    modeAutoBtn.addEventListener("click", () => {{
      refreshMode = "auto";
      localStorage.setItem(MODE_KEY, refreshMode);
      applyUserInterval();
    }});

    applyIntervalBtn.addEventListener("click", () => {{
      refreshMode = "auto";
      localStorage.setItem(MODE_KEY, refreshMode);
      applyUserInterval();
    }});

    refreshNowBtn.addEventListener("click", triggerRefresh);

    syncIntervalInputsFromSeconds();
    populateFilters();
    renderHeaderAndKpis();
    runPipelineAnimation();
    renderSectors();
    renderWatchlist();
    renderTable();
    updateRefreshUI();
    startTickLoop();

    if (IS_EMBED) {{
      const syncEmbedHeight = () => {{
        try {{
          const wrap = document.getElementById("appWrap");
          const foot = document.querySelector("footer");
          if (window.frameElement && wrap) {{
            const bottom = foot
              ? foot.getBoundingClientRect().bottom
              : wrap.getBoundingClientRect().bottom;
            const target = Math.ceil(Math.max(bottom + 8, wrap.scrollHeight + 8));
            window.frameElement.style.height = target + "px";
            if (window.frameElement.parentElement) {{
              window.frameElement.parentElement.style.height = "auto";
            }}
          }}
        }} catch (_) {{}}
      }};
      if (typeof ResizeObserver !== "undefined") {{
        new ResizeObserver(syncEmbedHeight).observe(document.getElementById("appWrap"));
      }}
      window.addEventListener("load", syncEmbedHeight);
      setTimeout(syncEmbedHeight, 150);
      setTimeout(syncEmbedHeight, 600);
    }}
  </script>
</body>
</html>
"""


def _run_regime_safe(regime_args: list[str]) -> dict:
    """Run regime.py causally; fail closed to Correction (max_new=0) on any error."""
    try:
        data = run_skill_json(REGIME_SCRIPT, [*regime_args, "--causal-ftd"])
        data["degraded"] = False
        return data
    except Exception as exc:
        return {
            "regime": {"label": "Correction", "exposure_ceiling_pct": 0, "max_new_positions": 0},
            "degraded": True,
            "warning": f"Fail-closed fallback triggered: {exc}",
        }


def generate_report() -> dict:
    """Fetch NIFTY 50 data, run quantitative skill kernels, save outputs atomically, and return payload."""
    with _PIPELINE_LOCK:
        fetch_info = fetch_nifty50_data(period="2y")

        # 1. Run regime.py and momentum.py rs concurrently (independent inputs)
        regime_args = ["status", "--csv", "data/NIFTY.csv"]
        if fetch_info["vix"] is not None:
            regime_args.extend(["--vix", str(fetch_info["vix"])])

        with ThreadPoolExecutor(max_workers=2) as pool:
            regime_fut = pool.submit(_run_regime_safe, regime_args)
            rs_fut = pool.submit(
                run_skill_json,
                MOMENTUM_SCRIPT,
                ["rs", "--csv-dir", "data/nifty50", "--benchmark-csv", "data/NIFTY.csv"],
            )
            regime_data = regime_fut.result()
            rs_data = rs_fut.result()

        regime_label = detect_regime_label(regime_data)

        # 2. Regime-conditioned scan + parallel in-process TA & MAD Z-score enrichment
        with ThreadPoolExecutor(max_workers=2) as pool:
            scan_fut = pool.submit(
                run_skill_json,
                MOMENTUM_SCRIPT,
                [
                    "scan",
                    "--csv-dir",
                    "data/nifty50",
                    "--benchmark-csv",
                    "data/NIFTY.csv",
                    "--regime",
                    regime_label,
                    "--top",
                    "15",
                ],
            )
            stocks_fut = pool.submit(enrich_with_ta, rs_data.get("ratings", []))
            scan_data = scan_fut.result()
            stocks_enriched = stocks_fut.result()

        watchlist_clean = _sanitize_watchlist(scan_data.get("watchlist", []))
        advisory_clean = _sanitize_watchlist(scan_data.get("advisory_preview", []))

        as_of_raw = rs_data.get("as_of") or datetime.now(IST).date().isoformat()
        as_of_str = str(as_of_raw)[:10]
        bench_as_of = str(fetch_info.get("nifty_as_of") or regime_data.get("as_of") or as_of_str)[:10]
        as_of_skew = as_of_str != bench_as_of
        partial_bar = _is_nse_intraday_partial_bar(bench_as_of)

        payload = {
            "as_of": as_of_str,
            "benchmark_as_of": bench_as_of,
            "as_of_skew": as_of_skew,
            "intraday_partial_bar": partial_bar,
            "generated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
            "india_vix": fetch_info["vix"],
            "nifty_index": fetch_info.get("nifty_index"),
            "regime_label": regime_label,
            "regime_degraded": bool(regime_data.get("degraded", False)),
            "regime_enforced": bool(scan_data.get("regime_enforced", False)),
            "gated_out_count": int(scan_data.get("gated_out_count", 0) or 0),
            "regime_detail": regime_data,
            "bench_rating": rs_data.get("bench_rating"),
            "candidates": scan_data.get("candidates", 0),
            "watchlist": watchlist_clean,
            "advisory_preview": advisory_clean,
            "rejected": scan_data.get("rejected", {}),
            "stocks": stocks_enriched,
        }

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        json_path = OUTPUT_DIR / "momentum_report.json"
        _atomic_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False))

        csv_rows = []
        for s in stocks_enriched:
            csv_rows.append({
                "Symbol": s["symbol"],
                "Sector": s["sector"],
                "RS_Rating": s["rs_rating"],
                "Close": s["close"],
                "1D_Chg_%": s["day_chg_pct"],
                "3M_%": s["returns"].get("3m"),
                "6M_%": s["returns"].get("6m"),
                "9M_%": s["returns"].get("9m"),
                "12M_%": s["returns"].get("12m"),
                "vs_52wH_%": s["from_high_pct"],
                "RS_Line_State": s["rs_line_state"],
                "RSI_14": s["rsi14"],
                "Above_50DMA": s["above_sma50"],
                "Above_200DMA": s["above_sma200"],
                "Avg_Turnover_Cr": s["avg_turnover_cr"],
                "Ret_MAD_Z": s["ret_mad_z"],
                "Vol_MAD_Z": s["vol_mad_z"],
                "Shock_Flag": s["shock_flag"],
            })
        _atomic_write_csv(pd.DataFrame(csv_rows), OUTPUT_DIR / "nifty50_rs_table.csv")

        _atomic_write_text(REPORT_HTML_PATH, build_report_html(payload))

        print(f"Done! Wrote:\n  - {json_path}\n  - {OUTPUT_DIR / 'nifty50_rs_table.csv'}\n  - {REPORT_HTML_PATH}")
        return payload


def main(open_browser: bool = True) -> int:
    """Run NIFTY 50 data fetch, regime & factor scan, and Interactive Quantitative Report generation."""
    generate_report()
    if open_browser:
        webbrowser.open(REPORT_HTML_PATH.resolve().as_uri())
    return 0


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="Run ArthaSignal NIFTY 50 regime & factor pipeline and build interactive report."
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open output/arthasignal_report.html in the browser.",
    )
    args = parser.parse_args()
    return main(open_browser=not args.no_open)


if __name__ == "__main__":
    raise SystemExit(_cli())
