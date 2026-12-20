#!/usr/bin/env python3
"""ArthaSignal — Reproducible 3-Way Causal Regime-Gating Ablation Benchmark.

Compares three execution modes across NSE constituent OHLCV histories using
`.agents/skills/backtest-lab/scripts/backtest.py` with realistic Indian delivery
frictions (Zerodha brokerage, STT, stamp duty, GST, slippage):
  1. unconditional : No macro filter (lower baseline)
  2. sma200        : Binary NIFTY close > 200 DMA filter (naive heuristic baseline)
  3. regime_sm     : Causal bar-by-bar 4-state `regime.py` macro state machine

Statistical rigor (pure Python stdlib, zero extra dependencies):
  - Paired bootstrap 95% confidence intervals (median Delta MaxDD, Delta CAGR)
  - Tie-corrected Wilcoxon signed-rank test (two-sided p-value)
  - Distinct suppressed signal episodes (merging consecutive blocked bars)
  - Idle-cash yield sensitivity (0% vs. 6.5% p.a. liquid T-bill proxy on flat days)
  - Slippage sensitivity sweep (0, 5, 15, 25 bps per fill)
  - Multiple-testing chance hurdle via `backtest.expected_max_z`
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
SKILLS_DIR = PROJECT_DIR / ".agents" / "skills"
BACKTEST_SCRIPT = SKILLS_DIR / "backtest-lab" / "scripts" / "backtest.py"
REGIME_SCRIPT = SKILLS_DIR / "market-regime" / "scripts" / "regime.py"
TA_SCRIPT = SKILLS_DIR / "technical-analysis" / "scripts" / "ta.py"

DEFAULT_CSV_DIR = PROJECT_DIR / "data" / "nifty50"
DEFAULT_REGIME_CSV = PROJECT_DIR / "data" / "NIFTY.csv"
ABLATION_DATA_DIR = PROJECT_DIR / "data" / "ablation"
DEFAULT_STRATEGIES = ("donchian-breakout", "sma-cross", "52w-high")
DEFAULT_MODES = ("unconditional", "sma200", "regime_sm")
DEFAULT_SLIPPAGE_GRID = (0.0, 5.0, 15.0, 25.0)
DEFAULT_RF_PCT = 6.5

_LOADED_MODS: dict[str, object] = {}


def _load_mod(name: str, path: Path):
    if name in _LOADED_MODS:
        return _LOADED_MODS[name]
    if name in sys.modules:
        _LOADED_MODS[name] = sys.modules[name]
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _LOADED_MODS[name] = mod
    return mod


def _get_kernels():
    ta_mod = _load_mod("arthasignal_ablation_ta", TA_SCRIPT)
    regime_mod = _load_mod("arthasignal_ablation_regime", REGIME_SCRIPT)
    bt_mod = _load_mod("arthasignal_ablation_backtest", BACKTEST_SCRIPT)
    return ta_mod, regime_mod, bt_mod


def _median_or_none(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(statistics.median(clean), 2) if clean else None


def _percentile(sorted_vals: list[float], q: float) -> float:
    pos = (len(sorted_vals) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def paired_bootstrap_ci(
    diffs: list[float],
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Compute paired bootstrap percentile CI for the median difference."""
    clean = [float(d) for d in diffs if d is not None and math.isfinite(float(d))]
    if not clean:
        return {"n": 0, "median": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    k = len(clean)
    medians = []
    for _ in range(n_boot):
        sample = [clean[rng.randrange(k)] for _ in range(k)]
        medians.append(statistics.median(sample))
    medians.sort()
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    return {
        "n": k,
        "median": round(statistics.median(clean), 2),
        "ci_low": round(_percentile(medians, lo_q), 2),
        "ci_high": round(_percentile(medians, hi_q), 2),
    }


def wilcoxon_signed_rank(diffs: list[float]) -> dict:
    """Two-sided tie-corrected Wilcoxon signed-rank test (normal approximation, stdlib only)."""
    clean = [float(d) for d in diffs if d is not None and math.isfinite(float(d))]
    improved = sum(1 for d in clean if d > 1e-12)
    worsened = sum(1 for d in clean if d < -1e-12)
    tied = len(clean) - improved - worsened
    nonzero = [d for d in clean if abs(d) > 1e-12]
    n = len(nonzero)
    if n < 5:
        return {
            "n_nonzero": n,
            "improved": improved,
            "worsened": worsened,
            "tied": tied,
            "w_stat": None,
            "z_stat": None,
            "p_value": None,
        }

    # Rank absolute values with average ranks for ties
    indexed = sorted((abs(d), 1 if d > 0 else -1) for d in nonzero)
    w_pos = 0.0
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][0] - indexed[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        count = j - i + 1
        if count > 1:
            tie_corr += (count ** 3 - count)
        for k in range(i, j + 1):
            if indexed[k][1] > 0:
                w_pos += avg_rank
        i = j + 1

    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 1e-12:
        return {
            "n_nonzero": n,
            "improved": improved,
            "worsened": worsened,
            "tied": tied,
            "w_stat": round(w_pos, 2),
            "z_stat": 0.0,
            "p_value": 1.0,
        }
    sd_w = math.sqrt(var_w)
    # Continuity-corrected z statistic
    diff_w = w_pos - mean_w
    z = (diff_w - math.copysign(0.5, diff_w)) / sd_w if abs(diff_w) > 0.5 else 0.0
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "n_nonzero": n,
        "improved": improved,
        "worsened": worsened,
        "tied": tied,
        "w_stat": round(min(w_pos, n * (n + 1) / 2.0 - w_pos), 2),
        "z_stat": round(z, 3),
        "p_value": round(p_val, 6),
    }


def count_suppressed_episodes(entry_long: list[bool], regime_pairs: list[tuple[bool, bool]] | None, trades: list[dict], n_bars: int) -> tuple[int, int]:
    """Count (suppressed_bars, distinct_episodes) where a flat-state long entry was blocked."""
    if not regime_pairs:
        return 0, 0
    # Mark bars where a position was already carried into the close
    carried = [False] * n_bars
    for t in trades:
        ei = int(t["entry_index"])
        xi = int(t["exit_index"])
        for k in range(ei, xi):  # open at close of k (exit happens on xi)
            if 0 <= k < n_bars:
                carried[k] = True

    suppressed_bars = 0
    episodes = 0
    in_episode = False
    for i in range(max(0, n_bars - 1)):
        is_blocked = bool(entry_long[i]) and (not carried[i]) and (not regime_pairs[i][0])
        if is_blocked:
            suppressed_bars += 1
            if not in_episode:
                episodes += 1
                in_episode = True
        else:
            in_episode = False
    return suppressed_bars, episodes


def cash_adjusted_sharpe(equity_curve: list[tuple], capital: float, trades: list[dict], rf_pct: float, bt_mod) -> float | None:
    """Compute Sharpe ratio when uninvested (flat) days earn daily liquid T-bill rate rf_pct."""
    if len(equity_curve) < 2:
        return None
    dates = [d for d, _ in equity_curve]
    raw_vals = [capital] + [float(e) for _, e in equity_curve]
    ppy = bt_mod.periods_per_year(dates)
    daily_rf = (1.0 + rf_pct / 100.0) ** (1.0 / ppy) - 1.0

    # Mark bars with active market exposure (carried overnight from previous bar or entered today)
    exposed = [False] * len(dates)
    for t in trades:
        ei = int(t["entry_index"])
        xi = int(t["exit_index"])
        for k in range(ei, xi + 1):
            if 0 <= k < len(exposed):
                exposed[k] = True

    adj_vals = [capital]
    for i in range(1, len(raw_vals)):
        prev_raw = raw_vals[i - 1]
        strat_ret = (raw_vals[i] / prev_raw - 1.0) if prev_raw > 0 else 0.0
        eff_ret = strat_ret if exposed[i - 1] else daily_rf
        adj_vals.append(adj_vals[-1] * (1.0 + eff_ret))

    stats = bt_mod.return_stats(adj_vals, ppy, rf_pct)
    return stats.get("sharpe")


def _align_regime_sm_to_series(s, bench_rows: list[dict], regime_mod) -> tuple[list[tuple[bool, bool]], dict]:
    """Attach strictly causal bar-by-bar `regime.py` 4-state decisions aligned to stock dates."""
    clean_bench = [r for r in bench_rows if r.get("close") is not None and float(r["close"]) > 0]
    mode = "volume" if regime_mod.volume_quality(clean_bench)["usable"] else "price-only"
    reg_series = regime_mod.causal_regime_series(clean_bench, mode=mode)
    bd = [r["date"].date() if hasattr(r["date"], "date") else r["date"] for r in clean_bench]

    aligned: list[tuple[bool, bool]] = []
    j = -1
    for d in s.dates:
        while j + 1 < len(bd) and bd[j + 1] <= d:
            j += 1
        if j < 0:
            aligned.append((False, False))
        else:
            ok = bool(reg_series[j]["allow_long"])
            aligned.append((ok, not ok))

    counts: dict[str, int] = {}
    for row in reg_series:
        lbl = row["label"]
        counts[lbl] = counts.get(lbl, 0) + 1
    return aligned, {"volume_mode": mode, "state_counts": counts}


def run_single_backtest(
    csv_path: Path,
    strategy: str,
    regime_csv: Path | None = None,
    regime_ma: int = 200,
    timeout_secs: float = 60.0,
) -> dict:
    """Execute backtest.py CLI in offline JSON mode (kept for backward compatibility)."""
    cmd = [
        sys.executable,
        str(BACKTEST_SCRIPT),
        "run",
        "--csv",
        str(csv_path),
        "--strategy",
        strategy,
        "--json",
    ]
    if regime_csv is not None:
        cmd.extend(["--regime-csv", str(regime_csv), "--regime-ma", str(regime_ma)])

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
        raise RuntimeError(f"backtest.py timed out on {csv_path.name} ({strategy})") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"backtest.py failed on {csv_path.name} ({strategy}): {proc.stderr.strip() or proc.stdout.strip()}")
    return json.loads(proc.stdout)


def evaluate_ablation(
    csv_dir: Path = DEFAULT_CSV_DIR,
    regime_csv: Path = DEFAULT_REGIME_CSV,
    strategies: tuple[str, ...] = DEFAULT_STRATEGIES,
    modes: tuple[str, ...] = DEFAULT_MODES,
    regime_ma: int = 200,
    slippage_bps: float = 5.0,
    rf_pct: float = DEFAULT_RF_PCT,
    include_cost_sweep: bool = True,
    slippage_grid: tuple[float, ...] = DEFAULT_SLIPPAGE_GRID,
) -> dict:
    """Run paired 3-way causal ablation across all constituent CSVs in csv_dir."""
    files = sorted(p for p in csv_dir.glob("*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No OHLCV CSV files found in {csv_dir}")
    if not regime_csv.exists():
        raise FileNotFoundError(f"Regime benchmark CSV not found: {regime_csv}")

    ta_mod, regime_mod, bt_mod = _get_kernels()
    bench_raw = ta_mod.load_csv(str(regime_csv))
    bench_rows, _, _ = bt_mod.sanitize(bench_raw)

    # Pre-load all stock Series once in memory
    series_list = []
    skipped_files = []
    for p in files:
        try:
            s = bt_mod.build_series(ta_mod.load_csv(str(p)), p.stem)
            series_list.append(s)
        except Exception as exc:
            skipped_files.append({"symbol": p.stem, "error": str(exc)})

    if not series_list:
        raise RuntimeError(f"No usable CSV series loaded from {csv_dir}")

    # Precompute aligned regime arrays once per symbol
    sma200_regimes: dict[str, list[tuple[bool, bool]]] = {}
    sm_regimes: dict[str, list[tuple[bool, bool]]] = {}
    regime_sm_meta: dict = {}
    for s in series_list:
        bt_mod.attach_regime(s, bench_rows, regime_ma, regime_csv.stem)
        sma200_regimes[s.name] = list(s.regime)
        aligned_sm, meta = _align_regime_sm_to_series(s, bench_rows, regime_mod)
        sm_regimes[s.name] = aligned_sm
        if not regime_sm_meta:
            regime_sm_meta = meta
        s.regime = None

    cfg = bt_mod.Config(slippage_bps=slippage_bps, rf_pct=rf_pct)
    rows: list[dict] = []
    per_symbol_store: dict[tuple[str, str], dict[str, dict]] = {}
    bh_cagrs: list[float | None] = []
    bh_dds: list[float | None] = []
    bh_sharpes: list[float | None] = []
    sample_starts: list[str] = []
    sample_ends: list[str] = []
    sample_bars: list[int] = []

    for s in series_list:
        sample_starts.append(s.dates[0].isoformat())
        sample_ends.append(s.dates[-1].isoformat())
        sample_bars.append(s.n)
        bh = bt_mod.buy_and_hold(s, cfg, 0, s.n, cfg.capital)
        if bh:
            bh_cagrs.append(bh.get("cagr_pct"))
            bh_dds.append(bh.get("max_drawdown_pct"))
            bh_sharpes.append(bh.get("sharpe"))

    years_list: list[float] = []
    for strategy in strategies:
        params = bt_mod.make_params(strategy)
        for mode in modes:
            metrics_list: list[dict] = []
            cash_sharpes: list[float | None] = []
            blocked_bars_total = 0
            blocked_episodes_total = 0
            sym_map: dict[str, dict] = {}
            for s in series_list:
                if mode == "unconditional":
                    s.regime = None
                elif mode == "sma200":
                    s.regime = sma200_regimes[s.name]
                elif mode == "regime_sm":
                    s.regime = sm_regimes[s.name]
                else:
                    raise ValueError(f"Unknown ablation mode: {mode}")

                sig = bt_mod.build_signals(s, strategy, params)
                if s.n - sig["warmup"] < 2:
                    continue
                res = bt_mod.simulate(s, sig, params, cfg, 0, s.n, cfg.capital)
                m = bt_mod.summarize(res, cfg)
                metrics_list.append(m)
                sym_map[s.name] = m
                if m.get("years"):
                    years_list.append(float(m["years"]))

                s_bars, s_eps = count_suppressed_episodes(sig["entry_long"], s.regime, res["trades"], s.n)
                blocked_bars_total += int(m.get("blocked_by_regime", 0) or 0)
                blocked_episodes_total += s_eps
                cash_sharpes.append(cash_adjusted_sharpe(res["equity"], cfg.capital, res["trades"], rf_pct, bt_mod))

            per_symbol_store[(strategy, mode)] = sym_map
            rows.append({
                "strategy": strategy,
                "mode": mode,
                "regime_gated": mode != "unconditional",
                "universe_size": len(metrics_list),
                "total_trades": sum(int(m.get("trades", 0) or 0) for m in metrics_list),
                "blocked_entries": blocked_bars_total,
                "suppressed_episodes": blocked_episodes_total,
                "median_cagr_pct": _median_or_none([m.get("cagr_pct") for m in metrics_list]),
                "median_max_dd_pct": _median_or_none([m.get("max_drawdown_pct") for m in metrics_list]),
                "median_sharpe": _median_or_none([m.get("sharpe") for m in metrics_list]),
                "median_sharpe_cash_yield": _median_or_none(cash_sharpes),
                "median_win_rate_pct": _median_or_none([m.get("win_rate_pct") for m in metrics_list]),
                "median_expectancy_r": _median_or_none([m.get("expectancy_r") for m in metrics_list]),
                "median_exposure_pct": _median_or_none([m.get("exposure_pct") for m in metrics_list]),
            })

    # Paired statistical significance tests: each gated arm vs. unconditional on shared symbols
    paired_tests: list[dict] = []
    for strategy in strategies:
        base_map = per_symbol_store.get((strategy, "unconditional"), {})
        for mode in modes:
            if mode == "unconditional":
                continue
            cand_map = per_symbol_store.get((strategy, mode), {})
            common_syms = sorted(set(base_map) & set(cand_map))
            dd_diffs = [
                cand_map[sym]["max_drawdown_pct"] - base_map[sym]["max_drawdown_pct"]
                for sym in common_syms
                if cand_map[sym].get("max_drawdown_pct") is not None and base_map[sym].get("max_drawdown_pct") is not None
            ]
            cagr_diffs = [
                cand_map[sym]["cagr_pct"] - base_map[sym]["cagr_pct"]
                for sym in common_syms
                if cand_map[sym].get("cagr_pct") is not None and base_map[sym].get("cagr_pct") is not None
            ]
            paired_tests.append({
                "strategy": strategy,
                "mode": mode,
                "baseline": "unconditional",
                "n_paired": len(common_syms),
                "delta_max_dd_pp": {
                    "bootstrap": paired_bootstrap_ci(dd_diffs),
                    "wilcoxon": wilcoxon_signed_rank(dd_diffs),
                },
                "delta_cagr_pp": {
                    "bootstrap": paired_bootstrap_ci(cagr_diffs),
                    "wilcoxon": wilcoxon_signed_rank(cagr_diffs),
                },
            })

    # Slippage / cost sensitivity sweep (primary strategy = strategies[0])
    cost_sensitivity: list[dict] = []
    if include_cost_sweep and strategies:
        s0 = strategies[0]
        p0 = bt_mod.make_params(s0)
        for bps in slippage_grid:
            c_cfg = bt_mod.Config(slippage_bps=bps, rf_pct=rf_pct)
            for mode in modes:
                cagrs, dds = [], []
                for s in series_list:
                    s.regime = None if mode == "unconditional" else (sma200_regimes[s.name] if mode == "sma200" else sm_regimes[s.name])
                    sig = bt_mod.build_signals(s, s0, p0)
                    if s.n - sig["warmup"] < 2:
                        continue
                    res = bt_mod.simulate(s, sig, p0, c_cfg, 0, s.n, c_cfg.capital)
                    m = bt_mod.summarize(res, c_cfg)
                    cagrs.append(m.get("cagr_pct"))
                    dds.append(m.get("max_drawdown_pct"))
                cost_sensitivity.append({
                    "strategy": s0,
                    "mode": mode,
                    "slippage_bps": bps,
                    "median_cagr_pct": _median_or_none(cagrs),
                    "median_max_dd_pct": _median_or_none(dds),
                })

    n_variants = max(2, len(strategies) * len(modes))
    med_years = statistics.median(years_list) if years_list else None
    luck_hurdle_sharpe = (
        round(bt_mod.expected_max_z(n_variants) / math.sqrt(med_years), 2)
        if (med_years and med_years > 0)
        else None
    )

    return {
        "window": {
            "start_date": min(sample_starts),
            "end_date": max(sample_ends),
            "median_start_date": sorted(sample_starts)[len(sample_starts) // 2],
            "bars": int(statistics.median(sample_bars)),
            "min_bars": min(sample_bars),
            "max_bars": max(sample_bars),
            "benchmark_bars": len(bench_rows),
            "benchmark_start": bench_rows[0]["date"].date().isoformat(),
            "benchmark_end": bench_rows[-1]["date"].date().isoformat(),
            "median_years": round(med_years, 2) if med_years else None,
        },
        "regime_ma": regime_ma,
        "slippage_bps": slippage_bps,
        "rf_pct": rf_pct,
        "skipped_files": skipped_files,
        "regime_sm_meta": regime_sm_meta,
        "multiple_testing": {
            "n_variants": n_variants,
            "luck_hurdle_sharpe": luck_hurdle_sharpe,
        },
        "buy_hold_benchmark": {
            "universe_size": len(bh_cagrs),
            "median_cagr_pct": _median_or_none(bh_cagrs),
            "median_max_dd_pct": _median_or_none(bh_dds),
            "median_sharpe": _median_or_none(bh_sharpes),
        },
        "results": rows,
        "paired_tests": paired_tests,
        "cost_sensitivity": cost_sensitivity,
    }


def _fmt_metric(val: float | None, fmt: str, suffix: str = "") -> str:
    return "—" if val is None else f"{format(val, fmt)}{suffix}"


def _mode_label(mode: str) -> str:
    return {
        "unconditional": "Unconditional",
        "sma200": "200-DMA Gate",
        "regime_sm": "Regime State-Machine (Causal)",
    }.get(mode, mode)


def format_markdown_table(report: dict) -> str:
    """Format 3-way ablation results, paired stats, and cost sensitivity as Markdown."""
    win = report["window"]
    bh = report["buy_hold_benchmark"]
    mt = report.get("multiple_testing", {})
    lines = [
        f"Window: {win['start_date']} to {win['end_date']} "
        f"(median {win['bars']} stock bars, range {win['min_bars']}–{win['max_bars']}; "
        f"benchmark {win['benchmark_bars']} bars: {win['benchmark_start']} to {win['benchmark_end']}) | "
        f"Slippage: {report['slippage_bps']:g} bps | RF: {report['rf_pct']:g}% | "
        f"Luck hurdle Sharpe ({mt.get('n_variants', '—')} variants): {mt.get('luck_hurdle_sharpe', '—')}",
        "",
        "| Strategy | Mode | n | Trades | Suppressed Bars (Episodes) | Median CAGR | Median Max DD | Median Exposure | Median Win Rate | Sharpe (0% Cash) | Sharpe (6.5% Cash) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["results"]:
        sup_cell = "—" if r["mode"] == "unconditional" else f"{r['blocked_entries']} ({r['suppressed_episodes']})"
        lines.append(
            f"| `{r['strategy']}` | {_mode_label(r['mode'])} | {r['universe_size']} | {r['total_trades']} | "
            f"{sup_cell} | {_fmt_metric(r['median_cagr_pct'], '+.2f', '%')} | {_fmt_metric(r['median_max_dd_pct'], '.2f', '%')} | "
            f"{_fmt_metric(r['median_exposure_pct'], '.1f', '%')} | {_fmt_metric(r['median_win_rate_pct'], '.1f', '%')} | "
            f"{_fmt_metric(r['median_sharpe'], '.2f')} | {_fmt_metric(r['median_sharpe_cash_yield'], '.2f')} |"
        )
    lines.append(
        f"| `buy-and-hold` | Benchmark | {bh['universe_size']} | — | — | "
        f"{_fmt_metric(bh['median_cagr_pct'], '+.2f', '%')} | {_fmt_metric(bh['median_max_dd_pct'], '.2f', '%')} | "
        f"100.0% | — | {_fmt_metric(bh['median_sharpe'], '.2f')} | {_fmt_metric(bh['median_sharpe'], '.2f')} |"
    )

    if report.get("paired_tests"):
        lines.extend([
            "",
            "| Strategy | Mode vs. Unconditional | n | Median ΔMax DD (95% Boot CI) | Wilcoxon p (Improved) | Median ΔCAGR (95% Boot CI) | Wilcoxon p (Improved) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for pt in report["paired_tests"]:
            db = pt["delta_max_dd_pp"]["bootstrap"]
            dw = pt["delta_max_dd_pp"]["wilcoxon"]
            cb = pt["delta_cagr_pp"]["bootstrap"]
            cw = pt["delta_cagr_pp"]["wilcoxon"]
            dp = "—" if dw["p_value"] is None else f"{dw['p_value']:.4f}"
            cp = "—" if cw["p_value"] is None else f"{cw['p_value']:.4f}"
            lines.append(
                f"| `{pt['strategy']}` | {_mode_label(pt['mode'])} | {pt['n_paired']} | "
                f"{_fmt_metric(db['median'], '+.2f', ' pp')} [{_fmt_metric(db['ci_low'], '+.2f')}, {_fmt_metric(db['ci_high'], '+.2f')}] | "
                f"{dp} ({dw['improved']}/{pt['n_paired']}) | "
                f"{_fmt_metric(cb['median'], '+.2f', ' pp')} [{_fmt_metric(cb['ci_low'], '+.2f')}, {_fmt_metric(cb['ci_high'], '+.2f')}] | "
                f"{cp} ({cw['improved']}/{pt['n_paired']}) |"
            )

    if report.get("cost_sensitivity"):
        lines.extend([
            "",
            "| Strategy | Mode | Slippage (bps) | Median CAGR | Median Max DD |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ])
        for cs in report["cost_sensitivity"]:
            lines.append(
                f"| `{cs['strategy']}` | {_mode_label(cs['mode'])} | {cs['slippage_bps']:g} | "
                f"{_fmt_metric(cs['median_cagr_pct'], '+.2f', '%')} | {_fmt_metric(cs['median_max_dd_pct'], '.2f', '%')} |"
            )
    return "\n".join(lines)


def download_ablation_data(period: str = "10y", out_dir: Path = ABLATION_DATA_DIR) -> tuple[Path, Path]:
    """Download multi-year OHLCV data into an isolated ablation directory (never overwrites data/)."""
    import yfinance as yf

    sys.path.insert(0, str(PROJECT_DIR))
    import run_pipeline

    stock_dir = out_dir / "nifty50"
    stock_dir.mkdir(parents=True, exist_ok=True)
    symbols = sorted(run_pipeline.NIFTY50_SECTORS.keys())
    yf_tickers = [f"{s}.NS" for s in symbols]
    print(f"Downloading {period} ablation history for {len(yf_tickers)} symbols into {out_dir}...")
    raw = yf.download(
        tickers=yf_tickers,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    saved = 0
    for sym, ticker in zip(symbols, yf_tickers):
        try:
            sub = raw[ticker] if len(yf_tickers) > 1 else raw
            if run_pipeline._save_ohlcv_csv(sub, stock_dir / f"{sym}.csv"):
                saved += 1
        except Exception:
            continue
    nifty_df = yf.download("^NSEI", period=period, interval="1d", auto_adjust=False, progress=False)
    bench_csv = out_dir / "NIFTY.csv"
    run_pipeline._save_ohlcv_csv(nifty_df, bench_csv)
    print(f"Saved {saved}/{len(symbols)} ablation stock CSVs + NIFTY.csv in {out_dir}.")
    return stock_dir, bench_csv


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ArthaSignal 3-way causal regime-gating ablation benchmark.")
    default_dir = (ABLATION_DATA_DIR / "nifty50") if (ABLATION_DATA_DIR / "nifty50").exists() else DEFAULT_CSV_DIR
    default_bench = (ABLATION_DATA_DIR / "NIFTY.csv") if (ABLATION_DATA_DIR / "NIFTY.csv").exists() else DEFAULT_REGIME_CSV
    parser.add_argument("--csv-dir", type=Path, default=default_dir, help="Directory of stock OHLCV CSVs.")
    parser.add_argument("--regime-csv", type=Path, default=default_bench, help="Benchmark CSV for regime gating.")
    parser.add_argument("--regime-ma", type=int, default=200, help="Benchmark moving-average period (default: 200).")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="Adverse slippage per fill in bps (default: 5).")
    parser.add_argument("--download", choices=("5y", "10y"), help="Download isolated history into data/ablation/ before running.")
    parser.add_argument("--out-json", type=Path, help="Optional path to save structured JSON report atomically.")
    parser.add_argument("--no-cost-sweep", action="store_true", help="Skip slippage sensitivity sweep.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON instead of Markdown.")
    args = parser.parse_args()

    csv_dir, regime_csv = args.csv_dir, args.regime_csv
    if args.download:
        csv_dir, regime_csv = download_ablation_data(period=args.download)

    report = evaluate_ablation(
        csv_dir=csv_dir,
        regime_csv=regime_csv,
        regime_ma=args.regime_ma,
        slippage_bps=args.slippage_bps,
        include_cost_sweep=not args.no_cost_sweep,
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
