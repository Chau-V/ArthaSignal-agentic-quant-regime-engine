#!/usr/bin/env python3
"""ArthaSignal — Reproducible Offline Regime-Gating Ablation Benchmark.

Evaluates whether macro regime conditioning (--regime-csv benchmark 200-DMA gate)
improves risk-adjusted downside control across deterministic technical rulesets on
the local OHLCV universe using `.agents/skills/backtest-lab/scripts/backtest.py`
with realistic Indian delivery costs, STT, stamp duty, GST, and slippage.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
BACKTEST_SCRIPT = PROJECT_DIR / ".agents" / "skills" / "backtest-lab" / "scripts" / "backtest.py"
DEFAULT_CSV_DIR = PROJECT_DIR / "data" / "nifty50"
DEFAULT_REGIME_CSV = PROJECT_DIR / "data" / "NIFTY.csv"
DEFAULT_STRATEGIES = ("donchian-breakout", "sma-cross", "52w-high")


def _median_or_none(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return round(statistics.median(clean), 2) if clean else None


def run_single_backtest(
    csv_path: Path,
    strategy: str,
    regime_csv: Path | None = None,
    regime_ma: int = 200,
) -> dict:
    """Execute backtest.py in offline JSON mode for a single symbol CSV."""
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
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"backtest.py failed on {csv_path.name} ({strategy}): {proc.stderr.strip() or proc.stdout.strip()}")
    return json.loads(proc.stdout)


def evaluate_ablation(
    csv_dir: Path = DEFAULT_CSV_DIR,
    regime_csv: Path = DEFAULT_REGIME_CSV,
    strategies: tuple[str, ...] = DEFAULT_STRATEGIES,
    regime_ma: int = 200,
) -> dict:
    """Run paired Unconditional vs. Regime-Gated ablation across all CSVs in csv_dir."""
    files = sorted(p for p in csv_dir.glob("*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No OHLCV CSV files found in {csv_dir}")
    if not regime_csv.exists():
        raise FileNotFoundError(f"Regime benchmark CSV not found: {regime_csv}")

    rows: list[dict] = []
    bh_cagrs: list[float | None] = []
    bh_dds: list[float | None] = []
    bh_sharpes: list[float | None] = []
    sample_window: dict[str, str | int | None] = {"start_date": None, "end_date": None, "bars": None}

    for strategy in strategies:
        for gated in (False, True):
            metrics_list: list[dict] = []
            blocked_total = 0
            for csv_path in files:
                out = run_single_backtest(
                    csv_path=csv_path,
                    strategy=strategy,
                    regime_csv=regime_csv if gated else None,
                    regime_ma=regime_ma,
                )
                m = out["metrics"]
                metrics_list.append(m)
                blocked_total += int(m.get("blocked_by_regime", 0) or 0)

                if sample_window["start_date"] is None:
                    sample_window = {
                        "start_date": m.get("start_date"),
                        "end_date": m.get("end_date"),
                        "bars": m.get("bars"),
                    }
                if strategy == strategies[0] and not gated:
                    bh = out.get("buy_hold", {})
                    bh_cagrs.append(bh.get("cagr_pct"))
                    bh_dds.append(bh.get("max_drawdown_pct"))
                    bh_sharpes.append(bh.get("sharpe"))

            rows.append({
                "strategy": strategy,
                "regime_gated": gated,
                "universe_size": len(metrics_list),
                "total_trades": sum(int(m.get("trades", 0) or 0) for m in metrics_list),
                "blocked_entries": blocked_total,
                "median_cagr_pct": _median_or_none([m.get("cagr_pct") for m in metrics_list]),
                "median_max_dd_pct": _median_or_none([m.get("max_drawdown_pct") for m in metrics_list]),
                "median_sharpe": _median_or_none([m.get("sharpe") for m in metrics_list]),
                "median_win_rate_pct": _median_or_none([m.get("win_rate_pct") for m in metrics_list]),
                "median_expectancy_r": _median_or_none([m.get("expectancy_r") for m in metrics_list]),
                "median_exposure_pct": _median_or_none([m.get("exposure_pct") for m in metrics_list]),
            })

    return {
        "window": sample_window,
        "regime_ma": regime_ma,
        "buy_hold_benchmark": {
            "universe_size": len(bh_cagrs),
            "median_cagr_pct": _median_or_none(bh_cagrs),
            "median_max_dd_pct": _median_or_none(bh_dds),
            "median_sharpe": _median_or_none(bh_sharpes),
        },
        "results": rows,
    }


def _fmt_metric(val: float | None, fmt: str, suffix: str = "") -> str:
    return "—" if val is None else f"{format(val, fmt)}{suffix}"


def format_markdown_table(report: dict) -> str:
    """Format ablation results as a concise Markdown table."""
    win = report["window"]
    bh = report["buy_hold_benchmark"]
    lines = [
        f"Window: {win['start_date']} to {win['end_date']} ({win['bars']} bars) | "
        f"Regime gate: Benchmark > {report['regime_ma']} DMA",
        "",
        "| Strategy | Mode | Trades (Blocked) | Median CAGR | Median Max DD | Median Exposure | Median Win Rate | Median Sharpe |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["results"]:
        mode = "Regime-Gated" if r["regime_gated"] else "Unconditional"
        lines.append(
            f"| `{r['strategy']}` | {mode} | {r['total_trades']} ({r['blocked_entries']}) | "
            f"{_fmt_metric(r['median_cagr_pct'], '+.2f', '%')} | {_fmt_metric(r['median_max_dd_pct'], '.2f', '%')} | "
            f"{_fmt_metric(r['median_exposure_pct'], '.1f', '%')} | {_fmt_metric(r['median_win_rate_pct'], '.1f', '%')} | "
            f"{_fmt_metric(r['median_sharpe'], '.2f')} |"
        )
    lines.append(
        f"| `buy-and-hold` | Benchmark (n={bh['universe_size']}) | — | "
        f"{_fmt_metric(bh['median_cagr_pct'], '+.2f', '%')} | {_fmt_metric(bh['median_max_dd_pct'], '.2f', '%')} | "
        f"100.0% | — | {_fmt_metric(bh['median_sharpe'], '.2f')} |"
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ArthaSignal offline regime-gating ablation benchmark.")
    parser.add_argument("--csv-dir", type=Path, default=DEFAULT_CSV_DIR, help="Directory of stock OHLCV CSVs.")
    parser.add_argument("--regime-csv", type=Path, default=DEFAULT_REGIME_CSV, help="Benchmark CSV for regime gating.")
    parser.add_argument("--regime-ma", type=int, default=200, help="Benchmark moving-average period (default: 200).")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON instead of Markdown.")
    args = parser.parse_args()

    report = evaluate_ablation(csv_dir=args.csv_dir, regime_csv=args.regime_csv, regime_ma=args.regime_ma)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
