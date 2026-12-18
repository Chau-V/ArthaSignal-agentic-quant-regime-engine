"""Deterministic offline unit tests for ArthaSignal quantitative engines and hygiene."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SKILLS_DIR = PROJECT_DIR / ".agents" / "skills"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import run_ablation  # noqa: E402
import run_pipeline  # noqa: E402


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ta = _load_module("arthasignal_test_ta", SKILLS_DIR / "technical-analysis" / "scripts" / "ta.py")
momentum = _load_module("arthasignal_test_momentum", SKILLS_DIR / "momentum-scanner" / "scripts" / "momentum.py")


def _synthetic_bars(closes: list[float], start_date: datetime | None = None) -> list[dict]:
    base_dt = start_date or datetime(2025, 1, 1)
    rows = []
    for idx, close in enumerate(closes):
        rows.append({
            "date": base_dt + timedelta(days=idx),
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": float(close),
            "volume": 1_000_000.0,
        })
    return rows


class TestRelativeStrengthMath(unittest.TestCase):
    """Verify 40/20/20/20 recency-weighted RS calculations and cross-sectional ranking."""

    def test_weighted_return_40_20_20_20_exact(self) -> None:
        # 253 bars: indices 0..252 so c[-1] vs c[-1-k] covers k in {63, 126, 189, 252}
        closes = [100.0] * 253
        closes[-1 - 252] = 100.0  # 12M base
        closes[-1 - 189] = 120.0  # 9M base
        closes[-1 - 126] = 125.0  # 6M base
        closes[-1 - 63] = 150.0   # 3M base
        closes[-1] = 180.0        # Latest close

        r3m = (180.0 / 150.0 - 1.0) * 100.0   # +20%
        r6m = (180.0 / 125.0 - 1.0) * 100.0   # +44%
        r9m = (180.0 / 120.0 - 1.0) * 100.0   # +50%
        r12m = (180.0 / 100.0 - 1.0) * 100.0  # +80%
        expected = 0.40 * r3m + 0.20 * r6m + 0.20 * r9m + 0.20 * r12m

        score, rets, partial = momentum.weighted_return(closes)
        self.assertFalse(partial)
        self.assertAlmostEqual(rets["3m"], r3m, places=6)
        self.assertAlmostEqual(rets["6m"], r6m, places=6)
        self.assertAlmostEqual(rets["9m"], r9m, places=6)
        self.assertAlmostEqual(rets["12m"], r12m, places=6)
        self.assertAlmostEqual(score, expected, places=6)

    def test_rs_table_cross_sectional_ranking(self) -> None:
        n = 260
        leader_closes = [100.0 * (1.002 ** i) for i in range(n)]
        mid_closes = [100.0 * (1.0008 ** i) for i in range(n)]
        laggard_closes = [100.0 * (0.999 ** i) for i in range(n)]
        bench_closes = [100.0 * (1.0005 ** i) for i in range(n)]

        stocks = [
            momentum.build_stock(_synthetic_bars(laggard_closes), "LAG"),
            momentum.build_stock(_synthetic_bars(leader_closes), "LEAD"),
            momentum.build_stock(_synthetic_bars(mid_closes), "MID"),
        ]
        bench = {"name": "NIFTY", "rows": _synthetic_bars(bench_closes)}
        rows, skipped, bench_rating = momentum.rs_table(stocks, bench)

        self.assertEqual(skipped, [])
        self.assertEqual([r["symbol"] for r in rows], ["LEAD", "MID", "LAG"])
        self.assertEqual(rows[0]["rating"], 99)
        self.assertEqual(rows[-1]["rating"], 1)
        self.assertIsNotNone(bench_rating)
        self.assertGreaterEqual(bench_rating, 1)
        self.assertLessEqual(bench_rating, 99)


class TestWilderRSI(unittest.TestCase):
    """Verify Wilder RSI(14) smoothing, edge cases, and warm-up alignment."""

    def test_wilder_rsi14_manual_reference(self) -> None:
        closes = [
            44.34, 44.09, 44.15, 43.61, 44.33,
            44.83, 45.10, 45.42, 45.84, 46.08,
            45.89, 46.03, 45.61, 46.28, 46.28,
            46.00, 46.03, 46.41, 46.22, 45.64,
        ]
        vals = ta.rsi(closes, 14)
        self.assertEqual(len(vals), len(closes))
        self.assertTrue(all(v is None for v in vals[:14]))

        # First RSI(14) at index 14 uses simple mean of initial 14 gains/losses
        gains = [max(0.0, closes[i] - closes[i - 1]) for i in range(1, 15)]
        losses = [max(0.0, closes[i - 1] - closes[i]) for i in range(1, 15)]
        ag = sum(gains) / 14.0
        al = sum(losses) / 14.0
        expected_14 = 100.0 - 100.0 / (1.0 + ag / al)
        self.assertAlmostEqual(vals[14], expected_14, places=6)

        # Next bar uses Wilder smoothing: (prev_avg * 13 + curr) / 14
        g15 = max(0.0, closes[15] - closes[14])
        l15 = max(0.0, closes[14] - closes[15])
        ag = (ag * 13.0 + g15) / 14.0
        al = (al * 13.0 + l15) / 14.0
        expected_15 = 100.0 - 100.0 / (1.0 + ag / al)
        self.assertAlmostEqual(vals[15], expected_15, places=6)

    def test_wilder_rsi14_edge_cases(self) -> None:
        up = [100.0 + i for i in range(20)]
        flat = [100.0] * 20
        self.assertEqual(ta.rsi(up, 14)[-1], 100.0)
        self.assertEqual(ta.rsi(flat, 14)[-1], 50.0)


class TestRegimeGating(unittest.TestCase):
    """Verify regime state mapping and regime-conditioned signal exposure gating."""

    def test_detect_regime_label_mapping(self) -> None:
        self.assertEqual(run_pipeline.detect_regime_label({"regime": {"label": "Confirmed uptrend"}}), "confirmed")
        self.assertEqual(run_pipeline.detect_regime_label({"regime": {"label": "Uptrend under pressure"}}), "pressure")
        self.assertEqual(run_pipeline.detect_regime_label({"regime": {"label": "Rally attempt"}}), "rally")
        self.assertEqual(run_pipeline.detect_regime_label({"regime": {"label": "Market in correction"}}), "correction")
        self.assertEqual(run_pipeline.detect_regime_label({"status": "Defensive bear regime"}), "correction")

    def test_momentum_regime_gates(self) -> None:
        self.assertEqual(momentum.regime_gate("correction")["max_new"], 0)
        self.assertEqual(momentum.regime_gate("rally")["max_new"], 1)
        self.assertEqual(momentum.regime_gate("pressure")["max_new"], 2)
        self.assertEqual(momentum.regime_gate("confirmed")["max_new"], 5)
        with self.assertRaises(ValueError):
            momentum.regime_gate("unknown-regime")


class TestHygieneAndArtifacts(unittest.TestCase):
    """Verify zero legacy branding, no 'dashboard' terminology, and no local path leaks."""

    FORBIDDEN_LITERALS = (
        "dashboard",
        "antigravity",
        "india trading skills",
        "india-stock-momentum-dashboard",
        "nifty 50 momentum dashboard",
        "momentum.yml",
        "run_momentum_scan",
        "live_dashboard_server",
        "nifty50_momentum_lab",
        "d:\\cv\\",
        "d:/cv/",
    )

    def _assert_clean_text(self, text: str, label: str) -> None:
        lowered = text.lower()
        for token in self.FORBIDDEN_LITERALS:
            self.assertNotIn(token, lowered, msg=f"Forbidden token {token!r} found in {label}")

    def test_sanitize_watchlist_strips_local_paths(self) -> None:
        raw_path = str(PROJECT_DIR / "data" / "nifty50" / "TCS.csv")
        bench_path = str(PROJECT_DIR / "data" / "NIFTY.csv")
        cleaned = run_pipeline._sanitize_watchlist([
            {
                "symbol": "TCS",
                "source": raw_path,
                "handoff": f"python3 .agents/skills/breakout-planner/scripts/breakout.py check --csv {raw_path} --benchmark-csv {bench_path}",
            }
        ])
        self.assertEqual(cleaned[0]["source"], "data/nifty50/TCS.csv")
        self.assertNotIn("D:\\", cleaned[0]["handoff"])
        self.assertNotIn("D:/", cleaned[0]["handoff"])
        self.assertIn("data/nifty50/TCS.csv", cleaned[0]["handoff"])
        self.assertIn("data/NIFTY.csv", cleaned[0]["handoff"])

    def test_generated_html_and_json_hygiene(self) -> None:
        sample_payload = {
            "as_of": "2026-12-18",
            "generated_at_ist": "2026-12-18 14:45:00 IST",
            "india_vix": 14.2,
            "nifty_index": None,
            "regime_label": "confirmed",
            "regime_detail": {"regime": {"label": "Confirmed uptrend"}},
            "bench_rating": 55,
            "candidates": 1,
            "watchlist": [
                {
                    "symbol": "TCS",
                    "close": 4100.0,
                    "source": "data/nifty50/TCS.csv",
                    "signals": ["RS leader"],
                    "flags": [],
                    "rs_rating": 92,
                    "score": 68.5,
                    "reason": "RS leader near 52-week high",
                }
            ],
            "rejected": {"bursts": 0, "pivots": 0},
            "stocks": [
                {
                    "symbol": "TCS",
                    "sector": "IT Services",
                    "close": 4100.0,
                    "day_chg_pct": 1.2,
                    "rs_rating": 92,
                    "returns": {"3m": 12.5, "6m": 18.0, "9m": 22.0, "12m": 28.0},
                    "from_high_pct": -1.5,
                    "rs_line_state": "new high with price",
                    "rs_new_high": True,
                    "rsi14": 62.4,
                    "above_sma50": True,
                    "above_sma200": True,
                    "avg_turnover_cr": 1250.0,
                    "sparkline": [4000.0, 4050.0, 4100.0],
                }
            ],
        }
        payload_json = json.dumps(sample_payload, ensure_ascii=False)
        self._assert_clean_text(payload_json, "sample_payload JSON")

        html = run_pipeline.build_report_html(sample_payload)
        self._assert_clean_text(html, "build_report_html() output")
        self.assertIn("ArthaSignal — Agentic Quantitative &amp; Regime-Gated Engine", html)
        self.assertIn("Tool-grounded Agentic AI, regime-conditioned non-stationary time-series inference &amp; cross-sectional factor engine</p>", html)
        self.assertIn("· Last Scan:", html)
        self.assertIn("h-8 inline-flex items-center", html)
        self.assertNotIn("TIER-1 DETERMINISTIC ENGINE", html)

    def test_project_surfaces_hygiene(self) -> None:
        files_to_check = [
            PROJECT_DIR / "serve_engine.py",
            PROJECT_DIR / "streamlit_app.py",
            PROJECT_DIR / "run_ablation.py",
            PROJECT_DIR / "arthasignal_lab.ipynb",
            PROJECT_DIR / ".github" / "workflows" / "deploy.yml",
            PROJECT_DIR / ".streamlit" / "config.toml",
            PROJECT_DIR / ".gitignore",
        ]
        readme = PROJECT_DIR / "README.md"
        if readme.exists():
            files_to_check.append(readme)

        for path in files_to_check:
            self.assertTrue(path.exists(), msg=f"Missing required project file: {path.name}")
            self._assert_clean_text(path.read_text(encoding="utf-8"), path.name)

        streamlit_src = (PROJECT_DIR / "streamlit_app.py").read_text(encoding="utf-8")
        self.assertIn("ArthaSignal — Agentic Quantitative &amp; Regime-Gated Engine", streamlit_src)
        self.assertIn("Tool-grounded Agentic AI, regime-conditioned non-stationary time-series inference &amp; cross-sectional factor engine\n", streamlit_src)
        self.assertIn("· Last Scan:", streamlit_src)
        self.assertIn("height:2.15rem", streamlit_src)
        self.assertNotIn("TIER-1 DETERMINISTIC ENGINE", streamlit_src)


class TestAblationBenchmark(unittest.TestCase):
    """Verify offline regime-gating ablation runner on synthetic daily bars."""

    def test_evaluate_ablation_and_markdown_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_dir = root / "universe"
            csv_dir.mkdir()
            bench_csv = root / "BENCH.csv"

            # Build 260 synthetic trading days with alternating rally/pullback legs
            base_dt = datetime(2025, 1, 1)
            lines = ["Date,Open,High,Low,Close,Volume"]
            bench_lines = ["Date,Open,High,Low,Close,Volume"]
            px = 100.0
            bpx = 1000.0
            for idx in range(260):
                dt_str = (base_dt + timedelta(days=idx)).strftime("%Y-%m-%d")
                step = 1.003 if (idx % 40) < 25 else 0.996
                px *= step
                bpx *= 1.001 if idx < 180 else 0.998
                lines.append(f"{dt_str},{px*0.998:.2f},{px*1.01:.2f},{px*0.99:.2f},{px:.2f},1000000")
                bench_lines.append(f"{dt_str},{bpx*0.999:.2f},{bpx*1.005:.2f},{bpx*0.995:.2f},{bpx:.2f},5000000")

            (csv_dir / "SYNTH.csv").write_text("\n".join(lines), encoding="utf-8")
            bench_csv.write_text("\n".join(bench_lines), encoding="utf-8")

            report = run_ablation.evaluate_ablation(
                csv_dir=csv_dir,
                regime_csv=bench_csv,
                strategies=("donchian-breakout",),
                regime_ma=50,
            )
            self.assertEqual(len(report["results"]), 2)
            self.assertFalse(report["results"][0]["regime_gated"])
            self.assertTrue(report["results"][1]["regime_gated"])
            md = run_ablation.format_markdown_table(report)
            self.assertIn("donchian-breakout", md)
            self.assertIn("Regime-Gated", md)
            self.assertIn("buy-and-hold", md)


if __name__ == "__main__":
    unittest.main()
