# ArthaSignal — Agentic Quantitative & Regime-Gated Engine

*Built by Chau* · [Repository](https://github.com/Chau-V/ArthaSignal-agentic-quant-regime-engine) · [Live Interactive System (GitHub Pages)](https://chau-v.github.io/ArthaSignal-agentic-quant-regime-engine/)

An applied AI and quantitative inference engine investigating **tool-grounded agentic reasoning** and **regime-conditioned decisioning** on noisy, non-stationary financial time series (evaluated empirically on the 50-constituent NSE NIFTY 50 microstructure testbed). Rather than permitting an LLM to compute returns, indicators, or risk metrics in-context, ArthaSignal enforces strict separation between stochastic natural-language reasoning and **deterministic Python inference kernels** (regime.py, momentum.py, ta.py, backtest.py, and 35 modular skills in [.agents/skills/](.agents/skills/)) communicating exclusively over structured JSON contracts.

## Applied AI Research Focus & Hypotheses

* **RQ1 — Zero-Hallucination Agent-Tool Decoupling:** Can typed JSON contracts (`--json`) across modular domain kernels eliminate arithmetic and time-series drift while preserving human-auditable rationales?
* **RQ2 — Regime Conditioning as an Inductive Bias:** Does conditioning cross-sectional momentum qualification on a macro state-machine (Confirmed, Pressure, Rally, Correction) reduce tail drawdowns compared to unconditional rule execution?
* **RQ3 — Explainability & Sample Efficiency:** On limited daily equity histories ($N \approx 500$ bars per asset), how do transparent, low-degree-of-freedom factor rankings and state-machine gates behave relative to transaction costs and drawdown risk?

## Two-Tier Hybrid Architecture

To maintain strict governance and reproducibility in production while enabling agentic workflows:

1. **Tier 1 — Deterministic Inference & Feature Pipeline ([run_pipeline.py](run_pipeline.py)):** Runs a reproducible, scheduled Python DAG (yfinance ingestion → regime.py → momentum.py → ta.py) with zero LLM latency or stochasticity across five synchronized delivery surfaces.
2. **Tier 2 — Tool-Grounded Agentic Skill Layer ([.agents/skills/](.agents/skills/)):** Exposes 35 self-contained CLI modules (SKILL.md + `--json` schemas) and pre-trade governance gates (trading-discipline, position-sizing, backtest-lab) invoked on demand by reasoning agents for hypothesis validation, risk auditing, and offline ablation ([run_ablation.py](run_ablation.py)).

```mermaid
flowchart LR
    Ingest["Batch Time-Series Ingestion (50 .NS + ^NSEI + ^INDIAVIX)"] --> Normalize["OHLCV & IST (+05:30) Normalization"]
    Normalize --> Regime["Tier-1 Kernel: regime.py (Macro State Machine)"]
    Regime -->|"--regime gate"| Momentum["Tier-1 Kernel: momentum.py (40/20/20/20 RS & Scan)"]
    Normalize --> Momentum
    Momentum --> TA["Tier-1 Kernel: ta.py (Wilder RSI-14, DMAs, Turnover)"]
    TA --> Orchestrator["run_pipeline.py (JSON + CSV + HTML Builder)"]
    Orchestrator --> S1["output/arthasignal_report.html (Static Report)"]
    Orchestrator --> S2["serve_engine.py (Starlette + Uvicorn ASGI :8765)"]
    Orchestrator --> S3["streamlit_app.py (Live Signal Console)"]
    Orchestrator --> S4["arthasignal_lab.ipynb (Jupyter Research Lab)"]
    Orchestrator --> S5[".github/workflows/deploy.yml (CI + GitHub Pages)"]
    Normalize --> Ablation["run_ablation.py + backtest.py (Offline Ablation)"]
    Skills[".agents/skills/ (35 Tier-2 --json Agent Tools)"] -.->|"Typed Contracts"| Regime
```

## Methodological Foundations, Feature Engineering & Inference Pipeline

### 1. Batch Time-Series Ingestion & Timezone Normalization

* Threaded yfinance ingestion fetches **2 years** of daily OHLCV bars (`auto_adjust=False`) across 50 equity series, benchmark index **^NSEI**, and volatility index **^INDIAVIX**.
* Intraday **1m bars (5d)** for ^NSEI are timezone-normalized from UTC to **IST (+05:30)** and merged with fast_info quotes to capture session Open / High / Low timestamps and rolling **52-week High/Low** dates.

### 2. Macro Market Regime State-Machine (regime.py)

Evaluates macro market stability prior to cross-sectional selection directly from index price/volume tape:

* Tracks **25-session distribution-day clusters**, **correction / rally-attempt / follow-through-day state transitions**, **50 / 200 DMA alignment**, **52-week drawdown depth**, and **India VIX** into a **0–100 composite risk score**.
* Maps the active regime state $s_t$ to a discrete position-admission ceiling $g(s_t)$ (REGIME_GATES in momentum.py):

```math
g(s_t) = \begin{cases} 0, & s_t = \text{Correction} \\ 1, & s_t = \text{Rally Attempt} \\ 2, & s_t = \text{Uptrend Under Pressure} \\ 5, & s_t = \text{Confirmed Uptrend} \end{cases}
```

### 3. Cross-Sectional Factor Ranking & Signal Gating (momentum.py)

* **Recency-Weighted Relative Strength (1–99 Percentile Rank):** Aggregates cumulative returns over 63 (3M), 126 (6M), 189 (9M), and 252 (12M) trading sessions and maps each asset $i$ against peers $j \neq i$ via mid-rank percentile scaling:

```math
\begin{aligned}
\mathrm{RS}_{\mathrm{raw}, i} &= 0.40 \cdot R_{3\mathrm{M}, i} + 0.20 \cdot R_{6\mathrm{M}, i} + 0.20 \cdot R_{9\mathrm{M}, i} + 0.20 \cdot R_{12\mathrm{M}, i} \\
\mathrm{RS}_i &= \mathrm{clip}\!\left(\mathrm{round}\!\left(1 + 98 \cdot \frac{|\{j : \mathrm{RS}_{\mathrm{raw}, j} < \mathrm{RS}_{\mathrm{raw}, i}\}| + 0.5\,|\{j : \mathrm{RS}_{\mathrm{raw}, j} = \mathrm{RS}_{\mathrm{raw}, i}\}|}{N - 1}\right), 1, 99\right)
\end{aligned}
```

* **Regime-Conditioned Scanning (scan):** Ranks momentum bursts (+4%+ out of a quiet base on rising volume), episodic pivots (+5%+ opening gaps on ≥ 3x 50-day volume), and RS leaders near 52-week highs conditioned on `--regime`, applying microstructure penalties for NSE 2 / 5 / 10 / 20% circuit bands, upper-circuit locks, and illiquidity.

### 4. Technical Feature Enrichment (ta.py & pandas)

Computes **50 / 200 DMA** trend flags, **20-day average turnover (₹ Cr)**, **60-day sparkline vectors**, and **Wilder RSI(14)** using Wilder's smoothed gain/loss recursion initialized at $t = 14$ with simple 14-bar mean gain and loss ($\bar{g}$ and $\bar{l}$):

```math
\bar{g}_t = \frac{13\,\bar{g}_{t-1} + g_t}{14}, \qquad \bar{l}_t = \frac{13\,\bar{l}_{t-1} + l_t}{14}, \qquad \mathrm{RSI}_t = 100 - \frac{100}{1 + \bar{g}_t / \bar{l}_t}
```

### 5. Modular Agentic Skill Library (35 Skills)

Encompasses 35 domain-specific deterministic Python modules across **Market & Macro** (*market-regime, macro-regime, market-breadth, fii-dii-flows, sector-rotation*), **Factor & Pattern Engines** (*momentum-scanner, breakout-planner, exhaustion-reversal, rsi-divergence, fibonacci-trading, pair-trading*), **Validation & Risk** (*backtest-lab, position-sizing, risk-reward-ratio, stop-loss-strategies, trailing-stops*), and **Market Microstructure & Governance** (*indian-market-structure, fno-options-analysis, fundamental-screening, trading-costs, trading-discipline*).

## Empirical Evaluation & Regime-Gating Ablation

To test **RQ2** empirically without look-ahead bias, [run_ablation.py](run_ablation.py) executes paired offline backtests via [.agents/skills/backtest-lab/scripts/backtest.py](.agents/skills/backtest-lab/scripts/backtest.py) across all 50 local constituent CSVs (2024-12-18 to 2026-12-18, 496 daily bars): signals are evaluated on bar close, filled at the **next bar open**, charged full Indian delivery frictions (Zerodha brokerage, STT, stamp duty, GST, 5 bps slippage), and evaluated against a 6.5% annualized risk-free rate.

| Strategy | Mode | Trades (Blocked) | Median CAGR | Median Max DD | Median Exposure | Median Win Rate | Median Sharpe |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| donchian-breakout | Unconditional | 441 (0) | -2.25% | -20.28% | 35.5% | 31.7% | -0.57 |
| donchian-breakout | Regime-Gated | 151 (989) | -0.32% | -9.59% | 11.4% | 33.3% | -0.84 |
| sma-cross | Unconditional | 268 (0) | -2.32% | -22.20% | 38.8% | 33.3% | -0.60 |
| sma-cross | Regime-Gated | 87 (181) | -1.25% | -10.24% | 9.8% | 50.0% | -1.01 |
| 52w-high | Unconditional | 68 (0) | -0.73% | -5.96% | 2.0% | 0.0% | -1.54 |
| 52w-high | Regime-Gated | 39 (89) | +0.00% | -3.59% | 0.9% | 0.0% | -1.77 |
| buy-and-hold | Benchmark (n=50) | — | +6.72% | -26.96% | 100.0% | — | 0.14 |

**Key Empirical Findings:**
* **Consistent Downside Compression:** Conditioning entries on NIFTY > 200 DMA blocked 989 (donchian-breakout), 181 (sma-cross), and 89 (52w-high) adverse-regime entries, **halving median maximum drawdown** (-20.28% → -9.59%; -22.20% → -10.24%) and improving median CAGR across all three strategy families.
* **Negative/Null Benchmark Result:** Over this choppy 2-year window, naive single-asset trend rules net of Indian delivery costs underperformed passive buy-and-hold (+6.72% median CAGR, -26.96% median Max DD), and 52w-high suffered from small-sample sparsity (39–68 trades across 50 symbols due to the 252-bar lookback warm-up).
* **Risk-Free Cash Drag in Sharpe:** Because backtest.py models **0% return on idle cash** while subtracting a 6.5% risk-free rate, lowering exposure (35.5% → 11.4%) shrinks portfolio volatility faster than excess return closes the 6.5% hurdle, depressing Sharpe even when CAGR and drawdown strictly improve—highlighting why risk-free cash yield (e.g., liquid T-bills) should be modeled in low-exposure regime strategies.

## Methodological Limitations & Threats to Validity

1. **Survivorship & Universe Bias:** Evaluating current index constituents over historical windows introduces upward return bias; multi-year empirical claims require point-in-time constituent membership.
2. **Price Adjustment Trade-Off (`auto_adjust=False`):** Retains split-adjusted nominal levels matching exchange/broker charts, but omits dividend yield in total-return comparisons.
3. **State-Machine Hysteresis & Regime Lag:** Distribution-day clustering (25-session window) and 4-day follow-through confirmation inherently lag V-shaped reversals, trading early recovery upside for tail-risk compression.
4. **Multiple-Hypothesis Variance:** Offering 35 modular analytical rules raises data-snooping risk unless paired with coarse parameter plateaus, walk-forward validation, and Monte Carlo resampling (backtest.py).

## Technical Specifications & Engineering Governance

| Dimension | Specification / Nuance | Why It Matters in Production |
| :--- | :--- | :--- |
| **Two-Tier Control Separation** | Deterministic Python pipeline ([run_pipeline.py](run_pipeline.py)) separated from Tier-2 `--json` agent skills ([.agents/skills/](.agents/skills/)) | Guarantees reproducible scheduled snapshots while giving LLM agents verifiable numerical tools |
| **Concurrency, Async & Caching** | [serve_engine.py](serve_engine.py) uses Starlette + Uvicorn async ASGI with `asyncio.shield` single-flight coalescing; [streamlit_app.py](streamlit_app.py) uses `@st.cache_data(ttl=180)` + `Future` single-flight coalescing; [run_pipeline.py](run_pipeline.py) parallelizes TA enrichment and uses atomic `os.replace` writes | Eliminates duplicate yfinance scans under simultaneous refresh clicks and guarantees zero partial-file reads |
| **Cross-Platform I/O Isolation** | Skill subprocesses enforce `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` | Eliminates Windows cp1252 encoding failures on Unicode glyphs (₹, →, ≥) |
| **Automated CI/CD Quality Gates** | [.github/workflows/deploy.yml](.github/workflows/deploy.yml) runs `py_compile`, offline `unittest` ([tests/](tests/)), and scheduled builds every **15 minutes** during NSE hours (09:15–15:45 IST, Mon–Fri) | Blocks regressions in RS math, Wilder RSI(14), regime gating, or path/artifact hygiene prior to deployment |
| **Empirical Data Caveats** | Uses delayed public yfinance feeds, raw split-adjusted OHLCV (`auto_adjust=False`), and current index constituents | Built for swing/EOD research and screening rather than tick-level execution |

## Verification & Reproducibility

Every commit and scheduled build runs automated offline checks in [tests/test_arthasignal.py](tests/test_arthasignal.py) verifying:
* Exact 40/20/20/20 recency-weighted RS arithmetic and [1, 99] cross-sectional ranking.
* Wilder RSI(14) smoothing recursion and edge cases (all-up 100.0, flat 50.0).
* Regime state mapping and exposure ceiling gating (correction=0, rally=1, pressure=2, confirmed=5).
* Offline ablation benchmark aggregation ([run_ablation.py](run_ablation.py)) and zero local-path or legacy-brand leakage across generated HTML/JSON artifacts.
* Async ASGI `/healthz` routing, single-flight refresh coalescing across concurrent `serve_engine.py` and `streamlit_app.py` callers, and atomic temp-file writes.

## Tech Stack

* **Core & Data Engineering:** Python 3.11, pandas, yfinance, requests
* **Agentic & Quantitative Architecture:** 35 modular `--json` skill engines (.agents/skills/), regime.py, momentum.py, ta.py, backtest.py
* **Visualization & Serving Interfaces:** Tailwind CSS & JavaScript, Starlette + Uvicorn (async ASGI), Streamlit, Jupyter Notebook ([arthasignal_lab.ipynb](arthasignal_lab.ipynb))
* **Deployment & CI/CD:** GitHub Actions ([.github/workflows/deploy.yml](.github/workflows/deploy.yml)), GitHub Pages, Streamlit Community Cloud

## Project Structure

```text
ArthaSignal-agentic-quant-regime-engine/
├── .agents/skills/              # 35 modular deterministic quant & market-analysis skills
├── .github/workflows/deploy.yml # Scheduled NSE market-hours CI (py_compile + unittest + Pages)
├── .streamlit/config.toml       # Dark theme configuration aligned with report styling
├── tests/                       # Offline deterministic unit tests (RS, RSI, regime, ablation, hygiene)
├── run_pipeline.py              # Tier-1 deterministic pipeline & report/JSON/CSV builder
├── run_ablation.py              # Reproducible offline regime-gating ablation benchmark
├── serve_engine.py              # Local Async Live Inference Server (Starlette + Uvicorn :8765)
├── streamlit_app.py             # Streamlit Community Cloud Live Signal Console entrypoint
├── arthasignal_lab.ipynb        # Interactive Jupyter research & ablation notebook
└── requirements.txt
```

## Running Locally

```bash
git clone https://github.com/Chau-V/ArthaSignal-agentic-quant-regime-engine.git
cd ArthaSignal-agentic-quant-regime-engine
pip install -r requirements.txt
```

* **Run syntax check and offline deterministic unit tests:**

```bash
python -m py_compile run_pipeline.py serve_engine.py streamlit_app.py run_ablation.py tests/test_arthasignal.py
python -m unittest discover -s tests -v
```

* **Run Tier-1 pipeline & open static Interactive Quantitative Report (output/arthasignal_report.html):**

```bash
python run_pipeline.py
```

* **Run reproducible offline regime-gating ablation benchmark (after data download):**

```bash
python run_ablation.py
```

* **Start Local Live Inference Server (`http://127.0.0.1:8765/` with Manual / Auto Refresh):**

```bash
python serve_engine.py
```

* **Start Interactive Streamlit Live Signal Console (`http://localhost:8501/`):**

```bash
streamlit run streamlit_app.py
```

* **Open Interactive Jupyter Research Lab:**

```bash
jupyter lab arthasignal_lab.ipynb
```

*Delayed Market Data · Educational and research analysis only — not SEBI-registered investment advice.*
