# ArthaSignal — Agentic Quantitative & Regime-Gated Engine

*Built by Chau* · [Repository](https://github.com/Chau-V/ArthaSignal-agentic-quant-regime-engine) · [Live Interactive System (GitHub Pages)](https://chau-v.github.io/ArthaSignal-agentic-quant-regime-engine/) · [Live Signal Console (Streamlit)](https://arthasignal-agentic-quant-regime-engine.streamlit.app)

An applied AI and quantitative inference engine investigating **tool-grounded agentic reasoning** and **regime-conditioned decisioning** on noisy, non-stationary financial time series (evaluated empirically on the 50-constituent NSE NIFTY 50 microstructure testbed). Rather than permitting an LLM to compute returns, indicators, or risk metrics in-context, ArthaSignal enforces strict separation between stochastic natural-language reasoning and **deterministic Python inference kernels** (regime.py, momentum.py, ta.py, backtest.py, and 35 modular skills in [.agents/skills/](.agents/skills/)) communicating exclusively over structured JSON contracts.

## Applied AI Research Focus & Hypotheses

* **RQ1 — Zero-Hallucination Agent-Tool Decoupling:** Can typed JSON contracts (`--json`) across modular domain kernels eliminate arithmetic and time-series drift while preserving human-auditable rationales?
* **RQ2 — Regime Conditioning as an Inductive Bias:** Does conditioning cross-sectional momentum qualification on a macro state-machine (Confirmed, Pressure, Rally, Correction) reduce tail drawdowns compared to unconditional rule execution?
* **RQ3 — Explainability & Sample Efficiency:** On limited daily equity histories ($N \approx 500$ bars in the live 2-year scan; $N \approx 2,472$ median bars in the 10-year ablation), how do transparent, low-degree-of-freedom factor rankings and state-machine gates behave relative to transaction costs and drawdown risk?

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
    Orchestrator --> S5[".github/workflows/ci.yml → deploy.yml (CI-Gated GitHub Pages)"]
    Normalize --> Ablation["run_ablation.py + backtest.py (Offline Ablation)"]
    Skills[".agents/skills/ (35 Tier-2 --json Agent Tools)"] -.->|"Typed Contracts"| Regime
```

## Methodological Foundations, Feature Engineering & Inference Pipeline

### 1. Batch Time-Series Ingestion & Timezone Normalization

* Threaded yfinance ingestion fetches **2 years** of daily OHLCV bars (`auto_adjust=False`) across 50 equity series, benchmark index **^NSEI**, and volatility index **^INDIAVIX**.
* Intraday **1m bars (5d)** for ^NSEI are timezone-normalized from UTC to **IST (+05:30)** and merged with fast_info quotes to capture session Open / High / Low timestamps and rolling **52-week High/Low** dates.

### 2. Macro Market Regime State-Machine (regime.py)

Evaluates macro market stability prior to cross-sectional selection directly from index price/volume tape:

* Tracks **25-session distribution-day clusters**, **correction / rally-attempt / follow-through-day state transitions** (`--causal-ftd` computes the trailing 250-bar volatility threshold strictly up to bar $t$ with zero look-ahead), **50 / 200 DMA alignment**, **52-week drawdown depth**, and **India VIX** into a **0–100 composite risk score**.
* Fails **closed** to `correction` (`max_new_positions = 0`, `regime_degraded = true`) if the regime kernel errors or times out.
* Maps the active regime state $s_t$ to an **enforced** position-admission ceiling $g(s_t)$ (`REGIME_GATES` in `momentum.py scan`, exposing filtered names separately under `advisory_preview` + `gated_out_count`):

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

### 4. Technical Feature Enrichment & Causal MAD Z-Score Shock Indicator (ta.py & run_pipeline.py)

Computes **50 / 200 DMA** trend flags, **20-day average turnover (₹ Cr)**, **60-day sparkline vectors**, and **Wilder RSI(14)** using Wilder's smoothed gain/loss recursion initialized at $t = 14$ with simple 14-bar mean gain and loss ($\bar{g}$ and $\bar{l}$):

```math
\bar{g}_t = \frac{13\,\bar{g}_{t-1} + g_t}{14}, \qquad \bar{l}_t = \frac{13\,\bar{l}_{t-1} + l_t}{14}, \qquad \mathrm{RSI}_t = 100 - \frac{100}{1 + \bar{g}_t / \bar{l}_t}
```

To flag tail shocks without being distorted by extreme outliers or future data, `run_pipeline.py` computes **strictly causal rolling MAD Z-scores** on daily return (%) and $\ln(1 + \mathrm{Volume})$ using only the 60 sessions strictly **preceding** bar $t$ (bar $t$ is excluded from median/MAD estimation):

```math
z_{\mathrm{MAD}, t} = \frac{0.6745 \cdot \left(x_t - \mathrm{median}(x_{t-60:t-1})\right)}{\mathrm{median}\!\left(\left|x_{t-60:t-1} - \mathrm{median}(x_{t-60:t-1})\right|\right)}
```

Each stock is tagged `EXTREME` ($\max(|z_{\mathrm{ret}}|, z_{\mathrm{vol}}^{+}) \ge 3.5$), `ELEVATED` ($\ge 2.5$), or `NORMAL`.

### 5. Modular Agentic Skill Library (35 Skills)

Encompasses 35 domain-specific deterministic Python modules across **Market & Macro** (*market-regime, macro-regime, market-breadth, fii-dii-flows, sector-rotation*), **Factor & Pattern Engines** (*momentum-scanner, breakout-planner, exhaustion-reversal, rsi-divergence, fibonacci-trading, pair-trading*), **Validation & Risk** (*backtest-lab, position-sizing, risk-reward-ratio, stop-loss-strategies, trailing-stops*), and **Market Microstructure & Governance** (*indian-market-structure, fno-options-analysis, fundamental-screening, trading-costs, trading-discipline*).

## Empirical Evaluation & 10-Year 3-Way Causal Ablation

To test **RQ2** empirically with zero look-ahead bias, [run_ablation.py](run_ablation.py) evaluates **three paired execution modes** using [.agents/skills/backtest-lab/scripts/backtest.py](.agents/skills/backtest-lab/scripts/backtest.py) across an isolated **10-year** constituent dataset (`2016-12-19` to `2026-12-18`, median **2,472** stock bars, range **822–2,472** due to newer listings; benchmark **2,467** bars in `volume` mode: 1,270 Confirmed, 475 Pressure, 563 Rally attempt, 130 Correction, 29 warmup). Signals are decided on bar close, filled at the **next bar open**, charged full Indian delivery frictions (Zerodha brokerage, STT, stamp duty, GST, 5 bps slippage), and evaluated against a 6.5% annualized risk-free rate.

| Strategy | Mode | n | Trades | Suppressed Bars (Episodes) | Median CAGR | Median Max DD | Median Exposure | Median Win Rate | Sharpe (0% Cash) | Sharpe (6.5% Cash) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `donchian-breakout` | Unconditional | 50 | 2144 | — | +1.59% | -42.49% | 42.2% | 34.0% | -0.18 | 0.05 |
| `donchian-breakout` | 200-DMA Gate | 50 | 1707 | 1774 (1260) | +1.13% | -38.40% | 32.4% | 33.3% | -0.27 | 0.00 |
| `donchian-breakout` | Regime State-Machine (Causal) | 50 | 1832 | 1401 (987) | +0.75% | -37.95% | 34.8% | 33.3% | -0.25 | -0.02 |
| `sma-cross` | Unconditional | 50 | 1287 | — | +5.65% | -39.44% | 52.2% | 38.2% | 0.07 | 0.24 |
| `sma-cross` | 200-DMA Gate | 50 | 927 | 360 (360) | +2.78% | -37.75% | 34.8% | 34.9% | -0.13 | 0.13 |
| `sma-cross` | Regime State-Machine (Causal) | 50 | 961 | 326 (326) | +2.14% | -39.20% | 36.0% | 36.8% | -0.16 | 0.06 |
| `52w-high` | Unconditional | 50 | 617 | — | +0.88% | -32.36% | 17.9% | 33.3% | -0.42 | 0.04 |
| `52w-high` | 200-DMA Gate | 50 | 571 | 186 (136) | +0.78% | -30.05% | 17.2% | 35.7% | -0.46 | 0.04 |
| `52w-high` | Regime State-Machine (Causal) | 50 | 553 | 303 (216) | +0.84% | -27.85% | 16.0% | 36.4% | -0.46 | 0.04 |
| `buy-and-hold` | Benchmark | 50 | — | — | +15.13% | -53.94% | 100.0% | — | 0.42 | 0.42 |

### Paired Statistical Significance (Bootstrap 95% CI & Wilcoxon Signed-Rank Test)

| Strategy | Mode vs. Unconditional | n | Median ΔMax DD (95% Boot CI) | Wilcoxon p (Improved) | Median ΔCAGR (95% Boot CI) | Wilcoxon p (Improved) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `donchian-breakout` | 200-DMA Gate | 50 | +2.13 pp [+0.32, +5.30] | 0.0009 (34/50) | -1.04 pp [-1.48, +0.37] | 0.0893 (20/50) |
| `donchian-breakout` | Regime State-Machine (Causal) | 50 | +1.87 pp [+0.36, +2.95] | 0.0079 (36/50) | -0.65 pp [-1.37, +0.39] | 0.0284 (21/50) |
| `sma-cross` | 200-DMA Gate | 50 | +3.85 pp [+1.05, +5.14] | 0.0045 (34/50) | -2.16 pp [-3.09, -0.77] | < 0.0001 (13/50) |
| `sma-cross` | Regime State-Machine (Causal) | 50 | +2.27 pp [+0.00, +4.07] | 0.0441 (30/50) | -2.07 pp [-3.40, -0.60] | 0.0001 (17/50) |
| `52w-high` | 200-DMA Gate | 50 | +0.00 pp [+0.00, +0.18] | 0.0086 (21/50) | +0.00 pp [-0.06, +0.01] | 0.9537 (18/50) |
| `52w-high` | Regime State-Machine (Causal) | 50 | +1.77 pp [+0.02, +2.79] | 0.0013 (34/50) | -0.05 pp [-0.40, +0.33] | 0.5570 (21/50) |

### Slippage / Cost Sensitivity (`donchian-breakout`, 10-Year Window)

| Mode | 0 bps CAGR / Max DD | 5 bps CAGR / Max DD | 15 bps CAGR / Max DD | 25 bps CAGR / Max DD |
| :--- | :---: | :---: | :---: | :---: |
| Unconditional | +2.15% / -40.74% | +1.59% / -42.49% | +0.72% / -44.75% | -0.06% / -46.82% |
| 200-DMA Gate | +1.49% / -37.46% | +1.13% / -38.40% | +0.50% / -39.97% | -0.27% / -40.70% |
| Regime State-Machine (Causal) | +1.22% / -37.34% | +0.75% / -37.95% | -0.41% / -40.36% | -1.36% / -41.31% |

**Key Empirical Findings:**
* **Statistically Significant Drawdown Compression (All 6 Pairs, p < 0.05):** Both the 200-DMA baseline and the causal `regime.py` 4-state machine significantly compressed max drawdown vs. unconditional execution (Wilcoxon $p \le 0.0441$ across all 6 strategy–gate pairs; improved on 30–36/50 symbols for `donchian-breakout`, `sma-cross`, and `52w-high`+State-Machine, and 21/50 with 17 ties for `52w-high`+200-DMA).
* **Breakout vs. Trend-Following Trade-Off:** On the sparse breakout rule (`52w-high`), the causal 4-state machine achieved lower median max drawdown than both baselines (-27.85% vs. -30.05% 200-DMA vs. -32.36% unconditional; state-machine vs. unconditional $p = 0.0013$) with virtually no CAGR penalty (-0.05 pp, $p = 0.5570$). On slower trend-following (`sma-cross`), gating sacrificed ~2.1 pp CAGR ($p < 0.001$; `0.000032` for 200-DMA, `0.000108` for state-machine) due to lag during V-shaped recoveries (e.g., post-March 2020).
* **Multiple-Testing & Cash-Yield Reality Check:** Crediting a 6.5% liquid T-bill proxy on flat days raises median Sharpe substantially (`donchian-breakout` -0.18 → +0.05; `sma-cross` +0.07 → +0.24; `52w-high` -0.42 → +0.04). Even so, none of the naive single-asset technical rules cleared the **9-variant multiple-testing luck hurdle (Sharpe = 0.48)** or beat passive buy-and-hold (+15.13% CAGR, -53.94% Max DD) over India's secular 10-year bull market.
* **Why Episodes ≠ Bars:** Counting consecutive suppressed signal bars as **distinct episodes** separates true blocked entry opportunities (e.g., 987 episodes vs. 1,401 raw suppressed bars for `donchian-breakout` + State-Machine).

## Future Enhancements & Planned Extensions

ArthaSignal establishes a verified deterministic baseline; planned engineering and statistical extensions intentionally kept **out of the current rule-based engine** until supported by proper covariates and out-of-sample evaluation include:

1. **Probabilistic Latent-State Regime Models:** Benchmark the rule-based state machine (`regime.py`) against **Hidden Markov Models (HMM)** and **Bayesian Online Changepoint Detection** to quantify lag vs. false-alarm Pareto frontiers.
2. **Causal Discovery & Confounder Attribution:** Integrate external macro covariates (US 10Y yields, Brent crude, USD/INR, FII/DII flows) to separate true causal regime drivers from spurious equity-tape correlation.
3. **Expanding-Window Unsupervised Anomaly Detection:** Extend the current deterministic **causal MAD Z-score** shock indicator with walk-forward **Isolation Forest** ensembles calibrated against volatility-spike and drawdown-onset targets.
4. **Point-in-Time Constituent Universe:** Eliminate survivorship bias by integrating historical NIFTY 50 rebalancing logs alongside corporate-action total-return series.

## Methodological Limitations & Threats to Validity

1. **Survivorship & Universe Bias:** Evaluating current index constituents over historical windows introduces upward return bias; multi-year empirical claims require point-in-time constituent membership.
2. **Price Adjustment Trade-Off (`auto_adjust=False`):** Retains split-adjusted nominal levels matching exchange/broker charts, but omits dividend yield in total-return comparisons.
3. **State-Machine Hysteresis & Regime Lag:** Distribution-day clustering (25-session window) and 4-day follow-through confirmation inherently lag V-shaped reversals, trading early recovery upside for tail-risk compression.
4. **Multiple-Hypothesis Variance:** Offering 35 modular analytical rules raises data-snooping risk unless paired with coarse parameter plateaus, walk-forward validation, and Monte Carlo resampling (backtest.py).

## Technical Specifications & Engineering Governance

| Dimension | Specification / Nuance | Why It Matters in Production |
| :--- | :--- | :--- |
| **Two-Tier Control Separation** | Deterministic Python pipeline ([run_pipeline.py](run_pipeline.py)) separated from Tier-2 `--json` agent skills ([.agents/skills/](.agents/skills/)) | Guarantees reproducible scheduled snapshots while giving LLM agents verifiable numerical tools |
| **Concurrency, Async & Caching** | [serve_engine.py](serve_engine.py) uses Starlette + Uvicorn async ASGI with `asyncio.shield` single-flight coalescing, HTML caching by `mtime`, and refresh cooldown; [streamlit_app.py](streamlit_app.py) uses `@st.cache_data(ttl=180)` + `Future` single-flight coalescing; [run_pipeline.py](run_pipeline.py) enforces fail-closed regime fallback, subprocess timeouts, parallel TA/MAD enrichment, and atomic `os.replace` writes | Eliminates duplicate yfinance scans, prevents hung-subprocess deadlocks, and keeps EOD vs. intraday snapshots strictly separated |
| **Cross-Platform I/O Isolation** | Skill subprocesses enforce `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` | Eliminates Windows cp1252 encoding failures on Unicode glyphs (₹, →, ≥) |
| **Automated CI/CD Quality Gates** | [.github/workflows/ci.yml](.github/workflows/ci.yml) runs `py_compile` and offline `unittest` ([tests/](tests/), incl. `TestAblationBenchmark`) on pushes/PRs to `main`; [.github/workflows/deploy.yml](.github/workflows/deploy.yml) deploys GitHub Pages only after `ci.yml` passes (and refreshes data every **15 minutes** during NSE hours, 09:15–15:45 IST, Mon–Fri, without re-running tests) | Blocks regressions in RS math, Wilder RSI(14), regime gating, ablation helpers, or path/artifact hygiene prior to deployment while keeping scheduled refreshes fast |
| **Empirical Data Caveats** | Uses delayed public yfinance feeds, raw split-adjusted OHLCV (`auto_adjust=False`), and current index constituents | Built for swing/EOD research and screening rather than tick-level execution |

## Verification & Reproducibility

Every push and pull request to `main` runs **22 automated offline tests** via [.github/workflows/ci.yml](.github/workflows/ci.yml) in [tests/test_arthasignal.py](tests/test_arthasignal.py) before [.github/workflows/deploy.yml](.github/workflows/deploy.yml) publishes to GitHub Pages (15-minute scheduled NSE refreshes skip tests and only fetch fresh data), verifying:
* Exact 40/20/20/20 recency-weighted RS arithmetic and [1, 99] cross-sectional ranking.
* Wilder RSI(14) smoothing recursion and edge cases (all-up 100.0, flat 50.0).
* Strict regime gating enforcement (`correction` → empty `watchlist` + `advisory_preview` + `gated_out_count`), fail-closed `_run_regime_safe()`, and subprocess timeout handling.
* Zero-look-ahead causal `regime.py` state-machine invariance under future crash injection, plus exact causal MAD Z-score and shock classification (`NORMAL` / `ELEVATED` / `EXTREME`).
* 3-way ablation benchmark aggregation, paired bootstrap 95% CI, Wilcoxon signed-rank test, and distinct suppressed-episode counting.
* Script-tag breakout escaping (`</script>`), artifact/surface hygiene across project files and `.agents/skills/*.md` docs, async ASGI `/healthz`, single-flight refresh coalescing + cooldown, and atomic temp-file writes.

## Tech Stack

* **Core & Data Engineering:** Python 3.11, pandas, yfinance, requests
* **Agentic & Quantitative Architecture:** 35 modular `--json` skill engines (.agents/skills/), regime.py, momentum.py, ta.py, backtest.py
* **Visualization & Serving Interfaces:** Tailwind CSS & JavaScript, Starlette + Uvicorn (async ASGI), Streamlit, Jupyter Notebook ([arthasignal_lab.ipynb](arthasignal_lab.ipynb))
* **Deployment & CI/CD:** GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml), [.github/workflows/deploy.yml](.github/workflows/deploy.yml)), [GitHub Pages](https://chau-v.github.io/ArthaSignal-agentic-quant-regime-engine/), [Streamlit Community Cloud](https://arthasignal-agentic-quant-regime-engine.streamlit.app)

## Project Structure

```text
ArthaSignal-agentic-quant-regime-engine/
├── .agents/skills/              # 35 modular deterministic quant & market-analysis skills
├── .github/workflows/ci.yml     # Push/PR CI gate (py_compile + 22 offline unittest checks)
├── .github/workflows/deploy.yml # Scheduled NSE market-hours refresh + Pages deploy (gated by ci.yml)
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

* **Run reproducible 3-way causal ablation benchmark (use `--download 10y` once for isolated 10-year history):**

```bash
python run_ablation.py --download 10y --out-json output/ablation_summary.json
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
