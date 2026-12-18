# ArthaSignal — Agentic Quantitative & Regime-Gated Equity Engine

*Built by Chau* · [Repository](https://github.com/Chau-V/ArthaSignal-agentic-quant-regime-engine) · [Live Interactive System (GitHub Pages)](https://chau-v.github.io/ArthaSignal-agentic-quant-regime-engine/)

An automated, zero-hallucination quantitative equity intelligence and agentic screening engine for all 50 NSE NIFTY 50 constituents. Rather than letting an LLM compute returns or technical indicators in-context, the system decouples **agentic reasoning** from **deterministic Python quantitative engines** (`regime.py`, `momentum.py`, `ta.py`, and 35 modular `.agents/skills/`) communicating over structured `--json` contracts.

## Core Design Principles

* **Zero Numerical Hallucination (Agent-Tool Decoupling):** Quantitative calculations—cross-sectional factor rankings, moving averages, Wilder `RSI(14)`, regime risk scores, and backtests—are executed deterministically by Python domain engines (`regime.py`, `momentum.py`, `ta.py`, `backtest.py`) via structured `--json` contracts.

* **Explainable Multi-Factor Scoring vs. Black-Box ML:** Uses auditable recency-weighted cross-sectional factor weights (`40% / 20% / 20% / 20%` across 3M / 6M / 9M / 12M) and state-machine regime gating instead of opaque neural models, ensuring every ranked constituent carries a human-readable trigger rationale.

* **Single Pipeline, Five Delivery Surfaces:** One core orchestrator (`run_pipeline.py`) drives a static Interactive Quantitative Report (`output/arthasignal_report.html`), an interactive Jupyter research notebook (`arthasignal_lab.ipynb`), a local Live Inference Server (`serve_engine.py`), a scheduled GitHub Pages deployment (`.github/workflows/deploy.yml`), and an interactive Streamlit Live Signal Console (`streamlit_app.py`).

## System Architecture

```mermaid
flowchart LR
    Ingest["Batch yfinance Ingestion (50 .NS + ^NSEI + ^INDIAVIX)"] --> Normalize["OHLCV & IST (+05:30) Normalization"]
    Normalize --> Regime["regime.py (Macro State Machine & Risk Score)"]
    Regime -->|"--regime gate"| Momentum["momentum.py (40/20/20/20 RS & Signal Scan)"]
    Normalize --> Momentum
    Momentum --> TA["ta.py (Wilder RSI-14, 50/200 DMA, Turnover)"]
    TA --> Orchestrator["run_pipeline.py (JSON + CSV + HTML Builder)"]
    Orchestrator --> S1["output/arthasignal_report.html (Static Report)"]
    Orchestrator --> S2["serve_engine.py (Live Inference Server :8765)"]
    Orchestrator --> S3["streamlit_app.py (Live Signal Console)"]
    Orchestrator --> S4["arthasignal_lab.ipynb (Jupyter Research Lab)"]
    Orchestrator --> S5[".github/workflows/deploy.yml (GitHub Pages CI/CD)"]
```

## Data Science & Quantitative Pipeline

### 1. Batch Time-Series Ingestion & Timezone Normalization

* Threaded `yfinance` ingestion fetches **2 years (`period="2y"`)** of daily OHLCV history across all **50 NIFTY 50 `.NS` constituents**, the benchmark index **`^NSEI`**, and volatility index **`^INDIAVIX`**.

* Intraday **`1m` bars (`period="5d"`)** for `^NSEI` are timezone-normalized from UTC to **IST (`+05:30`)** and merged with `fast_info` quotes to capture session Open / High / Low timestamps and rolling **52-week High/Low** dates.

* Raw DataFrames are flattened and normalized into standard `Date,Open,High,Low,Close,Volume` time-series CSVs prior to downstream feature computation.

### 2. Macro Market Regime State-Machine (`regime.py`)

Evaluates macro market health before stock selection (`Confirmed`, `Pressure`, `Rally`, `Correction`) directly from index price/volume tape:

* Tracks **25-session distribution-day clusters**, **correction / rally-attempt / follow-through-day state transitions**, **`50 / 200 DMA` trend alignment**, **52-week drawdown depth**, and **India VIX**.

* Aggregates signals into a **0–100 composite risk score** with an exposure ceiling and position-sizing stance.

### 3. Cross-Sectional Factor Ranking & Regime-Gated Scanning (`momentum.py`)

* **Recency-Weighted Relative Strength (`1–99` Percentile Rank):** Evaluates cross-sectional momentum across `63` (3M), `126` (6M), `189` (9M), and `252` (12M) trading sessions, combined with 52-week high proximity and RS-line breakouts relative to `^NSEI`:

```math
\text{RS}_{\text{raw}} = 0.40 \cdot R_{3\text{M}} + 0.20 \cdot R_{6\text{M}} + 0.20 \cdot R_{9\text{M}} + 0.20 \cdot R_{12\text{M}}
```

* **Regime-Conditioned Scanning (`scan`):** Ranks momentum bursts (`+4%+` out of a quiet base on rising volume), episodic pivots (`+5%+` opening gaps on `>= 3x` 50-day volume), and RS leaders conditioned on the active `--regime` state, incorporating India-specific microstructure checks (NSE `2 / 5 / 10 / 20%` circuit bands, upper-circuit locks, and ₹-crore liquidity floors).

### 4. Technical Feature Enrichment & Explainability (`ta.py` & `pandas`)

* Enriches every constituent with **Wilder `RSI(14)`**, **`50 / 200 DMA`** alignment flags, **20-day average turnover (`₹ Cr`)**, **60-day sparkline vectors**, and **NSE sector average RS aggregations**.

* Outputs human-readable trigger rationales and structured exports (`output/momentum_report.json` and `output/nifty50_rs_table.csv`) ready for downstream research or backtesting.

### 5. Modular Agentic Skill Library (`.agents/skills/` — 35 Skills)

Includes 35 domain-specific Python skills covering **Market & Macro** (`market-regime`, `macro-regime`, `market-breadth`, `fii-dii-flows`, `sector-rotation`), **Factor & Pattern Engines** (`momentum-scanner`, `breakout-planner`, `exhaustion-reversal`, `rsi-divergence`, `fibonacci-trading`, `pair-trading`), **Validation & Risk** (`backtest-lab`, `position-sizing`, `risk-reward-ratio`, `stop-loss-strategies`, `trailing-stops`), and **India Market Microstructure** (`indian-market-structure`, `fno-options-analysis`, `fundamental-screening`, `trading-costs`, `broker-integration`).

## Applied AI Research Focus

ArthaSignal explores **explainable, tool-grounded agentic workflows** for quantitative equity screening:

* **Deterministic Tool Contracts for Agents:** Evaluates how 35 modular Python skills (`.agents/skills/`) communicating via `--json` schemas prevent LLM arithmetic and time-series hallucination.

* **Regime-Conditioned Inference:** Investigates macro state-machine gating (`regime.py`) as an inductive bias to suppress false momentum breakouts during high-volatility or distribution regimes.

* **Explainability Over Black-Box Overfitting:** Contrasts auditable, recency-weighted multi-factor ranking (`40/20/20/20`) and explicit trigger rationales against opaque neural models on noisy daily equity series.

## Technical Specifications & Data Science Nuances

| Dimension | Specification / Nuance | Why It Matters in Production |
| :--- | :--- | :--- |
| **Explainable Rules vs. Black-Box ML** | Transparent multi-factor weights (`40/20/20/20`) and state-machine regime logic instead of opaque neural models | Financial screening requires full auditability (exact reason why a stock ranked and triggered) and avoids overfitting daily equity samples |
| **Regime-Gated Inference** | `scan` conditions signal qualification on `--regime` output from `regime.py` | Reduces false momentum breakouts during high-volatility or distribution-heavy markets |
| **Concurrency & Caching** | `streamlit_app.py` uses `@st.cache_data(ttl=15)` + `threading.Lock()`; `serve_engine.py` serializes scans via `ThreadingHTTPServer` + `threading.Lock()` and hot-reloads JSON | Prevents concurrent `yfinance` rate-limit spikes under multi-user or auto-refresh traffic |
| **Cross-Platform I/O Isolation** | Skill subprocesses enforce `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` | Eliminates Windows `cp1252` encoding failures when scripts output Unicode glyphs (`₹`, `→`, `≥`) |
| **Automated CI/CD & Testing** | `.github/workflows/deploy.yml` runs `unittest` (`tests/`) on `ubuntu-latest` (`Python 3.11`) and deploys every **15 minutes** during NSE hours (`09:15–15:45 IST`, Mon–Fri) to GitHub Pages | Guarantees deterministic factor/indicator regressions are caught before cloud snapshots update |
| **Empirical Data Caveats** | Uses delayed public `yfinance` feeds, unadjusted raw OHLCV (`auto_adjust=False`), and current NIFTY 50 constituents | Built for swing/EOD screening rather than tick-level execution; multi-year backtests on current constituents should account for survivorship bias |

## Tech Stack

* **Core & Data Engineering:** Python, `pandas`, `yfinance`, `requests`

* **Agentic & Quantitative Architecture:** Modular Agent Skills (`.agents/skills/` — 35 deterministic `--json` skills), `regime.py`, `momentum.py`, `ta.py`

* **Visualization & Interfaces:** Tailwind CSS & JavaScript, `Streamlit`, Jupyter Notebook (`arthasignal_lab.ipynb`)

* **Deployment & CI/CD:** GitHub Actions (`.github/workflows/deploy.yml`), GitHub Pages, Streamlit Community Cloud

## Project Structure

```text
ArthaSignal-agentic-quant-regime-engine/
├── .agents/skills/              # 35 modular deterministic quant & market-analysis skills
├── .github/workflows/deploy.yml # Scheduled NSE market-hours CI + GitHub Pages deploy
├── tests/                       # Offline deterministic unit tests (RS, RSI, regime, hygiene)
├── run_pipeline.py              # Core pipeline orchestrator & report/JSON/CSV builder
├── serve_engine.py              # Local Live Inference Server (ThreadingHTTPServer :8765)
├── streamlit_app.py             # Streamlit Community Cloud Live Signal Console entrypoint
├── arthasignal_lab.ipynb        # Interactive Jupyter research notebook
└── requirements.txt
```

## Running Locally

```bash
git clone https://github.com/Chau-V/ArthaSignal-agentic-quant-regime-engine.git
cd ArthaSignal-agentic-quant-regime-engine
pip install -r requirements.txt
```

* **Run offline deterministic unit tests:**

```bash
python -m unittest discover -s tests -v
```

* **Run pipeline & open static Interactive Quantitative Report (`output/arthasignal_report.html`):**

```bash
python run_pipeline.py
```

* **Local Live Inference Server (`http://127.0.0.1:8765/` with Manual / Auto Refresh):**

```bash
python serve_engine.py
```

* **Interactive Streamlit Live Signal Console (`http://localhost:8501/`):**

```bash
streamlit run streamlit_app.py
```

* **Interactive Jupyter Research Lab:**

```bash
jupyter lab arthasignal_lab.ipynb
```

*Delayed Market Data · Educational analysis only — not SEBI-registered investment advice.*
