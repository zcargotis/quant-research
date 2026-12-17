# Quant Research Terminal

A full-stack algorithmic-trading **research platform** that runs 29 strategies across FX, metals and index symbols on real broker data, machine-learns their parameters and entry signals, **walk-forward validates** every result, puts the survivors through a four-test **overfitting audit**, and exports any strategy as a compilable **MetaTrader 5 Expert Advisor**. An autonomous campaign runs the whole loop unattended, breeding composite strategies in search of a genuine edge.

Python backend · Streamlit/Plotly dashboard · LightGBM ML · Optuna · MQL5 code generation.

![python](https://img.shields.io/badge/python-3.12-blue) ![dashboard](https://img.shields.io/badge/dashboard-streamlit-ff4b4b) ![ml](https://img.shields.io/badge/ML-LightGBM%20%2B%20ONNX-success) ![license](https://img.shields.io/badge/license-MIT-black)

---

## The dashboard

**Leaderboard** — every strategy × pair × timeframe ranked by the campaign objective, with walk-forward out-of-sample metrics and real-spread costing. Click any row to drill in.

![Leaderboard](assets/01_leaderboard.png)

**Strategy detail** — the stitched walk-forward out-of-sample equity curve (ML-filtered vs. params-only), re-optimised and retrained on every fold. In-sample is never the headline.

![Strategy detail](assets/02_strategy_detail.png)

**Stress ranking** — every contender scored by a batch overfitting audit (Monte-Carlo, deflated Sharpe, spread reality). Ranked pass → caution → fail. *Nothing has cleared the full audit — and that result is the point (see below).*

![Stress ranking](assets/03_stress_ranking.png)

---

## What this project demonstrates

- **Statistical discipline against overfitting** — anchored walk-forward validation (params **and** the ML model refit per fold), a deflated Sharpe that penalises the number of candidates tried, Monte-Carlo bootstrap on the out-of-sample trade list, and parameter-plateau tests. The headline number is always the curve nothing was fit on.
- **Machine learning in a leakage-sensitive setting** — a LightGBM entry-signal filter over 26 point-in-time features, trained per walk-forward fold, with an objective-aware threshold pick. No feature sees the future.
- **Reverse-engineering a proprietary binary format** — a from-scratch reader for MetaTrader 5's undocumented `.hcc` history files (day index + `MqlRates` records), turning raw broker history into a clean per-bar dataset with true tick volume and real spread.
- **Research-to-production code generation** — any strategy (including composites and the ML filter) transpiles to a complete, compilable MQL5 Expert Advisor, with a pandas-faithful indicator library re-implemented in MQL5 and the LightGBM tree emitted as pure double-precision MQL5.
- **Autonomous experimentation at scale** — a campaign that sweeps thousands of strategy/pair/timeframe combinations, breeds confluence and regime-gated composites from the best, and never stops early.
- **Full-stack delivery** — from binary parsing and a vectorised backtester to an Optuna search, a themed interactive dashboard, and a deployable trading artifact.

### The honest headline

After thousands of combinations and seven campaigns, **no strategy has survived the complete Stress Lab** (deflated Sharpe ≥ the pass bar). Strong backtests are common; strong backtests that hold up under walk-forward *and* selection-bias correction are not. Surfacing that cleanly — rather than shipping an overfit curve that looks great and loses money live — is exactly what the tooling is built to do. The platform's value is the rigor, not a lucky equity line.

---

## How it works

1. **Builds data** from real MT5 broker history (`.hcc` M1 files): 22 symbols resampled to 1m/5m/15m/30m/1h/4h/1d, each bar carrying its observed spread and true tick volume.
2. **Runs 29 strategies** — classic technical (MA/MACD/RSI/ADX+DI/Ichimoku/SuperTrend/Parabolic SAR/…), smart-money / price-action (Fair Value Gap, Order Block, Liquidity Sweep, Engulfing, BOS/CHoCH), support/resistance (pivot, swing-fractal, round-number), intraday (opening-range breakout, session VWAP, squeeze breakout), and a cross-pair confirmation strategy that gates entries on a correlation-weighted basket of economically-linked peers.
3. **Optimises each** in two stages — **Optuna** tunes parameters to the campaign objective (profit factor *or* annualised Sharpe) subject to ≥ 3 trades/week, then a **LightGBM** filter (26 features) learns which raw entries to keep.
4. **Walk-forward validates** — anchored expanding windows; parameters and the ML model are refit on every fold, then tested forward. The stitched out-of-sample curve is the headline.
5. **Charges real costs** — each bar's observed spread is charged on every position change, exposing strategies that were only "profitable" at stale-quote hours with wide spreads.
6. **Hunts for robustness** — scores every result 0–100 (fold consistency · in→OOS retention · parameter stability, hard-gated by frequency), then **breeds composites** from the top singles — confluence pairs/triples that must agree, regime-gated variants (ADX / EMA-trend / volatility gates), and regime-routers that switch strategy by market state — validating each through the identical pipeline.
7. **Audits for overfitting** (the **Stress Lab**) — parameter-plateau perturbation, Monte-Carlo bootstrap of the OOS trades (5th-percentile PF + edge retention), deflated Sharpe (corrects for candidates tried), and spread-reality re-costing.
8. **Runs autonomously** — a staged campaign across timeframes/pairs/strategies, eligibility-gated to symbols with enough history, that continues past its objective by design. Two objectives (`QR_OBJECTIVE`): profit factor and annualised Sharpe, with results isolated so they never clobber each other.
9. **Serves the dashboard** — leaderboard, hunter, comparison, detail + interactive risk manager, trade autopsy (per-trade MAE/MFE replay, session forensics, bootstrapped Kelly), portfolio builder, and one-click EA / playbook export.

---

## Native MQL5 EA generation

Any combo — all 29 strategies, composites, and the ML entry filter — emits a complete, compilable `.mq5`. The strategy math is machine-translated from the research code itself:

- A pandas-semantics indicator library in MQL5 (ewm recursions with min-periods masking, ddof=1 std, NaN-comparison rules) and the same position state machines.
- Optimised parameters as tweakable `input`s; spread filter, optional ATR stop/target + volatility-target sizing; cross-pair peers via as-of lookups.
- ML variant: exact double-precision MQL5 transpile of the LightGBM tree plus the ONNX model for MT5's native runtime.
- **Two modes:** a single-fold snapshot EA (quick test), and a **walk-forward replay EA** with date-guarded per-fold parameters — each segment of the backtest uses the params that were actually live at that time. The replay EA is the honest one to ship.

Each EA's header carries a one-line "evidence" string (walk-forward OOS PF, trade count, source fold) to validate against in the MT5 Strategy Tester.

---

## Methodology & honesty

- **No look-ahead** — a position decided on bar *t* earns the *t → t+1* return.
- **Realistic costs** — observed per-bar spread + configurable slippage on every position change; a flat floor as backstop/fallback.
- **Train/test split** — parameters and the ML model are fit in-sample; the headline defaults to the stitched **out-of-sample** curve.
- **Robustness gate** — a result counts as a candidate only if it passes the Stress Lab audits *and* has enough OOS trades *and* clears the frequency floor.

### Reverse-engineered MT5 `.hcc` format

228-byte file header (magic `0x1F6`, UTF-16 metadata), then 18-byte descending day-index entries `{day_key, n_bars, …, size, offset}`, each pointing at a block of a 189-byte header + `n_bars` × 60-byte `MqlRates` records (`i64 time, f64 OHLC, i64 tick_volume, i32 spread, i64 real_volume`). To extend history, drop more `history/<symbol>/<year>.hcc` folders from any MT5 terminal into `history/` and rebuild — the dataset and manifest regenerate idempotently.

---

## Project layout

```
src/
├── config.py              pairs, timeframes, costs, constraints, objective
├── indicators.py          vectorised technical indicators
├── data/                  MT5 .hcc binary reader + dataset builder
├── strategies/            base + the 29 strategies + composites/routers
├── backtest/              vectorised long/short engine, risk sim, metrics
├── optimize/              26 ML features, Optuna+LightGBM, walk-forward,
│                          robustness score, Stress Lab
├── export/                MQL5 codegen + runtime, LightGBM→ONNX/MQL5,
│                          EA-builder prompt, human playbook
├── analysis/              per-trade autopsy (MAE/MFE, Kelly, forensics)
├── pipeline.py            runs the full grid
├── search.py              strategy hunter (breeds composites)
├── campaign.py            autonomous campaign (profit-factor objective)
├── campaign_sharpe.py     autonomous campaign (Sharpe objective)
└── hunt_forever.py        continuous 24/7 hunter
dashboard/
├── app.py                 Streamlit dashboard (campaign tabs × sub-tabs)
└── theme.py               dark theme, palette, typography
```

> Data, results and broker history (`data/`, `results_*/`, `history/`) are **not** committed — they are large, local, and regenerate from the scripts above.

---

## Quick start (Windows PowerShell)

```powershell
# from the project root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. parse MT5 .hcc history (drop history/<symbol>/<year>.hcc folders first)
python src\data\mt5_build.py

# 2. run the optimisation grid
python src\pipeline.py --dataset mt5 --trials 50
#    …or a subset: --pairs EURUSD XAUUSD --timeframes 1h

# 3. launch the dashboard  ->  http://localhost:8501
.\start_dashboard.ps1

# 4. (optional) autonomous campaign
python src\campaign_sharpe.py
```

---

> ⚠️ Research tooling, **not** trading or investment advice. Past performance does not guarantee future results.
