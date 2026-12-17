# Quant Research Terminal

A Streamlit + Plotly dashboard that runs **29 trading strategies** across FX /
metal / index symbols, with **machine-learned parameters and entry signals**,
**walk-forward validation**, a **Stress Lab** overfitting audit (plateau, Monte
Carlo, deflated Sharpe, real-spread re-costing), and a **live autonomous
campaign**. Campaigns 1–6 hunted a walk-forward OOS·ML profit factor ≥ 1.8 at
≥ 3 trades/week; **campaign 7 (current) maximises the annualised Sharpe ratio**
at ≥ 3 trades/week (`QR_OBJECTIVE=sharpe`), with results isolated in
`results_mt5_sharpe/` so the PF campaigns' results stay browsable. Every
campaign keeps going past its objective to find better strategies.
Backend in Python, dashboard in Streamlit, MQL5 EA export for MetaTrader 5.

![stack](https://img.shields.io/badge/python-3.12-blue) ![ui](https://img.shields.io/badge/dashboard-streamlit-red)

One dataset, two campaign objectives, each with its own top-level dashboard tab:

- **🛰 MT5 real data** — real broker M1 history parsed from MetaTrader 5's native
  `history/<symbol>/<year>.hcc` files (reverse-engineered binary, see below).
  22 symbols, back to 2018 where available, resampled to **1m/5m/15m/30m/1h/4h/1d**.
  Real per-bar spread costs the engine uses to penalise stale signals.
  Profit-factor campaign results (`results_mt5/`).
- **🎯 MT5 · Sharpe hunt** — the same data under the Sharpe-maximisation
  objective (`results_mt5_sharpe/`, campaign 7).

---

## Working in Claude Code Desktop

This project was built in Claude Code (CLI), then opened in **Claude Code
Desktop** to continue. Claude Code Desktop reads the same files CLI does, plus
the project-local memory + skills baked into this repo.

### First-time setup on a new machine

```powershell
# 1. Open the project folder in Claude Code Desktop (File → Open Folder).
# 2. The agent will set up the rest automatically via the .claude/ directory,
#    but you can verify manually:
cd "C:\Users\vcargotis\Favorites\Downloads\Quant Research"

# 3. Create / activate the virtualenv (Python 3.12+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Day-to-day workflow

The repo has one-click PowerShell launchers — **don't fight the shell, use these:**

| Script | What it does |
|---|---|
| `Start Dashboard.bat` | Double-click → launches Streamlit on http://localhost:8501 and opens your browser. |
| `start_dashboard.ps1` | Same, but from PowerShell: kills any stale 8501 process, starts fresh, waits for health, opens browser. |
| `run_pipeline_mt5.ps1 [-Trials N] [-Pairs ...] [-Timeframes ...]` | Builds the MT5 dataset (idempotent) + runs the full optimisation grid. |
| `run_search_mt5.ps1` | Runs the strategy hunter (breeds confluence composites). |
| `launch_campaign6.ps1` | Launches the autonomous PF campaign `src\campaign.py` in the background, logs to `results_mt5\campaign6.log`. |
| `launch_campaign7.ps1` | Launches the **Sharpe-maximisation** campaign `src\campaign_sharpe.py` in the background, logs to `results_mt5_sharpe\campaign7.log`. |

**Long-running work in Claude Code Desktop:** when you ask the agent to run a
campaign, a pipeline, or a MT5 build, it will start it **detached** (via
`Start-Process` in PowerShell with a `.log` redirect). The agent's session can
end and the work keeps going — re-open the dashboard and the live expander
("🛠 Campaign status & log" in the MT5 tab) will surface the tail of the log.

### What the .claude/ folder is doing for you

- **`memory/quant-dashboard-env.md`** — auto-loaded by Claude at every session
  start. Contains the standing context the project needs: where Python lives,
  how to launch the dashboard, MT5 terminal gotchas, the campaign race-condition
  lesson, what changed in the recent UI revamp, etc. The agent reads it, you
  don't have to repeat yourself.
- **`memory/MEMORY.md`** — index of all saved memories.
- **`skills/ui-ux-pro-max/`** — the UI/UX design skill the dashboard's visual
  language comes from (blue/amber palette, Fira Sans + Fira Code typography).
  Install it system-wide if you want to use the same design system elsewhere:
  copy `skills/ui-ux-pro-max/` into your user-level `~/.claude/skills/`.
- **`settings.local.json`** — local permission grants so common read-only
  commands (e.g. `Get-Process streamlit`, `Get-NetTCPConnection`) don't ask
  every time.

### If you ask the agent something vague

The agent doesn't have the dashboard visible to it. When you say "the dashboard
is broken" or "stats look wrong", expect it to ask (or just look at) the
Streamlit log (`results_mt5\dashboard.log` and `dashboard.err.log`), the campaign
log (`results_mt5\campaign6.log`), and the latest `summary.json`. The agent is
explicitly told to verify changes by re-running the pipeline, reading the
output, and *not* declaring done until it has. You can lean on that.

### Backgrounded jobs (the gotcha)

**Claude Code Desktop's harness kills background tasks between turns.** If the
agent runs `python src/pipeline.py ...` in the foreground, the process dies
when the next user turn comes in. Two ways around this:

1. **Launch detached** with `Start-Process ... -WindowStyle Hidden` and write
   stdout/stderr to a file (see `launch_campaign6.ps1` for the pattern). The
   work survives.
2. **Use a foreground harness command** that ends quickly (a verification, a
   compile check, a log tail) — these are fine in the foreground.

The "Background tasks" indicator you see in the CLI is **not** the same as a
detached process — it's the agent's own task tracker, and a killed tracker
process can still leave an orphan running. Use `Get-Process python` to confirm.

### Known traps the agent knows about

- **Race condition on `results_mt5/summary.json`** — never run `pipeline.py`
  manually while the live campaign is writing to the same dataset. The two
  processes do read-full-list → append → atomic-write with no lock; one update
  will silently clobber the other. Pause the campaign first.
- **MT5 terminal will not honour `/config:`** if an instance is already
  running — `Stop-Process terminal64` first for a clean test launch.
- **A bare `%` in a Python triple-quoted string** breaks `.format()` later in
  the same string. Avoid `% {}` substitution in CSS blocks.
- **Streamlit on a backgrounded tab freezes stats**: cache TTL expires silently
  and the page only re-renders when the user interacts. The leaderboard has a
  🔄 Refresh button (top-right) and a 30-second `st.fragment` self-refresh
  exactly to fix this.

---

## Quick start (Windows PowerShell)

Drop MT5 `bases/<server>/history/` symbol folders into `history/`, then:

```powershell
# 1. Parse .hcc binaries -> data\processed_mt5\  (+ manifest with observed spreads)
.\.venv\Scripts\python.exe src\data\mt5_build.py

# 2. Optimisation grid -> results_mt5\
.\.venv\Scripts\python.exe src\pipeline.py --dataset mt5 --trials 50
#    …or a subset: --pairs EURUSD XAUUSD VOL75 --timeframes 1h

# 3. Launch the dashboard  ->  http://localhost:8501
.\start_dashboard.ps1

# 4. (optional) hunter: breed & validate composite strategies
.\.venv\Scripts\python.exe src\search.py --dataset mt5

# 5. (optional) autonomous campaign: staged search + stress audit
.\.venv\Scripts\python.exe src\campaign.py          # PF objective
.\.venv\Scripts\python.exe src\campaign_sharpe.py   # Sharpe objective (current)
```

The dashboard shows a coverage table (per-symbol range, digits, observed median
spread), leaderboard, hunter, comparison, detail + risk manager, autopsy and
portfolio — one tab per campaign objective.

---

## What it does

1. **Builds data** from MT5 broker history (real `.hcc` M1 files):
   full-range M1, 22 symbols, resampled to 1m/5m/15m/30m/1h/4h/1d
   with real per-bar spread.
2. **Runs 29 strategies:** MA Crossover, RSI Reversal, MACD, Bollinger Reversion,
   Donchian Breakout, Stochastic, ADX+DI, Ichimoku, Z-Score Reversion, SuperTrend,
   Keltner Breakout, CCI Reversal, Williams %R, Vortex, Parabolic SAR, TS Momentum,
   EMA Ribbon, Heikin-Ashi — price-action / smart-money concepts:
   **Fair Value Gap**, **Order Block**, **Liquidity Sweep**, **Engulfing** —
   support/resistance: **Pivot S/R** (previous-session pivots, fade or breakout),
   **Swing S/R** (fractal levels), **Round-Number S/R** (psychological levels) —
   intraday (sub-daily bars): **Opening Range Breakout**, **Session VWAP**
   (fade/trend, real tick volume), **Squeeze Breakout** (BB-inside-Keltner coil) —
   cross-market: **Cross-Pair Confirmation** (`corr_confirm`) — entries must be
   confirmed by a correlation-weighted basket of economically-linked peer pairs
   (EURUSD↔GBPUSD/−USDCHF, AUDUSD↔NZDUSD, gold↔silver, JPY-cross bloc, triangular
   crosses…), or in *catchup* mode the basket leads and the lagging pair is traded
   toward convergence. Peers are proposed by a hand-picked map but weighted by
   *realized* rolling correlation, so misbehaving peers drop out automatically.
3. **Optimises each** (per pair, per timeframe) in two stages:
   - **Optuna** tunes parameters to maximise the campaign objective (profit
     factor, or annualised Sharpe under `QR_OBJECTIVE=sharpe`) s.t. ≥3 trades/week.
   - **LightGBM** entry-signal filter (26 features) learns which raw entries to keep.
4. **Walk-forward validates** — re-optimises parameters and retrains the ML model on
   every fold (anchored expanding windows), then tests forward. The stitched
   out-of-sample curve is the honest headline.
5. **Risk-manages** — ATR stop-loss/take-profit + volatility-targeted position sizing.
6. **Charges real costs.** On the MT5 dataset the engine reads each bar's
   observed spread and charges it on position change (with a configurable flat
   floor as a backstop). This catches strategies that were "profitable" only
   because they were firing at stale-quote hours with 3× median spread. Result
   rows are tagged `cost_model = "spread_aware_v2"` so you can tell which
   costing was used.
7. **Hunts for robustness** (`src/search.py`) — scores every result **0–100** for
   robustness (walk-forward OOS profit factor · fold consistency · in→OOS retention ·
   parameter stability, hard-gated by ≥3 trades/week), then **breeds composites**
   from the top singles — confluence pairs (`mix_a__b`, both must agree) and
   regime-gated variants (`flt_a__b`: ADX / EMA-trend / volatility-band gates) —
   and validates each with the identical Optuna → ML → walk-forward pipeline.
8. **Audits for overfitting** (`src/optimize/stress.py`, the **Stress Lab**):
   - **Plateau** — ±15% perturbations of the optimised params still beat a
     minimum profit factor (sensitive to over-tuning).
   - **Monte Carlo** — bootstrap the walk-forward OOS trade list; report
     5th-percentile PF and the *edge-retention* fraction. The full-sample
     blotter is circular evidence and is never accepted.
   - **Deflated Sharpe** — corrects the headline Sharpe for the number of
     candidates tried (selection bias).
   - **Spread reality** — re-cost the WF trades with the per-bar spread actually
     observed in the data, measure the edge retention; skipped automatically
     when the engine already used the spread-aware model.
9. **Runs an autonomous campaign** — staged search across timeframes / pairs /
   strategies, hunter breeding, polish stage. Continues past the objective by
   design (records `hits_verified`, never stops early); eligibility-gated to
   symbols with ≥ 1M M1 bars and ≥ 730 days of span (short feeds make
   hot-regime artifacts). Two flavours, selected by `QR_OBJECTIVE` (which the
   Optuna parameter search **and** the ML-threshold pick both honour):
   - `src/campaign.py` — profit-factor objective (campaigns 1–6, `results_mt5/`).
   - `src/campaign_sharpe.py` — **annualised-Sharpe objective** (campaign 7,
     current; writes to `results_mt5_sharpe/` via `QR_RESULTS_SUFFIX=_sharpe`
     so the two never clobber each other; hit bar Sharpe ≥ 1.0, stress-gated).
10. **Serves a dashboard** — leaderboard, **Strategy Hunter** (robustness ranking,
    champion card, one-click **to-the-decimal playbook** + **MT5 EA prompt**),
    heatmaps, walk-forward equity, ML feature importance, an interactive risk
    manager, and an equal-weight **portfolio builder** with a correlation matrix.
    Leaderboard stat row auto-refreshes every 30s (button to force-refresh).
    The MT5 tab always shows the live campaign log expander.

---

## Project layout

```
Quant Research/
├── .venv/                       Python 3.12 environment
├── history/                     raw MT5 .hcc files (one folder per symbol)
├── data/processed_mt5/          MT5 parquet + manifest.json (built from history/)
├── src/
│   ├── config.py                pairs, timeframes, costs, constraints, objective
│   ├── indicators.py            vectorised technical indicators
│   ├── data/
│   │   ├── mt5_history.py       MT5 .hcc binary reader (day index + MqlRates)
│   │   └── mt5_build.py         history/*.hcc → parquet + manifest (mt5 dataset)
│   ├── strategies/
│   │   ├── base.py              Strategy base + param search-space plumbing
│   │   ├── library.py          the 29 strategies
│   │   └── composite.py        confluence mixes + regime gates (hunter building blocks)
│   ├── backtest/
│   │   ├── engine.py           vectorised long/short backtester w/ real-spread costs
│   │   ├── risk.py             ATR stop/target + vol-target sizing simulator
│   │   └── metrics.py          profit factor, Sharpe, trades/week, drawdown…
│   ├── optimize/
│   │   ├── features.py         26 point-in-time ML features
│   │   ├── optimizer.py        Optuna param search + LightGBM entry filter
│   │   ├── walkforward.py      anchored walk-forward validation
│   │   ├── robustness.py       0–100 robustness score (gated, 4 components)
│   │   └── stress.py           Stress Lab (plateau, MC, deflated Sharpe, spread reality)
│   ├── export/
│   │   ├── mql5_codegen.py     generate complete .mq5 EAs from any combo
│   │   ├── mql5_runtime.py     MQL5 indicator library + position state machine
│   │   ├── ml_bundle.py        LightGBM → ONNX + MQL5 transpile (entry_model.mqh)
│   │   ├── mt5_prompt.py       precise MQL5 EA-builder prompt (singles + composites)
│   │   └── playbook.py         to-the-decimal human trading playbook
│   ├── analysis/
│   │   └── autopsy.py          per-trade MAE/MFE replay, session forensics, Kelly
│   ├── pipeline.py             runs the full grid, writes results*/
│   ├── search.py               brute-force strategy hunter (breeds composites)
│   ├── campaign.py             autonomous staged search + stress audit (PF objective)
│   └── campaign_sharpe.py      same, Sharpe-maximisation objective → results_mt5_sharpe/
├── dashboard/
│   ├── app.py                  Streamlit dashboard (campaign tabs × 7 sub-tabs)
│   └── theme.py                dark theme, blue/amber palette, Fira Sans+Code
├── results_mt5/                PF campaign: summary.json + search_report.json + equity/ equity_wf/ trades/
├── results_mt5_sharpe/         Sharpe campaign: same structure
├── .claude/                    project-local memory + skills + permission settings
├── .streamlit/                 streamlit theme overrides
├── Start Dashboard.bat         double-click to launch the dashboard
├── start_dashboard.ps1         PowerShell launcher (kills stale, restarts, opens browser)
├── run_pipeline_mt5.ps1        build data + run grid
├── run_search_mt5.ps1          strategy hunter
├── launch_campaign6.ps1        PF campaign launcher (detached)
├── launch_campaign7.ps1        Sharpe campaign launcher (detached)
└── requirements.txt
```

---

## Native MQL5 EA generation

The Strategy Detail tab can emit a complete, compilable `.mq5` for **any** combo
— all 29 strategies, confluence/gated composites, and the ML entry filter.
The strategy math is machine-translated from the research code itself:

- A pandas-semantics indicator library in MQL5 (ewm recursions with
  min-periods masking, ddof=1 std, NaN-comparison rules).
- The same position state machines.
- Optimised parameters as tweakable `input`s.
- Spread filter, optional ATR stop/target + vol-target sizing.
- Cross-pair peers via as-of lookups (`InpPeerSuffix` for broker naming).
- ML variant: exact double-precision MQL5 transpile of the LightGBM tree
  (`entry_model.mqh`) plus the ONNX model for MT5's native ONNX runtime
  (`model.onnx`).

The EA's header includes a one-line "evidence" — the walk-forward OOS PF,
trades, and which fold the params came from. Compile in MetaEditor and validate
in the Strategy Tester against that line.

Two EA modes are generated:

- **Single-fold EA** — runs the one snapshot of params the app reports. Useful
  for a quick test, but a single fold is a lottery; PF can be 4.8 on one fold
  and 0.3 on the next.
- **Walk-forward replay EA** — date-guarded multi-fold dispatch. Each segment
  of the backtest range uses the params that were actually live at that time
  in the walk-forward. This is the honest one to ship.

---

## Trade Autopsy

`src/analysis/autopsy.py`, the "🩻" sub-tab. Reconstructs each validated
trade's path — **true M1 minutes** on the MT5 dataset — and measures MAE/MFE
per trade. Sequence-exact stop/target replays find where a stop cuts losers
without touching winners; session forensics show PnL by entry hour;
bootstrapped Kelly / risk-of-ruin tables answer "how much can I risk per
trade" (only for positive-edge trade sets). Works from the walk-forward OOS
trade list when stored.

---

## Methodology & honesty

- **No look-ahead:** a position decided on bar *t* earns the *t → t+1* return.
- **Realistic costs:** each bar's observed spread + a configurable
  slippage is charged on every position change. The flat-cost model is kept
  as a floor (and as fallback for data without a spread column).
- **Train/test split:** parameters and the ML model are fit on the first
  ~70% of each fold (in-sample); the headline numbers default to the stitched
  **out-of-sample** curve that nothing was fit on. In-sample always looks
  better — OOS is what matters.
- **Profit factor** = gross profit ÷ gross loss (after costs). ≥ 1 is profitable.
- **Robustness gates:** a result counts as a "robust" candidate only if it
  passes all four Stress Lab audits AND has ≥ 30 OOS trades AND ≥ 3
  trades/week.

### Data-source notes

- **MT5 `.hcc` format** (reverse-engineered here): 228-byte file header
  (magic `0x1F6`, UTF-16 copyright/"History"/symbol), then 18-byte day-index
  entries `{day_key u16, n_bars u16, const u32, x u16, size u32, offset u32}`
  (descending by day, zero-padded), each pointing at a block of
  189-byte header + `n_bars` × 60-byte `MqlRates` records
  (`i64 time, f64 O/H/L/C, i64 tick_volume, i32 spread, i64 real_volume`).
  Timestamps are **MT5 server time** (EET-like); we store them as-is with UTC
  labels — a constant offset that doesn't affect any backtest statistic.
  Core pairs keep the standard cost model for comparability; new symbols use
  the observed median spread from the data itself.
- **To extend history:** drop more `history/<symbol>/<year>.hcc` folders from
  any MT5 terminal into `history/` and re-run `src\data\mt5_build.py` — the
  parquet dataset and manifest rebuild idempotently.

---

> ⚠️ Research tooling, **not** trading advice. Past performance ≠ future results.
