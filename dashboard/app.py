"""Quant Research dashboard — compare 29 strategies across FX/metal/index pairs
with ML-optimised parameters + entry filters, walk-forward validation, and
risk-managed position sizing.  One dataset (real MT5 broker M1 history parsed
from history/*.hcc, 2018→now), two objective campaigns:

  🛰 MT5 real data    — profit-factor objective (results_mt5/)
  🎯 MT5 · Sharpe hunt — Sharpe-maximisation objective (results_mt5_sharpe/)

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio
import streamlit as st

pio.templates.default = "plotly_dark"   # replaced by theme.inject_theme()

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))   # for sibling theme.py
from config import (TIMEFRAMES, INITIAL_CAPITAL, MIN_TRADES_PER_WEEK,  # noqa: E402
                    results_dir_for, processed_dir_for, load_mt5_manifest,
                    MT5_HISTORY_DIR, MT5_ELIGIBLE_PAIRS, MT5_MIN_M1_BARS)
from analysis.autopsy import autopsy  # noqa: E402
import strategies.library  # noqa: E402,F401
import strategies.composite  # noqa: E402,F401  (regime gates + composite resolver)
from strategies.base import get_strategy  # noqa: E402
from backtest.risk import simulate_risk, RiskConfig  # noqa: E402
from export.mt5_prompt import build_ea_prompt  # noqa: E402
from export.ml_bundle import (train_entry_filter, train_entry_filter_for_fold,  # noqa: E402
                              model_to_onnx_bytes, model_to_lgbm_text,
                              model_to_mql5, build_ml_ea_prompt)
from export.mql5_codegen import build_ea_source, build_replay_ea_source  # noqa: E402
from export.ml_ea import build_ml_ea_source, build_ml_replay_ea_source  # noqa: E402
from export.playbook import build_playbook  # noqa: E402
from optimize.robustness import score_all, best_per_combo, ROBUST_BAR, WEIGHTS  # noqa: E402
from optimize.stress import stress_report, THRESHOLDS as STRESS_BARS  # noqa: E402
from theme import inject_theme, app_header  # noqa: E402

st.set_page_config(page_title="Quant Research Terminal", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")
inject_theme()

BASIS = {
    "Walk-forward OOS · ML filter": "wfml",
    "Walk-forward OOS · params only": "wfp",
    "Single-split OOS · ML filter": "ml_oos",
    "Full sample · ML filter": "ml",
}
TF_LABEL = {"1m": "1-min", "5m": "5-min", "15m": "15-min", "30m": "30-min",
            "1h": "Hourly", "4h": "4-hour", "1d": "Daily"}
TF_ORDER = ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]


@dataclass(frozen=True)
class Dataset:
    key: str            # unique per tab (widget keys)
    tab: str
    tagline: str
    results_dir: str
    processed_dir: str
    empty_hint: str
    data_key: str = ""  # which dataset's DATA/features this tab uses ("mt5")
    rank_metric: str = "pf"  # leaderboard default ranking ("pf"|"sharpe")

    def __post_init__(self):
        if not self.data_key:
            object.__setattr__(self, "data_key", self.key)


MT5_METHOD_MD = f"""
### How this works

**Data.** Real broker history exported straight from MetaTrader 5's native
`history/<symbol>/<year>.hcc` files (a reverse-engineered binary format: a day
index + 60-byte `MqlRates` records). That gives **M1 bars with actual tick
volume and per-bar spread** — no web API caps: hourly bars cover the full
range per symbol (2018→present for EURUSD, GBPUSD, USDCHF, USDJPY, XAUUSD;
later starts where the broker feed begins). M1 is resampled to **1m, 5m, 15m,
30m, 1h, 4h and daily** with left-closed/left-labelled bins.

**Timestamps** are MT5 *server* time (EET-like, five clean 24h FX sessions per
week), stored with UTC labels. A constant offset — it changes no statistic,
and session-anchored strategies (pivots) actually align better.

**Costs.** The 10 core FX/metal pairs use the app's standard spread+slippage
model. Other symbols (BTCUSD, XAGUSD, XAUEUR, indices, Volatility
synthetics …) use their **observed median spread** measured from this data
(see the coverage table above) plus the same slippage add-on. When the data
carries a per-bar spread column the engine charges **real per-bar costs**
(flat model kept as a floor).

**29 strategies.** MA Crossover, RSI, MACD, Bollinger, Donchian, Stochastic, ADX+DI,
Ichimoku, Z-Score, SuperTrend, Keltner, CCI, Williams %R, Vortex, Parabolic SAR,
TS Momentum, EMA Ribbon, Heikin-Ashi — price-action/SMC: **Fair Value Gap**,
**Order Block**, **Liquidity Sweep**, **Engulfing** — support/resistance:
**Pivot S/R** (prev-session pivots, fade/break), **Swing S/R** (fractal levels),
**Round-Number S/R** (psychological levels) — intraday: **Opening Range Breakout**,
**Session VWAP** (fade/trend), **Squeeze Breakout** — cross-market: **Cross-Pair
Confirmation** (a correlation-weighted basket of economically-linked peers must
agree with the entry, or — in *catchup* mode — the basket leads and the lagging
pair is traded toward it).

**Backtest.** Vectorised long/short, no look-ahead, realistic spread + slippage costs.

**Stage 1 — parameters.** Optuna maximises the campaign objective — profit factor
(🛰 tab) or annualised Sharpe (🎯 tab) — s.t. **≥{MIN_TRADES_PER_WEEK:.0f} trades/week**.

**Stage 2 — ML entry filter.** LightGBM trained on 26 point-in-time features predicts
whether each raw entry will be profitable; a probability threshold lifts the objective
while preserving trade frequency.

**Walk-forward validation.** Parameters are **re-optimised and the ML model retrained on
every fold** (anchored expanding windows), then tested forward. The stitched out-of-sample
curve is the honest headline — parameters drift over time exactly as they would live.

**Risk manager.** ATR stop-loss/take-profit + volatility-targeted sizing, applied
interactively on the Strategy Detail tab.

**Stress Lab (overfitting audit).** Any candidate can be audited on the Strategy
Detail tab: **plateau** (all parameters perturbed ±15% — a real edge survives its
neighbours), **Monte Carlo** (bootstrap of the walk-forward OOS trades — judge the
5th-percentile PF, not the headline; the full-sample blotter is never accepted as
evidence because the ML filter was fit on it), **deflated Sharpe** (corrects
for the number of candidates examined), and **spread reality** (re-costs the WF
trades with the actual per-bar spread at entry/exit). The autonomous campaign
only verifies candidates that pass all audits.

**Trade Autopsy.** Reconstructs every validated trade's intrabar path (true M1
minutes) and measures Maximum Adverse/Favorable Excursion —
then replays the trade set against stop/target grids (sequence-exact), maps PnL
by entry hour/weekday, and bootstraps position-sizing risk-of-ruin (Kelly,
P(max DD > 20/30/50%) per exposure multiple). Evidence-based stops, targets,
session filters and sizing for entries you already trust.

**Strategy Hunter.** Every result gets a 0–100 **robustness score** (WF-OOS profit
factor · fold consistency · in→out-of-sample retention · parameter stability, gated by
≥{MIN_TRADES_PER_WEEK:.0f} trades/week). `python src/search.py --dataset mt5` then breeds
**composites** — confluence pairs that must agree, and regime-gated variants (ADX /
EMA-trend / volatility band gates) — from the top singles and validates them with the
identical pipeline. The champion exports a to-the-decimal playbook and an MT5 EA prompt.

**Portfolio.** Equal-weight combination of the best walk-forward combos, with a
correlation matrix to show diversification.

Rebuild data: `python src/data/mt5_build.py` · run grid:
`python src/pipeline.py --dataset mt5` · hunt: `python src/search.py --dataset mt5`

> ⚠️ Research tooling, **not** trading advice. Past performance ≠ future results.
"""

DATASETS = [
    Dataset(
        key="mt5", tab="🛰 MT5 real data (M1 history)",
        tagline="Real MT5 broker history parsed from `history/*.hcc` — M1 bars with "
                "true tick volume & per-bar spread, resampled to hourly/daily.",
        results_dir=str(results_dir_for("mt5")),
        processed_dir=str(processed_dir_for("mt5")),
        empty_hint="No MT5 results yet. The data is parsed & ready (see coverage above) "
                   "— now run `python src/pipeline.py --dataset mt5` (or "
                   "`.\\run_pipeline_mt5.ps1`). Results stream in live as combos "
                   "complete; this tab refreshes every 30 s.",
    ),
    Dataset(
        key="mt5_sharpe", tab="🎯 MT5 · Sharpe hunt",
        tagline="Same real MT5 M1 history — but every optimisation stage maximises the "
                "**annualised Sharpe ratio** (≥3 trades/week enforced) instead of "
                "profit factor. Campaign 7's results, isolated from the PF campaigns.",
        results_dir=str(results_dir_for("mt5")) + "_sharpe",
        processed_dir=str(processed_dir_for("mt5")),
        empty_hint="No Sharpe-campaign results yet. Launch `python src/campaign_sharpe.py` "
                   "(or `.\\launch_campaign7.ps1`). Results stream in live as combos "
                   "complete; this tab refreshes every 30 s.",
        data_key="mt5", rank_metric="sharpe",
    ),
]


# ---------------------------------------------------------------------------
# Loaders (all parameterized by dataset directory so both datasets coexist)
# ---------------------------------------------------------------------------
def _mt(path) -> float:
    """File mtime as a cache key — caches invalidate only when data changes,
    not on a wall-clock TTL (summary.json is ~37 MB; re-parsing it every 30 s
    was a large part of the app's slowness once the campaigns finished)."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


@st.cache_data(show_spinner=False, max_entries=8)
def _raw_summary_cached(results_dir: str, mtime: float) -> list:
    import time as _t
    path = Path(results_dir) / "summary.json"
    if not path.exists():
        return []
    for _ in range(4):  # tolerate a concurrent writer mid-save
        try:
            return json.load(open(path))
        except (json.JSONDecodeError, ValueError):
            _t.sleep(0.25)
    return []


def load_raw_summary(results_dir: str) -> list:
    return _raw_summary_cached(results_dir, _mt(Path(results_dir) / "summary.json"))


@st.cache_data(show_spinner="Scoring robustness (first load after new results)…",
               max_entries=4)
def _scores_cached(results_dir: str, mtime: float) -> pd.DataFrame:
    raw = _raw_summary_cached(results_dir, mtime)
    return score_all(raw, results_dir) if raw else pd.DataFrame()


def load_scores(results_dir: str) -> pd.DataFrame:
    """Robustness scores, cached twice: st.cache_data in-process AND a pickle
    on disk keyed by summary.json's mtime, so even a server restart doesn't
    redo the expensive full scoring pass (it reads thousands of parquets)."""
    mtime = _mt(Path(results_dir) / "summary.json")
    cache = Path(results_dir) / "_scores_cache.pkl"
    if cache.exists():
        try:
            blob = pd.read_pickle(cache)
            if blob.get("mtime") == mtime:
                return blob["df"]
        except Exception:  # noqa: BLE001 — stale/corrupt cache: recompute
            pass
    df = _scores_cached(results_dir, mtime)
    try:
        pd.to_pickle({"mtime": mtime, "df": df}, cache)
    except Exception:  # noqa: BLE001 — cache write is best-effort
        pass
    return df


@st.cache_data(ttl=15)
def load_campaign_report(results_dir: str):
    p = Path(results_dir) / "campaign_report.json"
    try:
        return json.load(open(p)) if p.exists() else None
    except Exception:  # mid-write
        return None


def render_campaign_status(ds):
    """Always-visible campaign status + log — not tied to whether the
    currently-selected timeframe/filter happens to have results yet."""
    rep = load_campaign_report(ds.results_dir)
    with st.expander("🛠 Campaign status & log", expanded=False):
        if not rep:
            st.caption("No campaign report found — run `python src/campaign.py`.")
            return
        st.caption(f"Stage: **{rep.get('stage', '?')}** · "
                   f"{rep.get('combos_done', 0)} combos total · "
                   f"{len(rep.get('hits_verified', []))} verified winner(s) so far · "
                   f"status **{rep.get('status')}** · updated {rep.get('generated', '')}")
        st.caption("Stage order: 30m/4h → 1h → hunter → 15m → 5m → wide pairs "
                   "→ 4h → daily → deep hunts → polish. Timeframes fill in as their "
                   "stage runs; the hunt continues past the objective by design.")
        st.code("\n".join(rep.get("log", [])[-30:]) or "(empty)", language="text")


def render_campaign_progress(ds, df, tf):
    """Live build progress for a timeframe the campaign hasn't filled yet."""
    from strategies.base import all_strategies
    from config import MT5_ELIGIBLE_PAIRS
    n_tf = int((df["timeframe"] == tf).sum()) if not df.empty else 0
    expected = max(len(all_strategies()) * max(len(MT5_ELIGIBLE_PAIRS), 1), 1)
    st.markdown(f"#### 🛠 {TF_LABEL.get(tf, tf)} is still being computed")
    st.progress(min(n_tf / expected, 1.0),
                text=f"{n_tf} / ~{expected} single-strategy combos done on "
                     f"{TF_LABEL.get(tf, tf)} (page refreshes results every 30 s)")


@st.cache_data(ttl=15)
def load_search_report(results_dir: str):
    p = Path(results_dir) / "search_report.json"
    if not p.exists():
        return None
    try:
        return json.load(open(p))
    except Exception:  # mid-write
        return None


@st.cache_data(show_spinner=False, max_entries=8)
def _summary_cached(results_dir: str, mtime: float) -> pd.DataFrame:
    data = _raw_summary_cached(results_dir, mtime)
    if not data:
        return pd.DataFrame()
    metric_keys = ("profit_factor", "trades_per_week", "sharpe", "total_return",
                   "max_drawdown", "win_rate", "num_trades", "cagr", "sortino")
    rows = []
    for r in data:
        wf = r.get("walkforward", {}) or {}
        row = {"strategy": r["strategy"], "name": r["strategy_name"],
               "category": r["category"], "pair": r["pair"], "timeframe": r["timeframe"],
               "params": r["best_params"], "ml": r.get("ml", {}),
               "oos_start": r.get("oos_start", ""),
               "wf_oos_start": wf.get("oos_start", ""), "wf_folds": wf.get("folds", []),
               "wf_n_folds": wf.get("n_folds", 0)}
        variants = {"base": r.get("baseline_full", {}), "opt": r.get("optimized_full", {}),
                    "ml": r.get("ml_full", {}), "ml_oos": r.get("ml_oos", {}),
                    "opt_oos": r.get("optimized_oos", {}),
                    "wfml": wf.get("wf_ml_oos", {}), "wfp": wf.get("wf_param_oos", {}),
                    "rm": r.get("risk_managed", {})}
        for v, m in variants.items():
            for mk in metric_keys:
                row[f"{v}_{mk}"] = m.get(mk, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def load_summary(results_dir: str) -> pd.DataFrame:
    return _summary_cached(results_dir, _mt(Path(results_dir) / "summary.json"))


@st.cache_data(show_spinner=False, max_entries=64)
def _parquet_cached(path: str, mtime: float):
    p = Path(path)
    return pd.read_parquet(p) if p.exists() else None


def load_parquet(folder: str, tag: str):
    p = Path(folder) / f"{tag}.parquet"
    return _parquet_cached(str(p), _mt(p))


def _ds(obj, n: int = 6000):
    """Downsample a Series/DataFrame for plotting — the browser chokes on
    million-point traces (each rerun ships the full trace over the websocket;
    that's what the 'out of memory' websocket errors were)."""
    if obj is None or len(obj) <= n:
        return obj
    step = max(1, len(obj) // n)
    out = obj.iloc[::step]
    return out if obj.index[-1] == out.index[-1] else pd.concat([out, obj.iloc[[-1]]])


@st.cache_data(ttl=3600, max_entries=4)   # 1m frames are ~100MB+ in RAM: bound them
def load_ohlcv(processed_dir: str, pair: str, tf: str):
    p = Path(processed_dir) / f"{pair}_{tf}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df.attrs.update({"pair": pair, "timeframe": tf, "processed_dir": processed_dir})
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def build_ml_bundle(processed_dir: str, pair: str, tf: str, strategy_key: str,
                    params_json: str, rowd_json: str, targets_json: str,
                    risk_json: str, oos_period: str):
    """Deterministically re-fit the pipeline's entry filter and package it
    (EA prompt + ONNX + native dump). JSON-string args keep the cache key stable."""
    df = load_ohlcv(processed_dir, pair, tf)
    if df is None:
        raise RuntimeError(f"no OHLCV parquet for {pair}_{tf}")
    df.attrs.update({"pair": pair, "timeframe": tf, "processed_dir": processed_dir})
    params = json.loads(params_json)
    model, thr, stats = train_entry_filter(strategy_key, params, df, pair)
    prompt = build_ml_ea_prompt(json.loads(rowd_json), params, pair, tf,
                                json.loads(targets_json), json.loads(risk_json),
                                thr, stats, oos_period=oos_period)
    try:
        onnx_bytes = model_to_onnx_bytes(model)
    except Exception:  # ONNX converter missing/broken — the .mqh path suffices
        onnx_bytes = b""
    return (prompt, onnx_bytes, model_to_lgbm_text(model),
            model_to_mql5(model, thr), thr)


@st.cache_resource(ttl=3600, show_spinner=False)
def load_m1_path(folder: str) -> pd.DataFrame:
    """True M1 high/low path for excursion analysis (parsed once, shared)."""
    from data.mt5_history import load_symbol_m1
    return load_symbol_m1(folder)[["high", "low"]]


@st.cache_data(show_spinner=False, max_entries=16)
def run_autopsy(results_dir: str, processed_dir: str, ds_key: str,
                strategy_key: str, pair: str, tf: str) -> dict:
    tag = f"{strategy_key}_{pair}_{tf}"
    src, tr = None, None
    p_wf = Path(results_dir) / "trades_wf" / f"{tag}.parquet"
    p_full = Path(results_dir) / "trades" / f"{tag}.parquet"
    if p_wf.exists():
        t = pd.read_parquet(p_wf)
        t = t[t["variant"] == "ml"] if "variant" in t else t
        if len(t) >= 10:
            src, tr = "walk-forward OOS trades (honest)", t
    if tr is None and p_full.exists():
        t = pd.read_parquet(p_full)
        if len(t) >= 10:
            src, tr = "full-sample ML blotter (optimistic — re-run combo for WF trades)", t
    if tr is None:
        return {"error": "no stored trade list for this combo yet"}
    tf_df = load_ohlcv(processed_dir, pair, tf)
    if tf_df is None:
        return {"error": f"no OHLCV parquet for {pair}_{tf}"}
    bars, gran = tf_df, f"{TF_LABEL.get(tf, tf)} bars"
    if ds_key == "mt5":
        folder = load_mt5_manifest().get("symbols", {}).get(pair, {}).get("folder")
        if folder:
            try:
                bars = load_m1_path(str(MT5_HISTORY_DIR / folder))
                gran = "true M1 path"
            except Exception:
                pass  # fall back to tf bars
    payload = autopsy(tr, bars, tf_df, pair)
    payload["source"] = src
    payload["granularity"] = gran
    return payload


@st.cache_data(ttl=3600, show_spinner=False)
def build_ea_code(processed_dir: str, ds_key: str, strategy_key: str, pair: str,
                  tf: str, params_json: str, targets_json: str, risk_json: str,
                  ml: bool, fold_json: str = "null"):
    """Native .mq5 source (+ entry_model.mqh for the ML variant).

    When ``fold_json`` carries a walk-forward fold record, params/model come
    from THAT fold's own re-optimisation (see train_entry_filter_for_fold) —
    the only way a single static EA can honestly reproduce a walk-forward
    number, since that number comes from a re-optimise-every-fold PROCESS,
    not one static model. Without a fold (no walk-forward data stored), falls
    back to a fresh full-sample fit, matching the non-walk-forward bases.
    """
    fold = json.loads(fold_json)
    # fold came through json.dumps/loads, so fold["params"] is already a dict
    params = fold["params"] if fold else json.loads(params_json)
    if strategy_key.startswith("ml_"):
        # Blank-slate ML strategies: train a deployable model and transpile it +
        # the 26 features to a self-contained .mq5 (no ONNX runtime needed).
        df = load_ohlcv(processed_dir, pair, tf)
        if df is None:
            raise RuntimeError(f"no OHLCV parquet for {pair}_{tf}")
        df.attrs.update({"pair": pair, "timeframe": tf, "processed_dir": processed_dir})
        src = build_ml_ea_source(strategy_key, df, pair, tf, params,
                                 dataset=ds_key, targets=json.loads(targets_json))
        return src, None
    thr, mqh, fold_info = None, None, None
    df = None
    if ml or fold:
        df = load_ohlcv(processed_dir, pair, tf)
        if df is None:
            raise RuntimeError(f"no OHLCV parquet for {pair}_{tf}")
        df.attrs.update({"pair": pair, "timeframe": tf, "processed_dir": processed_dir})
    if ml:
        if fold:
            model, thr, fold_info = train_entry_filter_for_fold(
                strategy_key, df, pair, fold)
        else:
            model, thr, _stats = train_entry_filter(strategy_key, params, df, pair)
        mqh = model_to_mql5(model, thr)
    elif fold:
        fold_info = {"fold": fold.get("fold"), "fold_test_start": fold["train_end"],
                     "fold_test_end": fold["test_end"]}
    src = build_ea_source(strategy_key, params, pair, tf, dataset=ds_key,
                          targets=json.loads(targets_json),
                          risk=json.loads(risk_json), ml_threshold=thr,
                          fold_info=fold_info)
    return src, mqh


@st.cache_data(ttl=3600, show_spinner=False)
def build_replay_ea(results_dir: str, ds_key: str, strategy_key: str, pair: str,
                    tf: str):
    """Walk-forward replay .mq5 (single strategies) — reproduces the app's
    walk-forward params-only number in one Strategy Tester run."""
    if strategy_key.startswith("ml_"):
        # Walk-forward replay for ML: bake each fold's model behind date guards so
        # a single Strategy Tester run over the OOS window mirrors the app number.
        raw = load_raw_summary(results_dir)
        entry = next((e for e in raw if (e["strategy"], e["pair"], e["timeframe"])
                      == (strategy_key, pair, tf)), None)
        if entry is None:
            raise RuntimeError("result not found in summary.json")
        pdir = processed_dir_for("mt5")
        df = load_ohlcv(str(pdir), pair, tf)
        if df is None:
            raise RuntimeError(f"no OHLCV parquet for {pair}_{tf}")
        df.attrs.update({"pair": pair, "timeframe": tf, "processed_dir": str(pdir)})
        return build_ml_replay_ea_source(strategy_key, df, pair, tf,
                                         entry.get("best_params") or {}, dataset=ds_key)
    raw = load_raw_summary(results_dir)
    entry = next((e for e in raw if (e["strategy"], e["pair"], e["timeframe"])
                  == (strategy_key, pair, tf)), None)
    if entry is None:
        raise RuntimeError("result not found in summary.json")
    wf = entry.get("walkforward") or {}
    folds = wf.get("folds") or []
    if not folds:
        raise RuntimeError("no walk-forward folds stored for this combo")
    return build_replay_ea_source(strategy_key, folds, pair, tf, dataset=ds_key,
                                  targets=wf.get("wf_param_oos"),
                                  oos_start=wf.get("oos_start"))


@st.cache_data(ttl=3600, show_spinner=False)
def run_stress(results_dir: str, processed_dir: str, strategy_key: str,
               pair: str, tf: str, params_json: str, n_candidates: int):
    df = load_ohlcv(processed_dir, pair, tf)
    if df is None:
        raise RuntimeError(f"no OHLCV parquet for {pair}_{tf}")
    df.attrs.update({"pair": pair, "timeframe": tf, "processed_dir": processed_dir})
    entry = next((e for e in load_raw_summary(results_dir)
                  if (e["strategy"], e["pair"], e["timeframe"])
                  == (strategy_key, pair, tf)), {})
    return stress_report(strategy_key, json.loads(params_json), pair, tf,
                         df, results_dir, n_candidates,
                         cost_model=entry.get("cost_model"))


@st.cache_data(ttl=300)
def mt5_coverage() -> pd.DataFrame:
    """Coverage from the build manifest, incl. observed spread & digits."""
    man = load_mt5_manifest()
    rows = []
    for sym, i in man.get("symbols", {}).items():
        rows.append({"Symbol": sym,
                     "Objective": "✅ counts" if sym in MT5_ELIGIBLE_PAIRS
                                  else "🚫 short history",
                     "MT5 name": i.get("folder", sym),
                     "M1 bars": i.get("m1_bars"),
                     "Hourly bars": i.get("bars", {}).get("1h"),
                     "Daily bars": i.get("bars", {}).get("1d"),
                     "From": str(i.get("start", ""))[:10],
                     "To": str(i.get("end", ""))[:10],
                     "Digits": i.get("digits"),
                     "Median spread": i.get("median_spread_price")})
    return pd.DataFrame(rows)


def f2(v):
    return "—" if pd.isna(v) else f"{v:.2f}"


def sticky_selectbox(container, label, options, key):
    """Selectbox that survives its options churning.

    Background jobs rewrite summary.json continuously (the polish stage even
    drops a combo for minutes while re-optimising it). When a selected option
    momentarily disappears, Streamlit discards the widget state and resets to
    default. We remember the choice in a separate session key and re-anchor
    via ``index`` each run, so the selection falls back gracefully and snaps
    back when its option returns.
    """
    mem_key = f"{key}__mem"
    remembered = st.session_state.get(mem_key)
    idx = options.index(remembered) if remembered in options else 0
    val = container.selectbox(label, options, index=idx, key=key)
    # record the user's live choice — but never let a temporary fallback
    # overwrite the remembered value while it is merely missing
    if remembered is None or remembered in options or val != options[idx]:
        st.session_state[mem_key] = val
    return val


def _grad_col(col, vmin, vmax):
    """matplotlib-free red→yellow→green cell shading for a Styler column."""
    stops = [(0.0, (200, 50, 50)), (0.5, (190, 170, 40)), (1.0, (40, 165, 70))]
    out = []
    for v in col:
        if pd.isna(v):
            out.append("")
            continue
        t = float(np.clip((v - vmin) / (vmax - vmin), 0, 1))
        for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
            if t <= t1:
                f = 0 if t1 == t0 else (t - t0) / (t1 - t0)
                r, g, b = (int(a + (bb - a) * f) for a, bb in zip(c0, c1))
                break
        out.append(f"background-color: rgba({r},{g},{b},0.30); color: #f0f0f0")
    return out


# ---------------------------------------------------------------------------
# Per-dataset tab renderers (the whole app, once per dataset)
# ---------------------------------------------------------------------------
def render_leaderboard(ds, d, basis_label, tf, pfx):
    pf_c, tpw_c = f"{pfx}_profit_factor", f"{pfx}_trades_per_week"
    ret_c, sh_c, mdd_c = f"{pfx}_total_return", f"{pfx}_sharpe", f"{pfx}_max_drawdown"
    # Subheader + a manual refresh control on the right.  Streamlit's data
    # caches expire silently on their TTL, but a backgrounded tab won't
    # actually re-render until the user interacts with it — this button
    # is the escape hatch: it clears every cache and forces a fresh read
    # of results_mt5/summary.json so the stats below reflect the live run.
    hdr_l, hdr_r = st.columns([6, 1])
    with hdr_l:
        st.subheader(f"{basis_label} — {TF_LABEL.get(tf, tf)}")
    with hdr_r:
        if st.button("🔄 Refresh", key=f"{ds.key}_{tf}_{pfx}_refresh",
                     help="Clear caches and re-read the latest results"):
            st.cache_data.clear()
            st.rerun()
    # Auto-refresh the stat row every 30s — but only while a campaign is
    # actually writing results; with static data the timer is pure waste.
    _rep = load_campaign_report(ds.results_dir)
    _live = bool(_rep) and _rep.get("status") == "running"

    @st.fragment(run_every=30 if _live else None)
    def _stat_row():
        n_prof = int(((d[pf_c] > 1.0) & (d[tpw_c] >= MIN_TRADES_PER_WEEK)).sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Profitable & meets freq.", f"{n_prof} / {len(d)}")
        if ds.rank_metric == "sharpe":
            c2.metric("Best Sharpe", f2(d[sh_c].max()))
            c3.metric("Median Sharpe", f2(d[sh_c].median()))
        else:
            c2.metric("Best profit factor", f2(d[pf_c].max()))
            c3.metric("Median profit factor", f2(d[pf_c].median()))
        c4.metric("Avg trades/week", f"{d[tpw_c].mean():.1f}")
    _stat_row()

    board = d[["name", "category", "pair", pf_c, tpw_c, sh_c, ret_c, mdd_c,
               "opt_profit_factor", "base_profit_factor"]].copy()
    board.columns = ["Strategy", "Category", "Pair", "Profit Factor", "Trades/Wk",
                     "Sharpe", "Return", "Max DD", "PF (opt full)", "PF (baseline)"]
    board = board.sort_values("Sharpe" if ds.rank_metric == "sharpe"
                              else "Profit Factor", ascending=False)
    st.caption("Click a row to open that strategy in 🔬 Strategy Detail.")
    _lbsel = st.dataframe(board.style.format({
        "Profit Factor": "{:.2f}", "Trades/Wk": "{:.2f}", "Sharpe": "{:.2f}",
        "Return": "{:+.1%}", "Max DD": "{:.1%}", "PF (opt full)": "{:.2f}",
        "PF (baseline)": "{:.2f}"}).apply(
        _grad_col, vmin=0.6, vmax=1.6, subset=["Profit Factor"]).apply(
        _grad_col, vmin=-1, vmax=2, subset=["Sharpe"]),
        use_container_width=True, height=520, hide_index=True, on_select="rerun",
        selection_mode="single-row", key=f"{ds.key}_{tf}_{pfx}_lbtab")
    try:
        _lbpicks = _lbsel["selection"]["rows"]
    except (KeyError, TypeError):
        _lbpicks = getattr(getattr(_lbsel, "selection", None), "rows", []) or []
    if _lbpicks:
        _r = board.iloc[_lbpicks[0]]
        st.session_state["_sr_jump"] = (ds.key, _r["Strategy"], _r["Pair"], tf)
        st.rerun()
    st.download_button("⬇ Download leaderboard CSV", board.to_csv(index=False),
                       f"leaderboard_{ds.key}_{tf}_{pfx}.csv", "text/csv",
                       key=f"{ds.key}_lb_csv")


def render_hunter(ds):
    st.subheader("🎯 Strategy Hunter — brute-force robustness search")
    st.caption("Every result is scored 0–100 for **robustness** (walk-forward OOS profit "
               "factor · fold consistency · in→out-of-sample retention · parameter "
               "stability, hard-gated by ≥3 trades/week). When no single strategy clears "
               "the bar, the hunter **breeds composites** — confluence pairs that must "
               "agree, and regime-gated variants (ADX / EMA-trend / volatility gates) — "
               "and pushes each through the identical Optuna → ML → walk-forward pipeline.")
    hs = load_scores(ds.results_dir)
    rep = load_search_report(ds.results_dir)
    hunt_cmd = "python src/search.py --dataset mt5"
    if ds.key == "mt5_sharpe":
        hunt_cmd = ("$env:QR_OBJECTIVE='sharpe'; $env:QR_RESULTS_SUFFIX='_sharpe'; "
                    + hunt_cmd)
    if hs.empty:
        st.info("No results to score yet — run "
                "`python src/pipeline.py --dataset mt5` first.")
        return
    hbest = best_per_combo(hs)
    if rep:
        state = rep.get("status", "?")
        badge = "🟢 hunting…" if state == "running" else "✅ hunt complete"
        st.markdown(f"**{badge}** · markets: {', '.join(rep.get('markets', [])) or '—'}"
                    + (f" · {rep.get('elapsed_s', 0):.0f}s" if state == "done" else "")
                    + f" · last update {rep.get('generated', '')}")
        with st.expander("Hunt log"):
            st.code("\n".join(rep.get("log", [])[-40:]) or "(empty)", language="text")
    else:
        st.info("No hunt has been run yet — this ranking scores the existing single-strategy "
                f"results. Breed composites with `{hunt_cmd}`.")

    with st.expander("How the robustness score works"):
        st.markdown(f"""
Score = 100 × weighted blend of four components, **hard-gated to 0** unless the result has
≥{MIN_TRADES_PER_WEEK:.0f} trades/week, ≥30 OOS trades and OOS profit factor > 1:

| Component | Weight | Meaning |
|---|---|---|
| PF | {WEIGHTS['pf']:.0%} | walk-forward OOS profit factor above break-even (PF 2.0 → full marks) |
| Consistency | {WEIGHTS['consistency']:.0%} | fraction of walk-forward folds that made money out of sample |
| Retention | {WEIGHTS['retention']:.0%} | how much of the (optimistic) full-sample PF survives out of sample |
| Stability | {WEIGHTS['stability']:.0%} | 1 − dispersion of the re-optimised parameters across folds |

**{ROBUST_BAR:.0f}+ = actually robust.** Variants: **param** = pure rules (followable by
hand or EA) · **ml** = rules + LightGBM entry filter.""")

    n_gate = int((hbest["score"] > 0).sum())
    n_rob = int((hbest["score"] >= ROBUST_BAR).sum())
    hc1, hc2, hc3 = st.columns(3)
    hc1.metric("Candidates scored", len(hbest))
    hc2.metric("Pass all gates", n_gate)
    hc3.metric(f"Robust (≥ {ROBUST_BAR:.0f})", n_rob)

    st.markdown("#### Robustness ranking — best variant per candidate, all markets")
    tbl = hbest.head(30)[["name", "type", "pair", "timeframe", "variant", "score",
                          "wf_pf", "tpw", "c_consistency", "c_retention",
                          "c_stability", "gates"]].copy()
    tbl.columns = ["Strategy", "Type", "Pair", "TF", "Variant", "Score", "WF-OOS PF",
                   "Trades/Wk", "Consistency", "Retention", "Stability", "Gates"]
    st.caption("Click a row to open that strategy in 🔬 Strategy Detail.")
    _hsel = st.dataframe(tbl.style.format({
        "Score": "{:.0f}", "WF-OOS PF": "{:.2f}", "Trades/Wk": "{:.2f}",
        "Consistency": "{:.0%}", "Retention": "{:.0%}", "Stability": "{:.0%}"},
        na_rep="—").apply(_grad_col, vmin=0, vmax=100, subset=["Score"]).apply(
        _grad_col, vmin=0.6, vmax=1.6, subset=["WF-OOS PF"]),
        use_container_width=True, height=420, hide_index=True, on_select="rerun",
        selection_mode="single-row", key=f"{ds.key}_huntrank_tab")
    try:
        _hpicks = _hsel["selection"]["rows"]
    except (KeyError, TypeError):
        _hpicks = getattr(getattr(_hsel, "selection", None), "rows", []) or []
    if _hpicks:
        _hr = tbl.iloc[_hpicks[0]]
        st.session_state["_sr_jump"] = (ds.key, _hr["Strategy"], _hr["Pair"], _hr["TF"])
        st.rerun()

    # ---- champion & to-the-decimal exports ----
    st.markdown("---")
    st.markdown("### 🏅 Champion & exact exports")
    pickable = hbest[hbest["score"] > 0]
    if pickable.empty:
        st.warning("Nothing passes the robustness gates yet — showing the best raw "
                   "candidates. Run the hunter to breed composites.")
        pickable = hbest
    pick_recs = pickable.head(12).to_dict("records")
    raw_sum = load_raw_summary(ds.results_dir)

    labels = [f"{r['name']} · {r['pair']} {r['timeframe']} · {r['variant']} · "
              f"score {r['score']:.0f}" for r in pick_recs]
    # labels embed live scores, so the stored label goes stale on every data
    # refresh — anchor the selection on the combo identity instead
    mem_key = f"{ds.key}_hunt_pick__mem"
    mem = st.session_state.get(mem_key)
    idx = next((i for i, r in enumerate(pick_recs)
                if (r["strategy"], r["pair"], r["timeframe"], r["variant"]) == mem), 0)
    choice = st.selectbox("Candidate (ranked — champion first)", labels, index=idx,
                          key=f"{ds.key}_hunt_pick")
    rec = pick_recs[labels.index(choice) if choice in labels else idx]
    st.session_state[mem_key] = (rec["strategy"], rec["pair"],
                                 rec["timeframe"], rec["variant"])
    entry = next((e for e in raw_sum
                  if (e["strategy"], e["pair"], e["timeframe"])
                  == (rec["strategy"], rec["pair"], rec["timeframe"])), None)
    if entry is None:
        st.error("Underlying result not found in summary.json.")
        return
    wf = entry.get("walkforward") or {}
    follow_m = wf.get("wf_param_oos", {})   # rules-only = followable evidence
    params = entry.get("best_params", {})
    htag = f"{entry['strategy']}_{entry['pair']}_{entry['timeframe']}"

    hk1, hk2, hk3, hk4, hk5 = st.columns(5)
    hk1.metric("Robustness", f"{rec['score']:.0f}/100")
    hk2.metric("WF-OOS PF (rules)", f2(follow_m.get("profit_factor")))
    hk3.metric("Trades/Wk", f2(follow_m.get("trades_per_week")))
    hk4.metric("Win rate", f"{follow_m['win_rate']:.0%}"
               if pd.notna(follow_m.get("win_rate", np.nan)) else "—")
    hk5.metric("Max DD", f"{follow_m['max_drawdown']:.1%}"
               if pd.notna(follow_m.get("max_drawdown", np.nan)) else "—")

    hwfe = load_parquet(str(Path(ds.results_dir) / "equity_wf"), htag)
    if hwfe is not None:
        hwfe.index = pd.to_datetime(hwfe.index)
        hfig = go.Figure()
        hfig.add_trace(go.Scatter(x=hwfe.index, y=hwfe["wf_param"],
                                  name="Walk-fwd (rules only)",
                                  line=dict(color="#1f77b4", width=2)))
        if "wf_ml" in hwfe:
            hfig.add_trace(go.Scatter(x=hwfe.index, y=hwfe["wf_ml"],
                                      name="Walk-fwd (+ ML filter)",
                                      line=dict(color="#2ca02c", width=2)))
        hfig.update_layout(height=280, margin=dict(l=0, r=0, t=24, b=0),
                           title="Walk-forward out-of-sample equity (the evidence)",
                           legend=dict(orientation="h", y=1.2))
        st.plotly_chart(hfig, use_container_width=True)

    st.markdown("**The exact recipe — every variable, full precision**")
    st.dataframe(pd.DataFrame({
        "parameter": list(params),
        "exact value": [repr(v) if isinstance(v, float) else str(v)
                        for v in params.values()]}),
        use_container_width=True, hide_index=True)

    hb1, hb2 = st.columns(2)
    if hb1.button("📜 Exact playbook — follow it by hand", type="primary",
                  key=f"{ds.key}_hunt_pb"):
        st.session_state[f"{ds.key}_hunt_export"] = ("pb", htag)
    if hb2.button("🛠 MT5 EA-builder prompt", key=f"{ds.key}_hunt_ea"):
        st.session_state[f"{ds.key}_hunt_export"] = ("ea", htag)
    hkind, httag = st.session_state.get(f"{ds.key}_hunt_export", (None, None))
    if httag == htag:
        rowd = {"strategy": entry["strategy"], "name": entry["strategy_name"],
                "category": entry["category"]}
        oosp = f"walk-forward OOS from {str(wf.get('oos_start', ''))[:10]}"
        if hkind == "pb":
            text = build_playbook(rowd, params, entry["pair"], entry["timeframe"],
                                  follow_m, oos_period=oosp,
                                  n_folds=wf.get("n_folds", 4))
            fname = f"playbook_{htag}.md"
        else:
            text = build_ea_prompt(rowd, params, entry["pair"], entry["timeframe"],
                                   follow_m,
                                   {"stop_mult": 0.0, "target_mult": 0.0,
                                    "vol_target": None, "atr_n": 14},
                                   oos_period=oosp)
            fname = f"EA_prompt_{htag}.md"
        st.code(text, language="markdown")
        st.download_button("⬇ Download (.md)", text, fname, "text/markdown",
                           key=f"{ds.key}_hunt_dl")
        st.caption("Tip: the ⧉ icon at the top-right of the box copies everything.")


def render_comparison(ds, d, basis_label, tf, pfx):
    pf_c = f"{pfx}_profit_factor"
    st.subheader(f"Profit-factor heatmap — {basis_label} · {TF_LABEL.get(tf, tf)}")
    piv = d.pivot_table(index="name", columns="pair", values=pf_c, aggfunc="mean")
    if not piv.empty:
        fig = px.imshow(piv, color_continuous_scale="RdYlGn", zmin=0.6, zmax=1.6,
                        aspect="auto", text_auto=".2f", labels=dict(color="PF"))
        fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    for col, grp, title in [(col1, "name", "strategy"), (col2, "pair", "pair")]:
        with col:
            st.markdown(f"**Avg profit factor by {title}**")
            s = d.groupby(grp)[pf_c].mean().sort_values()
            fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                                   marker_color=np.where(s.values >= 1, "#2ca02c", "#d62728")))
            fig.add_vline(x=1.0, line_dash="dash", line_color="gray")
            fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0),
                              xaxis_title="Profit Factor")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("**ML lift** — Δ profit factor from the entry-signal filter (full sample)")
    lift = (d["ml_profit_factor"] - d["opt_profit_factor"]).groupby(d["name"]).mean().sort_values()
    figl = go.Figure(go.Bar(x=lift.values, y=lift.index, orientation="h",
                            marker_color=np.where(lift.values >= 0, "#1f77b4", "#ff7f0e")))
    figl.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0),
                       xaxis_title="Δ Profit Factor (ML − optimised)")
    st.plotly_chart(figl, use_container_width=True)


def render_detail(ds, d, tf):
    st.subheader("Drill into a strategy / pair")
    # A jump from the Stress Ranking forces this strategy/pair (via the mem keys
    # sticky_selectbox anchors on; if the option isn't present it falls back).
    _force = st.session_state.pop(f"{ds.key}_det_force", None)
    if _force:
        st.session_state[f"{ds.key}_det_strat__mem"] = _force[0]
        st.session_state[f"{ds.key}_det_pair__mem"] = _force[1]
        st.session_state.pop(f"{ds.key}_det_strat", None)
        st.session_state.pop(f"{ds.key}_det_pair", None)
    ca, cb = st.columns(2)
    sel_name = sticky_selectbox(ca, "Strategy", sorted(d["name"].unique()),
                                key=f"{ds.key}_det_strat")
    sel_pair = sticky_selectbox(cb, "Pair", sorted(d["pair"].unique()),
                                key=f"{ds.key}_det_pair")
    row = d[(d["name"] == sel_name) & (d["pair"] == sel_pair)]
    if row.empty:
        st.info("No result for that combination at this timeframe.")
        return
    row = row.iloc[0]
    tag = f"{row['strategy']}_{sel_pair}_{tf}"
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("WF Profit Factor", f2(row["wfml_profit_factor"]),
              delta=f2(row["wfml_profit_factor"] - row["base_profit_factor"]) + " vs base")
    m2.metric("WF Trades/Week", f2(row["wfml_trades_per_week"]))
    m3.metric("WF Sharpe", f2(row["wfml_sharpe"]))
    m4.metric("WF Return", f"{row['wfml_total_return']:+.1%}"
              if pd.notna(row["wfml_total_return"]) else "—")
    m5.metric("WF Max DD", f"{row['wfml_max_drawdown']:.1%}"
              if pd.notna(row["wfml_max_drawdown"]) else "—")

    # Walk-forward stitched OOS equity
    wfe = load_parquet(str(Path(ds.results_dir) / "equity_wf"), tag)
    if wfe is not None:
        wfe.index = pd.to_datetime(wfe.index)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=wfe.index, y=wfe["wf_param"], name="Walk-fwd (params only)",
                                 line=dict(color="#1f77b4", width=2)))
        fig.add_trace(go.Scatter(x=wfe.index, y=wfe["wf_ml"], name="Walk-fwd (+ ML filter)",
                                 line=dict(color="#2ca02c", width=2)))
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=24, b=0),
                          title="Walk-forward out-of-sample equity (stitched across folds)",
                          yaxis_title=f"Equity (from ${INITIAL_CAPITAL:,.0f})",
                          legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, use_container_width=True)

    # Full-sample equity (baseline / optimised / ML)
    eq = load_parquet(str(Path(ds.results_dir) / "equity"), tag)
    if eq is not None:
        eq.index = pd.to_datetime(eq.index)
        names = {"baseline": "Baseline", "optimized": "Param-optimised",
                 "ml_filtered": "ML entry-filter"}
        colors = {"baseline": "#999999", "optimized": "#1f77b4", "ml_filtered": "#2ca02c"}
        fig = go.Figure()
        for c in ["baseline", "optimized", "ml_filtered"]:
            if c in eq:
                fig.add_trace(go.Scatter(x=eq.index, y=eq[c], name=names[c],
                                         line=dict(color=colors[c], width=2)))
        if row["oos_start"]:
            fig.add_vline(x=pd.to_datetime(row["oos_start"]).timestamp() * 1000,
                          line_dash="dash", line_color="red",
                          annotation_text="single-split OOS", annotation_position="top")
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=24, b=0),
                          title="Full-sample equity (in-sample fit shown for context)",
                          yaxis_title="Equity", legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Optimised parameters** (full sample)")
        st.json(row["params"])
        if row["wf_folds"]:
            st.markdown("**Walk-forward fold parameters** (params drift over time)")
            st.dataframe(pd.DataFrame(row["wf_folds"]), use_container_width=True, height=200)
    with c2:
        ml = row["ml"]
        if ml.get("feature_importance"):
            st.markdown("**ML feature importance**")
            fi = pd.Series(ml["feature_importance"]).sort_values().tail(14)
            figf = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h",
                                    marker_color="#9467bd"))
            figf.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(figf, use_container_width=True)

    # Interactive risk-managed sizing
    st.markdown("---")
    st.markdown("### ⚖️ Interactive risk manager  \nApply ATR stops/targets and "
                "volatility-targeted sizing to the optimised signal, live.")
    rc1, rc2, rc3, rc4 = st.columns(4)
    stop_m = rc1.slider("Stop (ATR ×)", 0.0, 5.0, 2.0, 0.5, key=f"{ds.key}_rm_stop")
    tgt_m = rc2.slider("Target (ATR ×)", 0.0, 8.0, 4.0, 0.5, key=f"{ds.key}_rm_tgt")
    volt = rc3.slider("Vol target (ann.)", 0.0, 0.4, 0.15, 0.05, key=f"{ds.key}_rm_vol")
    maxlev = rc4.slider("Max leverage", 1.0, 5.0, 3.0, 0.5, key=f"{ds.key}_rm_lev")
    ohlcv = load_ohlcv(ds.processed_dir, sel_pair, tf)
    if ohlcv is not None:
        # cache round-trips can drop DataFrame.attrs — cross-market strategies need them
        ohlcv.attrs.update({"pair": sel_pair, "timeframe": tf,
                            "processed_dir": ds.processed_dir})
        sig = get_strategy(row["strategy"]).generate(ohlcv, **row["params"])
        cfg = RiskConfig(stop_mult=stop_m, target_mult=tgt_m,
                         vol_target=(volt or None), max_leverage=maxlev)
        eqr, _, trdf, rm = simulate_risk(ohlcv, sig, sel_pair, cfg)
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Profit Factor", f2(rm["profit_factor"]))
        k2.metric("Return", f"{rm['total_return']:+.1%}")
        k3.metric("Max DD", f"{rm['max_drawdown']:.1%}")
        k4.metric("Sharpe", f2(rm["sharpe"]))
        k5.metric("Trades/Wk", f2(rm["trades_per_week"]))
        k6.metric("Stop / Target hit", f"{rm['stop_rate']:.0%} / {rm['target_rate']:.0%}")
        eqr = _ds(eqr)
        figr = go.Figure(go.Scatter(x=pd.to_datetime(eqr.index), y=eqr.values,
                                    line=dict(color="#d62728", width=2)))
        figr.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                           yaxis_title="Risk-managed equity")
        st.plotly_chart(figr, use_container_width=True)
        if trdf is not None and not trdf.empty:
            st.download_button("⬇ Download risk-managed trades CSV",
                               trdf.to_csv(index=False), f"trades_{tag}.csv", "text/csv",
                               key=f"{ds.key}_rm_csv")

    # ---- Overfitting audit ----
    st.markdown("---")
    st.markdown("### 🧪 Stress Lab — overfitting audit")
    st.caption("Three independent checks that a good-looking backtest is an edge, not "
               "luck: **plateau** (perturb every parameter ±15% — a real edge survives "
               "its neighbours), **Monte Carlo** (bootstrap the trades — plan on the "
               "5th-percentile PF, not the headline) and **deflated Sharpe** (corrects "
               "for how many candidates were examined before this one). The autonomous "
               "campaign only declares victory on candidates that pass all three.")
    if st.button("🧪 Run stress tests", key=f"{ds.key}_stress_btn"):
        st.session_state[f"{ds.key}_stress_for"] = tag
    if st.session_state.get(f"{ds.key}_stress_for") == tag:
        try:
            with st.spinner("Perturbing parameters, bootstrapping trades, deflating…"):
                srep = run_stress(ds.results_dir, ds.processed_dir, row["strategy"],
                                  sel_pair, tf,
                                  json.dumps(row["params"], sort_keys=True, default=str),
                                  2 * max(len(load_raw_summary(ds.results_dir)), 1))
        except Exception as e:  # noqa: BLE001
            st.error(f"Stress test failed: {e}")
            srep = None
        if srep:
            verdict = srep["overall"]["verdict"]
            banner = {"pass": st.success, "caution": st.warning,
                      "inconclusive": st.warning}.get(verdict, st.error)
            n_app = srep["overall"].get("n_applicable", 3)
            banner(f"**Verdict: {verdict.upper()}** — {srep['overall']['n_pass']}/"
                   f"{n_app} audits clear."
                   + ("" if not srep["overall"]["reasons"]
                      else " " + " · ".join(srep["overall"]["reasons"])))

            def _chk(v):
                return "✅" if v is True else ("⚠️ inconclusive" if v is None else "❌")
            pl, mct, dsr = srep["plateau"], srep["mc_trades"], srep["deflated"]
            spr = srep.get("spread", {})
            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc4:
                st.markdown(f"**💸 Spread reality** {_chk(spr.get('passed'))}")
                if "pf_real" in spr:
                    st.metric("PF at REAL spreads", f2(spr.get("pf_real")),
                              delta=f"model {spr.get('pf_model')}",
                              help="Trades re-costed with the recorded per-bar "
                                   "spread at their own entry/exit times — the "
                                   "cost MT5's tester actually charges.")
                    st.metric("Entry spread p90",
                              f"{spr.get('entry_spread_p90_pt', 0):.0f} pt",
                              delta=f"median {spr.get('median_spread_pt', 0):.0f} pt")
                    st.metric("Entries at blown-out spread",
                              f"{spr.get('frac_entries_blown_spread', 0):.0%}",
                              help=f"entered at >3× median spread; mostly hours "
                                   f"{spr.get('blown_entry_hours')} (server)")
                elif "error" in spr:
                    st.info(spr["error"])
            with sc1:
                st.markdown(f"**🏔 Plateau** {_chk(pl.get('passed'))}")
                st.metric("Peak PF (full sample)", f2(pl.get("peak_pf")))
                st.metric("Neighbour median PF", f2(pl.get("neighbor_median_pf")),
                          delta=f"ratio {pl.get('ratio', 0):.2f} "
                                f"(need ≥{STRESS_BARS['plateau_ratio']:.2f})")
                st.metric("Neighbours profitable",
                          f"{pl.get('frac_gt1', 0):.0%} of {pl.get('n_neighbors', 0)}")
            with sc2:
                st.markdown(f"**🎲 Monte Carlo** {_chk(mct.get('passed'))}")
                if "error" in mct:
                    st.info(mct["error"])
                else:
                    st.metric("PF 5th percentile", f2(mct.get("pf_p05")),
                              delta=f"median {mct.get('pf_p50')}")
                    st.metric("P(PF < 1)", f"{mct.get('prob_pf_lt1', 0):.1%}")
                    st.metric("Worst-tail drawdown (p95)",
                              f"{mct.get('maxdd_p95', 0):.1%}")
                    st.caption(f"source: {mct.get('source')} · "
                               f"{mct.get('n_trades')} trades × {mct.get('n_boot')} draws")
            with sc3:
                st.markdown(f"**📉 Deflated Sharpe** {_chk(dsr.get('passed'))}")
                if "error" in dsr:
                    st.info(dsr["error"])
                else:
                    st.metric("P(edge is real)", f"{dsr.get('dsr', 0):.1%}",
                              delta=f"need ≥{STRESS_BARS['dsr']:.0%}")
                    st.metric("Per-trade Sharpe", f"{dsr.get('sr_per_trade', 0):.3f}",
                              delta=f"best-of-N null {dsr.get('sr0_best_of_n', 0):.3f}")
                    st.caption(f"corrected for {dsr.get('n_candidates'):,} "
                               "candidates examined")
            g1, g2 = st.columns(2)
            if pl.get("neighbor_pfs"):
                figp = go.Figure(go.Bar(x=list(range(len(pl["neighbor_pfs"]))),
                                        y=pl["neighbor_pfs"],
                                        marker_color=["#2ca02c" if v > 1 else "#d62728"
                                                      for v in pl["neighbor_pfs"]]))
                figp.add_hline(y=pl.get("peak_pf", 1), line_dash="dot",
                               line_color="#e6e6e6", annotation_text="peak")
                figp.add_hline(y=1.0, line_dash="dash", line_color="gray")
                figp.update_layout(height=260, margin=dict(l=0, r=0, t=28, b=0),
                                   title="Neighbour parameter sets — PF",
                                   xaxis_title="perturbed config", yaxis_title="PF")
                g1.plotly_chart(figp, use_container_width=True)
            if mct.get("pf_sample"):
                figm = go.Figure(go.Histogram(x=mct["pf_sample"], nbinsx=40,
                                              marker_color="#1f77b4"))
                figm.add_vline(x=1.0, line_dash="dash", line_color="red")
                figm.update_layout(height=260, margin=dict(l=0, r=0, t=28, b=0),
                                   title="Bootstrap PF distribution",
                                   xaxis_title="profit factor", yaxis_title="draws")
                g2.plotly_chart(figm, use_container_width=True)
            if isinstance(srep.get("mc_equity"), dict) and "ret_p05" in srep["mc_equity"]:
                me = srep["mc_equity"]
                st.caption(f"Walk-forward equity block-bootstrap: return p5 "
                           f"{me['ret_p05']:+.1%} · median {me['ret_p50']:+.1%} · "
                           f"worst-tail max drawdown {me['maxdd_p95']:.1%}")

    # ---- MT5 EA-builder prompt ----
    st.markdown("---")
    st.markdown("### 🛠 Export to MetaTrader 5")
    st.caption("Generate a precise MQL5 spec for this strategy — paste it into the "
               "**ea-builder** skill to build an EA that reproduces these results on MT5. "
               "The prompt uses the risk-manager settings above.")
    ml_ok = isinstance(row["ml"], dict) and row["ml"].get("threshold") is not None
    VARIANT_RULES = "Rules only — matches Walk-forward OOS · params only"
    VARIANT_ML = "Rules + ML entry filter (ONNX) — matches Walk-forward OOS · ML filter"
    if ml_ok:
        ea_variant = st.radio(
            "EA variant", [VARIANT_ML, VARIANT_RULES], key=f"{ds.key}_ea_variant",
            help="The ML variant ships the exact LightGBM entry filter as an ONNX "
                 "model (MT5 runs ONNX natively) plus the feature recipe and the "
                 "to-the-decimal probability threshold — reproducing the ML-filtered "
                 "walk-forward behaviour, which usually has the better profit factor.")
    else:
        ea_variant = VARIANT_RULES
        st.caption("ℹ️ No ML filter was fitted for this combo (too few trades) — "
                   "rules-only export offered.")
    include_risk = st.checkbox(
        "Include the ATR stop/target + vol-target sizing above (unchecked = rules-only, "
        "matches the walk-forward curves most closely)", value=False,
        key=f"{ds.key}_ea_risk")
    if st.button("🛠 Generate MT5 EA prompt", type="primary", key=f"{ds.key}_ea_btn"):
        st.session_state[f"{ds.key}_ea_prompt_for"] = (tag, ea_variant)
    if st.session_state.get(f"{ds.key}_ea_prompt_for", (None,))[0] == tag:
        gen_variant = st.session_state[f"{ds.key}_ea_prompt_for"][1]
        risk_cfg = ({"stop_mult": stop_m, "target_mult": tgt_m,
                     "vol_target": (volt or None), "atr_n": 14, "max_leverage": maxlev}
                    if include_risk else
                    {"stop_mult": 0.0, "target_mult": 0.0, "vol_target": None, "atr_n": 14})
        rowd = {"strategy": row["strategy"], "name": row["name"], "category": row["category"]}
        oosp = f"walk-forward OOS from {str(row.get('wf_oos_start', ''))[:10]}"
        def _targets(vpfx):
            return {"profit_factor": row[f"{vpfx}_profit_factor"],
                    "trades_per_week": row[f"{vpfx}_trades_per_week"],
                    "win_rate": row[f"{vpfx}_win_rate"],
                    "max_drawdown": row[f"{vpfx}_max_drawdown"],
                    "num_trades": (int(row[f"{vpfx}_num_trades"])
                                   if pd.notna(row[f"{vpfx}_num_trades"]) else None)}

        if gen_variant == VARIANT_ML:
            targets = _targets("wfml")
            try:
                with st.spinner("Re-fitting the entry filter and exporting the model…"):
                    prompt, onnx_bytes, lgbm_txt, mqh_txt, thr = build_ml_bundle(
                        ds.processed_dir, sel_pair, tf, row["strategy"],
                        json.dumps(row["params"], sort_keys=True, default=str),
                        json.dumps(rowd), json.dumps(targets, default=str),
                        json.dumps(risk_cfg, default=str), oosp)
                st.success(f"Entry filter exported — probability threshold "
                           f"`{thr!r}` (pipeline recorded "
                           f"`{row['ml'].get('threshold')!r}`).")
                st.code(prompt, language="markdown")
                dl1, dl2, dl3, dl4 = st.columns(4)
                dl1.download_button("⬇ EA prompt (.md)", prompt,
                                    f"EA_prompt_ml_{tag}.md", "text/markdown",
                                    key=f"{ds.key}_ea_ml_dl")
                dl2.download_button("⬇ entry_model.mqh (exact)", mqh_txt,
                                    "entry_model.mqh", "text/plain",
                                    key=f"{ds.key}_ea_mqh_dl")
                dl3.download_button("⬇ model.onnx", onnx_bytes,
                                    f"model_{tag}.onnx", "application/octet-stream",
                                    key=f"{ds.key}_ea_onnx_dl",
                                    disabled=not onnx_bytes)
                dl4.download_button("⬇ LightGBM dump (.txt)", lgbm_txt,
                                    f"model_{tag}_lgbm.txt", "text/plain",
                                    key=f"{ds.key}_ea_lgbm_dl")
                st.caption("Give the EA builder the prompt **and** `entry_model.mqh` "
                           "(exact double-precision transpile of the model — "
                           "`model.onnx` is an alternative runtime with float32 "
                           "rounding at tree splits; the .txt is for audit).")
            except Exception as e:  # noqa: BLE001
                st.error(f"ML export failed ({e}) — falling back to the "
                         "rules-only prompt below.")
                gen_variant = VARIANT_RULES
        if gen_variant == VARIANT_RULES:
            prompt = build_ea_prompt(rowd, row["params"], sel_pair, tf,
                                     _targets("wfp"), risk_cfg, oos_period=oosp)
            st.code(prompt, language="markdown")
            st.download_button("⬇ Download EA prompt (.md)", prompt,
                               f"EA_prompt_{tag}.md", "text/markdown",
                               key=f"{ds.key}_ea_dl")
        st.caption("Tip: the ⧉ icon at the top-right of the box copies the whole prompt.")

    # ---- native EA source (no external builder needed) ----
    st.markdown("#### ⚙️ Generate the EA source directly (compilable .mq5)")
    folds = row.get("wf_folds") or []
    is_single = not row["strategy"].startswith(("mix_", "flt_")) \
        and row["strategy"] != "corr_confirm"
    with st.expander("❓ Why a normal EA won't reproduce the walk-forward number "
                     "— read this first", expanded=False):
        st.markdown(
            "The **Walk-forward OOS** number (the headline) is **not one strategy** "
            "— it's the stitched result of **re-optimising the parameters on every "
            "fold** and testing each forward. Each fold picks *different* parameters. "
            "So:\n\n"
            "- A **single static EA cannot reproduce it.** One fold's performance is "
            "a wild draw — e.g. a strategy with a stitched PF of 1.76 had per-fold "
            "PFs of 4.84, 2.03, 1.98 and **0.32**. Build an EA from the last fold "
            "and backtest the whole history and you'll see that last fold's ~0.3, "
            "not 1.76. **That's not a bug — it's what walk-forward means.**\n"
            "- The **full-sample fit** (one parameter set over all history) *does* "
            "reproduce exactly — but it's the optimistic in-sample number "
            f"(**PF {f2(row.get('opt_profit_factor'))}** here), not the walk-forward one.\n\n"
            "**The honest way to reproduce the walk-forward number in MT5** is the "
            "**Walk-forward Replay** EA below: it bakes *every* fold's parameters "
            "behind date guards, so one Strategy Tester run over the OOS window "
            "replays the exact sequence the research did.")

    modes = []
    if folds and is_single:
        modes.append("🔁 Walk-forward replay — reproduces the app's walk-forward PF")
    if folds:
        modes.append("📅 Latest fold only — forward-deployable snapshot")
    modes.append("📈 Full-sample fit — reproduces the 'Full sample' basis")
    ea_mode = st.radio("EA generation mode", modes, key=f"{ds.key}_ea_mode",
                       help="Replay = validation (prove the research matches MT5). "
                            "Latest fold = what you'd actually run live. Full-sample "
                            "= reproduces the optimistic in-sample backtest.")
    st.caption("All modes emit a complete `.mq5` — indicator math machine-translated "
               "from the research code (pandas-exact), same position state machines, "
               "notional-scaled lots (dollar P&L tracks the backtest's %-return "
               "weighting), spread filter. Compile in MetaEditor, validate in the "
               "Strategy Tester against the window in the file header.")
    if st.button("⚙️ Generate EA source (.mq5)", type="primary",
                 key=f"{ds.key}_ea_src_btn"):
        st.session_state[f"{ds.key}_ea_src_for"] = (tag, ea_mode, ea_variant)
    if st.session_state.get(f"{ds.key}_ea_src_for", (None,))[:1] == (tag,):
        _, gen_mode, src_variant = st.session_state[f"{ds.key}_ea_src_for"]
        ea_src, ea_mqh, gen_ok = None, None, True
        if gen_mode.startswith("🔁"):
            try:
                with st.spinner("Baking every fold's params into a replay EA…"):
                    ea_src = build_replay_ea(ds.results_dir, ds.data_key, row["strategy"],
                                             sel_pair, tf)
                st.success(
                    f"**Walk-forward replay** `WFReplay_{tag}.mq5` generated — "
                    f"{len(ea_src.splitlines()):,} lines. Set the Strategy Tester "
                    f"date range to the walk-forward OOS window shown in the file "
                    f"header and it will reproduce the app's **params-only** "
                    f"walk-forward PF ({f2(row.get('wfp_profit_factor'))}). This is "
                    f"the proof the research holds up in MT5. (Rules-only; the ML "
                    f"filter isn't replayed per-fold yet.)")
            except Exception as e:  # noqa: BLE001
                st.error(f"Replay generation failed: {e}")
                gen_ok = False
        else:
            use_ml = (src_variant == VARIANT_ML) and ml_ok
            fold = folds[-1] if (gen_mode.startswith("📅") and folds) else None
            vpfx2 = "wfml" if use_ml else "wfp"
            targets2 = {k: (None if pd.isna(row[f"{vpfx2}_{k}"]) else float(row[f"{vpfx2}_{k}"]))
                        for k in ("profit_factor", "trades_per_week", "win_rate",
                                  "max_drawdown")}
            risk_cfg2 = ({"stop_mult": stop_m, "target_mult": tgt_m,
                          "vol_target": (volt or None), "atr_n": 14,
                          "max_leverage": maxlev} if include_risk else {})
            try:
                with st.spinner("Translating strategy to MQL5"
                                + (" and re-fitting the ML gate…" if use_ml else "…")):
                    ea_src, ea_mqh = build_ea_code(
                        ds.processed_dir, ds.data_key, row["strategy"], sel_pair, tf,
                        json.dumps(row["params"], sort_keys=True, default=str),
                        json.dumps(targets2, default=str),
                        json.dumps(risk_cfg2, default=str), use_ml,
                        json.dumps(fold, default=str) if fold else "null")
            except Exception as e:  # noqa: BLE001
                st.error(f"EA generation failed: {e}")
                gen_ok = False
            if ea_src and fold:
                st.success(
                    f"**Latest-fold** `{tag}.mq5` from fold {fold.get('fold')} — "
                    f"validated {str(fold['train_end'])[:10]} → "
                    f"{str(fold['test_end'])[:10]}. **Test that exact window.** This "
                    f"is what you'd deploy live, but note it's ONE regime — its PF "
                    f"can differ a lot from the stitched walk-forward number "
                    f"(that's expected; see the explainer above). "
                    f"{len(ea_src.splitlines()):,} lines."
                    + (" Includes the exact ML gate (`entry_model.mqh` must sit "
                       "next to the .mq5)." if ea_mqh else ""))
            elif ea_src:
                st.success(
                    f"**Full-sample** `{tag}.mq5` — reproduces the optimistic "
                    f"in-sample 'Full sample' backtest (PF "
                    f"{f2(row.get('opt_profit_factor'))}) over the full history, "
                    f"NOT the walk-forward number. {len(ea_src.splitlines()):,} lines."
                    + (" Includes the exact ML gate (`entry_model.mqh` must sit "
                       "next to the .mq5)." if ea_mqh else ""))
        if ea_src:
            if "InpPeerSuffix" in ea_src:
                st.caption("Uses peer symbols for cross-pair confirmation — set "
                           "`InpPeerSuffix` if your broker suffixes symbol names.")
            with st.expander("Preview (header + inputs)"):
                st.code("\n".join(ea_src.splitlines()[:90]), language="cpp")
            fname = (f"WFReplay_{tag}.mq5" if gen_mode.startswith("🔁") else f"{tag}.mq5")
            e1, e2 = st.columns(2)
            e1.download_button(f"⬇ {fname}", ea_src, fname, "text/plain",
                               key=f"{ds.key}_ea_src_dl")
            if ea_mqh:
                e2.download_button("⬇ entry_model.mqh", ea_mqh, "entry_model.mqh",
                                   "text/plain", key=f"{ds.key}_ea_src_mqh_dl")

    if st.button("📜 Generate exact playbook (follow by hand, every decimal)",
                 key=f"{ds.key}_pb_btn"):
        st.session_state[f"{ds.key}_playbook_for"] = tag
    if st.session_state.get(f"{ds.key}_playbook_for") == tag:
        pb_risk = ({"stop_mult": stop_m, "target_mult": tgt_m,
                    "vol_target": (volt or None), "atr_n": 14,
                    "max_leverage": maxlev} if include_risk else None)
        pb_m = {k: row.get(f"wfp_{k}") for k in
                ("profit_factor", "trades_per_week", "win_rate",
                 "max_drawdown", "total_return", "num_trades")}
        pb_m = {k: (None if pd.isna(v) else float(v)) for k, v in pb_m.items()}
        if pb_m["num_trades"] is not None:
            pb_m["num_trades"] = int(pb_m["num_trades"])
        pb = build_playbook(
            {"strategy": row["strategy"], "name": row["name"],
             "category": row["category"]},
            row["params"], sel_pair, tf, pb_m, risk=pb_risk,
            oos_period=f"walk-forward OOS from {str(row.get('wf_oos_start', ''))[:10]}",
            n_folds=int(row.get("wf_n_folds", 4) or 4))
        st.code(pb, language="markdown")
        st.download_button("⬇ Download playbook (.md)", pb,
                           f"playbook_{tag}.md", "text/markdown",
                           key=f"{ds.key}_pb_dl")


def render_autopsy(ds, d, tf):
    st.subheader("🩻 Trade Autopsy — inside the trades")
    st.caption("Backtests judge trades by their end points; this reconstructs each "
               "validated trade's **path** (true minute-by-minute for the MT5 dataset) "
               "and measures the Maximum Adverse / Favorable Excursion. From that: "
               "evidence-based stops & targets (sequence-exact replays), session "
               "forensics, and bootstrapped position-sizing / risk-of-ruin — more PF "
               "from entries you already trust, without touching the strategy.")
    ca, cb = st.columns(2)
    sel_name = sticky_selectbox(ca, "Strategy", sorted(d["name"].unique()),
                                key=f"{ds.key}_au_strat")
    sel_pair = sticky_selectbox(cb, "Pair", sorted(d["pair"].unique()),
                                key=f"{ds.key}_au_pair")
    row = d[(d["name"] == sel_name) & (d["pair"] == sel_pair)]
    if row.empty:
        st.info("No result for that combination at this timeframe.")
        return
    row = row.iloc[0]
    tag = f"{row['strategy']}_{sel_pair}_{tf}"
    if st.button("🩻 Run autopsy", type="primary", key=f"{ds.key}_au_btn"):
        st.session_state[f"{ds.key}_au_for"] = tag
    if st.session_state.get(f"{ds.key}_au_for") != tag:
        return
    with st.spinner("Reconstructing trade paths…"):
        a = run_autopsy(ds.results_dir, ds.processed_dir, ds.data_key,
                        row["strategy"], sel_pair, tf)
    if "error" in a:
        st.warning(a["error"])
        return
    st.caption(f"Source: **{a['source']}** · path granularity: **{a['granularity']}** "
               f"· {a['n_trades']} trades")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Base PF (this trade set)", f2(a["base_pf"]))
    k2.metric("Win rate", f"{a['win_rate']:.0%}")
    k3.metric("Winners' MAE p90", f"{a['mae_win_q90']}× ATR",
              help="90% of winning trades never went further against you than this — "
                   "a stop just beyond it barely touches winners.")
    k4.metric("Losers' median MAE", f"{a['mae_loss_q50']}× ATR")
    k5.metric("Winners' median MFE", f"{a['mfe_win_q50']}× ATR",
              help="Half of winners reached at least this much open profit.")

    g1, g2 = st.columns(2)
    with g1:
        pts = a["scatter"]
        figs = go.Figure()
        for win, color, name in [(True, "#2ca02c", "winners"), (False, "#d62728", "losers")]:
            sub = [p for p in pts if p["win"] == win]
            figs.add_trace(go.Scatter(x=[p["mae"] for p in sub], y=[p["mfe"] for p in sub],
                                      mode="markers", name=name,
                                      marker=dict(color=color, size=5, opacity=0.45)))
        if a["mae_win_q90"]:
            figs.add_vline(x=a["mae_win_q90"], line_dash="dash", line_color="#e6e6e6",
                           annotation_text="winners' MAE p90")
        figs.update_layout(height=340, margin=dict(l=0, r=0, t=28, b=0),
                           title="MAE vs MFE per trade (ATR units)",
                           xaxis_title="max adverse excursion (× ATR)",
                           yaxis_title="max favorable excursion (× ATR)",
                           legend=dict(orientation="h", y=1.12))
        st.plotly_chart(figs, use_container_width=True)
    with g2:
        sc, tc = a["stop_curve"], a["target_curve"]
        figc = go.Figure()
        figc.add_trace(go.Scatter(x=sc["grid"], y=sc["pf"], name="stop-only replay",
                                  line=dict(color="#d62728", width=2)))
        figc.add_trace(go.Scatter(x=tc["grid"], y=tc["pf"], name="target-only replay",
                                  line=dict(color="#2ca02c", width=2)))
        figc.add_hline(y=a["base_pf"], line_dash="dash", line_color="gray",
                       annotation_text="no stop/target")
        figc.update_layout(height=340, margin=dict(l=0, r=0, t=28, b=0),
                           title="PF if a stop / target is imposed (sequence-exact)",
                           xaxis_title="distance (× ATR)", yaxis_title="profit factor",
                           legend=dict(orientation="h", y=1.12))
        st.plotly_chart(figc, use_container_width=True)

    j = a["joint"]
    st.markdown(f"**Joint stop × target replay** — best cell: stop "
                f"**{j['best']['stop']}× ATR**, target **{j['best']['target']}× ATR** "
                f"→ PF **{j['best']['pf']}** (base {a['base_pf']}). Dial these into "
                "the Strategy Detail risk manager / EA export to adopt them.")
    figj = px.imshow(np.array(j["pf"]), x=[str(t) for t in j["targets"]],
                     y=[str(s) for s in j["stops"]], color_continuous_scale="RdYlGn",
                     text_auto=".2f", aspect="auto",
                     labels=dict(x="target (× ATR)", y="stop (× ATR)", color="PF"))
    figj.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(figj, use_container_width=True)

    ses = a.get("session") or {}
    if ses:
        s1, s2 = st.columns([2, 1])
        with s1:
            hours = sorted(ses["hour_pnl"])
            vals = [ses["hour_pnl"][h] for h in hours]
            figh = go.Figure(go.Bar(x=hours, y=vals,
                                    marker_color=["#2ca02c" if v >= 0 else "#d62728"
                                                  for v in vals]))
            figh.update_layout(height=280, margin=dict(l=0, r=0, t=28, b=0),
                               title="Total PnL by entry hour (server time)",
                               xaxis_title="hour", yaxis_title="summed return")
            st.plotly_chart(figh, use_container_width=True)
        with s2:
            st.metric("PF excluding 3 worst hours", f2(ses["pf_excl_worst_hours"]),
                      delta=f"{ses['pf_excl_worst_hours'] - ses['pf_base']:+.2f} vs base")
            st.caption(f"Worst entry hours: **{', '.join(f'{h:02d}:00' for h in ses['worst_hours'])}** "
                       f"(server time) — excluding them keeps "
                       f"{ses['frac_trades_kept']:.0%} of trades. A time filter this "
                       "specific is easy to overfit — trust it only if the same hours "
                       "are bad across pairs and years.")

    kel = a.get("kelly") or {}
    if "error" not in kel:
        st.markdown("**⚖️ Position sizing — bootstrapped risk of ruin** "
                    f"(per-trade Kelly ≈ {kel['kelly_full']}× unit exposure; "
                    f"half-Kelly ≈ {kel['kelly_half']}×)")
        kt = pd.DataFrame(kel["table"]).rename(columns={
            "mult": "Exposure ×", "median_return": "Median return",
            "p_dd_gt_20": "P(DD>20%)", "p_dd_gt_30": "P(DD>30%)",
            "p_dd_gt_50": "P(DD>50%)"})
        st.dataframe(kt.style.format({"Median return": "{:+.1%}", "P(DD>20%)": "{:.1%}",
                                      "P(DD>30%)": "{:.1%}", "P(DD>50%)": "{:.1%}"}),
                     use_container_width=True, hide_index=True)
        rec = kel["recommended_mult"]
        if rec > 0:
            (st.success if rec >= 1 else st.warning)(
                f"Largest exposure multiple with positive median outcome and "
                f"P(max DD > 30%) ≤ 5%: **{rec}×** the backtest's unit exposure. "
                "Kelly assumes the edge estimate is right — half-Kelly or less is "
                "the grown-up choice.")
        else:
            st.error("No exposure level qualifies — this trade set has no positive "
                     "edge to size. Sizing advice only means something on top of a "
                     "strategy that passes the Stress Lab.")


def render_portfolio(ds, d, tf):
    st.subheader("💼 Portfolio builder")
    st.caption("Combine the best strategies into an equal-weight portfolio using their "
               "walk-forward out-of-sample equity curves.")
    pool = d[(d["wfml_profit_factor"] > 1.0) &
             (d["wfml_trades_per_week"] >= MIN_TRADES_PER_WEEK)].copy()
    pool["combo"] = pool["name"] + " · " + pool["pair"]
    pool = pool.sort_values("wfml_profit_factor", ascending=False)
    if pool.empty:
        st.info("No combos meet PF>1 & ≥3 trades/week at this timeframe/basis.")
        return
    topn = st.slider("How many top combos to combine", 2, min(20, len(pool)),
                     min(6, len(pool)), key=f"{ds.key}_pf_topn") \
        if len(pool) > 2 else len(pool)
    one_per_pair = st.checkbox("Diversify: max one per pair", value=True,
                               key=f"{ds.key}_pf_onepp")
    sel = pool.drop_duplicates("pair") if one_per_pair else pool
    sel = sel.head(topn)
    curves = {}
    for _, r in sel.iterrows():
        wfe = load_parquet(str(Path(ds.results_dir) / "equity_wf"),
                           f"{r['strategy']}_{r['pair']}_{tf}")
        if wfe is not None and "wf_ml" in wfe:
            s = wfe["wf_ml"].copy()
            s.index = pd.to_datetime(s.index)
            curves[f"{r['name']} · {r['pair']}"] = s / s.iloc[0]
    if not curves:
        return
    mat = pd.DataFrame(curves).sort_index().ffill().dropna(how="all")
    rets = mat.pct_change().fillna(0.0)
    port = (1 + rets.mean(axis=1)).cumprod()
    years = max((mat.index[-1] - mat.index[0]).days / 365.25, 1e-9)
    p_ret = port.iloc[-1] - 1
    p_cagr = port.iloc[-1] ** (1 / years) - 1
    p_mdd = (port / port.cummax() - 1).min()
    p_sh = rets.mean(axis=1).mean() / rets.mean(axis=1).std() * np.sqrt(252 * 24) \
        if rets.mean(axis=1).std() > 0 else 0  # noqa: F841 (kept for parity)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Portfolio return", f"{p_ret:+.1%}")
    k2.metric("CAGR", f"{p_cagr:+.1%}")
    k3.metric("Max drawdown", f"{p_mdd:.1%}")
    k4.metric("Components", len(curves))

    fig = go.Figure()
    for name, s in curves.items():
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name,
                                 line=dict(width=1), opacity=0.45))
    fig.add_trace(go.Scatter(x=port.index, y=port.values, name="PORTFOLIO",
                             line=dict(color="black", width=3)))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0),
                      yaxis_title="Growth of $1", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Component correlation** (walk-forward returns)")
    corr = rets.corr()
    figc = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     text_auto=".2f", aspect="auto")
    figc.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(figc, use_container_width=True)
    st.caption("Lower correlation → more diversification benefit. Equal-weight, "
               "combined on the overlapping walk-forward window.")


@st.cache_data(ttl=300, show_spinner=False)
def load_stress_ranking(results_dir: str):
    p = Path(results_dir) / "stress_ranking.json"
    if not p.exists():
        return None
    try:
        return json.load(open(p))
    except (ValueError, OSError):
        return None


def render_stress_ranking(ds):
    st.markdown("### 🧪 Stress Ranking — every contender, ranked by robustness")
    st.caption("Each contender (>=2y history, enough trades, strong PF **or** Sharpe) "
               "scored on three audits from its stored walk-forward trades — "
               "**Monte-Carlo, deflated Sharpe, spread reality** (deflated Sharpe "
               "weighted highest). The plateau/parameter-robustness test is omitted "
               "here (it re-runs the strategy — too slow to batch); run it per-strategy "
               "via **Run stress tests** in Strategy Detail. Ranked pass -> caution -> fail.")
    data = load_stress_ranking(ds.results_dir)
    if not data:
        st.info(f"No stress ranking yet. Run  `python src/stress_rank.py --dir "
                f"{Path(ds.results_dir).name}`  — it batch-audits the contenders "
                "and writes stress_ranking.json.")
        return
    rows = data.get("rows", [])
    npass = sum(1 for r in rows if r.get("verdict") == "pass")
    ncau = sum(1 for r in rows if r.get("verdict") == "caution")
    nother = len(rows) - npass - ncau
    c1, c2, c3 = st.columns(3)
    c1.metric("✅ Pass", npass)
    c2.metric("⚠️ Caution", ncau)
    c3.metric("❌ Fail / other", nother)
    st.caption(f"Ranked {data.get('n_ranked', 0)} contenders · generated "
               f"{data.get('generated', '')}")
    if rows:
        cols = ["strategy", "pair", "timeframe", "verdict", "score", "sharpe", "pf",
                "tpw", "n_trades", "dsr", "mc_p05", "plateau_ratio"]
        rdf = pd.DataFrame(rows)
        rdf = rdf[[c for c in cols if c in rdf.columns]]
        st.caption("Click a row to open that strategy in 🔬 Strategy Detail.")
        sel = st.dataframe(rdf, use_container_width=True, hide_index=True, height=560,
                           on_select="rerun", selection_mode="single-row",
                           key=f"{ds.key}_sr_table")
        try:
            picks = sel["selection"]["rows"]
        except (KeyError, TypeError):
            picks = getattr(getattr(sel, "selection", None), "rows", []) or []
        if picks:
            r = rows[picks[0]]
            st.session_state["_sr_jump"] = (ds.key, r.get("name") or r["strategy"],
                                            r["pair"], r["timeframe"])
            st.rerun()


def render_dataset(ds: Dataset, tf, basis_label, pfx, cats, only_good):
    st.caption(ds.tagline)
    with st.expander("📦 Data coverage", expanded=False):
        cov = mt5_coverage()
        if cov.empty:
            st.info("No processed data found. "
                    "Run `python src/data/mt5_build.py` to parse history/*.hcc.")
        else:
            fmt = {"Median spread": "{:g}"} if "Median spread" in cov else {}
            st.dataframe(cov.style.format(fmt), use_container_width=True,
                         hide_index=True, height=min(38 * (len(cov) + 1), 420))
            st.caption("Median spread is measured per bar from the raw M1 data "
                       "(price units). Timestamps are MT5 server time.")

    render_campaign_status(ds)

    df = load_summary(ds.results_dir)
    if df.empty:
        st.warning(ds.empty_hint)
        render_campaign_progress(ds, df, tf)
        return

    d = df[df["timeframe"] == tf].copy()
    d = d[d["category"].isin(cats)]
    if MT5_ELIGIBLE_PAIRS:
        excluded = sorted(set(d["pair"].unique()) - set(MT5_ELIGIBLE_PAIRS))
        hide_short = st.checkbox(
            f"Hide short-history symbols ({', '.join(excluded) or 'none'}) — "
            f"they don't count toward the objective (< {MT5_MIN_M1_BARS:,} M1 "
            "bars or < 2y span)",
            value=True, key=f"{ds.key}_hide_short")
        if hide_short:
            d = d[d["pair"].isin(MT5_ELIGIBLE_PAIRS)]
    pf_c, tpw_c = f"{pfx}_profit_factor", f"{pfx}_trades_per_week"
    if only_good:
        d = d[(d[pf_c] > 1.0) & (d[tpw_c] >= MIN_TRADES_PER_WEEK)]
    if d.empty:
        st.info("No results at this timeframe / filter combination yet. "
                "The campaign may still be running — see progress below.")
        render_campaign_progress(ds, df, tf)
        return

    # Radio, not st.tabs: tabs render EVERY panel on every rerun — for a 1m
    # timeframe that meant Strategy Detail's risk simulation and the Autopsy's
    # M1 parse ran eagerly while the user was just reading the leaderboard.
    # With a radio only the selected panel executes.
    panels = {"🏆 Leaderboard": lambda: render_leaderboard(ds, d, basis_label, tf, pfx),
              "🎯 Strategy Hunter": lambda: render_hunter(ds),
              "🔥 Comparison": lambda: render_comparison(ds, d, basis_label, tf, pfx),
              "🔬 Strategy Detail": lambda: render_detail(ds, d, tf),
              "🩻 Trade Autopsy": lambda: render_autopsy(ds, d, tf),
              "🧪 Stress Ranking": lambda: render_stress_ranking(ds),
              "💼 Portfolio": lambda: render_portfolio(ds, d, tf),
              "📋 Methodology": lambda: st.markdown(MT5_METHOD_MD)}
    sub_pick = st.radio("Section", list(panels), horizontal=True,
                        label_visibility="collapsed", key=f"{ds.key}_sub_pick")
    st.markdown("")
    panels[sub_pick]()


# ---------------------------------------------------------------------------
app_header(
    "Quant Research", "Terminal",
    "29 strategies (cross-pair confirmation, opening-range / VWAP / squeeze intraday, "
    "FVG, order block, liquidity sweeps, pivot / swing / round-number S/R) across "
    "FX, metals &amp; indices · 1m→1d · ML-optimised params &amp; entry signals · "
    "walk-forward validated with real-spread costing · profit-factor &amp; Sharpe "
    "objectives at ≥3 trades/week.",
    ["<b>29</b> strategies", "<b>7</b> timeframes", "<b>2</b> objectives",
     "real-spread costing", "walk-forward + 4 audits"])

summaries = {ds.key: load_summary(ds.results_dir) for ds in DATASETS}
if all(s.empty for s in summaries.values()):
    st.warning("No results yet. Run `python src/pipeline.py --dataset mt5` or a "
               "campaign launcher. Results appear here as they complete "
               "(cached data refreshes every 30s).")

all_tfs = sorted({t for s in summaries.values() if not s.empty
                  for t in s["timeframe"].unique()},
                 key=lambda t: (TF_ORDER.index(t) if t in TF_ORDER else 99, t)) \
    or list(TIMEFRAMES)
all_cats = sorted({c for s in summaries.values() if not s.empty
                   for c in s["category"].unique()})

# Consume a pending jump (e.g. clicking a Stress Ranking row) BEFORE the
# timeframe / dataset / section / detail widgets are built, so they adopt it.
_jump = st.session_state.pop("_sr_jump", None)
if _jump:
    jds, jname, jpair, jtf = _jump
    if jtf in all_tfs:
        st.session_state["_gtf"] = jtf
    _tab = next((x.tab for x in DATASETS if x.key == jds), None)
    if _tab:
        st.session_state["ds_pick"] = _tab
    st.session_state[f"{jds}_sub_pick"] = "🔬 Strategy Detail"
    st.session_state[f"{jds}_det_force"] = (jname, jpair)

st.sidebar.header("Controls")
if st.session_state.get("_gtf") not in all_tfs:
    st.session_state["_gtf"] = "1h" if "1h" in all_tfs else all_tfs[0]
tf = st.sidebar.radio("Timeframe", all_tfs,
                      format_func=lambda k: TF_LABEL.get(k, k), key="_gtf")
basis_label = st.sidebar.radio("Evaluation basis", list(BASIS),
                               help="Walk-forward re-optimises parameters on each fold and "
                                    "tests forward — the most honest estimate of live results.")
pfx = BASIS[basis_label]
cats = st.sidebar.multiselect("Category", all_cats, default=all_cats) if all_cats else []
only_good = st.sidebar.checkbox("Only PF > 1 & ≥3 trades/week", value=False)
st.sidebar.markdown("---")
for ds in DATASETS:
    n = len(summaries[ds.key])
    st.sidebar.caption(f"{ds.tab.split(' ')[0]} **{ds.key}**: {n} combos loaded")
st.sidebar.caption(f"Basis: **{basis_label}**")

# One dataset rendered at a time (st.tabs builds EVERY tab's full UI — charts,
# autopsy, EA panels ×2 datasets — on every rerun; with 1m data that produced
# multi-MB websocket payloads and most of the app's slowness).
_pick = st.radio("Campaign", [ds.tab for ds in DATASETS],
                 horizontal=True, label_visibility="collapsed", key="ds_pick")
ds_sel = next(d for d in DATASETS if d.tab == _pick)
render_dataset(ds_sel, tf, basis_label, pfx, cats, only_good)
