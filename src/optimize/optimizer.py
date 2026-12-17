"""Two-stage optimisation for a (strategy, pair, timeframe):

  1. **Parameter search** — Optuna maximises the in-sample objective (profit
     factor by default, annualised Sharpe when QR_OBJECTIVE=sharpe) subject to
     a hard >= MIN_TRADES_PER_WEEK constraint.
  2. **ML entry filter** — a LightGBM classifier, trained only on in-sample
     trades, predicts whether each raw entry will be profitable. A probability
     threshold is chosen to lift the objective while keeping trade frequency
     above the constraint; the whole thing is then judged out-of-sample.

Everything is split chronologically (in-sample first, out-of-sample last) so the
reported OOS numbers are a fair estimate of live performance.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

import optuna
import lightgbm as lgb

try:
    from ..config import MIN_TRADES_PER_WEEK, OBJECTIVE
    from ..strategies.base import get_strategy
    from ..backtest.engine import run_backtest
    from ..backtest.metrics import compute_metrics, span_weeks
    from .features import build_features, FEATURE_COLS
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import MIN_TRADES_PER_WEEK, OBJECTIVE
    from strategies.base import get_strategy
    from backtest.engine import run_backtest
    from backtest.metrics import compute_metrics, span_weeks
    from optimize.features import build_features, FEATURE_COLS

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
logging.getLogger("lightgbm").setLevel(logging.ERROR)

MIN_TRADES_IS = 25          # need a minimum sample to trust the metrics
PF_CAP = 6.0                # cap profit factor so no-loss flukes don't dominate
SHARPE_CAP = 10.0           # same idea for the sharpe objective
WEEKS_PER_YEAR = 52.1775


def _split(df: pd.DataFrame, frac: float = 0.70):
    cut = int(len(df) * frac)
    return df.iloc[:cut], df.iloc[cut:]


def _pf_from_pnl(pnl: np.ndarray) -> float:
    gp = pnl[pnl > 0].sum()
    gl = -pnl[pnl < 0].sum()
    if gl <= 0:
        return PF_CAP if gp > 0 else 0.0
    return min(gp / gl, PF_CAP)


def _sharpe_from_pnl(pnl: np.ndarray, weeks: float) -> float:
    """Annualised Sharpe of a per-trade pnl sample: per-trade SR scaled by
    sqrt(trades/year), so more-frequent edges of equal per-trade quality rank
    higher — the frequency-aware analog of the bar-based metric."""
    n = len(pnl)
    if n < 2 or weeks <= 0:
        return 0.0
    sd = pnl.std(ddof=1)
    if sd <= 0:
        return SHARPE_CAP if pnl.mean() > 0 else 0.0
    tpy = n / (weeks / WEEKS_PER_YEAR)
    return float(np.clip(pnl.mean() / sd * np.sqrt(tpy), -SHARPE_CAP, SHARPE_CAP))


def _objective_from_pnl(pnl: np.ndarray, weeks: float) -> float:
    """The threshold-pick objective on a kept-trades pnl sample."""
    return _sharpe_from_pnl(pnl, weeks) if OBJECTIVE == "sharpe" else _pf_from_pnl(pnl)


def _score(m: dict) -> float:
    """Optuna objective: feasible -> the objective metric, infeasible ->
    graded penalty. The sharpe branch floors at -0.4 so a feasible but losing
    combo still outranks every infeasibility penalty (those reach -0.5)."""
    n, tpw = m["num_trades"], m["trades_per_week"]
    if n < MIN_TRADES_IS:
        return -2.0 + n / MIN_TRADES_IS
    if tpw < MIN_TRADES_PER_WEEK:
        return -1.0 + 0.5 * (tpw / MIN_TRADES_PER_WEEK)
    if OBJECTIVE == "sharpe":
        return float(np.clip(m["sharpe"], -0.4, SHARPE_CAP))
    return m["profit_factor"]


def optimise_params(strat, df_is, pair, n_trials=60, seed=42):
    def objective(trial):
        overrides = {p.name: p.suggest(trial) for p in strat.params}
        try:
            sig = strat.generate(df_is, **overrides)
            res = run_backtest(df_is, sig, pair)
        except Exception:  # noqa: BLE001
            return -3.0
        return _score(res.metrics)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(strat.default_params())  # seed with sane defaults
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = strat.merge_params(study.best_params)
    return best, study.best_value


def _positions_from_trades(index, trades, keep_mask):
    """Rebuild a {-1,0,1} position series from the kept trades only."""
    pos = pd.Series(0.0, index=index)
    if trades.empty:
        return pos
    locs = index.get_indexer(trades["entry_time"])
    exit_locs = index.get_indexer(trades["exit_time"])
    arr = pos.values
    for keep, ei, xi, d in zip(keep_mask, locs, exit_locs, trades["direction"]):
        if keep and ei >= 0 and xi > ei:
            arr[ei:xi] = d
    return pos


def make_entry_model(seed=42):
    return lgb.LGBMClassifier(
        n_estimators=250, num_leaves=15, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
        class_weight="balanced", random_state=seed, verbosity=-1)


def fit_entry_proba(feats, trades, train_mask, seed=42):
    """Train the entry classifier on ``train_mask`` trades and return
    (proba over ALL trades, feature-importance dict) — or (None, None) if the
    training sample is too small / single-class."""
    X = feats.reindex(trades["entry_time"]).reset_index(drop=True)[FEATURE_COLS]
    y = (trades["pnl"] > 0).astype(int)
    valid = X.notna().all(axis=1)
    tr = train_mask & valid
    if tr.sum() < MIN_TRADES_IS or y[tr].nunique() < 2:
        return None, None
    model = make_entry_model(seed)
    model.fit(X[tr], y[tr])
    proba = model.predict_proba(X.fillna(X.median()))[:, 1]
    importance = dict(sorted(zip(FEATURE_COLS, model.feature_importances_.tolist()),
                             key=lambda kv: kv[1], reverse=True))
    return proba, importance


def pick_threshold(proba, trades, train_mask, train_weeks):
    """Threshold that maximises the train objective s.t. >= MIN trades/week."""
    best_thr, best_val = 0.0, -np.inf
    pool = proba[train_mask.values]
    if len(pool) == 0:
        return 0.0
    for thr in np.quantile(pool, np.linspace(0.0, 0.85, 30)):
        keep = train_mask.values & (proba >= thr)
        n = int(keep.sum())
        if n < MIN_TRADES_IS or n / train_weeks < MIN_TRADES_PER_WEEK:
            continue
        val = _objective_from_pnl(trades.loc[keep, "pnl"].values, train_weeks)
        if val > best_val:
            best_val, best_thr = val, float(thr)
    return best_thr


def train_ml_filter(strat, df, best_params, pair, is_frac=0.70, seed=42):
    """Train the entry-signal classifier and evaluate raw vs filtered, OOS."""
    feats = build_features(df)
    sig = strat.generate(df, **best_params)
    res = run_backtest(df, sig, pair)
    trades = res.trades.reset_index(drop=True)

    out = {"ml_used": False}
    if len(trades) < MIN_TRADES_IS * 2:
        return out, res, res

    cut_time = df.index[int(len(df) * is_frac)]
    is_mask = trades["entry_time"] < cut_time
    oos_mask = ~is_mask

    X = feats.reindex(trades["entry_time"]).reset_index(drop=True)[FEATURE_COLS]
    y = (trades["pnl"] > 0).astype(int)
    valid = X.notna().all(axis=1)

    is_idx = is_mask & valid
    if is_idx.sum() < MIN_TRADES_IS or y[is_idx].nunique() < 2:
        return out, res, res

    model = lgb.LGBMClassifier(
        n_estimators=250, num_leaves=15, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
        class_weight="balanced", random_state=seed, verbosity=-1)
    model.fit(X[is_idx], y[is_idx])
    proba = pd.Series(model.predict_proba(X.fillna(X.median()))[:, 1],
                      index=trades.index)

    # Choose probability threshold on IS: maximise the objective s.t.
    # trades/week >= MIN.
    is_weeks = span_weeks(df.loc[:cut_time].index)
    best_thr, best_val = 0.0, -np.inf
    for thr in np.quantile(proba[is_idx], np.linspace(0.0, 0.85, 30)):
        keep = is_idx & (proba >= thr)
        n = int(keep.sum())
        if n < MIN_TRADES_IS:
            continue
        tpw = n / is_weeks
        if tpw < MIN_TRADES_PER_WEEK:
            continue
        val = _objective_from_pnl(trades.loc[keep, "pnl"].values, is_weeks)
        if val > best_val:
            best_val, best_thr = val, float(thr)

    keep_all = (proba >= best_thr).values
    filt_pos = _positions_from_trades(df.index, trades, keep_all)
    filt_res = run_backtest(df, filt_pos, pair)

    importance = dict(sorted(zip(FEATURE_COLS, model.feature_importances_.tolist()),
                             key=lambda kv: kv[1], reverse=True))
    out = {
        "ml_used": True, "threshold": best_thr,
        "n_trades_raw": int(len(trades)),
        "n_trades_filtered": int(keep_all.sum()),
        "feature_importance": importance,
        "oos_kept": int((oos_mask.values & keep_all).sum()),
        "oos_total": int(oos_mask.sum()),
    }
    return out, res, filt_res


def _oos_metrics(strat, df, params, pair, is_frac=0.70):
    _, df_oos = _split(df, is_frac)
    sig = strat.generate(df, **params)                 # compute on full for warmup
    res = run_backtest(df, sig.loc[df_oos.index], pair)
    return res.metrics


def optimise(strategy_key, df, pair, tf, n_trials=60, seed=42) -> dict:
    """Full pipeline for one (strategy, pair, timeframe). Returns a result dict."""
    strat = get_strategy(strategy_key)
    df_is, df_oos = _split(df)

    # Baseline (default params) for comparison.
    base_sig = strat.generate(df, **strat.default_params())
    base_full = run_backtest(df, base_sig, pair)

    # Stage 1: parameter optimisation on in-sample.
    best_params, best_val = optimise_params(strat, df_is, pair, n_trials, seed)
    opt_full = run_backtest(df, strat.generate(df, **best_params), pair)
    opt_oos = _oos_metrics(strat, df, best_params, pair)

    # Stage 2: ML entry-signal filter.
    ml_info, opt_res, filt_res = train_ml_filter(strat, df, best_params, pair, seed=seed)
    filt_oos = run_backtest(
        df, filt_res.position.loc[df_oos.index], pair).metrics if ml_info["ml_used"] else opt_oos

    result = {
        "strategy": strategy_key, "strategy_name": strat.name,
        "category": strat.category, "pair": pair, "timeframe": tf,
        "best_params": best_params, "optuna_best_value": best_val,
        "n_bars": len(df),
        "start": str(df.index[0]), "end": str(df.index[-1]),
        "oos_start": str(df_oos.index[0]),
        "baseline_full": base_full.metrics,
        "optimized_full": opt_full.metrics,
        "optimized_oos": opt_oos,
        "ml": ml_info,
        "ml_full": filt_res.metrics if ml_info["ml_used"] else opt_full.metrics,
        "ml_oos": filt_oos,
    }
    # Non-JSON artifacts for persistence/plotting (popped by the pipeline).
    equity = pd.DataFrame({
        "baseline": base_full.equity,
        "optimized": opt_full.equity,
        "ml_filtered": filt_res.equity,
    })
    result["_artifacts"] = {"equity": equity, "trades": filt_res.trades}
    return result
