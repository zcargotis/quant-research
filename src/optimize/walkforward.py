"""Anchored (expanding-window) walk-forward optimisation.

Instead of a single train/test split, the series is cut into ``n_folds`` sequential
test blocks. For each block the parameters are re-optimised and the ML entry model
retrained on *all data before that block*, then applied to the block. The block
results are stitched into one continuous out-of-sample equity curve — a far more
honest estimate of live performance, because the parameters are allowed to drift
over time exactly as they would in production.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from ..config import MIN_TRADES_PER_WEEK
    from ..strategies.base import get_strategy
    from ..backtest.engine import run_backtest
    from ..backtest.metrics import span_weeks
    from .features import build_features, FEATURE_COLS
    from .optimizer import (optimise_params, fit_entry_proba, pick_threshold,
                           _positions_from_trades, MIN_TRADES_IS)
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import MIN_TRADES_PER_WEEK
    from strategies.base import get_strategy
    from backtest.engine import run_backtest
    from backtest.metrics import span_weeks
    from optimize.features import build_features, FEATURE_COLS
    from optimize.optimizer import (optimise_params, fit_entry_proba, pick_threshold,
                                   _positions_from_trades, MIN_TRADES_IS)


def _fold_bounds(n, n_folds, min_train_frac):
    """Return list of (train_end, test_end) integer indices for each fold."""
    test_total = 1.0 - min_train_frac
    step = test_total / n_folds
    bounds = []
    for i in range(n_folds):
        tr_end = int(round((min_train_frac + i * step) * n))
        te_end = int(round((min_train_frac + (i + 1) * step) * n))
        if te_end - tr_end < 5:
            continue
        bounds.append((tr_end, te_end))
    return bounds


def walk_forward(strategy_key, df, pair, tf, n_folds=4, n_trials=40,
                 min_train_frac=0.5, seed=42) -> dict:
    strat = get_strategy(strategy_key)
    feats = build_features(df)
    n = len(df)
    bounds = _fold_bounds(n, n_folds, min_train_frac)

    # Collect the kept test-block trades across folds, then build the stitched
    # position ONCE (test windows are disjoint by entry time).
    param_trade_frames = []
    ml_trade_frames = []
    fold_records = []
    ml_used_any = False

    for fi, (tr_end, te_end) in enumerate(bounds):
        train = df.iloc[:tr_end]
        test_start, test_end = df.index[tr_end], df.index[te_end - 1]

        best_params, _ = optimise_params(strat, train, pair, n_trials, seed)

        # Signals over data up to the end of this test block (warm-up + train + test).
        span = df.iloc[:te_end]
        sig = strat.generate(span, **best_params)
        res = run_backtest(span, sig, pair)
        trades = res.trades.reset_index(drop=True)
        if trades.empty:
            continue

        entry = trades["entry_time"]
        in_test = (entry >= test_start) & (entry <= test_end)
        train_mask = entry < test_start
        param_trade_frames.append(trades[in_test.values])

        # ML filter trained on this fold's training trades
        keep_test = in_test.values.copy()
        thr = None
        proba, importance = fit_entry_proba(feats, trades, train_mask, seed)
        if proba is not None:
            tr_weeks = span_weeks(train.index)
            thr = pick_threshold(proba, trades, train_mask, tr_weeks)
            keep_test = in_test.values & (proba >= thr)
            ml_used_any = True
        ml_trade_frames.append(trades[keep_test])

        fold_records.append({
            "fold": fi + 1,
            "train_end": str(test_start), "test_end": str(test_end),
            "params": best_params,
            "threshold": None if thr is None else round(float(thr), 3),
            "n_test_trades": int(in_test.sum()),
            "n_test_kept": int(keep_test.sum()),
        })

    # Stitched OOS window = from first test bar to end.
    if not fold_records:
        raise ValueError("not enough data for walk-forward")
    oos_start_i = bounds[0][0]
    oos_index = df.index[oos_start_i:]

    def _build(frames):
        if not frames:
            return pd.Series(0.0, index=df.index)
        allt = pd.concat(frames).sort_values("entry_time")
        return _positions_from_trades(df.index, allt.reset_index(drop=True),
                                      np.ones(len(allt), bool))

    pos_param = _build(param_trade_frames)
    pos_ml = _build(ml_trade_frames)
    param_oos = run_backtest(df.loc[oos_index], pos_param.loc[oos_index], pair)
    ml_oos = run_backtest(df.loc[oos_index], pos_ml.loc[oos_index], pair)

    def _cat(frames, variant):
        if not frames:
            return None
        t = pd.concat(frames).reset_index(drop=True)
        t["variant"] = variant
        return t

    wf_trades = pd.concat([t for t in (_cat(param_trade_frames, "param"),
                                       _cat(ml_trade_frames, "ml"))
                           if t is not None], ignore_index=True) \
        if (param_trade_frames or ml_trade_frames) else pd.DataFrame()

    return {
        "_wf_trades": wf_trades,
        "n_folds": len(fold_records),
        "oos_start": str(df.index[oos_start_i]),
        "folds": fold_records,
        "ml_used": ml_used_any,
        "wf_param_oos": param_oos.metrics,
        "wf_ml_oos": ml_oos.metrics,
        "_wf_equity": pd.DataFrame({
            "wf_param": param_oos.equity, "wf_ml": ml_oos.equity}),
        "_wf_ml_position": pos_ml,
    }
