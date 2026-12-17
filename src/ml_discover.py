"""Blank-slate ML pattern discovery — NO base strategy, NO hand-picked params.

Direct-prediction prototype: a gradient-boosted model is trained on a bank of
point-in-time features to predict the *direction of the forward return*, walk-
forward. Its OOS predictions become positions, which are costed with the real
per-bar spread engine and then put through the same robustness audits as the
rules side (Monte Carlo, deflated Sharpe, spread reality). It also reports which
features actually carried signal (gain importance) and how STABLE that ranking
was across folds — the "which parameters matter" question, answered from data.

This is deliberately honest about overfitting: walk-forward only, purged label
horizon, real costs, selection-bias-corrected Sharpe. A blank slate maximises
overfitting, so the audits are the whole point.

Run:
    python src/ml_discover.py                 # default 2 markets
    python src/ml_discover.py EURCHF 4h BTCUSD 1h
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("QR_DATASET", "mt5")
warnings.filterwarnings("ignore")
sys.path.append(str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import lightgbm as lgb

from config import PROCESSED_DIR
from optimize.features import build_features, FEATURE_COLS
from indicators import atr as _atr
from backtest.engine import run_backtest
from optimize.stress import mc_trades, deflated_sharpe, spread_reality

# Labelling: "direction" = crude sign of the forward h-bar return; "triple" =
# triple-barrier (vol-scaled): +1 if price hits +K*ATR before -K*ATR within h
# bars, -1 if the reverse, 0 (dropped from training) if neither — a cleaner,
# less noisy answer-key that only learns from decisive moves.
LABEL = os.environ.get("QR_ML_LABEL", "direction")
TB_K = float(os.environ.get("QR_ML_TB_K", "1.0"))


def _triple_barrier(df, atr, h, k):
    """+1 up-barrier first, -1 down-barrier first, 0 timeout, nan if no ATR."""
    close = df["close"].values; high = df["high"].values; low = df["low"].values
    a = atr.values; n = len(df)
    out = np.full(n, np.nan)
    for i in range(n):
        ai = a[i]
        if not (ai == ai) or ai <= 0:
            continue
        up = close[i] + k * ai; dn = close[i] - k * ai
        res = 0.0
        for j in range(i + 1, min(i + h, n - 1) + 1):
            if high[j] >= up:
                res = 1.0; break
            if low[j] <= dn:
                res = -1.0; break
        out[i] = res
    return out

HORIZON = {"1m": 15, "5m": 12, "15m": 8, "30m": 8, "1h": 6, "4h": 6, "1d": 3}
N_FOLDS = 5
# Frequency controls (env-tunable): a wider BAND and longer horizon = fewer,
# higher-conviction trades — the lower-frequency variant that cuts cost drag.
BAND = float(os.environ.get("QR_ML_BAND", "0.04"))   # trade when |P(up)-0.5| > BAND
HMULT = float(os.environ.get("QR_ML_HMULT", "1"))    # forward-horizon multiplier
OOS_FRACTION = 0.55    # last 55% of history is the walk-forward test region


def _model(seed=42):
    return lgb.LGBMClassifier(
        n_estimators=300, num_leaves=15, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        class_weight="balanced", random_state=seed, verbosity=-1)


def discover(pair: str, tf: str, n_candidates: int = 12):
    df = pd.read_parquet(PROCESSED_DIR / f"{pair}_{tf}.parquet")
    h = max(1, int(round(HORIZON.get(tf, 6) * HMULT)))
    feats = build_features(df)[FEATURE_COLS]
    close = df["close"]
    if LABEL == "triple":
        atr = _atr(df["high"], df["low"], df["close"], 14)
        tb = _triple_barrier(df, atr, h, TB_K)
        label = pd.Series(np.where(tb > 0, 1, 0), index=df.index)
        train_valid = pd.Series((tb != 0) & ~np.isnan(tb), index=df.index)
    else:
        fwd = close.shift(-h) / close - 1.0      # forward h-bar return
        label = (fwd > 0).astype(int)
        train_valid = fwd.notna()

    n = len(df)
    oos_start = int(n * (1 - OOS_FRACTION))
    bounds = np.linspace(oos_start, n, N_FOLDS + 1).astype(int)

    pos = pd.Series(0.0, index=df.index)
    imp_by_fold = []
    accs = []
    for k in range(N_FOLDS):
        te0, te1 = bounds[k], bounds[k + 1]
        tr_end = te0 - h                         # PURGE the label horizon
        tr = np.arange(0, tr_end)
        te = np.arange(te0, te1)
        Xtr, ytr = feats.iloc[tr], label.iloc[tr]
        m = (~Xtr.isna().any(axis=1)) & train_valid.iloc[tr].values
        Xtr, ytr = Xtr[m], ytr[m]
        if len(ytr) < 500 or ytr.nunique() < 2:
            continue
        model = _model()
        model.fit(Xtr.fillna(Xtr.median()), ytr)
        Xte = feats.iloc[te].fillna(Xtr.median())
        proba = model.predict_proba(Xte)[:, 1]
        # position from confidence band
        p = np.where(proba > 0.5 + BAND, 1.0,
                     np.where(proba < 0.5 - BAND, -1.0, 0.0))
        pos.iloc[te] = p
        # OOS directional accuracy on the taken bets
        yte = label.iloc[te].values
        taken = p != 0
        if taken.sum():
            accs.append(float(((p[taken] > 0) == (yte[taken] == 1)).mean()))
        gain = model.booster_.feature_importance(importance_type="gain")
        imp_by_fold.append(pd.Series(gain, index=FEATURE_COLS))

    if not imp_by_fold:
        return {"pair": pair, "tf": tf, "error": "insufficient data"}

    # backtest the contiguous OOS region with real per-bar spread costing
    oos_idx = df.index[oos_start:]
    br = run_backtest(df.loc[oos_idx], pos.loc[oos_idx], pair)
    met = br.metrics
    tr_pnl = br.trades["pnl"].to_numpy() if not br.trades.empty else np.array([])

    # audits (same functions the rules Stress Lab uses)
    mc = mc_trades(tr_pnl) if len(tr_pnl) >= 30 else {"error": "too few trades"}
    dsr = deflated_sharpe(tr_pnl, n_candidates) if len(tr_pnl) >= 30 else {}
    spr = spread_reality(br.trades, pair) if not br.trades.empty else {}

    # feature importance: mean share + cross-fold rank stability
    imp = pd.concat(imp_by_fold, axis=1)
    share = (imp.mean(axis=1) / imp.mean(axis=1).sum()).sort_values(ascending=False)
    ranks = imp.rank(ascending=False)
    rank_std = ranks.std(axis=1)                 # low std = consistently important

    weeks = max((oos_idx[-1] - oos_idx[0]).days / 7.0, 1e-9)
    return {
        "pair": pair, "tf": tf, "horizon": h,
        "oos_bars": len(oos_idx),
        "oos_sharpe": round(float(met.get("sharpe") or 0), 3),
        "oos_pf": round(float(met.get("profit_factor") or 0), 3),
        "oos_trades": int(met.get("num_trades") or 0),
        "tpw": round((met.get("num_trades") or 0) / weeks, 2),
        "dir_acc": round(float(np.mean(accs)), 4) if accs else None,
        "mc_pf_p05": mc.get("pf_p05"), "mc_pass": mc.get("passed"),
        "dsr": dsr.get("dsr"), "dsr_pass": dsr.get("passed"),
        "spread_pass": spr.get("passed"),
        "top_features": [(f, round(float(share[f]), 3), round(float(rank_std[f]), 1))
                         for f in share.index[:10]],
    }


def main(argv):
    if len(argv) >= 2:
        markets = [(argv[i], argv[i + 1]) for i in range(0, len(argv) - 1, 2)]
    else:
        markets = [("EURCHF", "4h"), ("BTCUSD", "1h")]
    for pair, tf in markets:
        print(f"\n=== ML DISCOVERY: {pair} {tf} (blank slate, walk-forward) ===",
              flush=True)
        r = discover(pair, tf, n_candidates=len(markets) * 3)
        if r.get("error"):
            print("  ", r["error"]); continue
        print(f"  OOS Sharpe={r['oos_sharpe']}  PF={r['oos_pf']}  "
              f"trades={r['oos_trades']}  tpw={r['tpw']}  "
              f"dir-acc={r['dir_acc']} (0.5 = coin flip)")
        print(f"  AUDITS: MonteCarlo pf_p05={r['mc_pf_p05']} pass={r['mc_pass']} | "
              f"deflated-Sharpe={r['dsr']} pass={r['dsr_pass']} | "
              f"spread pass={r['spread_pass']}")
        print(f"  which features carried signal (share, rank-stability; "
              f"lower std = steadier):")
        for f, sh, rs in r["top_features"]:
            print(f"     {f:14s} {sh:6.3f}   rank_std={rs}")


if __name__ == "__main__":
    main(sys.argv[1:])
