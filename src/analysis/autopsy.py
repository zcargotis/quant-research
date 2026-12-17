"""Trade autopsy — what happens *inside* validated trades.

Backtests judge trades by their end points. This module reconstructs each
trade's intrabar path (true M1 minutes for the MT5 dataset; native-timeframe
bars otherwise) and measures the Maximum Adverse / Favorable Excursion:

  MAE  how far the trade went AGAINST you before it closed
  MFE  how far it went FOR you before it closed

From those, evidence instead of guesswork:

  stop placement    winners rarely exceed some adverse excursion — a stop just
                    beyond the winners' MAE quantile truncates losers cheaply.
                    Stop-only / target-only replays are sequence-exact; the
                    joint stop+target replay uses first-crossing times on the
                    reconstructed path.
  session forensics PnL by entry hour / weekday (server time) — where the
                    strategy actually earns and bleeds.
  sizing            per-trade Kelly estimate plus bootstrapped risk-of-ruin:
                    P(max drawdown exceeds 20/30/50%) at several exposure
                    multiples, and the largest multiple that keeps
                    P(DD>30%) <= 5%.

All computations prefer the persisted walk-forward OOS trade list; the
full-sample blotter fallback is clearly labelled (it is ML-fit-optimistic).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .. import indicators as ind
    from ..config import PIP_SIZE, SPREAD_PIPS, COST_MODEL_SLIPPAGE_PIPS
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import indicators as ind
    from config import PIP_SIZE, SPREAD_PIPS, COST_MODEL_SLIPPAGE_PIPS

DD_LEVELS = (0.20, 0.30, 0.50)
RISK_MULTS = (0.5, 1.0, 1.5, 2.0, 3.0)


def _cost_frac(pair: str, tf_df: pd.DataFrame) -> float:
    """Per-side fractional cost — mirrors backtest.engine.run_backtest."""
    pip = PIP_SIZE.get(pair, 0.0001)
    avg = float(tf_df["close"].median())
    return (SPREAD_PIPS.get(pair, 1.0) + COST_MODEL_SLIPPAGE_PIPS) * pip / avg


def build_records(trades: pd.DataFrame, bars: pd.DataFrame,
                  tf_df: pd.DataFrame) -> list[dict]:
    """Per-trade excursion records with running-extreme paths.

    ``bars`` supplies the path granularity (M1 for MT5, tf bars otherwise);
    ``tf_df`` supplies the entry-time ATR that normalises the distances.
    """
    atr = ind.atr(tf_df["high"], tf_df["low"], tf_df["close"], 14)
    idx = bars.index
    hi, lo = bars["high"].to_numpy(), bars["low"].to_numpy()
    recs = []
    for t in trades.itertuples(index=False):
        e = float(t.entry_price)
        d = int(t.direction)
        a = float(atr.asof(t.entry_time))
        if not np.isfinite(a) or a <= 0 or e <= 0:
            continue
        i0 = idx.searchsorted(t.entry_time, side="right")
        i1 = idx.searchsorted(t.exit_time, side="right")
        if i1 <= i0:            # no path bars (immediate exit) — endpoints only
            adverse = favorable = np.zeros(1)
        elif d > 0:
            adverse = (e - lo[i0:i1]) / e
            favorable = (hi[i0:i1] - e) / e
        else:
            adverse = (hi[i0:i1] - e) / e
            favorable = (e - lo[i0:i1]) / e
        adv_run = np.maximum.accumulate(np.maximum(adverse, 0.0))
        fav_run = np.maximum.accumulate(np.maximum(favorable, 0.0))
        recs.append({
            "pnl": float(t.pnl), "atr_frac": a / e,
            "mae_atr": float(adv_run[-1]) / (a / e),
            "mfe_atr": float(fav_run[-1]) / (a / e),
            "adv_run": adv_run, "fav_run": fav_run,
            "hour": int(pd.Timestamp(t.entry_time).hour),
            "dow": int(pd.Timestamp(t.entry_time).dayofweek),
        })
    return recs


def _pf(pnls) -> float:
    pnls = np.asarray(pnls)
    gp = pnls[pnls > 0].sum()
    gl = -pnls[pnls < 0].sum()
    if gl <= 0:
        return 6.0 if gp > 0 else 0.0
    return float(min(gp / gl, 6.0))


def stop_curve(recs, cost: float, grid=None) -> dict:
    """Sequence-exact stop-only replay: if adverse excursion ever reached the
    stop, the trade ends there at -stop (plus round-trip cost)."""
    grid = grid if grid is not None else np.arange(0.25, 5.01, 0.25)
    out = {"grid": [], "pf": [], "winners_stopped": []}
    base_win = sum(1 for r in recs if r["pnl"] > 0) or 1
    for s in grid:
        pnls, stopped_w = [], 0
        for r in recs:
            thr = s * r["atr_frac"]
            if r["adv_run"][-1] >= thr:
                pnls.append(-thr - 2 * cost)
                if r["pnl"] > 0:
                    stopped_w += 1
            else:
                pnls.append(r["pnl"])
        out["grid"].append(round(float(s), 2))
        out["pf"].append(round(_pf(pnls), 3))
        out["winners_stopped"].append(round(stopped_w / base_win, 3))
    return out


def target_curve(recs, cost: float, grid=None) -> dict:
    grid = grid if grid is not None else np.arange(0.5, 8.01, 0.5)
    out = {"grid": [], "pf": []}
    for t in grid:
        pnls = [(t * r["atr_frac"] - 2 * cost) if r["fav_run"][-1] >= t * r["atr_frac"]
                else r["pnl"] for r in recs]
        out["grid"].append(round(float(t), 2))
        out["pf"].append(round(_pf(pnls), 3))
    return out


def joint_grid(recs, cost: float, stops=None, targets=None) -> dict:
    """Stop x target replay using first-crossing order on the real path
    (ties resolve to the stop — conservative)."""
    stops = stops if stops is not None else (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
    targets = targets if targets is not None else (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    pf = np.zeros((len(stops), len(targets)))
    for i, s in enumerate(stops):
        for j, t in enumerate(targets):
            pnls = []
            for r in recs:
                sthr, tthr = s * r["atr_frac"], t * r["atr_frac"]
                hit_s = r["adv_run"][-1] >= sthr
                hit_t = r["fav_run"][-1] >= tthr
                if hit_s and hit_t:
                    ts = int(np.argmax(r["adv_run"] >= sthr))
                    tt = int(np.argmax(r["fav_run"] >= tthr))
                    hit_t = tt < ts
                    hit_s = not hit_t
                if hit_s:
                    pnls.append(-sthr - 2 * cost)
                elif hit_t:
                    pnls.append(tthr - 2 * cost)
                else:
                    pnls.append(r["pnl"])
            pf[i, j] = _pf(pnls)
    best = np.unravel_index(np.argmax(pf), pf.shape)
    return {"stops": list(stops), "targets": list(targets),
            "pf": [[round(float(v), 3) for v in row] for row in pf],
            "best": {"stop": float(stops[best[0]]), "target": float(targets[best[1]]),
                     "pf": round(float(pf[best]), 3)}}


def session_table(recs) -> dict:
    df = pd.DataFrame([{"hour": r["hour"], "dow": r["dow"], "pnl": r["pnl"]}
                       for r in recs])
    if df.empty:
        return {}
    by_hour = df.groupby("hour")["pnl"].agg(["sum", "count"])
    by_dow = df.groupby("dow")["pnl"].agg(["sum", "count"])
    worst = by_hour["sum"].nsmallest(3)
    keep = ~df["hour"].isin(worst.index)
    return {
        "hour_pnl": {int(k): round(float(v), 5) for k, v in by_hour["sum"].items()},
        "hour_n": {int(k): int(v) for k, v in by_hour["count"].items()},
        "dow_pnl": {int(k): round(float(v), 5) for k, v in by_dow["sum"].items()},
        "worst_hours": [int(h) for h in worst.index],
        "pf_base": round(_pf(df["pnl"].values), 3),
        "pf_excl_worst_hours": round(_pf(df.loc[keep, "pnl"].values), 3),
        "frac_trades_kept": round(float(keep.mean()), 3),
    }


def kelly_ruin(pnls, n_boot: int = 2000, seed: int = 17) -> dict:
    """Kelly estimate + bootstrapped P(max drawdown > level) per exposure
    multiple. Assumes returns scale linearly with exposure — an approximation
    that degrades for multiples far above 1."""
    p = np.asarray(pnls, dtype=np.float64)
    n = len(p)
    if n < 20 or p.std() == 0:
        return {"error": "too few trades"}
    kelly = float(p.mean() / p.var())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    draws = p[idx]
    rows = []
    rec_mult = 0.0
    for k in RISK_MULTS:
        eq = np.cumprod(np.clip(1.0 + k * draws, 1e-9, None), axis=1)
        dd = (eq / np.maximum.accumulate(eq, axis=1) - 1.0).min(axis=1)
        probs = {f"p_dd_gt_{int(x*100)}": round(float((dd <= -x).mean()), 4)
                 for x in DD_LEVELS}
        med_ret = float(np.median(eq[:, -1] - 1.0))
        rows.append({"mult": k, "median_return": round(med_ret, 4), **probs})
        # only size up a positive edge: a slow bleeder can have tiny drawdowns
        # and still deserve zero exposure
        if probs["p_dd_gt_30"] <= 0.05 and med_ret > 0:
            rec_mult = max(rec_mult, k)
    return {"kelly_full": round(kelly, 2), "kelly_half": round(kelly / 2, 2),
            "table": rows, "recommended_mult": rec_mult,
            "note": "multiples scale the backtest's unit exposure"}


def autopsy(trades: pd.DataFrame, bars: pd.DataFrame, tf_df: pd.DataFrame,
            pair: str) -> dict:
    """Full autopsy payload (JSON-able) for one combo's trade list."""
    recs = build_records(trades, bars, tf_df)
    if len(recs) < 10:
        return {"error": f"only {len(recs)} usable trades"}
    cost = _cost_frac(pair, tf_df)
    wins = [r for r in recs if r["pnl"] > 0]
    losses = [r for r in recs if r["pnl"] <= 0]
    q = lambda xs, p: round(float(np.percentile(xs, p)), 2) if xs else None  # noqa: E731
    base_pf = _pf([r["pnl"] for r in recs])
    scatter = [{"mae": round(r["mae_atr"], 3), "mfe": round(r["mfe_atr"], 3),
                "win": r["pnl"] > 0} for r in recs[:2500]]
    return {
        "n_trades": len(recs), "base_pf": round(base_pf, 3),
        "win_rate": round(len(wins) / len(recs), 3),
        "mae_win_q90": q([r["mae_atr"] for r in wins], 90),
        "mae_loss_q50": q([r["mae_atr"] for r in losses], 50),
        "mfe_win_q50": q([r["mfe_atr"] for r in wins], 50),
        "mfe_loss_q90": q([r["mfe_atr"] for r in losses], 90),
        "scatter": scatter,
        "stop_curve": stop_curve(recs, cost),
        "target_curve": target_curve(recs, cost),
        "joint": joint_grid(recs, cost),
        "session": session_table(recs),
        "kelly": kelly_ruin([r["pnl"] for r in recs]),
    }
