"""Overfitting stress tests — "how likely is this result to be luck?"

Three independent audits of a finished (strategy, pair, timeframe) result:

plateau    Perturb every numeric parameter (±15% singly, plus random joint
           perturbations) and re-backtest. A real edge sits on a plateau —
           neighbouring parameter sets stay profitable; a lucky peak collapses.

monte_carlo  Resample the trade list with replacement (and block-bootstrap the
           walk-forward OOS equity) to turn point estimates into bands: the
           5th-percentile profit factor and 95th-percentile drawdown are what
           you should plan around, not the headline.

deflated   Correct for selection bias: after examining N candidates, the best
           zero-edge candidate *will* look good. Deflated Sharpe (Bailey &
           López de Prado) estimates the probability the observed per-trade
           Sharpe beats the best-of-N-random benchmark. (The cross-trial
           variance is approximated by this strategy's own SR estimator
           variance — standard practice when trial results aren't retained.)

`stress_report()` bundles all three plus an overall verdict:
  pass     all three audits clear their bars
  caution  one audit fails
  fail     two or more fail
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from ..config import MIN_TRADES_PER_WEEK
    from ..strategies.base import get_strategy
    from ..backtest.engine import run_backtest
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import MIN_TRADES_PER_WEEK
    from strategies.base import get_strategy
    from backtest.engine import run_backtest

THRESHOLDS = {
    "plateau_ratio": 0.60,      # median neighbour PF must keep >=60% of peak's edge-over-1... (ratio of PFs)
    "plateau_frac_gt1": 0.60,   # >=60% of neighbours must stay profitable
    "mc_pf_p05": 1.00,          # 5th-percentile bootstrap PF must clear break-even
    "dsr": 0.90,                # >=90% probability the edge survives selection bias
    "spread_pf": 1.00,          # PF must survive the REAL per-bar spreads at its own entry times
    "spread_retention": 0.50,   # ...and keep >=50% of the edge-over-1 — a PF that
                                # collapses (e.g. 5.0 -> 1.1) was mostly cost mispricing
}

_M1_SPREAD_CACHE: dict = {}


def spread_reality(trades: "pd.DataFrame", pair: str) -> dict:
    """Re-cost the trade list with the ACTUAL recorded spread at each trade's
    own entry/exit bars (MT5 dataset only). Catches the classic sub-hourly
    false positive: mean-reversion 'edges' that fire exactly when the spread
    blows out (rollover, spikes, thin hours) — the flat-median cost model
    prices those trades at ~median spread; the real market charges 10-100x
    that, and MT5's tester (which applies recorded spreads) agrees with
    reality, not with the model. Discovered on mix_zscore__bollinger_EURCHF_5m:
    model PF 5.03 -> real-spread PF 1.13, with 44% of entries at >3x median
    spread, almost all at 21-22h server (rollover)."""
    try:
        from ..config import (PIP_SIZE, COST_MODEL_SLIPPAGE_PIPS, SPREAD_PIPS,
                              MT5_HISTORY_DIR, load_mt5_manifest)
        from ..data.mt5_history import load_symbol_m1
    except ImportError:
        from config import (PIP_SIZE, COST_MODEL_SLIPPAGE_PIPS, SPREAD_PIPS,
                            MT5_HISTORY_DIR, load_mt5_manifest)
        from data.mt5_history import load_symbol_m1
    folder = load_mt5_manifest().get("symbols", {}).get(pair, {}).get("folder")
    if not folder:
        return {"passed": None, "error": "no M1 spread data for this symbol "
                                         "(unknown symbol)"}
    if pair not in _M1_SPREAD_CACHE:
        m1 = load_symbol_m1(MT5_HISTORY_DIR / folder)
        _M1_SPREAD_CACHE[pair] = (m1["spread"], float(m1["close"].median()))
    spread, avg_px = _M1_SPREAD_CACHE[pair]
    point = PIP_SIZE.get(pair, 0.0001)
    slip = COST_MODEL_SLIPPAGE_PIPS

    s_in = spread.asof(pd.DatetimeIndex(trades["entry_time"])).to_numpy(dtype=float)
    s_out = spread.asof(pd.DatetimeIndex(trades["exit_time"])).to_numpy(dtype=float)
    s_in = np.nan_to_num(s_in, nan=float(spread.median()))
    s_out = np.nan_to_num(s_out, nan=float(spread.median()))

    model_side = (SPREAD_PIPS.get(pair, 1.0) + slip) * point / avg_px
    gross = trades["pnl"].to_numpy() + 2 * model_side
    d = trades["direction"].to_numpy()
    # bars are bid prices: longs cross the spread at entry, shorts at exit
    real_cost = (np.where(d > 0, s_in, s_out) + 2 * slip) * point / avg_px
    pnl_real = gross - real_cost

    med = float(spread.median())
    blown = s_in > 3 * med
    hours = pd.DatetimeIndex(trades["entry_time"]).hour.to_numpy()
    worst = (pd.Series(hours[blown]).value_counts().head(3).index.tolist()
             if blown.any() else [])
    pf_model = _pf(trades["pnl"].to_numpy())
    pf_real = _pf(pnl_real)
    retention = ((pf_real - 1.0) / (pf_model - 1.0)) if pf_model > 1.0 else 1.0
    ok = (pf_real >= THRESHOLDS["spread_pf"]
          and retention >= THRESHOLDS["spread_retention"])
    return {"pf_model": round(pf_model, 3), "pf_real": round(pf_real, 3),
            "edge_retention": round(float(retention), 3),
            "median_spread_pt": med,
            "entry_spread_med_pt": round(float(np.median(s_in)), 1),
            "entry_spread_p90_pt": round(float(np.percentile(s_in, 90)), 1),
            "frac_entries_blown_spread": round(float(blown.mean()), 3),
            "blown_entry_hours": worst,
            "passed": bool(ok)}


def _pf(pnl: np.ndarray) -> float:
    gp = pnl[pnl > 0].sum()
    gl = -pnl[pnl < 0].sum()
    if gl <= 0:
        return 6.0 if gp > 0 else 0.0
    return float(min(gp / gl, 6.0))


# ---------------------------------------------------------------------------
# 1) parameter plateau
# ---------------------------------------------------------------------------
def _perturbed_configs(strat, params: dict, eps: float, n_joint: int, seed: int):
    rng = np.random.default_rng(seed)
    numeric = [p for p in strat.params
               if p.kind in ("int", "float") and p.name in params]

    def clip(p, v):
        v = min(max(v, p.low), p.high)
        return int(round(v)) if p.kind == "int" else float(v)

    configs = []
    for p in numeric:  # one-at-a-time ±eps
        for sign in (-1.0, +1.0):
            v0 = params[p.name]
            dv = abs(v0) * eps
            if p.kind == "int":
                dv = max(1.0, dv)
            v1 = clip(p, v0 + sign * dv)
            if v1 != v0:
                configs.append({**params, p.name: v1})
    for _ in range(n_joint):  # random joint perturbations
        c = dict(params)
        for p in numeric:
            v0 = params[p.name]
            dv = abs(v0) * eps
            if p.kind == "int":
                dv = max(1.0, dv)
            c[p.name] = clip(p, v0 + rng.uniform(-dv, dv))
        if c != params:
            configs.append(c)
    return configs


def plateau_test(strategy_key: str, params: dict, df: pd.DataFrame, pair: str,
                 eps: float = 0.15, n_joint: int = 8, seed: int = 7) -> dict:
    strat = get_strategy(strategy_key)

    def evaluate(cfg):
        m = run_backtest(df, strat.generate(df, **cfg), pair).metrics
        # a config that stops meeting the frequency constraint is a failure mode
        return (0.0 if m["trades_per_week"] < MIN_TRADES_PER_WEEK
                else min(m["profit_factor"], 6.0))

    peak = evaluate(params)
    neighbors = [evaluate(c) for c in _perturbed_configs(strat, params, eps, n_joint, seed)]
    if not neighbors:
        return {"peak_pf": peak, "n_neighbors": 0, "ratio": 1.0, "frac_gt1": 1.0,
                "neighbor_pfs": [], "passed": True,
                "note": "no numeric parameters to perturb"}
    med = float(np.median(neighbors))
    ratio = float(med / peak) if peak > 0 else 0.0
    frac = float(np.mean([n > 1.0 for n in neighbors]))
    return {"peak_pf": round(peak, 3), "neighbor_median_pf": round(med, 3),
            "neighbor_min_pf": round(float(min(neighbors)), 3),
            "n_neighbors": len(neighbors), "ratio": round(ratio, 3),
            "frac_gt1": round(frac, 3),
            "neighbor_pfs": [round(float(v), 3) for v in neighbors],
            "passed": bool(ratio >= THRESHOLDS["plateau_ratio"]
                           and frac >= THRESHOLDS["plateau_frac_gt1"])}


# ---------------------------------------------------------------------------
# 2) Monte Carlo
# ---------------------------------------------------------------------------
def mc_trades(pnl: np.ndarray, n_boot: int = 4000, seed: int = 11,
              optimistic: bool = False) -> dict:
    """``optimistic=True`` marks a full-sample trade source: the ML filter was
    *fit on those trades*, so a good bootstrap proves nothing — the audit is
    reported but can never count as a pass (passed=None → inconclusive)."""
    pnl = np.asarray(pnl, dtype=np.float64)
    n = len(pnl)
    if n < 10:
        return {"n_trades": int(n), "error": "too few trades for bootstrap"}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    draws = pnl[idx]
    pfs = np.array([_pf(d) for d in draws])
    # drawdown of the resampled trade sequences (order randomised by draw)
    eq = np.cumprod(1.0 + draws, axis=1)
    dd = (eq / np.maximum.accumulate(eq, axis=1) - 1.0).min(axis=1)
    ok = bool(np.percentile(pfs, 5) >= THRESHOLDS["mc_pf_p05"])
    return {"n_trades": int(n), "n_boot": n_boot,
            "pf_p05": round(float(np.percentile(pfs, 5)), 3),
            "pf_p50": round(float(np.percentile(pfs, 50)), 3),
            "pf_p95": round(float(np.percentile(pfs, 95)), 3),
            "prob_pf_lt1": round(float(np.mean(pfs < 1.0)), 3),
            "maxdd_p95": round(float(np.percentile(dd, 5)), 3),  # 5th pct = worst tail
            "pf_sample": [round(float(v), 3) for v in pfs[:400]],
            "passed": (None if optimistic else ok)}


def mc_equity(equity: pd.Series, n_boot: int = 2000, seed: int = 13) -> dict:
    r = equity.pct_change().dropna().to_numpy()
    n = len(r)
    if n < 50:
        return {"error": "equity too short"}
    rng = np.random.default_rng(seed)
    block = max(12, min(n // 10, 120))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    take = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    paths = r[take.reshape(n_boot, -1)[:, :n]]
    eq = np.cumprod(1.0 + paths, axis=1)
    ret = eq[:, -1] - 1.0
    dd = (eq / np.maximum.accumulate(eq, axis=1) - 1.0).min(axis=1)
    return {"n_bars": int(n), "block": int(block),
            "ret_p05": round(float(np.percentile(ret, 5)), 4),
            "ret_p50": round(float(np.percentile(ret, 50)), 4),
            "maxdd_p95": round(float(np.percentile(dd, 5)), 4)}


# ---------------------------------------------------------------------------
# 3) deflated Sharpe (selection-bias correction)
# ---------------------------------------------------------------------------
def deflated_sharpe(pnl: np.ndarray, n_candidates: int) -> dict:
    from scipy import stats as ss
    pnl = np.asarray(pnl, dtype=np.float64)
    n = len(pnl)
    if n < 10 or pnl.std() == 0:
        return {"error": "too few trades"}
    sr = float(pnl.mean() / pnl.std(ddof=1))          # per-trade Sharpe
    g3 = float(ss.skew(pnl))
    g4 = float(ss.kurtosis(pnl, fisher=False))
    # variance of the SR estimator (proxy for cross-trial dispersion)
    v_sr = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2) / max(n - 1, 1)
    v_sr = max(v_sr, 1e-12)
    em = 0.5772156649015329
    N = max(int(n_candidates), 2)
    sr0 = np.sqrt(v_sr) * ((1 - em) * ss.norm.ppf(1 - 1.0 / N)
                           + em * ss.norm.ppf(1 - 1.0 / (N * np.e)))
    denom = np.sqrt(max(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2, 1e-12))
    dsr = float(ss.norm.cdf((sr - sr0) * np.sqrt(max(n - 1, 1)) / denom))
    return {"sr_per_trade": round(sr, 4), "sr0_best_of_n": round(float(sr0), 4),
            "n_trades": int(n), "n_candidates": int(N), "dsr": round(dsr, 4),
            "passed": bool(dsr >= THRESHOLDS["dsr"])}


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------
def stress_report(strategy_key: str, params: dict, pair: str, tf: str,
                  df: pd.DataFrame, results_dir, n_candidates: int,
                  cost_model: str | None = None) -> dict:
    """Run all three audits for one combo. ``df`` must carry .attrs context."""
    from pathlib import Path
    results_dir = Path(results_dir)
    tag = f"{strategy_key}_{pair}_{tf}"

    plateau = plateau_test(strategy_key, params, df, pair)

    # trade list: ONLY the persisted walk-forward OOS trades are honest
    # evidence. The full-sample ML blotter is shown for context but cannot
    # produce a pass — the ML filter was fit on those very trades.
    trades_src, tr, optimistic = None, None, False
    p_wf = results_dir / "trades_wf" / f"{tag}.parquet"
    p_full = results_dir / "trades" / f"{tag}.parquet"
    if p_wf.exists():
        t = pd.read_parquet(p_wf)
        t = t[t["variant"] == "ml"] if "variant" in t else t
        if len(t) >= 10:
            trades_src, tr = "walk-forward OOS (ml)", t
    if tr is None and p_full.exists():
        t = pd.read_parquet(p_full)
        if len(t) >= 10:
            trades_src, tr, optimistic = "full-sample ML blotter (CIRCULAR — cannot pass)", t, True
    mc_t = (mc_trades(tr["pnl"].to_numpy(), optimistic=optimistic) if tr is not None
            else {"error": "no trade list stored", "passed": None})
    mc_t["source"] = trades_src

    p_eq = results_dir / "equity_wf" / f"{tag}.parquet"
    if p_eq.exists():
        eq = pd.read_parquet(p_eq)
        mc_e = mc_equity(eq["wf_ml"]) if "wf_ml" in eq else {"error": "no wf_ml curve"}
    else:
        mc_e = {"error": "no walk-forward equity stored"}

    if tr is not None and not optimistic:
        dsr = deflated_sharpe(tr["pnl"].to_numpy(), n_candidates)
    else:
        dsr = {"error": "needs the walk-forward trade list (re-run this combo "
                        "to persist it)", "passed": None}

    if cost_model == "spread_aware_v2":
        # the engine already charged the recorded per-bar spread (with the
        # flat model as a floor) — the reported PF IS the real-spread PF
        spr = {"passed": True,
               "note": "engine used per-bar real spreads for this result"}
    elif tr is not None and not optimistic:
        try:
            spr = spread_reality(tr, pair)
        except Exception as _e:  # noqa: BLE001
            spr = {"passed": None, "error": f"spread audit failed: {_e}"}
    else:
        spr = {"passed": None, "error": "needs the walk-forward trade list"}

    checks = {"plateau": plateau.get("passed"),
              "monte_carlo": mc_t.get("passed"),
              "deflated_sharpe": dsr.get("passed"),
              "spread_reality": spr.get("passed")}
    n_pass = sum(1 for v in checks.values() if v is True)
    n_fail = sum(1 for v in checks.values() if v is False)
    # MC/DSR are core: without them the audit is inconclusive. The spread
    # audit only applies where per-bar spread data exists (mt5 symbols) —
    # unavailable there means "not applicable", never a downgrade.
    core_missing = (checks["monte_carlo"] is None
                    or checks["deflated_sharpe"] is None)
    if n_fail == 0 and not core_missing:
        verdict = "pass"
    elif n_fail == 0:
        verdict = "inconclusive"
    elif n_fail == 1:
        verdict = "caution"
    else:
        verdict = "fail"
    reasons = []
    if checks["spread_reality"] is False:
        reasons.append(
            f"edge does not survive REAL spreads: PF {spr.get('pf_model')} -> "
            f"{spr.get('pf_real')} when trades pay the recorded spread at their "
            f"own entry times ({spr.get('frac_entries_blown_spread', 0):.0%} of "
            f"entries at >3x median spread, mostly at hours "
            f"{spr.get('blown_entry_hours')} server)")
    if checks["plateau"] is False:
        reasons.append(f"parameter peak is fragile (neighbour ratio "
                       f"{plateau.get('ratio')}, {plateau.get('frac_gt1', 0):.0%} "
                       f"of neighbours profitable)")
    if checks["monte_carlo"] is False:
        reasons.append(f"bootstrap 5th-pct PF {mc_t.get('pf_p05')} < "
                       f"{THRESHOLDS['mc_pf_p05']} ({mc_t.get('source')})")
    if checks["deflated_sharpe"] is False:
        reasons.append(f"deflated Sharpe prob {dsr.get('dsr')} < "
                       f"{THRESHOLDS['dsr']} after {dsr.get('n_candidates')} candidates")
    if verdict == "inconclusive":
        reasons.append("walk-forward trade list not stored (result predates the "
                       "stress upgrade) — Monte Carlo / deflated-Sharpe audits "
                       "need a re-run of this combo")
    n_applicable = sum(1 for v in checks.values() if v is not None)
    return {"tag": tag, "plateau": plateau, "mc_trades": mc_t, "mc_equity": mc_e,
            "deflated": dsr, "spread": spr, "checks": checks,
            "overall": {"verdict": verdict, "n_pass": n_pass,
                        "n_applicable": n_applicable, "reasons": reasons},
            "thresholds": THRESHOLDS}
