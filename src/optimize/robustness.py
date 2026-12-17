"""Robustness scoring for walk-forward results — "how much should you trust this?"

score = 100 x weighted blend of four 0..1 components, hard-gated to 0 when the
result is untradeable or statistically meaningless:

  pf           how far the stitched walk-forward OOS profit factor sits above
               break-even (PF 1.0 -> 0, PF >= 2.0 -> 1)            weight 0.35
  consistency  fraction of walk-forward folds with a positive
               out-of-sample return                                weight 0.25
  retention    how much of the (optimistic) full-sample profit factor
               survives out of sample: wf_pf / full_pf, capped 1   weight 0.20
  stability    1 - normalised dispersion of the re-optimised parameters
               across folds (a real edge keeps choosing similar
               parameters; an overfit one jumps around)            weight 0.20

Hard gates (any failure -> score 0; components still reported):
  trades/week >= MIN_TRADES_PER_WEEK · num OOS trades >= 30 · wf PF > 1

Both variants are scored: "param" (pure rules — followable by hand / EA) and
"ml" (rules + LightGBM entry filter).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

try:
    from ..config import RESULTS_DIR, MIN_TRADES_PER_WEEK
    from ..strategies.base import get_strategy
    from ..strategies import library  # noqa: F401  (registers strategies)
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import RESULTS_DIR, MIN_TRADES_PER_WEEK
    from strategies.base import get_strategy
    import strategies.library  # noqa: F401

WEIGHTS = {"pf": 0.35, "consistency": 0.25, "retention": 0.20, "stability": 0.20}
MIN_OOS_TRADES = 30
ROBUST_BAR = 70.0  # score at/above which we call a result "actually robust"


# Small on purpose: score_all touches each tag twice back-to-back (param + ml
# variant), so a handful of entries gives full reuse — a big cache pinned
# gigabytes of equity frames in RAM for the dashboard's lifetime.
@lru_cache(maxsize=8)
def _wf_equity(tag: str, results_dir: str | None = None):
    p = (Path(results_dir) if results_dir else RESULTS_DIR) / "equity_wf" / f"{tag}.parquet"
    if not p.exists():
        return None
    eq = pd.read_parquet(p)
    eq.index = pd.to_datetime(eq.index)
    return eq


def _consistency(tag: str, wf: dict, col: str, results_dir: str | None = None):
    """Fraction of walk-forward folds with a positive OOS return (+ the returns)."""
    eq = _wf_equity(tag, results_dir)
    if eq is None or col not in eq:
        return None, []
    rets = []
    for f in wf.get("folds", []):
        # NB: walkforward.py stores the fold's test-block START under "train_end".
        try:
            seg = eq[col].loc[pd.Timestamp(f["train_end"]):pd.Timestamp(f["test_end"])]
        except (KeyError, TypeError, ValueError):
            continue
        if len(seg) >= 2 and seg.iloc[0] > 0:
            rets.append(float(seg.iloc[-1] / seg.iloc[0] - 1.0))
    if not rets:
        return None, []
    return sum(r > 0 for r in rets) / len(rets), rets


def _stability(strategy_key: str, wf: dict):
    """1 - mean normalised dispersion of per-fold re-optimised parameters."""
    folds = [f for f in wf.get("folds", []) if f.get("params")]
    if len(folds) < 2:
        return None
    try:
        strat = get_strategy(strategy_key)
    except KeyError:
        return None
    disp = []
    for p in strat.params:
        vals = [f["params"].get(p.name) for f in folds]
        vals = [v for v in vals if v is not None]
        if len(vals) < 2:
            continue
        if p.kind == "categorical":
            disp.append((len(set(vals)) - 1) / max(len(vals) - 1, 1))
        else:
            rng = float(p.high) - float(p.low)
            if rng <= 0:
                continue
            # std relative to half the search range (uniform-random ~ 0.58)
            disp.append(min(float(np.std(vals)) / (rng / 2.0), 1.0))
    if not disp:
        return None
    return float(np.clip(1.0 - np.mean(disp), 0.0, 1.0))


def _strategy_type(key: str) -> str:
    if key.startswith("mix_"):
        return "confluence"
    if key.startswith("flt_"):
        return "regime-gated"
    return "single"


def score_entry(entry: dict, variant: str = "param",
                results_dir: str | None = None) -> dict:
    """Robustness record for one summary entry and one variant ("param"|"ml")."""
    key, pair, tf = entry["strategy"], entry["pair"], entry["timeframe"]
    tag = f"{key}_{pair}_{tf}"
    base = {
        "strategy": key, "name": entry.get("strategy_name", key),
        "category": entry.get("category", ""), "type": _strategy_type(key),
        "pair": pair, "timeframe": tf, "variant": variant,
    }
    wf = entry.get("walkforward") or {}
    mkey, fkey, col = (("wf_ml_oos", "ml_full", "wf_ml") if variant == "ml"
                       else ("wf_param_oos", "optimized_full", "wf_param"))
    if mkey not in wf:
        return {**base, "score": 0.0, "raw_score": 0.0, "wf_pf": np.nan,
                "tpw": np.nan, "num_trades": 0, "c_pf": np.nan,
                "c_consistency": np.nan, "c_retention": np.nan,
                "c_stability": np.nan, "fold_returns": [],
                "gates": "walk-forward failed"}

    m = wf[mkey]
    wf_pf = float(m.get("profit_factor") or 0.0)
    tpw = float(m.get("trades_per_week") or 0.0)
    nt = int(m.get("num_trades") or 0)

    comp = {"pf": float(np.clip(wf_pf - 1.0, 0.0, 1.0))}
    comp["consistency"], fold_rets = _consistency(tag, wf, col, results_dir)
    full_pf = float((entry.get(fkey) or {}).get("profit_factor") or 0.0)
    comp["retention"] = (None if full_pf <= 0
                         else float(np.clip(wf_pf / full_pf, 0.0, 1.0)))
    comp["stability"] = _stability(key, wf)

    avail = {k: v for k, v in comp.items() if v is not None}
    wsum = sum(WEIGHTS[k] for k in avail)
    raw = 100.0 * sum(WEIGHTS[k] * v for k, v in avail.items()) / wsum if wsum else 0.0

    reasons = []
    if tpw < MIN_TRADES_PER_WEEK:
        reasons.append(f"{tpw:.1f} trades/wk < {MIN_TRADES_PER_WEEK:.0f}")
    if nt < MIN_OOS_TRADES:
        reasons.append(f"only {nt} OOS trades")
    if wf_pf <= 1.0:
        reasons.append("OOS PF <= 1")

    return {**base,
            "score": 0.0 if reasons else round(raw, 1), "raw_score": round(raw, 1),
            "wf_pf": round(wf_pf, 3), "tpw": round(tpw, 2), "num_trades": nt,
            "c_pf": round(comp["pf"], 3),
            "c_consistency": np.nan if comp["consistency"] is None else round(comp["consistency"], 3),
            "c_retention": np.nan if comp["retention"] is None else round(comp["retention"], 3),
            "c_stability": np.nan if comp["stability"] is None else round(comp["stability"], 3),
            "fold_returns": [round(r, 4) for r in fold_rets],
            "gates": "PASS" if not reasons else " · ".join(reasons)}


def score_all(summary: list[dict], results_dir: str | None = None) -> pd.DataFrame:
    """Score every summary entry in both variants. One row per (entry, variant)."""
    rows = [score_entry(e, v, results_dir) for e in summary for v in ("param", "ml")]
    return pd.DataFrame(rows)


def best_per_combo(scores: pd.DataFrame) -> pd.DataFrame:
    """Keep each (strategy, pair, timeframe)'s better variant, ranked best-first."""
    if scores.empty:
        return scores
    s = scores.sort_values(["score", "raw_score", "wf_pf"], ascending=False)
    return s.drop_duplicates(["strategy", "pair", "timeframe"]).reset_index(drop=True)


if __name__ == "__main__":
    summary = json.load(open(RESULTS_DIR / "summary.json"))
    board = best_per_combo(score_all(summary))
    cols = ["name", "type", "pair", "timeframe", "variant", "score", "raw_score",
            "wf_pf", "tpw", "gates"]
    print(board[cols].head(25).to_string(index=False))
