"""Precompute an OVERALL Stress-Lab ranking of every contender combo (ML app).

The Stress Lab (plateau + Monte Carlo + deflated Sharpe + spread reality) is too
heavy to run live for thousands of combos, so this batch-audits the contenders
and writes a ranked cache the dashboard's "Stress Ranking" tab reads:

    <results_dir>/stress_ranking.json

Contender bar admits strong profit-factor OR strong-Sharpe combos (so the
Sharpe-oriented ML strategies qualify), with >=2y history, >=MIN_TRADES_PER_WEEK,
>=30 OOS trades. Each row carries a 0-100 stress score (deflated-Sharpe weighted
highest) plus the raw audit outcomes, ranked verdict-tier first then score.

Run:  python src/stress_rank.py --dir results_mt5_sharpe
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QR_DATASET", "mt5")
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from config import MT5_ELIGIBLE_PAIRS, MIN_TRADES_PER_WEEK, processed_dir_for  # noqa: E402
import strategies.library  # noqa: E402,F401
from optimize.stress import mc_trades, deflated_sharpe, spread_reality  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402

ELIGIBLE = set(MT5_ELIGIBLE_PAIRS)
PROCESSED_DIR = processed_dir_for("mt5")
RANK_MIN_PF = 1.3         # contender bar (profit factor) ...
RANK_MIN_SHARPE = 0.8     # ... OR strong Sharpe (admits ML strategies)
MIN_OOS_TRADES = 30
MIN_SPAN_Y = 2.0
CAP = 300
_VERDICT_RANK = {"pass": 3, "caution": 2, "inconclusive": 1, "fail": 0, "error": -1}


def _span_y(e):
    try:
        return (datetime.fromisoformat(str(e["end"]))
                - datetime.fromisoformat(str(e["start"]))).days / 365.25
    except Exception:  # noqa: BLE001
        return 0.0


def _wf(e):
    return (e.get("walkforward") or {}).get("wf_param_oos") or {}


def _clip01(x):
    return max(0.0, min(1.0, float(x)))


def _score_fast(dsr, mc, spr_pass, spr) -> float:
    """0-100 blend of the three CHEAP audits (plateau omitted — it's the only
    one that re-runs the strategy). Deflated Sharpe weighted highest."""
    d = dsr.get("dsr")
    c_dsr = _clip01(d) if isinstance(d, (int, float)) else 0.0
    mcp = mc.get("pf_p05")
    c_mc = _clip01(mcp - 1.0) if isinstance(mcp, (int, float)) else 0.0
    if spr_pass is None or spr_pass is True:
        c_spr = 1.0
    else:
        ret = spr.get("edge_retention")
        c_spr = _clip01(ret) if isinstance(ret, (int, float)) else 0.0
    return round(100.0 * (0.55 * c_dsr + 0.25 * c_mc + 0.20 * c_spr), 1)


def _score(rep) -> float:
    ch = rep.get("checks", {})
    dsr = rep.get("deflated", {}).get("dsr")
    plat = rep.get("plateau", {}).get("ratio")
    mc = rep.get("mc_trades", {}).get("pf_p05")
    c_dsr = _clip01(dsr) if isinstance(dsr, (int, float)) else 0.0
    c_plat = _clip01(plat) if isinstance(plat, (int, float)) else 0.0
    c_mc = _clip01((mc - 1.0)) if isinstance(mc, (int, float)) else 0.0
    sr = ch.get("spread_reality")
    if sr is None or sr is True:
        c_spr = 1.0
    else:
        ret = rep.get("spread", {}).get("edge_retention")
        c_spr = _clip01(ret) if isinstance(ret, (int, float)) else 0.0
    return round(100.0 * (0.40 * c_dsr + 0.25 * c_plat + 0.20 * c_mc + 0.15 * c_spr), 1)


def rank_dir(results_dir: Path) -> None:
    summ = results_dir / "summary.json"
    if not summ.exists():
        print(f"{results_dir}: no summary.json, skipping")
        return
    data = json.load(open(summ))
    cands = []
    for e in data:
        if ELIGIBLE and e["pair"] not in ELIGIBLE:
            continue
        if _span_y(e) < MIN_SPAN_Y:
            continue
        if e["strategy"] in ("ml_direction", "ml_triple"):
            continue   # plateau test re-trains the model per param perturbation —
                       # minutes per contender; too slow for the batch ranker.
        m = _wf(e)
        pf = float(m.get("profit_factor") or 0)
        sh = float(m.get("sharpe") or -9)
        tpw = float(m.get("trades_per_week") or 0)
        nt = int(m.get("num_trades") or 0)
        strong = pf >= RANK_MIN_PF or sh >= RANK_MIN_SHARPE
        if strong and tpw >= MIN_TRADES_PER_WEEK and nt >= MIN_OOS_TRADES:
            cands.append((sh, pf, e))
    cands.sort(key=lambda x: -x[0])            # by Sharpe (this app's objective)
    cands = cands[:CAP]
    print(f"{results_dir.name}: {len(cands)} contenders to audit "
          f"(PF>={RANK_MIN_PF} or Sharpe>={RANK_MIN_SHARPE}, "
          f"tpw>={MIN_TRADES_PER_WEEK}, >={MIN_OOS_TRADES} trades)")

    n_cand = 2 * max(len(data), 1)
    tw_dir = results_dir / "trades_wf"
    rows = []
    t0 = time.time()
    for i, (sh, pf, e) in enumerate(cands, 1):
        m = _wf(e)
        tag = f"{e['strategy']}_{e['pair']}_{e['timeframe']}"
        base = {"strategy": e["strategy"], "name": e.get("strategy_name", e["strategy"]),
                "pair": e["pair"], "timeframe": e["timeframe"],
                "pf": round(pf, 3), "sharpe": round(float(m.get("sharpe") or 0), 3),
                "tpw": round(float(m.get("trades_per_week") or 0), 2),
                "n_trades": int(m.get("num_trades") or 0), "plateau_ratio": None}
        try:
            tr = pd.read_parquet(tw_dir / f"{tag}.parquet")   # stored WF OOS trades
            pnl = tr["pnl"].to_numpy()
            mc = mc_trades(pnl)
            dsr = deflated_sharpe(pnl, n_cand)
            spr = spread_reality(tr, e["pair"])
            checks = {"monte_carlo": mc.get("passed"),
                      "deflated_sharpe": dsr.get("passed"),
                      "spread_reality": spr.get("passed")}
            napp = sum(1 for v in checks.values() if v is not None)
            npass = sum(1 for v in checks.values() if v is True)
            if napp and npass == napp:
                verdict = "pass"
            elif checks["monte_carlo"] and checks.get("spread_reality") is not False:
                verdict = "caution"
            else:
                verdict = "fail"
            rows.append({**base, "verdict": verdict, "n_pass": npass,
                         "n_applicable": napp, "dsr": dsr.get("dsr"),
                         "mc_p05": mc.get("pf_p05"),
                         "score": _score_fast(dsr, mc, checks["spread_reality"], spr)})
        except Exception as ex:  # noqa: BLE001
            rows.append({**base, "verdict": "error", "score": 0.0,
                         "n_pass": 0, "n_applicable": 0, "reason": str(ex)[:80]})
        if i % 40 == 0:
            print(f"  {i}/{len(cands)}  ({time.time()-t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: (-_VERDICT_RANK.get(r.get("verdict"), -2), -r.get("score", 0)))
    out = {"generated": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
           "summary_mtime": os.path.getmtime(summ),
           "min_pf": RANK_MIN_PF, "min_sharpe": RANK_MIN_SHARPE,
           "min_tpw": MIN_TRADES_PER_WEEK, "n_ranked": len(rows), "rows": rows}
    pipeline._atomic_write_json(results_dir / "stress_ranking.json", out)
    npass = sum(1 for r in rows if r.get("verdict") == "pass")
    ncau = sum(1 for r in rows if r.get("verdict") == "caution")
    print(f"{results_dir.name}: ranked {len(rows)} -> {npass} pass, {ncau} caution "
          f"in {time.time()-t0:.0f}s -> stress_ranking.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="single results dir (default: both)")
    a = ap.parse_args()
    dirs = [ROOT / a.dir] if a.dir else [ROOT / "results_mt5", ROOT / "results_mt5_sharpe"]
    for d in dirs:
        rank_dir(d)
