"""Brute-force strategy hunter.

One command that:
  1. scores every existing (strategy, pair, timeframe) walk-forward result for
     ROBUSTNESS (see optimize/robustness.py);
  2. on the most promising markets — or wherever you point it — breeds
     COMPOSITES from the top singles (confluence pairs that must agree +
     regime-gated variants using ADX / EMA-trend / volatility gates) and runs
     each one through the exact same Optuna -> LightGBM -> anchored
     walk-forward pipeline as the singles;
  3. keeps a live, atomically-written report in results/search_report.json
     (rendered by the dashboard's "Strategy Hunter" tab) while full results
     stream into results/summary.json like any other combo.

Usage:
  python src/search.py                          # auto-pick the 2 best markets
  python src/search.py --markets XAUUSD:1h GBPJPY:1h --top 6 --trials 60
  python src/search.py --n-markets 3 --max-combos 30
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent))

# --dataset must land in the env before config (and everything importing it).
if "--dataset" in sys.argv:
    os.environ["QR_DATASET"] = sys.argv[sys.argv.index("--dataset") + 1]

from config import RESULTS_DIR  # noqa: E402
import strategies.library  # noqa: E402,F401  (registers the 15 singles)
from strategies.composite import make_composite, FILTER_KEYS  # noqa: E402
from optimize.robustness import score_all, best_per_combo, ROBUST_BAR  # noqa: E402
import pipeline  # noqa: E402

REPORT_PATH = RESULTS_DIR / "search_report.json"
RANK_COLS = ["score", "raw_score", "wf_pf"]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _load_summary() -> list:
    p = RESULTS_DIR / "summary.json"
    return json.load(open(p)) if p.exists() else []


def _records(df, n=None):
    """JSON-safe records from a scores DataFrame."""
    d = df.drop(columns=["fold_returns"], errors="ignore")
    if n:
        d = d.head(n)
    return json.loads(d.to_json(orient="records"))


def _find_entry(summary, strategy, pair, tf):
    for e in summary:
        if (e["strategy"], e["pair"], e["timeframe"]) == (strategy, pair, tf):
            return e
    return None


def _champion_block(rowd: dict, summary: list) -> dict:
    e = _find_entry(summary, rowd["strategy"], rowd["pair"], rowd["timeframe"])
    if e is None:
        return rowd
    wf = e.get("walkforward") or {}
    return {**rowd, "params": e.get("best_params", {}),
            "wf_oos_start": wf.get("oos_start", ""),
            "n_folds": wf.get("n_folds", 0)}


def hunt(markets=None, n_markets=2, top=6, trials=60, folds=4,
         bar=ROBUST_BAR, max_combos=40):
    t0 = time.time()
    summary = _load_summary()
    if not summary:
        print("No results/summary.json yet — run `python src/pipeline.py` first.")
        return

    scores = score_all(summary)
    best = best_per_combo(scores)
    singles = best[best["type"] == "single"]

    rep = {"generated": _now(), "status": "running", "bar": bar,
           "top_singles": top, "trials": trials, "folds": folds,
           "markets": [], "log": [],
           "stage1_top": _records(singles.sort_values(RANK_COLS, ascending=False), 40),
           "stage2_top": []}

    def log(msg):
        print(msg, flush=True)
        rep["log"].append(f"[{_now()}] {msg}")
        rep["generated"] = _now()
        pipeline._atomic_write_json(REPORT_PATH, rep)

    top1 = singles.sort_values(RANK_COLS, ascending=False).iloc[0]
    log(f"Stage 1: scored {len(singles)} single-strategy results. "
        f"Best: {top1['name']} / {top1['pair']} {top1['timeframe']} "
        f"({top1['variant']}) robustness {top1['score']:.0f}/100 "
        f"({'clears' if top1['score'] >= bar else 'below'} the bar of {bar:.0f}).")

    # ---- choose markets to breed on ----
    if markets:
        mkts = []
        for m in markets:
            pair, _, tf = m.partition(":")
            mkts.append((pair.upper(), tf or "1h"))
    else:
        mkts, seen = [], set()
        for _, r in singles.sort_values(RANK_COLS, ascending=False).iterrows():
            mk = (r["pair"], r["timeframe"])
            if mk not in seen:
                seen.add(mk)
                mkts.append(mk)
            if len(mkts) >= n_markets:
                break
    rep["markets"] = [f"{p}:{t}" for p, t in mkts]
    log(f"Stage 2 markets: {', '.join(rep['markets'])} "
        f"(top {top} singles each -> confluence pairs + {len(FILTER_KEYS)} regime gates).")

    for pair, tf in mkts:
        mk = singles[(singles["pair"] == pair) & (singles["timeframe"] == tf)]
        if mk.empty:
            log(f"{pair} {tf}: no single results — skipping.")
            continue
        mk = mk.sort_values(RANK_COLS, ascending=False)
        if mk.iloc[0]["score"] >= bar:
            log(f"{pair} {tf}: {mk.iloc[0]['name']} is already robust "
                f"({mk.iloc[0]['score']:.0f} >= {bar:.0f}) — breeding anyway to look for better.")
        top_keys = mk.head(top)["strategy"].tolist()

        combo_keys = [make_composite(a, b, "mix")
                      for a, b in itertools.combinations(top_keys, 2)]
        combo_keys += [make_composite(k, f, "flt")
                       for k in top_keys for f in FILTER_KEYS]
        done = {(r["strategy"], r["pair"], r["timeframe"]) for r in summary}
        todo = [k for k in combo_keys if (k, pair, tf) not in done][:max_combos]
        log(f"{pair} {tf}: breeding {len(todo)} composites "
            f"({len(list(itertools.combinations(top_keys, 2)))} confluence + "
            f"{len(top_keys) * len(FILTER_KEYS)} gated, minus already done).")

        if todo:
            pipeline.run(pairs=[pair], timeframes=[tf], strategy_keys=todo,
                         n_trials=trials, n_folds=folds, resume=True)

        summary = _load_summary()
        scores = score_all(summary)
        best = best_per_combo(scores)
        comps = best[best["type"] != "single"]
        rep["stage2_top"] = _records(comps.sort_values(RANK_COLS, ascending=False), 40)
        here = best[(best["pair"] == pair) & (best["timeframe"] == tf)] \
            .sort_values(RANK_COLS, ascending=False)
        b = here.iloc[0]
        log(f"{pair} {tf}: best after breeding -> {b['name']} ({b['variant']}) "
            f"robustness {b['score']:.0f}, WF-OOS PF {b['wf_pf']:.2f}, "
            f"{b['tpw']:.1f} trades/wk.")

    # ---- champions ----
    ranked = best.sort_values(RANK_COLS, ascending=False)
    champ = ranked.iloc[0].to_dict()
    rules = scores[scores["variant"] == "param"].sort_values(RANK_COLS, ascending=False)
    champ_rules = rules.iloc[0].to_dict()
    for c in (champ, champ_rules):
        c.pop("fold_returns", None)
    rep["champion"] = _champion_block(champ, summary)
    rep["champion_rules"] = _champion_block(champ_rules, summary)
    rep["status"] = "done"
    rep["elapsed_s"] = round(time.time() - t0, 1)
    log(f"DONE in {rep['elapsed_s']:.0f}s. Champion: {champ['name']} / "
        f"{champ['pair']} {champ['timeframe']} ({champ['variant']}) "
        f"robustness {champ['score']:.0f}/100. "
        f"Best followable (rules-only): {champ_rules['name']} / {champ_rules['pair']} "
        f"{champ_rules['timeframe']} robustness {champ_rules['score']:.0f}/100.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Brute-force strategy hunter")
    ap.add_argument("--dataset", choices=["mt5"],
                    default=os.environ.get("QR_DATASET", "mt5"),
                    help="which dataset's results to hunt on (already applied above)")
    ap.add_argument("--markets", nargs="*", default=None,
                    help="markets like XAUUSD:1h (default: auto-pick best)")
    ap.add_argument("--n-markets", type=int, default=2,
                    help="how many markets to auto-pick")
    ap.add_argument("--top", type=int, default=6,
                    help="top singles per market to breed from")
    ap.add_argument("--trials", type=int, default=60,
                    help="Optuna trials per composite (and per WF fold)")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--bar", type=float, default=ROBUST_BAR)
    ap.add_argument("--max-combos", type=int, default=40,
                    help="cap on new composites per market")
    a = ap.parse_args()
    hunt(a.markets, a.n_markets, a.top, a.trials, a.folds, a.bar, a.max_combos)
