"""Autonomous robustness campaign on the MT5 dataset.

Goal (set by the user): find at least one candidate whose **walk-forward
out-of-sample · ML-filter** result clears

    profit factor >= 1.8   AND   trades/week >= 3   AND   >= 30 OOS trades

The campaign runs staged searches — intraday single-strategy sweeps on the
most liquid/trending markets, hunter breeding rounds (confluence composites +
regime gates), 5-minute refinement, then widening — checking after every
market whether the target has been met, and stops as soon as it has.

Everything goes through the standard resume-aware pipeline, so results stream
into results_mt5/ (and the dashboard) live, and the campaign is restartable.
A status report is kept in results_mt5/campaign_report.json.

Run (single mt5 writer — never alongside another pipeline/search on mt5):
    python src/campaign.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["QR_DATASET"] = "mt5"           # before any project import
sys.path.append(str(Path(__file__).resolve().parent))

from config import (RESULTS_DIR, PROCESSED_DIR, MT5_ELIGIBLE_PAIRS,  # noqa: E402
                    load_mt5_manifest)
import strategies.library  # noqa: E402,F401
import pipeline  # noqa: E402
import search  # noqa: E402
from optimize.stress import stress_report  # noqa: E402

# Symbols with short/incomplete history (below the bar-count/span floor in
# config) are excluded from sweeps AND from the objective: their results never
# count as hits or leaderboard entries.
ELIGIBLE = set(MT5_ELIGIBLE_PAIRS)
_MANIFEST_SYMS = set(load_mt5_manifest().get("symbols", {}))

TARGET_PF = 1.8
TARGET_TPW = 3.0
MIN_OOS_TRADES = 30
# a hit only *stops* the hunt when its market has enough history to mean
# something — short feeds (e.g. the 1-year gold duplicates) can clear 1.8 on
# a single hot regime; those are recorded but the search continues
MIN_SPAN_YEARS = 2.0
REPORT = RESULTS_DIR / "campaign_report.json"

# priority markets: long history and/or 24/7 sessions (frequency comes easy),
# strong intraday movement; duplicates & thin feeds excluded
CORE = [p for p in ["XAUUSD", "BTCUSD", "VOL75", "VOL100S", "XAGUSD",
                    "EURUSD", "GBPUSD", "USDJPY", "GBPJPY"] if p in ELIGIBLE]
WIDE = [p for p in ["AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "EURJPY",
                    "EURAUD", "EURGBP", "EURCHF", "XAUEUR", "ESP35"]
        if p in ELIGIBLE]


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _summary():
    p = RESULTS_DIR / "summary.json"
    try:
        return json.load(open(p)) if p.exists() else []
    except ValueError:
        return []


def _wfml(e):
    return (e.get("walkforward") or {}).get("wf_ml_oos") or {}


def _qualifies(m):
    return (float(m.get("profit_factor") or 0) >= TARGET_PF
            and float(m.get("trades_per_week") or 0) >= TARGET_TPW
            and int(m.get("num_trades") or 0) >= MIN_OOS_TRADES)


def _span_years(e) -> float:
    try:
        t0 = datetime.fromisoformat(str(e.get("start", "")))
        t1 = datetime.fromisoformat(str(e.get("end", "")))
        return (t1 - t0).days / 365.25
    except ValueError:
        return 0.0


def find_hits(summary, strict=False):
    hits = []
    for e in summary:
        if ELIGIBLE and e["pair"] not in ELIGIBLE:
            continue                     # short-history symbol: never counts
        m = _wfml(e)
        span = _span_years(e)
        if _qualifies(m) and (span >= MIN_SPAN_YEARS or not strict):
            hits.append({"strategy": e["strategy"], "name": e.get("strategy_name"),
                         "pair": e["pair"], "timeframe": e["timeframe"],
                         "wf_ml_oos_pf": round(float(m["profit_factor"]), 3),
                         "tpw": round(float(m["trades_per_week"]), 2),
                         "oos_trades": int(m["num_trades"]),
                         "history_years": round(span, 1)})
    return sorted(hits, key=lambda h: -h["wf_ml_oos_pf"])


def leaderboard(summary, n=10):
    rows = []
    for e in summary:
        if ELIGIBLE and e["pair"] not in ELIGIBLE:
            continue
        m = _wfml(e)
        if float(m.get("trades_per_week") or 0) >= TARGET_TPW \
                and int(m.get("num_trades") or 0) >= MIN_OOS_TRADES:
            rows.append({"strategy": e["strategy"], "pair": e["pair"],
                         "timeframe": e["timeframe"],
                         "wf_ml_oos_pf": round(float(m.get("profit_factor") or 0), 3),
                         "tpw": round(float(m.get("trades_per_week") or 0), 2)})
    return sorted(rows, key=lambda r: -r["wf_ml_oos_pf"])[:n]


class Campaign:
    def __init__(self):
        self.log = []
        self.stage = "starting"
        self.t0 = time.time()
        self._stress: dict = {}      # tag -> stress report (memoised)
        self._reran: set = set()     # tags re-run to persist WF trades
        self._logged: set = set()    # tags whose audit failure was logged
        self._verified: dict = {}    # tag -> hit that passed ALL audits

    def _stress_hit(self, hit, summary):
        """Overfitting audit for a qualifying hit (plateau/MC/deflated-SR)."""
        tag = f"{hit['strategy']}_{hit['pair']}_{hit['timeframe']}"
        if tag in self._stress:
            return self._stress[tag]
        entry = next((e for e in summary
                      if (e["strategy"], e["pair"], e["timeframe"])
                      == (hit["strategy"], hit["pair"], hit["timeframe"])), None)
        try:
            import pandas as pd
            df = pd.read_parquet(PROCESSED_DIR / f"{hit['pair']}_{hit['timeframe']}.parquet")
            df.attrs.update({"pair": hit["pair"], "timeframe": hit["timeframe"],
                             "processed_dir": str(PROCESSED_DIR)})
            rep = stress_report(hit["strategy"], entry["best_params"], hit["pair"],
                                hit["timeframe"], df, RESULTS_DIR,
                                n_candidates=2 * max(len(summary), 1),
                                cost_model=entry.get("cost_model"))
        except Exception as e:  # noqa: BLE001
            rep = {"overall": {"verdict": "error", "reasons": [str(e)]}}
        self._stress[tag] = rep
        return rep

    def say(self, msg):
        line = f"[{_now()}] {msg}"
        print(line, flush=True)
        self.log.append(line)
        self.report()

    def report(self, status="running"):
        summary = _summary()
        strict = find_hits(summary, strict=True)
        pipeline._atomic_write_json(REPORT, {
            "generated": _now(), "status": status, "stage": self.stage,
            "elapsed_s": round(time.time() - self.t0, 0),
            "target": {"wf_ml_oos_pf": TARGET_PF, "trades_per_week": TARGET_TPW,
                       "min_oos_trades": MIN_OOS_TRADES,
                       "stop_requires_history_years": MIN_SPAN_YEARS},
            "combos_done": len(summary),
            "objective_met": bool(self._verified),
            "hits_verified": list(self._verified.values()),
            "eligible_pairs": sorted(ELIGIBLE),
            "excluded_pairs": sorted({e["pair"] for e in summary}
                                     - ELIGIBLE) if ELIGIBLE else [],
            "hits_strict": strict,
            "hits_all": find_hits(summary),
            "stress": {t: {"verdict": r.get("overall", {}).get("verdict"),
                           "reasons": r.get("overall", {}).get("reasons", [])}
                       for t, r in self._stress.items()},
            "leaderboard": leaderboard(summary), "log": self.log[-60:]})
        return strict

    def _rerun_combo(self, hit, trials=50, why="to persist WF trades for the audit"):
        """Drop and re-run one combo (fresh WF trade list, and/or a deeper
        Optuna budget in the polish stage)."""
        key = (hit["strategy"], hit["pair"], hit["timeframe"])
        self.say(f"re-running {'_'.join(key)} ({trials} trials) {why}")
        summary = [e for e in _summary()
                   if (e["strategy"], e["pair"], e["timeframe"]) != key]
        pipeline._atomic_write_json(RESULTS_DIR / "summary.json", summary)
        pipeline.run(pairs=[hit["pair"]], timeframes=[hit["timeframe"]],
                     strategy_keys=[hit["strategy"]], n_trials=trials, resume=True)

    def check(self) -> bool:
        """Audit strict hits; VERIFIED winners are recorded but never stop the
        hunt — the user wants the search to continue past the objective so no
        better strategy is missed. Inconclusive audits (no stored WF trades)
        trigger one re-run."""
        found_new = False
        for _ in range(4):  # a few rerun-and-reaudit cycles per check
            hits = self.report()
            if not hits:
                return found_new
            summary = _summary()
            rerun = None
            for hit in hits:
                tag = f"{hit['strategy']}_{hit['pair']}_{hit['timeframe']}"
                rep = self._stress_hit(hit, summary)
                verdict = rep.get("overall", {}).get("verdict")
                if verdict == "pass":
                    if tag not in self._verified:
                        self._verified[tag] = hit
                        found_new = True
                        self.say(f"🏆 OBJECTIVE MET & STRESS-PASSED (#"
                                 f"{len(self._verified)}): {hit['strategy']} / "
                                 f"{hit['pair']} {hit['timeframe']} — WF-OOS·ML PF "
                                 f"{hit['wf_ml_oos_pf']} at {hit['tpw']} trades/wk "
                                 f"({hit['oos_trades']} OOS trades, "
                                 f"{hit['history_years']}y) — all audits clear. "
                                 f"Hunt continues for better.")
                    continue
                if verdict == "inconclusive" and tag not in self._reran:
                    rerun = (hit, tag)
                    break
                if tag not in self._logged:
                    why = "; ".join(rep.get("overall", {}).get("reasons", [])) or verdict
                    self.say(f"hit {tag} (PF {hit['wf_ml_oos_pf']}) did not pass "
                             f"the overfitting audit [{verdict}]: {why} — "
                             f"continuing hunt.")
                    self._logged.add(tag)
            if rerun is None:
                return found_new
            hit, tag = rerun
            self._reran.add(tag)
            self._stress.pop(tag, None)   # re-audit against the fresh result
            try:
                self._rerun_combo(hit)
            except Exception as e:  # noqa: BLE001
                self.say(f"re-run of {tag} failed: {e}")
        return found_new

    def sweep(self, name, pairs, tfs, trials):
        """Per-market single-strategy sweeps with a target check after each."""
        self.stage = name
        for tf in tfs:
            for pair in pairs:
                self.say(f"{name}: {pair} {tf} (all strategies, {trials} trials)")
                try:
                    pipeline.run(pairs=[pair], timeframes=[tf],
                                 n_trials=trials, resume=True)
                except Exception as e:  # noqa: BLE001
                    self.say(f"  {pair} {tf} sweep error: {e}")
                self.check()   # records verified winners; never aborts the sweep
        return False

    def breed(self, name, n_markets, top, trials, max_combos):
        """Hunter round: breed composites on the best current markets."""
        self.stage = name
        summary = _summary()
        board = leaderboard(summary, n=200)
        markets, seen = [], set()
        for r in board:
            mk = f"{r['pair']}:{r['timeframe']}"
            if mk not in seen:
                seen.add(mk)
                markets.append(mk)
            if len(markets) >= n_markets:
                break
        if not markets:
            self.say(f"{name}: nothing qualifies for breeding yet — skipping")
            return False
        self.say(f"{name}: breeding on {', '.join(markets)}")
        try:
            search.hunt(markets=markets, top=top, trials=trials,
                        folds=4, max_combos=max_combos)
        except Exception as e:  # noqa: BLE001
            self.say(f"{name} error: {e}")
        self.check()
        return False

    def polish(self, name, n_top, trials):
        """Re-optimise the current leaderboard's best combos with a much
        deeper Optuna budget (fresh WF trade lists come along for free)."""
        self.stage = name
        board = leaderboard(_summary(), n_top)
        self.say(f"{name}: deep re-optimisation of {len(board)} leaders")
        for r in board:
            tag = f"{r['strategy']}_{r['pair']}_{r['timeframe']}"
            try:
                self._rerun_combo(r, trials=trials, why="for a deeper search")
            except Exception as e:  # noqa: BLE001
                self.say(f"  {tag} polish error: {e}")
                continue
            self._stress.pop(tag, None)   # audit the fresh result, not a stale memo
            self._reran.add(tag)
            self.check()
        return False

    def _top_markets(self, n):
        """Best current markets (pair:tf), eligible only, by WF-OOS·ML PF."""
        seen, out = set(), []
        for r in leaderboard(_summary(), 400):
            mk = (r["pair"], r["timeframe"])
            if mk not in seen:
                seen.add(mk)
                out.append(mk)
            if len(out) >= n:
                break
        return out

    def run(self):
        self.say(f"Campaign start — target: WF-OOS·ML PF>={TARGET_PF}, "
                 f"tpw>={TARGET_TPW}, OOS trades>={MIN_OOS_TRADES} — on "
                 f"{len(ELIGIBLE)} eligible symbols (short-history feeds "
                 f"excluded: {sorted(set(_MANIFEST_SYMS) - ELIGIBLE) or 'none'})")
        self.check()
        # every stage runs to completion — verified winners are recorded along
        # the way (report.hits_verified) and never cut the search short
        steps = [
            lambda: self.sweep("S1 core singles 30m/4h", CORE, ["30m", "4h"], 40),
            lambda: self.sweep("S2 core singles 1h", CORE, ["1h"], 40),
            lambda: self.breed("S3 hunter on best markets", 4, 6, 60, 40),
            lambda: self.sweep("S4 core singles 15m", CORE, ["15m"], 40),
            lambda: self.breed("S5 hunter round 2", 5, 8, 60, 50),
            lambda: self.sweep("S6 top symbols 5m", CORE[:4], ["5m"], 30),
            lambda: self.sweep("S7 widen 30m/15m/1h", WIDE, ["30m", "15m", "1h"], 40),
            lambda: self.breed("S8 hunter", 6, 8, 80, 60),
            lambda: self.sweep("S9 wide 4h", WIDE, ["4h"], 40),
            lambda: self.sweep("S10 daily (core+wide)", CORE + WIDE, ["1d"], 40),
            lambda: self.sweep("S11 5m on more markets",
                               list(dict.fromkeys(p for p, _ in self._top_markets(8))),
                               ["5m"], 30),
            # --- backfill stages: previous runs had gaps in 5m and 1m ---
            # S12 fills 5m across every eligible symbol (the campaign's earlier
            # 5m stages only covered a subset).  S13 does the same for 1m with
            # a smaller trial budget — 1m bars are ~12x the compute of 1h and
            # per-bar spread costs compound, so we accept a coarser Optuna
            # search in exchange for actually finishing inside a reasonable
            # wall-clock window.
            lambda: self.sweep("S12 5m on all eligible",
                               sorted(ELIGIBLE), ["5m"], 30),
            lambda: self.sweep("S13 1m on all eligible",
                               sorted(ELIGIBLE), ["1m"], 20),
            lambda: self.breed("S14 deep hunter", 6, 8, 80, 60),
            lambda: self.polish("S15 polish leaders (120 trials)", 20, 120),
            lambda: self.breed("S16 final deep hunter", 8, 10, 100, 80),
        ]
        for step in steps:
            step()
        self.stage = "complete"
        n_win = len(self._verified)
        board = leaderboard(_summary(), 5)
        best = board[0] if board else {}
        self.say(f"Campaign COMPLETE: all stages finished. {n_win} verified "
                 f"winner(s) met the objective AND passed every audit"
                 + (f": {list(self._verified)}" if n_win else
                    f". Best qualifying: {best}.")
                 + " See hits_verified / leaderboard in the report.")
        self.report(status="complete")


if __name__ == "__main__":
    Campaign().run()
