"""24/7 strategy hunter for the ML app — runs forever, breeding and sweeping
singles + EVERY combination form through the full pipeline (Optuna + ML entry
filter + walk-forward + real-spread costing + Stress Lab), on the Sharpe side.

Each round it: (1) tops up any missing single-strategy combos, then (2) breeds a
randomised batch of 2-way (mix/flt), 3-way (mix3/mixg) and regime-router
(regime2/regime3) combinations on the best current markets, runs the ones not
done yet, stress-audits anything that clears the bar, and logs to
campaign_report.json. Random sampling of the (vast) combination space means it
keeps finding NEW candidates indefinitely instead of converging.

Single writer on results_mt5_sharpe — never run alongside another pipeline on it.
Run:  QR_OBJECTIVE=sharpe QR_RESULTS_SUFFIX=_sharpe python src/hunt_forever.py
Stop: kill the process (everything is resume=True, so it picks straight back up).
"""
from __future__ import annotations

import itertools
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ["QR_DATASET"] = "mt5"
os.environ.setdefault("QR_OBJECTIVE", "sharpe")
os.environ.setdefault("QR_RESULTS_SUFFIX", "_sharpe")
sys.path.append(str(Path(__file__).resolve().parent))

import strategies.library  # noqa: E402,F401
from strategies import base  # noqa: E402
from strategies.composite import (make_composite, make_triple, make_router,  # noqa: E402
                                  FILTER_KEYS)
import pipeline  # noqa: E402
from optimize.stress import stress_report  # noqa: E402
from config import (RESULTS_DIR, PROCESSED_DIR, MT5_ELIGIBLE_PAIRS,  # noqa: E402
                    MIN_TRADES_PER_WEEK, OBJECTIVE)

ELIGIBLE = sorted(set(MT5_ELIGIBLE_PAIRS))
# The hunt runs on these timeframes. 1m/5m are DELIBERATELY excluded: a single
# 1m combo can take 5-30 MINUTES (ML filter + walk-forward on ~1M bars) and its
# results are consistently garbage — grinding them starved the combination
# breeding (the whole point). Their earlier results stay in the leaderboard.
TFS = ["4h", "1h", "30m", "15m", "1d"]

# Families the router/composite breeding draws from (fast rules strategies; the
# ml_* strategies are swept separately — too slow to nest inside composites).
TREND = ["supertrend", "psar", "ma_crossover", "adx_trend", "ichimoku", "tsmom",
         "ema_ribbon", "macd", "vortex"]
RANGE = ["rsi_reversal", "zscore", "bollinger", "cci", "williams_r", "stochastic",
         "keltner", "bollinger_adaptive"]
BREAKOUT = ["donchian", "squeeze", "orb", "vol_breakout", "bos", "choch",
            "liq_pool_sweep", "ote_zone", "breaker_block"]
PA_VOL = BREAKOUT + ["obv_trend", "effort_result", "vol_climax", "forecast"]

TARGET_TPW = MIN_TRADES_PER_WEEK
MIN_OOS_TRADES = 30
HIT_SHARPE = 1.0
N_TRIALS = 25            # per combo (kept modest so rounds cycle)
PER_ROUND = 45          # max new combos bred per round
SLEEP_S = 20
REPORT = RESULTS_DIR / "campaign_report.json"


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _summary():
    p = RESULTS_DIR / "summary.json"
    try:
        return json.load(open(p)) if p.exists() else []
    except ValueError:
        return []


def _wf(e):
    return (e.get("walkforward") or {}).get("wf_param_oos") or {}


def _done_set(summary):
    return {(e["strategy"], e["pair"], e["timeframe"]) for e in summary}


def _is_single(k):
    return not k.startswith(("mix_", "flt_", "mix3_", "mixg_", "regime2_",
                             "regime3_")) and k != "corr_confirm"


class Hunter:
    def __init__(self):
        self.log = []
        self.stage = "starting"
        self.t0 = time.time()
        self.round = 0
        self._verified = {}
        self._logged = set()

    def say(self, msg):
        line = f"[{_now()}] {msg}"
        print(line, flush=True)
        self.log.append(line)
        self.report()

    def _hits(self, summary):
        out = []
        for e in summary:
            if ELIGIBLE and e["pair"] not in ELIGIBLE:
                continue
            m = _wf(e)
            if (float(m.get("sharpe") or 0) >= HIT_SHARPE
                    and float(m.get("trades_per_week") or 0) >= TARGET_TPW
                    and int(m.get("num_trades") or 0) >= MIN_OOS_TRADES):
                out.append({"strategy": e["strategy"], "pair": e["pair"],
                            "timeframe": e["timeframe"],
                            "wf_oos_sharpe": round(float(m.get("sharpe") or 0), 3),
                            "wf_oos_pf": round(float(m.get("profit_factor") or 0), 3),
                            "tpw": round(float(m.get("trades_per_week") or 0), 2),
                            "oos_trades": int(m.get("num_trades") or 0)})
        return sorted(out, key=lambda h: -h["wf_oos_sharpe"])

    def report(self, status="running"):
        summary = _summary()
        hits = self._hits(summary)
        pipeline._atomic_write_json(REPORT, {
            "generated": _now(), "status": status, "stage": self.stage,
            "elapsed_s": round(time.time() - self.t0), "objective": OBJECTIVE,
            "focus": "24/7 hunter — singles + all combinations (ML-filtered)",
            "round": self.round, "combos_done": len(summary),
            "target": {"wf_oos_sharpe": HIT_SHARPE, "trades_per_week": TARGET_TPW,
                       "min_oos_trades": MIN_OOS_TRADES},
            "objective_met": bool(self._verified),
            "hits_verified": list(self._verified.values()),
            "hits_all": hits[:40], "log": self.log[-80:]})

    def _run(self, pairs, tf, keys):
        if not keys:
            return
        try:
            pipeline.run(pairs=pairs, timeframes=[tf], strategy_keys=keys,
                         n_trials=N_TRIALS, resume=True)
        except Exception as e:  # noqa: BLE001
            self.say(f"  run error {pairs} {tf}: {e}")

    def check(self):
        """Stress-audit newly-qualifying hits; log verified winners."""
        summary = _summary()
        for hit in self._hits(summary):
            tag = f"{hit['strategy']}_{hit['pair']}_{hit['timeframe']}"
            if tag in self._verified or tag in self._logged:
                continue
            entry = next((e for e in summary if (e["strategy"], e["pair"],
                          e["timeframe"]) == (hit["strategy"], hit["pair"],
                          hit["timeframe"])), None)
            if entry is None:
                continue
            try:
                import pandas as pd
                df = pd.read_parquet(PROCESSED_DIR / f"{hit['pair']}_{hit['timeframe']}.parquet")
                df.attrs.update({"pair": hit["pair"], "timeframe": hit["timeframe"],
                                 "processed_dir": str(PROCESSED_DIR)})
                rep = stress_report(hit["strategy"], entry["best_params"], hit["pair"],
                                    hit["timeframe"], df, RESULTS_DIR,
                                    n_candidates=2 * max(len(summary), 1),
                                    cost_model=entry.get("cost_model"))
                verdict = rep.get("overall", {}).get("verdict")
            except Exception as e:  # noqa: BLE001
                verdict = f"error: {e}"
            if verdict == "pass":
                self._verified[tag] = hit
                self.say(f"🏆 VERIFIED WINNER #{len(self._verified)}: {hit['strategy']} "
                         f"/ {hit['pair']} {hit['timeframe']} — WF Sharpe "
                         f"{hit['wf_oos_sharpe']}, PF {hit['wf_oos_pf']}, "
                         f"{hit['tpw']} tpw — passed EVERY audit.")
            else:
                self._logged.add(tag)

    # ---- breeding helpers -------------------------------------------------
    def _top_markets(self, summary, n):
        best = defaultdict(lambda: -9.0)
        for e in summary:
            if ELIGIBLE and e["pair"] not in ELIGIBLE:
                continue
            if e["timeframe"] not in TFS:      # breed only on the fast timeframes
                continue
            if not _is_single(e["strategy"]):
                continue
            best[(e["pair"], e["timeframe"])] = max(
                best[(e["pair"], e["timeframe"])], float(_wf(e).get("sharpe") or -9))
        return [mk for mk, _ in sorted(best.items(), key=lambda x: -x[1])[:n]]

    def _top_singles(self, summary, market, k):
        rows = [(float(_wf(e).get("sharpe") or -9), e["strategy"]) for e in summary
                if _is_single(e["strategy"]) and (e["pair"], e["timeframe"]) == market]
        return [s for _, s in sorted(rows, reverse=True)[:k]]

    def sweep_singles(self):
        self.stage = "singles top-up"
        keys = [k for k in base.all_strategies() if not k.startswith("ml_")]
        for tf in TFS:
            for pair in ELIGIBLE:
                done = _done_set(_summary())
                todo = [k for k in keys if (k, pair, tf) not in done]
                if not todo:
                    continue
                self.say(f"singles {pair} {tf}: {len(todo)} strategies")
                self._run([pair], tf, todo)   # one market at a time = frequent log
                self.check()

    def breed_round(self):
        summary = _summary()
        done = _done_set(summary)
        markets = self._top_markets(summary, 14)
        if not markets:
            return
        random.shuffle(markets)
        bred = 0
        for (pair, tf) in markets:
            if bred >= PER_ROUND:
                break
            tops = self._top_singles(summary, (pair, tf), 8)
            trend = [s for s in tops if s in TREND] or [s for s in TREND if s in tops] or TREND[:3]
            rng = [s for s in tops if s in RANGE] or RANGE[:3]
            pav = [s for s in tops if s in PA_VOL] or PA_VOL[:3]
            cand = []
            # 2-way: confluence of two strong singles, and gated singles
            for a, b in random.sample(list(itertools.combinations(tops, 2)),
                                      min(4, len(tops) * (len(tops) - 1) // 2 or 1)):
                cand.append(make_composite(a, b, "mix"))
            for a in random.sample(tops, min(3, len(tops))):
                cand.append(make_composite(a, random.choice(FILTER_KEYS), "flt"))
            # 3-way: three strong singles agree; two agree + a regime filter
            if len(tops) >= 3:
                for combo in random.sample(list(itertools.combinations(tops, 3)),
                                           min(4, 10)):
                    cand.append(make_triple(list(combo), "mix3"))
                for a, b in random.sample(list(itertools.combinations(tops, 2)),
                                          min(3, len(tops))):
                    cand.append(make_triple([a, b, random.choice(FILTER_KEYS)], "mixg"))
            # routers: trend/range (+breakout) mode-switchers
            for _ in range(3):
                cand.append(make_router([random.choice(trend), random.choice(rng)], "regime2"))
            for _ in range(3):
                cand.append(make_router([random.choice(trend), random.choice(rng),
                                         random.choice(pav)], "regime3"))
            todo = [k for k in dict.fromkeys(cand) if (k, pair, tf) not in done]
            if not todo:
                continue
            todo = todo[:PER_ROUND - bred]
            bred += len(todo)
            self.say(f"round {self.round} breed {pair} {tf}: {len(todo)} combos")
            self._run([pair], tf, todo)
            self.check()

    def run(self):
        self.say(f"24/7 hunter START [{OBJECTIVE}] on {len(ELIGIBLE)} symbols x {TFS}. "
                 f"Singles + 2-way + 3-way + regime routers, ML-filtered. "
                 f"Target WF Sharpe>={HIT_SHARPE}, tpw>={TARGET_TPW}.")
        self.sweep_singles()
        while True:
            self.round += 1
            self.stage = f"breeding round {self.round}"
            try:
                self.breed_round()
            except Exception as e:  # noqa: BLE001
                self.say(f"round {self.round} error: {e}")
            n = len(self._verified)
            self.say(f"round {self.round} done — {len(_summary())} combos total, "
                     f"{n} verified winner(s). Sleeping {SLEEP_S}s.")
            time.sleep(SLEEP_S)


if __name__ == "__main__":
    Hunter().run()
