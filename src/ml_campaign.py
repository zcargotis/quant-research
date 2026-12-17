"""Sweep the blank-slate ML strategies (ml_direction, ml_triple) into the ML app
the same way every other strategy runs — through the full pipeline (Optuna hyper-
param search + ML filter + walk-forward + real-spread costing), landing in the
Sharpe leaderboard. Writes campaign_report.json continuously so the dashboard's
"Campaign status & log" tracks it. resume=True, single writer on results_mt5_sharpe.

Run:  QR_OBJECTIVE=sharpe QR_RESULTS_SUFFIX=_sharpe python src/ml_campaign.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["QR_DATASET"] = "mt5"
os.environ.setdefault("QR_OBJECTIVE", "sharpe")
os.environ.setdefault("QR_RESULTS_SUFFIX", "_sharpe")
sys.path.append(str(Path(__file__).resolve().parent))

import strategies.library  # noqa: E402,F401
import pipeline  # noqa: E402
from config import RESULTS_DIR, MT5_ELIGIBLE_PAIRS, OBJECTIVE  # noqa: E402

# Strategy keys + timeframes env-tunable (QR_ML_KEYS, QR_ML_TFS).
KEYS = [k.strip() for k in os.environ.get("QR_ML_KEYS", "ml_direction,ml_triple").split(",") if k.strip()]
TFS = [t.strip() for t in os.environ.get("QR_ML_TFS", "1h,4h,30m").split(",") if t.strip()]
N_TRIALS = 8
N_FOLDS = 4
REPORT = RESULTS_DIR / "campaign_report.json"


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def main():
    pairs = sorted(set(MT5_ELIGIBLE_PAIRS))
    log, t0 = [], time.time()

    def report(status, stage):
        try:
            n = len(json.load(open(RESULTS_DIR / "summary.json")))
        except Exception:  # noqa: BLE001
            n = 0
        pipeline._atomic_write_json(REPORT, {
            "generated": _now(), "status": status, "stage": stage,
            "objective": OBJECTIVE,
            "focus": "ML direct-prediction strategies (ml_direction / ml_triple)",
            "combos_done": n, "elapsed_s": round(time.time() - t0),
            "log": log[-60:]})

    def say(msg, stage):
        line = f"[{_now()}] {msg}"
        print(line, flush=True)
        log.append(line)
        report("running", stage)

    say(f"ML strategy sweep start: {KEYS} on {len(pairs)} pairs x {TFS} "
        f"[{OBJECTIVE}].", "start")
    for tf in TFS:
        for pair in pairs:
            say(f"{pair} {tf}: {KEYS}", f"sweep {tf}")
            try:
                pipeline.run(pairs=[pair], timeframes=[tf], strategy_keys=KEYS,
                             n_trials=N_TRIALS, n_folds=N_FOLDS, resume=True)
            except Exception as e:  # noqa: BLE001
                say(f"  {pair} {tf} error: {e}", f"sweep {tf}")
    say("ML strategy sweep COMPLETE.", "complete")
    report("complete", "complete")


if __name__ == "__main__":
    main()
