"""Run the full optimisation grid (strategies x pairs x timeframes) and persist
results for the dashboard.

Outputs under ``results/``:
  summary.json                 - list of per-combo result dicts (metrics + params)
  equity/<strat>_<pair>_<tf>.parquet   - baseline/optimized/ml equity curves
  trades/<strat>_<pair>_<tf>.parquet   - ML-filtered trade blotter
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# --dataset must take effect before config is imported (paths are module
# constants there), so pre-parse it into the env the config module reads.
if "--dataset" in sys.argv:
    os.environ["QR_DATASET"] = sys.argv[sys.argv.index("--dataset") + 1]

import pandas as pd

try:
    from .config import PROCESSED_DIR, RESULTS_DIR, PAIRS, TIMEFRAMES
    from . import strategies  # noqa
    from .strategies import library  # noqa: F401  (registers strategies)
    from .strategies.base import all_strategies
    from .optimize.optimizer import optimise
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent))
    from config import PROCESSED_DIR, RESULTS_DIR, PAIRS, TIMEFRAMES
    from strategies import library  # noqa: F401
    from strategies.base import all_strategies
    from optimize.optimizer import optimise
    from optimize.walkforward import walk_forward
    from strategies.base import get_strategy
    from backtest.risk import simulate_risk, RiskConfig

EQUITY_DIR = RESULTS_DIR / "equity"
EQUITY_WF_DIR = RESULTS_DIR / "equity_wf"
TRADES_DIR = RESULTS_DIR / "trades"
TRADES_WF_DIR = RESULTS_DIR / "trades_wf"   # stitched OOS trades (stress tests)
for _d in (EQUITY_DIR, EQUITY_WF_DIR, TRADES_DIR, TRADES_WF_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _atomic_write_json(path, obj):
    """Write JSON atomically so concurrent readers never see a partial file."""
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    # On Windows os.replace fails with WinError 5 if a reader (the dashboard
    # polls this file) has the destination open at that instant. Reads last
    # milliseconds, so a short retry rides out the race.
    for _ in range(12):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25)
    os.replace(tmp, path)


def run(pairs=None, timeframes=None, strategy_keys=None, n_trials=40,
        n_folds=4, resume=False):
    pairs = pairs or PAIRS
    timeframes = timeframes or list(TIMEFRAMES)
    strategy_keys = strategy_keys or list(all_strategies())

    summary = []
    done = set()
    summary_path = RESULTS_DIR / "summary.json"
    if resume and summary_path.exists():
        try:
            summary = json.load(open(summary_path))
            done = {(r["strategy"], r["pair"], r["timeframe"]) for r in summary}
            print(f"Resuming: {len(done)} combos already complete, will skip them.")
        except Exception as e:  # noqa: BLE001
            print(f"Could not resume ({e}); starting fresh.")
            summary, done = [], set()

    combos = [(s, p, tf) for tf in timeframes for p in pairs for s in strategy_keys]
    total = len(combos)
    print(f"Running {total} combinations "
          f"({len(strategy_keys)} strategies x {len(pairs)} pairs x {len(timeframes)} tf)")
    t_start = time.time()

    for i, (skey, pair, tf) in enumerate(combos, 1):
        if (skey, pair, tf) in done:
            continue
        path = PROCESSED_DIR / f"{pair}_{tf}.parquet"
        if not path.exists():
            print(f"[{i}/{total}] {skey}/{pair}/{tf}: no data, skipping")
            continue
        df = pd.read_parquet(path)
        # context for cross-market strategies (propagates through slices)
        df.attrs.update({"pair": pair, "timeframe": tf,
                         "processed_dir": str(PROCESSED_DIR)})
        try:
            t0 = time.time()
            res = optimise(skey, df, pair, tf, n_trials=n_trials)
            # per-bar real-spread costing is active when the data carries it
            res["cost_model"] = ("spread_aware_v2" if "spread" in df.columns
                                 else "flat_v1")
            artifacts = res.pop("_artifacts")
            tag = f"{skey}_{pair}_{tf}"
            artifacts["equity"].to_parquet(EQUITY_DIR / f"{tag}.parquet")
            if not artifacts["trades"].empty:
                artifacts["trades"].to_parquet(TRADES_DIR / f"{tag}.parquet")

            # Walk-forward robustness (the honest headline).
            try:
                wf = walk_forward(skey, df, pair, tf, n_folds=n_folds, n_trials=n_trials)
                wf.pop("_wf_ml_position", None)
                wf_eq = wf.pop("_wf_equity")
                wf_eq.to_parquet(EQUITY_WF_DIR / f"{tag}.parquet")
                wf_tr = wf.pop("_wf_trades", None)
                if wf_tr is not None and not wf_tr.empty:
                    wf_tr.to_parquet(TRADES_WF_DIR / f"{tag}.parquet")
                res["walkforward"] = wf
            except Exception as we:  # noqa: BLE001
                res["walkforward"] = {"error": str(we)}

            # Risk-managed overlay on the optimised signal (ATR stop/target + vol target).
            try:
                sig = get_strategy(skey).generate(df, **res["best_params"])
                _, _, _, rm = simulate_risk(df, sig, pair, RiskConfig())
                res["risk_managed"] = rm
            except Exception as re_:  # noqa: BLE001
                res["risk_managed"] = {"error": str(re_)}

            summary.append(res)
            wfm = res["walkforward"].get("wf_ml_oos", res["ml_oos"])
            print(f"[{i}/{total}] {skey:12s} {pair:7s} {tf:3s}  "
                  f"WF-OOS PF={wfm['profit_factor']:.2f} "
                  f"Sharpe={wfm.get('sharpe', 0.0):.2f} "
                  f"tpw={wfm['trades_per_week']:.2f}  ({time.time()-t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{total}] {skey}/{pair}/{tf}: ERROR {e}")

        # incremental atomic save so a crash never loses progress and readers
        # (the dashboard) never see a half-written file
        _atomic_write_json(summary_path, summary)

    print(f"\nDone. {len(summary)}/{total} combos in {time.time()-t_start:.0f}s. "
          f"Results -> {RESULTS_DIR/'summary.json'}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mt5"],
                    default=os.environ.get("QR_DATASET", "mt5"),
                    help="which dataset to read/write (already applied above)")
    ap.add_argument("--pairs", nargs="*", default=None)
    ap.add_argument("--timeframes", nargs="*", default=None)
    ap.add_argument("--strategies", nargs="*", default=None)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--resume", action="store_true",
                    help="skip combos already in summary.json")
    a = ap.parse_args()
    run(a.pairs, a.timeframes, a.strategies, a.trials, a.folds, a.resume)
