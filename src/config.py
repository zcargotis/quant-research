"""Central configuration for the Quant Research dashboard."""
from __future__ import annotations

import json
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & datasets
# ---------------------------------------------------------------------------
# One dataset: "mt5" (real broker M1 history parsed from history/*.hcc).
# Batch jobs pick it via the QR_DATASET env var / --dataset flag; the helpers
# stay parameterised so the dashboard can address results dirs explicitly.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MT5_HISTORY_DIR = ROOT / "history"       # raw MT5 .hcc files (per-symbol dirs)

DATASETS = ("mt5",)
DATASET = os.environ.get("QR_DATASET", "mt5").lower()
if DATASET not in DATASETS:
    raise ValueError(f"QR_DATASET must be one of {DATASETS}, got {DATASET!r}")


def processed_dir_for(dataset: str) -> Path:
    return DATA_DIR / f"processed_{dataset}"


def results_dir_for(dataset: str) -> Path:
    return ROOT / f"results_{dataset}"


PROCESSED_DIR = processed_dir_for(DATASET)   # cleaned parquet OHLCV
RESULTS_DIR = results_dir_for(DATASET)       # backtest & optimization outputs
# Optional results-dir suffix so campaigns with different objectives never
# clobber each other's summary.json (e.g. "_sharpe" -> results_mt5_sharpe).
# Data (PROCESSED_DIR) is shared; only the outputs split.
RESULTS_SUFFIX = os.environ.get("QR_RESULTS_SUFFIX", "")
if RESULTS_SUFFIX:
    RESULTS_DIR = RESULTS_DIR.with_name(RESULTS_DIR.name + RESULTS_SUFFIX)
# What the optimiser maximises (Optuna parameter search AND the ML-filter
# threshold pick). The >=MIN_TRADES_PER_WEEK constraint applies either way.
#   pf     — profit factor (campaigns 1-6)
#   sharpe — annualised Sharpe ratio (campaign 7+)
OBJECTIVES = ("pf", "sharpe")
OBJECTIVE = os.environ.get("QR_OBJECTIVE", "pf").lower()
if OBJECTIVE not in OBJECTIVES:
    raise ValueError(f"QR_OBJECTIVE must be one of {OBJECTIVES}, got {OBJECTIVE!r}")

for _d in (PROCESSED_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Universe — the 10 core FX/metal pairs (canonical ordering; the MT5 manifest
# extends this with every symbol found in history/)
# ---------------------------------------------------------------------------
PAIRS = [
    "EURUSD", "XAUUSD", "GBPUSD", "USDJPY", "AUDUSD",
    "USDCAD", "USDCHF", "NZDUSD", "EURJPY", "GBPJPY",
]

# Pip size per instrument (for cost modelling).
PIP_SIZE = {
    "EURUSD": 0.0001, "GBPUSD": 0.0001, "AUDUSD": 0.0001, "USDCAD": 0.0001,
    "USDCHF": 0.0001, "NZDUSD": 0.0001,
    "USDJPY": 0.01, "EURJPY": 0.01, "GBPJPY": 0.01,
    "XAUUSD": 0.10,
}

# Typical round-trip transaction cost in pips (spread + slippage) per trade.
SPREAD_PIPS = {
    "EURUSD": 0.6, "GBPUSD": 0.9, "AUDUSD": 0.8, "USDCAD": 1.0,
    "USDCHF": 1.2, "NZDUSD": 1.2, "USDJPY": 0.7, "EURJPY": 1.2,
    "GBPJPY": 1.8, "XAUUSD": 3.0,
}

# ---------------------------------------------------------------------------
# MT5 dataset: symbols discovered at build time (data/mt5_build.py).  The
# manifest also carries each symbol's point size and observed median spread,
# which extend the cost model for symbols the tables above don't know
# (config values keep precedence for the 10 core pairs).
# ---------------------------------------------------------------------------
MT5_MANIFEST_PATH = processed_dir_for("mt5") / "manifest.json"


def load_mt5_manifest() -> dict:
    try:
        return json.loads(MT5_MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _mt5_pairs(manifest: dict) -> list[str]:
    """MT5 symbols, core pairs first, alternate-quote duplicates last."""
    syms = list(manifest.get("symbols", {}))
    dupes = {"XAUUSDS", "XAUUSDMICRO"}
    return ([p for p in PAIRS if p in syms]
            + sorted(s for s in syms if s not in PAIRS and s not in dupes)
            + sorted(s for s in syms if s in dupes))


_MANIFEST = load_mt5_manifest()
for _sym, _info in _MANIFEST.get("symbols", {}).items():
    PIP_SIZE.setdefault(_sym, float(_info["point"]))
    SPREAD_PIPS.setdefault(_sym, float(_info["median_spread_points"]))

MT5_PAIRS = _mt5_pairs(_MANIFEST)
if DATASET == "mt5" and MT5_PAIRS:
    PAIRS = MT5_PAIRS

# Objective eligibility: symbols with too few M1 bars (short or incomplete
# broker feed) produce hot-regime artifacts — they stay browsable but their
# results never count toward the research objective.
MT5_MIN_M1_BARS = 1_000_000       # ≈2y of 24/7 or ≈2.7y of 24/5 minutes
MT5_MIN_SPAN_DAYS = 730


def mt5_eligible_pairs(manifest: dict | None = None) -> list[str]:
    from datetime import datetime
    man = manifest if manifest is not None else _MANIFEST
    out = []
    for sym, info in man.get("symbols", {}).items():
        try:
            span = (datetime.fromisoformat(str(info["end"]))
                    - datetime.fromisoformat(str(info["start"]))).days
        except (KeyError, ValueError):
            continue
        if int(info.get("m1_bars", 0)) >= MT5_MIN_M1_BARS \
                and span >= MT5_MIN_SPAN_DAYS:
            out.append(sym)
    return out


MT5_ELIGIBLE_PAIRS = mt5_eligible_pairs()

# ---------------------------------------------------------------------------
# Timeframes
# ---------------------------------------------------------------------------
# Keys are parquet/tag suffixes; all are resampled from MT5 M1 history
# (the pipeline skips combos whose parquet is absent).
TIMEFRAMES = {
    "1m":  {"label": "1-minute"},
    "5m":  {"label": "5-minute"},
    "15m": {"label": "15-minute"},
    "30m": {"label": "30-minute"},
    "1h":  {"label": "Hourly"},
    "4h":  {"label": "4-hour"},
    "1d":  {"label": "Daily"},
}

# ---------------------------------------------------------------------------
# Trading assumptions
# ---------------------------------------------------------------------------
INITIAL_CAPITAL = 10_000.0
MIN_TRADES_PER_WEEK = 3.0      # hard constraint for the optimizer
COST_MODEL_SLIPPAGE_PIPS = 0.3  # extra slippage added on top of spread
