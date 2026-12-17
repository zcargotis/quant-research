"""Export the ML entry filter as a deployable bundle for a MetaTrader 5 EA.

The pipeline's "ML filter" variants gate each raw strategy entry with a
LightGBM classifier (probability that the entry is profitable >= a tuned
threshold). A LightGBM model cannot be written down as a handful of if/then
rules — but MT5 natively executes **ONNX** models (OnnxCreateFromBuffer /
OnnxRun), so the exact model can ship inside the EA.

This module deterministically *re-fits* the very model the pipeline trained
(same data, same 70% in-sample split, same hyper-parameters, same seed —
LightGBM is deterministic under these), re-derives the same probability
threshold, and packages:

  model.onnx      the classifier, converted for MT5's ONNX runtime
  model_lgbm.txt  the native LightGBM dump (fallback / auditability)
  prompt .md      an EA-builder prompt: strategy rules + feature recipe +
                  threshold + ONNX wiring, targeting the walk-forward
                  OOS ML-filter metrics
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

try:
    from .. import indicators as ind
    from ..strategies.base import get_strategy
    from ..backtest.engine import run_backtest
    from ..backtest.metrics import span_weeks
    from ..optimize.features import build_features, FEATURE_COLS
    from ..optimize.optimizer import (make_entry_model, pick_threshold,
                                      MIN_TRADES_IS)
    from .mt5_prompt import build_ea_prompt
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import indicators as ind
    from strategies.base import get_strategy
    from backtest.engine import run_backtest
    from backtest.metrics import span_weeks
    from optimize.features import build_features, FEATURE_COLS
    from optimize.optimizer import make_entry_model, pick_threshold, MIN_TRADES_IS
    from export.mt5_prompt import build_ea_prompt

# indicator functions the feature recipe depends on — their exact source is
# embedded in the prompt so the EA builder has an unambiguous specification
_FEATURE_INDICATORS = ["sma", "ema", "rsi", "stochastic", "macd", "adx", "atr",
                       "bollinger", "zscore", "cci", "williams_r", "vortex",
                       "keltner"]


class MLExportError(RuntimeError):
    pass


def train_entry_filter(strategy_key: str, params: dict, df, pair: str,
                       is_frac: float = 0.70, seed: int = 42):
    """Re-fit the pipeline's entry classifier exactly (see optimizer.train_ml_filter).

    Returns (model, threshold, stats). Raises MLExportError when the combo
    never had a usable ML filter (too few trades / single-class labels).
    """
    strat = get_strategy(strategy_key)
    feats = build_features(df)
    sig = strat.generate(df, **params)
    trades = run_backtest(df, sig, pair).trades.reset_index(drop=True)
    if len(trades) < MIN_TRADES_IS * 2:
        raise MLExportError(f"only {len(trades)} raw trades — ML filter was never fitted")

    cut_time = df.index[int(len(df) * is_frac)]
    is_mask = trades["entry_time"] < cut_time
    X = feats.reindex(trades["entry_time"]).reset_index(drop=True)[FEATURE_COLS]
    y = (trades["pnl"] > 0).astype(int)
    valid = X.notna().all(axis=1)
    is_idx = is_mask & valid
    if is_idx.sum() < MIN_TRADES_IS or y[is_idx].nunique() < 2:
        raise MLExportError("in-sample trade set too small/degenerate for the ML filter")

    model = make_entry_model(seed)
    model.fit(X[is_idx], y[is_idx])
    proba = model.predict_proba(X.fillna(X.median()))[:, 1]
    threshold = pick_threshold(proba, trades, is_idx, span_weeks(df.loc[:cut_time].index))

    keep = proba >= threshold
    stats = {
        "n_train_trades": int(is_idx.sum()),
        "n_raw_trades": int(len(trades)),
        "n_kept_trades": int(keep.sum()),
        "kept_frac": float(keep.mean()),
        "train_end": str(cut_time),
        "feature_importance": dict(sorted(
            zip(FEATURE_COLS, model.feature_importances_.tolist()),
            key=lambda kv: kv[1], reverse=True)),
    }
    return model, float(threshold), stats


def train_entry_filter_for_fold(strategy_key: str, df, pair: str, fold: dict,
                                seed: int = 42):
    """Re-fit the ML entry filter EXACTLY as one walk-forward fold did.

    ``train_entry_filter`` (above) fits a FRESH model on a fresh 70/30 split —
    a different snapshot from any walk-forward fold. The walk-forward's
    reported "OOS · ML filter" performance comes from a PROCESS (re-optimise
    parameters + retrain the model on every anchored-expanding fold, test
    forward, stitch the OOS segments) — not from one static model. A single
    generated EA can only encode one snapshot, so the closest honest analog
    to "what the walk-forward validated" is the MOST RECENT fold: its own
    parameters, a model trained on exactly the data that fold's model saw
    (entries before the fold's test window), and its own stored threshold
    (not re-derived — reusing it keeps this consistent with the reported
    metrics). This is also the natural choice for "deploying live starting
    now" since it's the latest re-optimisation the pipeline actually ran.
    """
    strat = get_strategy(strategy_key)
    params = fold["params"]
    # NB (see optimize/robustness.py): walk_forward() stores the fold's
    # TEST-WINDOW START under the key "train_end" (naming leftover) — training
    # data for this fold is everything with an entry time before it.
    test_start = pd.Timestamp(fold["train_end"])
    test_end = pd.Timestamp(fold["test_end"])
    threshold = fold.get("threshold")
    if threshold is None:
        raise MLExportError("this fold ran rules-only (no ML filter was fitted)")

    span = df.loc[:test_end]
    feats = build_features(span)
    sig = strat.generate(span, **params)
    trades = run_backtest(span, sig, pair).trades.reset_index(drop=True)
    if len(trades) < MIN_TRADES_IS * 2:
        raise MLExportError(f"only {len(trades)} trades in this fold's window")

    X = feats.reindex(trades["entry_time"]).reset_index(drop=True)[FEATURE_COLS]
    y = (trades["pnl"] > 0).astype(int)
    valid = X.notna().all(axis=1)
    train_mask = (trades["entry_time"] < test_start) & valid
    if train_mask.sum() < MIN_TRADES_IS or y[train_mask].nunique() < 2:
        raise MLExportError("this fold's training window is too small/degenerate")

    model = make_entry_model(seed)
    model.fit(X[train_mask], y[train_mask])
    proba = model.predict_proba(X.fillna(X.median()))[:, 1]
    keep = proba >= threshold
    stats = {
        "n_train_trades": int(train_mask.sum()), "n_raw_trades": int(len(trades)),
        "n_kept_trades": int(keep.sum()),
        "kept_frac": float(keep.mean()) if len(trades) else 0.0,
        "train_end": str(test_start),
        "fold": fold.get("fold"), "fold_test_start": str(test_start),
        "fold_test_end": str(test_end),
        "feature_importance": dict(sorted(
            zip(FEATURE_COLS, model.feature_importances_.tolist()),
            key=lambda kv: kv[1], reverse=True)),
    }
    return model, float(threshold), stats


def model_to_onnx_bytes(model) -> bytes:
    """LightGBM classifier -> ONNX (float32 [N, n_features] -> label + probabilities)."""
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType
    onx = convert_lightgbm(
        model, initial_types=[("features", FloatTensorType([None, len(FEATURE_COLS)]))],
        zipmap=False)
    return onx.SerializeToString()


def model_to_lgbm_text(model) -> str:
    return model.booster_.model_to_string()


def _walk_node(node: dict, f):
    """Evaluate one dumped LightGBM tree on feature vector ``f`` (reference
    implementation — the MQL5 emitter below mirrors this traversal exactly)."""
    while "leaf_value" not in node:
        node = (node["left_child"] if f[node["split_feature"]] <= node["threshold"]
                else node["right_child"])
    return node["leaf_value"]


def predict_proba_reference(model, X) -> np.ndarray:
    """Sigmoid of summed leaf values from the dump — must equal predict_proba."""
    dump = model.booster_.dump_model()
    out = []
    for row in np.asarray(X, dtype=np.float64):
        s = sum(_walk_node(t["tree_structure"], row) for t in dump["tree_info"])
        out.append(1.0 / (1.0 + np.exp(-s)))
    return np.array(out)


def _emit_node(node: dict, lines: list, ind: str):
    if "leaf_value" in node:
        lines.append(f"{ind}return {node['leaf_value']!r};")
        return
    if node.get("decision_type", "<=") != "<=":
        raise MLExportError(f"unsupported split type {node['decision_type']!r}")
    lines.append(f"{ind}if(f[{node['split_feature']}] <= {node['threshold']!r}) {{")
    _emit_node(node["left_child"], lines, ind + "   ")
    lines.append(f"{ind}}} else {{")
    _emit_node(node["right_child"], lines, ind + "   ")
    lines.append(f"{ind}}}")


def model_to_mql5(model, threshold: float) -> str:
    """Transpile the LightGBM ensemble to a self-contained MQL5 include file.

    Double precision throughout — unlike the ONNX path (whose tree op stores
    split thresholds as float32), this reproduces the research filter exactly.
    """
    dump = model.booster_.dump_model()
    n_feat = len(FEATURE_COLS)
    lines = [
        "//+------------------------------------------------------------------+",
        "//| entry_model.mqh — machine-generated LightGBM entry filter        |",
        "//| Exact double-precision transpile of the research model.          |",
        f"//| Input: f[{n_feat}] in the documented feature order.             |",
        "//| Gate: EntryProba(f) >= ENTRY_THRESHOLD -> take the trade.        |",
        "//+------------------------------------------------------------------+",
        f"#define ENTRY_THRESHOLD {threshold!r}",
        f"#define ENTRY_N_FEATURES {n_feat}",
        ""]
    for i, t in enumerate(dump["tree_info"]):
        lines.append(f"double _entry_tree_{i}(const double &f[])\n  {{")
        _emit_node(t["tree_structure"], lines, "   ")
        lines.append("  }")
    lines.append("\ndouble EntryScore(const double &f[])\n  {")
    lines.append("   double s = 0.0;")
    for i in range(len(dump["tree_info"])):
        lines.append(f"   s += _entry_tree_{i}(f);")
    lines.append("   return s;\n  }")
    lines.append("\ndouble EntryProba(const double &f[])\n  {")
    lines.append("   return 1.0 / (1.0 + MathExp(-EntryScore(f)));\n  }")
    return "\n".join(lines)


def _source_appendix() -> str:
    chunks = ["```python\n# --- feature recipe (verbatim from the research code) ---",
              inspect.getsource(build_features),
              f"FEATURE_COLS = {FEATURE_COLS!r}",
              "\n# --- indicator definitions used above (verbatim) ---"]
    for name in _FEATURE_INDICATORS:
        fn = getattr(ind, name, None)
        if fn is not None:
            chunks.append(inspect.getsource(fn))
    chunks.append("```")
    return "\n".join(chunks)


def build_ml_ea_prompt(rowd: dict, params: dict, pair: str, tf: str,
                       wfml_targets: dict, risk: dict, threshold: float,
                       stats: dict, oos_period: str = "") -> str:
    """EA-builder prompt for the *ML-filtered* variant: base rules prompt plus
    the ONNX entry-filter contract (features, order, threshold, wiring)."""
    base = build_ea_prompt(rowd, params, pair, tf, wfml_targets, risk,
                           oos_period=oos_period)
    imp = list(stats["feature_importance"].items())[:8]
    imp_md = "\n".join(f"| {k} | {v:.0f} |" for k, v in imp)
    feat_rows = "\n".join(f"| {i} | `{c}` |" for i, c in enumerate(FEATURE_COLS))

    ml_md = f"""

---

# PART 2 — ML ENTRY FILTER (mandatory for this variant)

The performance targets above are the **walk-forward OOS · ML filter** result.
They are only reproducible if every raw entry signal from the rules in Part 1
is additionally gated by the attached machine-learned entry model:

> **Take the trade only if** `P(profitable) >= {threshold!r}`
> (probability from the attached model; skip the entry otherwise; the exit
> rules in Part 1 are unchanged).

The model is a LightGBM binary classifier trained on the first 70% of the
history ({stats['n_train_trades']} entries up to {stats['train_end'][:10]});
at this threshold it kept {stats['n_kept_trades']} of {stats['n_raw_trades']}
raw entries ({stats['kept_frac']:.0%}). Walk-forward evidence: the identical
train-then-gate procedure, re-fitted per fold, produced the OOS targets above.

**Attached artifacts** (use exactly one scoring path):

| file | what | fidelity |
|---|---|---|
| `entry_model.mqh` | the model transpiled to pure MQL5 (`EntryProba()`) | **exact** (double precision) — preferred |
| `model.onnx` | same model for MT5's built-in ONNX runtime | float32 tree thresholds — borderline entries can differ slightly |
| `model_lgbm.txt` | LightGBM native dump | audit / regeneration |

## 2.1 Feature vector contract (both scoring paths)

`double f[{len(FEATURE_COLS)}]` — the feature values of the *just-closed* bar
(the signal bar), in EXACTLY this order:

| idx | feature |
|---|---|
{feat_rows}

## 2.2 Preferred wiring — generated MQL5 (exact)

```mql5
#include "entry_model.mqh"   // defines EntryProba(), ENTRY_THRESHOLD

// on each new closed bar, when the Part-1 rules fire an entry:
double f[ENTRY_N_FEATURES];   // fill in the exact order of the table above
if(EntryProba(f) >= ENTRY_THRESHOLD)
    // proceed with the entry; otherwise skip it
```

## 2.2b Alternative wiring — ONNX

```mql5
// load once in OnInit (model.onnx placed in MQL5\\Files or as a resource)
long onnx = OnnxCreate("model.onnx", ONNX_DEFAULT);
OnnxSetInputShape(onnx, 0, 1, {len(FEATURE_COLS)});

// per entry signal:
float x[1][{len(FEATURE_COLS)}];      // same order; cast the doubles to float
long  label[1];
float proba[1][2];
if(OnnxRun(onnx, ONNX_DEFAULT, x, label, proba) && proba[0][1] >= {threshold!r})
    // proceed with the entry
```

The ONNX tree operator stores split thresholds in float32, so a small
fraction of borderline entries may be gated differently than in the research
backtest — the generated `entry_model.mqh` has no such rounding and matches
the research numbers exactly. Prefer it.

## 2.3 Feature computation rules

- Compute every feature on **closed bars only** (shift by one from the forming
  bar), matching the research backtest which acts on bar-close information.
- Warm-up: at least 60 closed bars before trading (longest lookback is 50).
- If any feature is not finite (division guards), **skip the entry**.
- `hour_sin`/`hour_cos`/`dow` use the bar timestamp exactly as the platform
  reports it (research data was MT5 server time, so `iTime` is already right).
- Feature top-importances for sanity-checking your implementation:

| feature | importance |
|---|---|
{imp_md}

## 2.4 Exact reference implementation of the features

The following Python is the ground truth the model was trained against —
reproduce it faithfully (pandas `ewm(span=n)` = standard EMA of period n;
`rolling(n)` = simple moving window of the last n closed bars):

{_source_appendix()}
"""
    return base + ml_md
