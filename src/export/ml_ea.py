"""EA export for the blank-slate ML strategies (ml_direction / ml_triple).

MT5 can't run Python/LightGBM, so this trains ONE deployable model on the full
history and transpiles it to pure MQL5 (ml_bundle.model_to_mql5 — exact double-
precision tree traversal), then emits MQL5 that recomputes the 26 research
features at the current bar and thresholds the model's P(up). Output is a single
self-contained, compilable .mq5 (no ONNX runtime needed).

Deploy note: this is the "most-recent snapshot" model. The walk-forward edge
comes from PERIODIC re-fitting, so regenerate as new data arrives.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

try:
    from .mql5_runtime import (EA_HEADER, INDICATOR_LIB, EA_ENGINE, RISK_INPUTS,
                               NO_RISK_FUNCS, NO_ML_GATE)
    from .ml_bundle import model_to_mql5
    from ..optimize.features import build_features, FEATURE_COLS
    from .. import indicators as ind
    from ..strategies.base import get_strategy
except ImportError:  # running as a script
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from export.mql5_runtime import (EA_HEADER, INDICATOR_LIB, EA_ENGINE,
                                     RISK_INPUTS, NO_RISK_FUNCS, NO_ML_GATE)
    from export.ml_bundle import model_to_mql5
    from optimize.features import build_features, FEATURE_COLS
    import indicators as ind
    from strategies.base import get_strategy


def _triple_barrier(df, atr, h, k):
    close = df["close"].values; high = df["high"].values; low = df["low"].values
    a = atr.values; n = len(df); out = np.full(n, np.nan); h = int(h)
    for i in range(n):
        ai = a[i]
        if not (ai == ai) or ai <= 0:
            continue
        up = close[i] + k * ai; dn = close[i] - k * ai; res = 0.0
        for j in range(i + 1, min(i + h, n - 1) + 1):
            if high[j] >= up:
                res = 1.0; break
            if low[j] <= dn:
                res = -1.0; break
        out[i] = res
    return out


def _labels(strategy_key, df, params):
    """Shared feature matrix + label recipe (matches strategies/library.py)."""
    feats = build_features(df)[FEATURE_COLS]
    close = df["close"]
    horizon = int(params.get("horizon", 6))
    if strategy_key == "ml_triple":
        atr = ind.atr(df["high"], df["low"], df["close"], 14)
        tb = _triple_barrier(df, atr, horizon, float(params.get("tb_k", 1.0)))
        label = np.where(tb > 0, 1, 0); valid = (tb != 0) & ~np.isnan(tb)
    else:
        fwd = close.shift(-horizon) / close - 1.0
        label = (fwd > 0).astype(int).values; valid = fwd.notna().values
    X = feats.values
    med = np.nan_to_num(feats.median().values)
    fvalid = ~np.isnan(X).any(axis=1)
    return X, med, fvalid, label, valid, horizon


def _fit(X, y):
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=120, num_leaves=15, learning_rate=0.04, subsample=0.8,
        colsample_bytree=0.8, min_child_samples=40, class_weight="balanced",
        random_state=42, verbosity=-1)
    model.fit(X, y)
    return model


def train_final_model(strategy_key, df, params):
    """One deployable LightGBM model on the full history (snapshot basis)."""
    X, med, fvalid, label, valid, _ = _labels(strategy_key, df, params)
    m = fvalid & valid
    return _fit(np.where(np.isnan(X[m]), med, X[m]), label[m])


def train_fold_models(strategy_key, df, params, n_folds=5, min_train_frac=0.5):
    """Walk-forward per-fold models: fold k trains ONLY on data before its test
    window (purged by the label horizon), predicts that window. Returns the
    folds (model + test_end time), the stitched OOS position array, and the OOS
    start index — the honest, mirror-able basis (like the rules replay EA)."""
    X, med, fvalid, label, valid, horizon = _labels(strategy_key, df, params)
    n = len(df); band = float(params.get("band", 0.04))
    step = (1.0 - min_train_frac) / n_folds
    folds = []; pos = np.zeros(n)
    for k in range(n_folds):
        s = int(round((min_train_frac + k * step) * n))
        e = min(int(round((min_train_frac + (k + 1) * step) * n)), n)
        trm = fvalid & valid
        trm[max(s - horizon, 0):] = False           # purge + past-only
        if trm.sum() < 400 or len(np.unique(label[trm])) < 2:
            folds.append({"model": None, "test_end": df.index[e - 1]}); continue
        model = _fit(np.where(np.isnan(X[trm]), med, X[trm]), label[trm])
        te = np.arange(s, e)
        proba = model.predict_proba(np.where(np.isnan(X[te]), med, X[te]))[:, 1]
        pos[s:e] = np.where(proba > 0.5 + band, 1.0,
                            np.where(proba < 0.5 - band, -1.0, 0.0))
        folds.append({"model": model, "test_end": df.index[e - 1]})
    return folds, pos, int(round(min_train_frac * n)), horizon


def ml_walkforward_reference(strategy_key, df, pair, params, n_folds=5):
    """The app-side walk-forward number the replay EA reproduces (stitched OOS of
    the per-fold models, costed with the real-spread engine)."""
    from backtest.engine import run_backtest
    folds, pos, oos_start, _ = train_fold_models(strategy_key, df, params, n_folds)
    oos_idx = df.index[oos_start:]
    ps = pd.Series(pos, index=df.index)
    br = run_backtest(df.loc[oos_idx], ps.loc[oos_idx], pair)
    return folds, br.metrics, oos_idx[0]


def _model_mql5_suffixed(model, k):
    """model_to_mql5 with per-fold-unique symbol names, #defines stripped."""
    code = model_to_mql5(model, 0.5)
    code = "\n".join(ln for ln in code.split("\n")
                     if not ln.strip().startswith("#define"))
    code = code.replace("_entry_tree_", f"_ent_f{k}_tree_")
    code = code.replace("EntryScore", f"EntryScore_f{k}")
    code = code.replace("EntryProba", f"EntryProba_f{k}")
    return code


# The 26 research features (features.py build_features), recomputed in MQL5 at
# the last closed bar, in FEATURE_COLS order.
_FEATURES_MQL5 = r"""
void ComputeFeatures(double &f[]) {
   int i = g_n - 1;
   ArrayResize(f, 26);
   double rsi14[]; RSI_(14, rsi14);
   double rsi7[];  RSI_(7, rsi7);
   double pk[], pd_[]; Stochastic_(14, 3, pk, pd_);
   double mln[], msg[], mh[]; MACD_(12, 26, 9, mln, msg, mh);
   double adx[], pdi[], mdi[]; ADX_(14, adx, pdi, mdi);
   double atr[]; ATR_(14, atr);
   double bmid[], bup[], blo[], bw[]; Bollinger_(20, 2.0, bmid, bup, blo, bw);
   double zs[]; ZScore_(20, zs);
   double cci[]; CCI_(20, cci);
   double wr[];  WilliamsR_(14, wr);
   double vip[], vim[]; Vortex_(14, vip, vim);
   double kmid[], kup[], klo[]; Keltner_(20, 2.0, kmid, kup, klo);
   double sma50[]; SMA_(g_close, 50, sma50);
   double ema20[]; EmaSpan(g_close, 20, ema20);
   double ret[]; ArrayResize(ret, g_n); ret[0] = 0.0;
   for(int j = 1; j < g_n; j++)
      ret[j] = (g_close[j-1] != 0.0) ? g_close[j]/g_close[j-1] - 1.0 : 0.0;
   double vol20[]; RollStd(ret, 20, vol20);
   double c = g_close[i];
   f[0]=rsi14[i]; f[1]=rsi7[i]; f[2]=pk[i]; f[3]=pd_[i];
   f[4]=(c!=0.0)? mh[i]/c : 0.0;
   f[5]=adx[i]; f[6]=pdi[i]-mdi[i];
   f[7]=(c!=0.0)? atr[i]/c : 0.0;
   f[8]=bw[i];
   f[9]=((bup[i]-blo[i])!=0.0)? (c-bmid[i])/(bup[i]-blo[i]) : 0.0;
   f[10]=zs[i]; f[11]=cci[i]; f[12]=wr[i];
   f[13]=vip[i]-vim[i];
   f[14]=((kup[i]-klo[i])!=0.0)? (c-kmid[i])/(kup[i]-klo[i]) : 0.0;
   f[15]=(i>=3)? rsi14[i]-rsi14[i-3] : 0.0;
   f[16]=(i>=5 && g_close[i-5]!=0.0)? c/g_close[i-5]-1.0 : 0.0;
   f[17]=(i>=10 && g_close[i-10]!=0.0)? c/g_close[i-10]-1.0 : 0.0;
   f[18]=(i>=1 && g_close[i-1]!=0.0)? c/g_close[i-1]-1.0 : 0.0;
   f[19]=(sma50[i]!=0.0)? c/sma50[i]-1.0 : 0.0;
   f[20]=(ema20[i]!=0.0)? c/ema20[i]-1.0 : 0.0;
   f[21]=vol20[i];
   f[22]=(c!=0.0)? (g_high[i]-g_low[i])/c : 0.0;
   MqlDateTime dt; TimeToStruct((datetime)g_time[i], dt);
   double hh = dt.hour + dt.min/60.0;
   f[23]=MathSin(2.0*M_PI*hh/24.0);
   f[24]=MathCos(2.0*M_PI*hh/24.0);
   f[25]=(double)dt.day_of_week;
}
"""


def build_ml_ea_source(strategy_key, df, pair, tf, params, dataset="mt5",
                       targets=None, warmup=2000):
    """Full compilable .mq5 for an ML strategy: features + transpiled model + band."""
    strat = get_strategy(strategy_key)
    band = float(params.get("band", 0.04))
    model = train_final_model(strategy_key, df, params)
    model_code = model_to_mql5(model, 0.5)   # defines EntryProba(f[])

    raw = f"""
int RawSignal() {{
   if(g_n < 80) return 0;
   double f[]; ComputeFeatures(f);
   double p = EntryProba(f);
   if(p > {0.5 + band:.6f}) return 1;
   if(p < {0.5 - band:.6f}) return -1;
   return 0;
}}"""

    t = targets or {}

    def _tv(k, fmt="{:.2f}"):
        v = t.get(k)
        try:
            return fmt.format(float(v)) if v == v and v is not None else "n/a"
        except (TypeError, ValueError):
            return "n/a"

    targets_line = (
        f"walk-forward OOS: Sharpe {_tv('sharpe')}, PF {_tv('profit_factor')}, "
        f"{_tv('trades_per_week')} trades/wk | LightGBM trained on FULL history "
        f"(horizon {int(params.get('horizon', 6))}, band {band}). This is a static "
        f"snapshot -- the walk-forward edge depends on PERIODIC re-fitting, so "
        f"regenerate this EA as new data arrives.")
    magic = 200000000 + zlib.crc32(f"{strategy_key}_{pair}_{tf}".encode()) % 100000000

    header = EA_HEADER.format(
        title=f"{strategy_key}_{pair}_{tf}.mq5",
        strategy_name=strat.name, strategy_key=strategy_key,
        pair=pair, tf=tf, dataset=dataset,
        params_line=", ".join(f"{k}={v}" for k, v in params.items()) or "defaults",
        targets_line=targets_line, ml_include="", magic=magic, warmup=warmup,
        risk_inputs=RISK_INPUTS.format(
            use_risk="false", stop_mult="2.0", target_mult="0.0", atr_n=14,
            use_vt="false", vol_target="0.15", max_leverage="3.0"),
        extra_inputs="\n")
    target_fn = "\nint TargetPosition() { return RawSignal(); }"

    src = (header + INDICATOR_LIB + NO_RISK_FUNCS + NO_ML_GATE
           + "\n" + model_code + "\n" + _FEATURES_MQL5 + "\n" + raw
           + "\n" + target_fn + EA_ENGINE)
    return src.replace("—", "--").replace("·", "*").replace("≥", ">=")


def build_ml_replay_ea_source(strategy_key, df, pair, tf, params, dataset="mt5",
                              targets=None, warmup=2000, n_folds=5):
    """Walk-forward REPLAY EA for an ML strategy: bakes each fold's model behind
    date guards, so a single Strategy Tester run over the walk-forward OOS window
    reproduces the app's honest walk-forward number (like the rules replay EA).
    Each fold's model saw ONLY data before its window — no look-ahead."""
    strat = get_strategy(strategy_key)
    band = float(params.get("band", 0.04))
    folds, metrics, oos_start_time = ml_walkforward_reference(
        strategy_key, df, pair, params, n_folds)
    active = [(i, fd) for i, fd in enumerate(folds) if fd["model"] is not None]
    if not active:
        raise RuntimeError("not enough data to train walk-forward fold models")

    model_blocks = [_model_mql5_suffixed(fd["model"], i) for i, fd in active]

    disp = ["\ndouble _ml_proba(const double &f[]) {",
            "   datetime t = (datetime)g_time[g_n-1];"]
    for i, fd in active[:-1]:
        te = pd.Timestamp(fd["test_end"]).strftime("%Y.%m.%d %H:%M:%S")
        disp.append(f"   if(t <= D'{te}') return EntryProba_f{i}(f);   // fold {i}")
    last_i = active[-1][0]
    disp.append(f"   return EntryProba_f{last_i}(f);                    // last fold thereafter")
    disp.append("}")
    dispatcher = "\n".join(disp)

    raw = f"""
int RawSignal() {{
   if(g_n < 80) return 0;
   double f[]; ComputeFeatures(f);
   double p = _ml_proba(f);
   if(p > {0.5 + band:.6f}) return 1;
   if(p < {0.5 - band:.6f}) return -1;
   return 0;
}}"""

    t = targets or metrics or {}

    def _tv(k, fmt="{:.2f}"):
        v = t.get(k)
        try:
            return fmt.format(float(v)) if v == v and v is not None else "n/a"
        except (TypeError, ValueError):
            return "n/a"

    win = (f"{pd.Timestamp(oos_start_time).strftime('%Y.%m.%d')} -> "
           f"{pd.Timestamp(active[-1][1]['test_end']).strftime('%Y.%m.%d')}")
    targets_line = (
        f"WALK-FORWARD REPLAY ({len(active)} folds, date-switched models). "
        f"Reproduces the app's walk-forward OOS: Sharpe {_tv('sharpe')}, "
        f"PF {_tv('profit_factor')}, {_tv('trades_per_week')} trades/wk. "
        f"Strategy-Test over {win} -- each fold's model was trained ONLY on data "
        f"before its window, so testing THAT window is the honest comparison "
        f"(the full history would mix models). Re-generate as new data arrives.")
    magic = 200000000 + zlib.crc32(f"replay_{strategy_key}_{pair}_{tf}".encode()) % 100000000

    header = EA_HEADER.format(
        title=f"WFReplay_{strategy_key}_{pair}_{tf}.mq5",
        strategy_name=strat.name + " (walk-forward replay)", strategy_key=strategy_key,
        pair=pair, tf=tf, dataset=dataset,
        params_line=", ".join(f"{k}={v}" for k, v in params.items()) or "defaults",
        targets_line=targets_line, ml_include="", magic=magic, warmup=warmup,
        risk_inputs=RISK_INPUTS.format(
            use_risk="false", stop_mult="2.0", target_mult="0.0", atr_n=14,
            use_vt="false", vol_target="0.15", max_leverage="3.0"),
        extra_inputs="\n")
    target_fn = "\nint TargetPosition() { return RawSignal(); }"

    src = (header + INDICATOR_LIB + NO_RISK_FUNCS + NO_ML_GATE
           + "\n" + "\n".join(model_blocks) + "\n" + _FEATURES_MQL5
           + "\n" + dispatcher + "\n" + raw + "\n" + target_fn + EA_ENGINE)
    return src.replace("—", "--").replace("·", "*").replace("≥", ">=")
