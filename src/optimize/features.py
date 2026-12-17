"""Point-in-time feature matrix used by the ML entry-signal filter.

Every column at bar *t* is computable from data up to and including *t* (no
look-ahead), so a model trained on these features and applied at entry bars is
tradeable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .. import indicators as ind
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import indicators as ind


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low = df["close"], df["high"], df["low"]
    f = pd.DataFrame(index=df.index)

    f["rsi_14"] = ind.rsi(close, 14)
    f["rsi_7"] = ind.rsi(close, 7)
    k, d = ind.stochastic(high, low, close, 14, 3)
    f["stoch_k"], f["stoch_d"] = k, d
    _, _, hist = ind.macd(close)
    f["macd_hist"] = hist / close
    adx_line, plus_di, minus_di = ind.adx(high, low, close, 14)
    f["adx"] = adx_line
    f["di_diff"] = plus_di - minus_di

    atr14 = ind.atr(high, low, close, 14)
    f["atr_pct"] = atr14 / close
    mid, upper, lower, width = ind.bollinger(close, 20, 2.0)
    f["bb_width"] = width
    f["bb_pos"] = (close - mid) / (upper - lower).replace(0.0, np.nan)
    f["zscore_20"] = ind.zscore(close, 20)

    f["cci_20"] = ind.cci(high, low, close, 20)
    f["williams_r"] = ind.williams_r(high, low, close, 14)
    vip, vim = ind.vortex(high, low, close, 14)
    f["vortex_diff"] = vip - vim
    kmid, kup, klo = ind.keltner(high, low, close, 20, 2.0)
    f["keltner_pos"] = (close - kmid) / (kup - klo).replace(0.0, np.nan)
    f["rsi_slope"] = ind.rsi(close, 14).diff(3)

    f["mom_5"] = close.pct_change(5)
    f["mom_10"] = close.pct_change(10)
    f["ret_1"] = close.pct_change(1)
    f["dist_sma50"] = close / ind.sma(close, 50) - 1.0
    f["dist_ema20"] = close / ind.ema(close, 20) - 1.0
    f["vol_20"] = close.pct_change().rolling(20).std()
    f["range_pct"] = (high - low) / close

    # Calendar features (cyclical)
    hour = df.index.hour + df.index.minute / 60.0
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["dow"] = df.index.dayofweek.astype(float)

    return f.replace([np.inf, -np.inf], np.nan)


FEATURE_COLS = [
    "rsi_14", "rsi_7", "stoch_k", "stoch_d", "macd_hist", "adx", "di_diff",
    "atr_pct", "bb_width", "bb_pos", "zscore_20", "cci_20", "williams_r",
    "vortex_diff", "keltner_pos", "rsi_slope", "mom_5", "mom_10", "ret_1",
    "dist_sma50", "dist_ema20", "vol_20", "range_pct",
    "hour_sin", "hour_cos", "dow",
]
