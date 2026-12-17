"""Vectorised technical indicators (pure pandas/numpy — no external TA lib).

Every function takes/returns pandas objects aligned to the input index so they
compose cleanly and are safe for vectorised backtesting (no look-ahead: values at
bar t use only data up to and including t).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Moving averages
# ---------------------------------------------------------------------------
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1)
    return s.rolling(n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


# ---------------------------------------------------------------------------
# Momentum / oscillators
# ---------------------------------------------------------------------------
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    roll_up = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    roll_down = down.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = roll_up / roll_down.replace(0.0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def stochastic(high, low, close, k: int = 14, d: int = 3):
    ll = low.rolling(k, min_periods=k).min()
    hh = high.rolling(k, min_periods=k).max()
    pct_k = 100 * (close - ll) / (hh - ll).replace(0.0, np.nan)
    pct_d = pct_k.rolling(d, min_periods=d).mean()
    return pct_k, pct_d


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def momentum(close: pd.Series, n: int = 10) -> pd.Series:
    return close.pct_change(n)


def roc(close: pd.Series, n: int = 10) -> pd.Series:
    return close.pct_change(n) * 100


# ---------------------------------------------------------------------------
# Volatility / trend strength
# ---------------------------------------------------------------------------
def true_range(high, low, close) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)


def atr(high, low, close, n: int = 14) -> pd.Series:
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(high, low, close, n: int = 14):
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = true_range(high, low, close)
    atr_n = tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(
        alpha=1 / n, adjust=False, min_periods=n).mean() / atr_n
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(
        alpha=1 / n, adjust=False, min_periods=n).mean() / atr_n
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_line = dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return adx_line, plus_di, minus_di


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std()
    upper = mid + k * sd
    lower = mid - k * sd
    width = (upper - lower) / mid
    return mid, upper, lower, width


def donchian(high, low, n: int = 20):
    upper = high.rolling(n, min_periods=n).max()
    lower = low.rolling(n, min_periods=n).min()
    mid = (upper + lower) / 2
    return upper, lower, mid


def zscore(close: pd.Series, n: int = 20) -> pd.Series:
    mean = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std()
    return (close - mean) / sd.replace(0.0, np.nan)


# ---------------------------------------------------------------------------
# Composite / regime indicators
# ---------------------------------------------------------------------------
def supertrend(high, low, close, n: int = 10, mult: float = 3.0):
    """Return (supertrend_line, direction) where direction is +1 up / -1 down."""
    atr_n = atr(high, low, close, n)
    hl2 = (high + low) / 2
    upper = hl2 + mult * atr_n
    lower = hl2 - mult * atr_n

    st = pd.Series(index=close.index, dtype=float)
    dir_ = pd.Series(index=close.index, dtype=float)
    final_upper = upper.copy()
    final_lower = lower.copy()
    c = close.values
    fu, fl = final_upper.values, final_lower.values
    for i in range(1, len(close)):
        fu[i] = min(upper.iloc[i], fu[i - 1]) if c[i - 1] <= fu[i - 1] else upper.iloc[i]
        fl[i] = max(lower.iloc[i], fl[i - 1]) if c[i - 1] >= fl[i - 1] else lower.iloc[i]
    d = np.ones(len(close))
    stv = np.full(len(close), np.nan)
    for i in range(1, len(close)):
        if c[i] > fu[i]:
            d[i] = 1
        elif c[i] < fl[i]:
            d[i] = -1
        else:
            d[i] = d[i - 1]
        stv[i] = fl[i] if d[i] == 1 else fu[i]
    st[:] = stv
    dir_[:] = d
    return st, dir_


def ichimoku(high, low, close, conv: int = 9, base: int = 26, span_b: int = 52):
    conv_line = (high.rolling(conv).max() + low.rolling(conv).min()) / 2
    base_line = (high.rolling(base).max() + low.rolling(base).min()) / 2
    span_a = ((conv_line + base_line) / 2).shift(base)
    span_b_line = ((high.rolling(span_b).max() + low.rolling(span_b).min()) / 2).shift(base)
    return conv_line, base_line, span_a, span_b_line


def cci(high, low, close, n: int = 20) -> pd.Series:
    tp = (high + low + close) / 3
    ma = tp.rolling(n, min_periods=n).mean()
    mad = (tp - ma).abs().rolling(n, min_periods=n).mean()
    return (tp - ma) / (0.015 * mad.replace(0.0, np.nan))


def williams_r(high, low, close, n: int = 14) -> pd.Series:
    hh = high.rolling(n, min_periods=n).max()
    ll = low.rolling(n, min_periods=n).min()
    return -100 * (hh - close) / (hh - ll).replace(0.0, np.nan)


def keltner(high, low, close, n: int = 20, mult: float = 2.0):
    mid = ema(close, n)
    rng = atr(high, low, close, n)
    return mid, mid + mult * rng, mid - mult * rng


def vortex(high, low, close, n: int = 14):
    tr = true_range(high, low, close)
    vmp = (high - low.shift(1)).abs()
    vmm = (low - high.shift(1)).abs()
    tr_n = tr.rolling(n, min_periods=n).sum()
    vip = vmp.rolling(n, min_periods=n).sum() / tr_n
    vim = vmm.rolling(n, min_periods=n).sum() / tr_n
    return vip, vim


def psar(high, low, af_step: float = 0.02, af_max: float = 0.2) -> pd.Series:
    h, l = high.values, low.values
    n = len(high)
    sar = np.zeros(n)
    if n == 0:
        return pd.Series(sar, index=high.index)
    bull = True
    af = af_step
    ep = h[0]
    sar[0] = l[0]
    for i in range(1, n):
        sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
        if bull:
            if l[i] < sar[i]:
                bull = False
                sar[i] = ep
                ep = l[i]
                af = af_step
            else:
                if h[i] > ep:
                    ep = h[i]
                    af = min(af + af_step, af_max)
                sar[i] = min(sar[i], l[i - 1], l[max(i - 2, 0)])
        else:
            if h[i] > sar[i]:
                bull = True
                sar[i] = ep
                ep = h[i]
                af = af_step
            else:
                if l[i] < ep:
                    ep = l[i]
                    af = min(af + af_step, af_max)
                sar[i] = max(sar[i], h[i - 1], h[max(i - 2, 0)])
    return pd.Series(sar, index=high.index)
