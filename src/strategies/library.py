"""The built-in single strategies (26). Each exposes a small Optuna search space.

Classic indicator strategies first; modern price-action / smart-money concepts
(Fair Value Gap, Order Block, liquidity sweep, engulfing) after; cross-market
correlation confirmation at the bottom.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .. import indicators as ind
    from .base import Param, Strategy, register, positions_from_entries
except ImportError:  # running as a script
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import indicators as ind
    from strategies.base import Param, Strategy, register, positions_from_entries


@register
class MACrossover(Strategy):
    key, name, category = "ma_crossover", "MA Crossover", "trend"
    params = [
        Param("fast", "int", 5, 50, 1, 12),
        Param("slow", "int", 20, 200, 5, 50),
        Param("ma_type", "categorical", choices=["ema", "sma"], default="ema"),
    ]

    def _signals(self, df, p):
        f = min(p["fast"], p["slow"] - 1)
        ma = ind.ema if p["ma_type"] == "ema" else ind.sma
        fast, slow = ma(df["close"], f), ma(df["close"], p["slow"])
        return pd.Series(np.where(fast > slow, 1.0, -1.0), index=df.index)


@register
class RSIReversal(Strategy):
    key, name, category = "rsi_reversal", "RSI Reversal", "mean-reversion"
    params = [
        Param("n", "int", 5, 30, 1, 14),
        Param("oversold", "int", 15, 40, 1, 30),
        Param("overbought", "int", 60, 85, 1, 70),
    ]

    def _signals(self, df, p):
        r = ind.rsi(df["close"], p["n"])
        return positions_from_entries(
            df.index,
            long_entry=r < p["oversold"], long_exit=r > 50,
            short_entry=r > p["overbought"], short_exit=r < 50)


@register
class MACDTrend(Strategy):
    key, name, category = "macd", "MACD", "momentum"
    params = [
        Param("fast", "int", 6, 20, 1, 12),
        Param("slow", "int", 20, 50, 1, 26),
        Param("signal", "int", 5, 15, 1, 9),
    ]

    def _signals(self, df, p):
        fast = min(p["fast"], p["slow"] - 1)
        line, sig, _ = ind.macd(df["close"], fast, p["slow"], p["signal"])
        return pd.Series(np.where(line > sig, 1.0, -1.0), index=df.index)


@register
class BollingerReversion(Strategy):
    key, name, category = "bollinger", "Bollinger Reversion", "mean-reversion"
    params = [
        Param("n", "int", 10, 40, 1, 20),
        Param("k", "float", 1.5, 3.0, 0.1, 2.0),
    ]

    def _signals(self, df, p):
        mid, upper, lower, _ = ind.bollinger(df["close"], p["n"], p["k"])
        c = df["close"]
        return positions_from_entries(
            df.index,
            long_entry=c < lower, long_exit=c >= mid,
            short_entry=c > upper, short_exit=c <= mid)


@register
class DonchianBreakout(Strategy):
    key, name, category = "donchian", "Donchian Breakout", "breakout"
    params = [
        Param("entry_n", "int", 10, 60, 1, 20),
        Param("exit_n", "int", 5, 30, 1, 10),
    ]

    def _signals(self, df, p):
        up, lo, _ = ind.donchian(df["high"], df["low"], p["entry_n"])
        ex_up, ex_lo, _ = ind.donchian(df["high"], df["low"], p["exit_n"])
        c = df["close"]
        long_entry = c > up.shift(1)
        short_entry = c < lo.shift(1)
        return positions_from_entries(
            df.index,
            long_entry=long_entry, long_exit=c < ex_lo.shift(1),
            short_entry=short_entry, short_exit=c > ex_up.shift(1))


@register
class StochasticCross(Strategy):
    key, name, category = "stochastic", "Stochastic", "mean-reversion"
    params = [
        Param("k", "int", 5, 21, 1, 14),
        Param("d", "int", 2, 6, 1, 3),
        Param("oversold", "int", 10, 35, 1, 20),
        Param("overbought", "int", 65, 90, 1, 80),
    ]

    def _signals(self, df, p):
        pk, pd_ = ind.stochastic(df["high"], df["low"], df["close"], p["k"], p["d"])
        cross_up = (pk > pd_) & (pk.shift(1) <= pd_.shift(1))
        cross_dn = (pk < pd_) & (pk.shift(1) >= pd_.shift(1))
        return positions_from_entries(
            df.index,
            long_entry=cross_up & (pk < p["oversold"] + 15), long_exit=pk > 50,
            short_entry=cross_dn & (pk > p["overbought"] - 15), short_exit=pk < 50)


@register
class ADXTrend(Strategy):
    key, name, category = "adx_trend", "ADX + DI", "trend"
    params = [
        Param("n", "int", 7, 30, 1, 14),
        Param("adx_thresh", "int", 15, 40, 1, 25),
    ]

    def _signals(self, df, p):
        adx_line, plus_di, minus_di = ind.adx(df["high"], df["low"], df["close"], p["n"])
        strong = adx_line > p["adx_thresh"]
        long = strong & (plus_di > minus_di)
        short = strong & (minus_di > plus_di)
        return pd.Series(np.where(long, 1.0, np.where(short, -1.0, 0.0)), index=df.index)


@register
class IchimokuTrend(Strategy):
    key, name, category = "ichimoku", "Ichimoku", "trend"
    params = [
        Param("conv", "int", 5, 20, 1, 9),
        Param("base", "int", 20, 60, 1, 26),
        Param("span_b", "int", 40, 120, 2, 52),
    ]

    def _signals(self, df, p):
        conv, base, span_a, span_b = ind.ichimoku(
            df["high"], df["low"], df["close"], p["conv"], p["base"], p["span_b"])
        c = df["close"]
        cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)
        long = (c > cloud_top) & (conv > base)
        short = (c < cloud_bot) & (conv < base)
        return pd.Series(np.where(long, 1.0, np.where(short, -1.0, 0.0)), index=df.index)


@register
class ZScoreReversion(Strategy):
    key, name, category = "zscore", "Z-Score Reversion", "mean-reversion"
    params = [
        Param("n", "int", 10, 60, 1, 20),
        Param("entry", "float", 1.0, 3.0, 0.1, 2.0),
    ]

    def _signals(self, df, p):
        z = ind.zscore(df["close"], p["n"])
        return positions_from_entries(
            df.index,
            long_entry=z < -p["entry"], long_exit=z >= 0,
            short_entry=z > p["entry"], short_exit=z <= 0)


@register
class SuperTrendFollow(Strategy):
    key, name, category = "supertrend", "SuperTrend", "trend"
    params = [
        Param("n", "int", 7, 20, 1, 10),
        Param("mult", "float", 1.5, 4.0, 0.1, 3.0),
    ]

    def _signals(self, df, p):
        _, direction = ind.supertrend(df["high"], df["low"], df["close"], p["n"], p["mult"])
        return direction.fillna(0.0)


@register
class KeltnerBreakout(Strategy):
    key, name, category = "keltner", "Keltner Breakout", "breakout"
    params = [
        Param("n", "int", 10, 40, 1, 20),
        Param("mult", "float", 1.0, 3.0, 0.1, 2.0),
    ]

    def _signals(self, df, p):
        mid, up, lo = ind.keltner(df["high"], df["low"], df["close"], p["n"], p["mult"])
        c = df["close"]
        return positions_from_entries(
            df.index,
            long_entry=c > up, long_exit=c < mid,
            short_entry=c < lo, short_exit=c > mid)


@register
class CCIReversal(Strategy):
    key, name, category = "cci", "CCI Reversal", "mean-reversion"
    params = [
        Param("n", "int", 10, 40, 1, 20),
        Param("thresh", "int", 80, 200, 5, 100),
    ]

    def _signals(self, df, p):
        c = ind.cci(df["high"], df["low"], df["close"], p["n"])
        return positions_from_entries(
            df.index,
            long_entry=c < -p["thresh"], long_exit=c > 0,
            short_entry=c > p["thresh"], short_exit=c < 0)


@register
class WilliamsR(Strategy):
    key, name, category = "williams_r", "Williams %R", "mean-reversion"
    params = [
        Param("n", "int", 7, 30, 1, 14),
        Param("oversold", "int", -95, -70, 1, -80),
        Param("overbought", "int", -30, -5, 1, -20),
    ]

    def _signals(self, df, p):
        wr = ind.williams_r(df["high"], df["low"], df["close"], p["n"])
        return positions_from_entries(
            df.index,
            long_entry=wr < p["oversold"], long_exit=wr > -50,
            short_entry=wr > p["overbought"], short_exit=wr < -50)


@register
class VortexTrend(Strategy):
    key, name, category = "vortex", "Vortex", "trend"
    params = [Param("n", "int", 7, 30, 1, 14)]

    def _signals(self, df, p):
        vip, vim = ind.vortex(df["high"], df["low"], df["close"], p["n"])
        return pd.Series(np.where(vip > vim, 1.0, -1.0), index=df.index)


@register
class ParabolicSAR(Strategy):
    key, name, category = "psar", "Parabolic SAR", "trend"
    params = [
        Param("af_step", "float", 0.01, 0.05, 0.01, 0.02),
        Param("af_max", "float", 0.1, 0.4, 0.05, 0.2),
    ]

    def _signals(self, df, p):
        sar = ind.psar(df["high"], df["low"], p["af_step"], p["af_max"])
        return pd.Series(np.where(df["close"] > sar, 1.0, -1.0), index=df.index)


# ---------------------------------------------------------------------------
# Momentum / trend additions
# ---------------------------------------------------------------------------
@register
class TimeSeriesMomentum(Strategy):
    key, name, category = "tsmom", "TS Momentum", "momentum"
    params = [
        Param("n", "int", 5, 120, 1, 24),
        Param("thresh", "float", 0.0, 0.02, 0.0005, 0.0),
    ]

    def _signals(self, df, p):
        r = df["close"] / df["close"].shift(p["n"]) - 1.0
        return pd.Series(np.where(r > p["thresh"], 1.0,
                                  np.where(r < -p["thresh"], -1.0, 0.0)),
                         index=df.index)


@register
class EMARibbon(Strategy):
    key, name, category = "ema_ribbon", "EMA Ribbon", "trend"
    params = [
        Param("fast", "int", 3, 15, 1, 6),
        Param("mid", "int", 10, 40, 1, 13),
        Param("slow", "int", 30, 150, 5, 48),
    ]

    def _signals(self, df, p):
        s_n = p["slow"]
        m_n = min(p["mid"], s_n - 1)
        f_n = min(p["fast"], m_n - 1)
        c = df["close"]
        f, m, s = ind.ema(c, f_n), ind.ema(c, m_n), ind.ema(c, s_n)
        long = (f > m) & (m > s)
        short = (f < m) & (m < s)
        return pd.Series(np.where(long, 1.0, np.where(short, -1.0, 0.0)),
                         index=df.index)


@register
class HeikinAshiTrend(Strategy):
    key, name, category = "heikin_ashi", "Heikin-Ashi", "trend"
    params = [
        Param("n_confirm", "int", 1, 4, 1, 2),
        Param("smooth_n", "int", 1, 10, 1, 1),
    ]

    def _signals(self, df, p):
        o, h, l, c = df["open"], df["high"], df["low"], df["close"]
        if p["smooth_n"] > 1:
            o, h, l, c = (ind.ema(x, p["smooth_n"]) for x in (o, h, l, c))
        ha_close = (o + h + l + c) / 4.0
        # ha_open[t] = (ha_open[t-1] + ha_close[t-1]) / 2  ==  EWM(alpha=.5) of
        # the lagged ha_close — identical recursion, vectorised.
        ha_open = ha_close.shift(1).ewm(alpha=0.5, adjust=False).mean()
        green = (ha_close > ha_open).astype(float)
        k = p["n_confirm"]
        all_green = green.rolling(k).sum() == k
        all_red = (1 - green).rolling(k).sum() == k
        sig = pd.Series(np.where(all_green, 1.0, np.where(all_red, -1.0, np.nan)),
                        index=df.index)
        return sig.ffill().fillna(0.0)  # hold until the opposite colour confirms


# ---------------------------------------------------------------------------
# Price-action / smart-money concepts (Fair Value Gap, Order Block, sweeps…)
# ---------------------------------------------------------------------------
def _event_positions(index, long_ev, short_ev, long_stop, short_stop, close, hold_n):
    """Enter on signal-event bars; exit on a close beyond the trade's protective
    level (captured at entry), a time stop of ``hold_n`` bars, or an opposite
    event (which reverses)."""
    pos = np.zeros(len(index))
    cur, stop, age = 0, np.nan, 0
    for i in range(len(index)):
        if cur == 1:
            age += 1
            if close[i] < stop or age >= hold_n or short_ev[i]:
                cur = 0
        elif cur == -1:
            age += 1
            if close[i] > stop or age >= hold_n or long_ev[i]:
                cur = 0
        if cur == 0:
            if long_ev[i]:
                cur, stop, age = 1, long_stop[i], 0
            elif short_ev[i]:
                cur, stop, age = -1, short_stop[i], 0
        pos[i] = cur
    return pd.Series(pos, index=index)


def _zone_retest(n, formed, z_hi, z_lo, high, low, close, bullish, max_age):
    """First-touch retest events against the latest formed zone on one side.

    A bullish zone (support) fires when price dips into it (low <= hi) while the
    close holds at/above its base; it dies on a close below the base, on expiry
    after ``max_age`` bars, or once traded. Bearish is the mirror image."""
    ev = np.zeros(n, dtype=bool)
    lvl = np.full(n, np.nan)
    hi = lo = np.nan
    born = -1
    for i in range(n):
        if born >= 0 and i - born > max_age:
            born = -1
        if born >= 0 and i > born:
            if bullish:
                if low[i] <= hi and close[i] >= lo:
                    ev[i], lvl[i], born = True, lo, -1
                elif close[i] < lo:
                    born = -1
            else:
                if high[i] >= lo and close[i] <= hi:
                    ev[i], lvl[i], born = True, hi, -1
                elif close[i] > hi:
                    born = -1
        if formed[i]:
            hi, lo, born = z_hi[i], z_lo[i], i
    return ev, lvl


@register
class FairValueGap(Strategy):
    key, name, category = "fvg", "Fair Value Gap", "price-action"
    params = [
        Param("min_gap_atr", "float", 0.0, 1.5, 0.05, 0.3),
        Param("max_age", "int", 5, 60, 1, 20),
        Param("hold_n", "int", 4, 72, 2, 24),
    ]

    def _signals(self, df, p):
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        a = ind.atr(df["high"], df["low"], df["close"], 14).values
        n = len(df)
        h2 = np.concatenate([[np.nan, np.nan], h[:-2]])
        l2 = np.concatenate([[np.nan, np.nan], l[:-2]])
        with np.errstate(invalid="ignore"):
            # 3-candle imbalance: bullish gap when low[t] clears high[t-2]
            bull_form = (l - h2) > p["min_gap_atr"] * a
            bear_form = (l2 - h) > p["min_gap_atr"] * a
        long_ev, long_stop = _zone_retest(n, bull_form, l, h2, h, l, c,
                                          True, p["max_age"])
        short_ev, short_stop = _zone_retest(n, bear_form, l2, h, h, l, c,
                                            False, p["max_age"])
        return _event_positions(df.index, long_ev, short_ev, long_stop,
                                short_stop, c, p["hold_n"])


@register
class OrderBlock(Strategy):
    key, name, category = "order_block", "Order Block", "price-action"
    params = [
        Param("disp_mult", "float", 0.5, 3.0, 0.1, 1.0),
        Param("disp_win", "int", 2, 10, 1, 5),
        Param("max_age", "int", 10, 80, 2, 40),
        Param("hold_n", "int", 4, 72, 2, 24),
    ]

    def _signals(self, df, p):
        o = df["open"].values
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        a = ind.atr(df["high"], df["low"], df["close"], 14).values
        n = len(df)
        lev = np.zeros(n, dtype=bool)
        les = np.full(n, np.nan)
        sev = np.zeros(n, dtype=bool)
        ses = np.full(n, np.nan)
        # bull side: last bearish candle before an upward displacement
        bc = -1
        bconf = np.nan
        bhi = blo = np.nan
        bborn = -1
        # bear side: last bullish candle before a downward displacement
        sc = -1
        sconf = np.nan
        shi = slo = np.nan
        sborn = -1
        for i in range(n):
            if bborn >= 0 and i - bborn > p["max_age"]:
                bborn = -1
            if bborn >= 0 and i > bborn:
                if l[i] <= bhi and c[i] >= blo:      # retest into the block
                    lev[i], les[i], bborn = True, blo, -1
                elif c[i] < blo:                     # block broken
                    bborn = -1
            elif bc >= 0:
                if i - bc > p["disp_win"]:
                    bc = -1
                elif c[i] > bconf:                   # displacement confirms the block
                    bhi, blo, bborn = h[bc], l[bc], i
                    bc = -1

            if sborn >= 0 and i - sborn > p["max_age"]:
                sborn = -1
            if sborn >= 0 and i > sborn:
                if h[i] >= slo and c[i] <= shi:
                    sev[i], ses[i], sborn = True, shi, -1
                elif c[i] > shi:
                    sborn = -1
            elif sc >= 0:
                if i - sc > p["disp_win"]:
                    sc = -1
                elif c[i] < sconf:
                    shi, slo, sborn = h[sc], l[sc], i
                    sc = -1

            if c[i] < o[i]:                          # bearish candle -> bull-OB candidate
                bc, bconf = i, h[i] + p["disp_mult"] * a[i]
            elif c[i] > o[i]:                        # bullish candle -> bear-OB candidate
                sc, sconf = i, l[i] - p["disp_mult"] * a[i]
        return _event_positions(df.index, lev, sev, les, ses, c, p["hold_n"])


@register
class LiquiditySweep(Strategy):
    key, name, category = "liq_sweep", "Liquidity Sweep", "price-action"
    params = [
        Param("n", "int", 10, 100, 2, 20),
        Param("hold_n", "int", 2, 48, 2, 12),
    ]

    def _signals(self, df, p):
        h, l, c = df["high"], df["low"], df["close"]
        prior_low = l.rolling(p["n"]).min().shift(1)
        prior_high = h.rolling(p["n"]).max().shift(1)
        # stop-hunt reversal: wick through the level, close back inside
        long_ev = ((l < prior_low) & (c > prior_low)).fillna(False).values
        short_ev = ((h > prior_high) & (c < prior_high)).fillna(False).values
        return _event_positions(df.index, long_ev, short_ev, l.values, h.values,
                                c.values, p["hold_n"])


@register
class EngulfingTrend(Strategy):
    key, name, category = "engulfing", "Engulfing", "price-action"
    params = [
        Param("trend_n", "int", 20, 200, 5, 50),
        Param("min_body_atr", "float", 0.0, 1.5, 0.05, 0.5),
        Param("mode", "categorical", choices=["trend", "reversal"], default="trend"),
        Param("hold_n", "int", 2, 48, 2, 12),
    ]

    def _signals(self, df, p):
        o, c = df["open"], df["close"]
        a = ind.atr(df["high"], df["low"], c, 14)
        body = (c - o).abs()
        bull = ((c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1))
                & (o <= c.shift(1)) & (body > p["min_body_atr"] * a))
        bear = ((c < o) & (c.shift(1) > o.shift(1)) & (c <= o.shift(1))
                & (o >= c.shift(1)) & (body > p["min_body_atr"] * a))
        ema_t = ind.ema(c, p["trend_n"])
        if p["mode"] == "trend":
            bull, bear = bull & (c > ema_t), bear & (c < ema_t)
        else:
            bull, bear = bull & (c < ema_t), bear & (c > ema_t)
        return _event_positions(df.index, bull.fillna(False).values,
                                bear.fillna(False).values, df["low"].values,
                                df["high"].values, c.values, p["hold_n"])


# ---------------------------------------------------------------------------
# Support / resistance strategies
# ---------------------------------------------------------------------------
@register
class PivotSR(Strategy):
    key, name, category = "pivot_sr", "Pivot S/R", "support-resistance"
    params = [
        Param("levels", "categorical", choices=["pivot", "prev_extreme"],
              default="pivot"),
        Param("mode", "categorical", choices=["fade", "break"], default="fade"),
        Param("hold_n", "int", 2, 48, 2, 12),
    ]

    def _signals(self, df, p):
        # previous completed session: day for intraday bars, week for daily bars
        step = df.index.to_series().diff().median()
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # to_period drops tz (UTC) — intended
            per = df.index.to_period("D" if step <= pd.Timedelta("4h") else "W")
        agg = pd.DataFrame({
            "H": df["high"].groupby(per).max(),
            "L": df["low"].groupby(per).min(),
            "C": df["close"].groupby(per).last(),
        }).shift(1)
        prev = agg.reindex(per)
        prev.index = df.index
        pp = (prev["H"] + prev["L"] + prev["C"]) / 3.0
        if p["levels"] == "pivot":
            up, dn = 2 * pp - prev["L"], 2 * pp - prev["H"]   # R1 / S1
        else:
            up, dn = prev["H"], prev["L"]                     # prior high / low
        h, l, c = df["high"], df["low"], df["close"]
        if p["mode"] == "fade":
            long_ev = ((l <= dn) & (c >= dn)).fillna(False).values
            short_ev = ((h >= up) & (c <= up)).fillna(False).values
            long_stop, short_stop = l.values, h.values
        else:  # break: first close through the level; failed break exits
            long_ev = ((c > up) & (c.shift(1) <= up.shift(1))).fillna(False).values
            short_ev = ((c < dn) & (c.shift(1) >= dn.shift(1))).fillna(False).values
            long_stop, short_stop = up.values, dn.values
        return _event_positions(df.index, long_ev, short_ev, long_stop,
                                short_stop, c.values, p["hold_n"])


@register
class SwingSR(Strategy):
    key, name, category = "swing_sr", "Swing S/R", "support-resistance"
    params = [
        Param("k", "int", 2, 15, 1, 5),
        Param("tol_atr", "float", 0.0, 1.0, 0.05, 0.1),
        Param("mode", "categorical", choices=["bounce", "break"], default="bounce"),
        Param("hold_n", "int", 2, 60, 2, 16),
    ]

    def _signals(self, df, p):
        k = p["k"]
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        a = ind.atr(df["high"], df["low"], df["close"], 14).values
        win = 2 * k + 1
        # a swing point is the extreme of a window centred on it; it only becomes
        # KNOWN k bars later (handled in the loop below -> no look-ahead)
        is_sh = (df["high"] == df["high"].rolling(win, center=True).max()).values
        is_sl = (df["low"] == df["low"].rolling(win, center=True).min()).values
        n = len(df)
        long_ev = np.zeros(n, dtype=bool)
        short_ev = np.zeros(n, dtype=bool)
        long_stop = np.full(n, np.nan)
        short_stop = np.full(n, np.nan)
        res = sup = np.nan
        above_res = below_sup = False
        bounce = p["mode"] == "bounce"
        for i in range(n):
            j = i - k
            if j >= 0:
                if is_sh[j]:
                    res, above_res = h[j], False
                if is_sl[j]:
                    sup, below_sup = l[j], False
            tol = p["tol_atr"] * a[i] if a[i] == a[i] else 0.0
            if bounce:
                if sup == sup and l[i] <= sup + tol and c[i] >= sup:
                    long_ev[i], long_stop[i] = True, l[i]
                if res == res and h[i] >= res - tol and c[i] <= res:
                    short_ev[i], short_stop[i] = True, h[i]
            else:  # break: first close through the level since being on the other side
                if res == res:
                    now = c[i] > res + tol
                    if now and not above_res:
                        long_ev[i], long_stop[i] = True, res
                    above_res = now
                if sup == sup:
                    now = c[i] < sup - tol
                    if now and not below_sup:
                        short_ev[i], short_stop[i] = True, sup
                    below_sup = now
        return _event_positions(df.index, long_ev, short_ev, long_stop,
                                short_stop, c, p["hold_n"])


@register
class RoundNumberSR(Strategy):
    key, name, category = "round_sr", "Round-Number S/R", "support-resistance"
    params = [
        Param("g", "int", 1, 50, 1, 10),
        Param("tol_atr", "float", 0.0, 0.5, 0.05, 0.1),
        Param("hold_n", "int", 2, 48, 2, 12),
    ]

    def _signals(self, df, p):
        h, l, c = df["high"], df["low"], df["close"]
        a = ind.atr(h, l, c, 14)
        # auto-scaled psychological grid: ~10 pips for FX, ~$1 for gold, per unit g
        px = float(np.nanmedian(c.values))
        base = 10.0 ** (np.floor(np.log10(px)) - 3)
        grid = p["g"] * base
        sup = np.floor(c / grid) * grid
        res = np.ceil(c / grid) * grid
        tol = p["tol_atr"] * a
        long_ev = ((l <= sup + tol) & (c > sup)).fillna(False).values
        short_ev = ((h >= res - tol) & (c < res)).fillna(False).values
        return _event_positions(df.index, long_ev, short_ev, l.values, h.values,
                                c.values, p["hold_n"])


# ---------------------------------------------------------------------------
# Intraday session strategies (need sub-daily bars; inert on daily data).
# Sessions are the data's natural day boundary — MT5 server time makes that
# the 5 clean 24h FX sessions per week.
# ---------------------------------------------------------------------------
@register
class OpeningRangeBreakout(Strategy):
    key, name, category = "orb", "Opening Range Breakout", "intraday"
    params = [
        Param("or_bars", "int", 2, 16, 1, 6),
        Param("buf_atr", "float", 0.0, 1.0, 0.1, 0.1),
    ]

    def _signals(self, df, p):
        day = df.index.normalize()
        barn = pd.Series(0.0, index=df.index).groupby(day).cumcount()
        k = p["or_bars"]
        orh = df["high"].where(barn < k).groupby(day).transform("max")
        orl = df["low"].where(barn < k).groupby(day).transform("min")
        buf = p["buf_atr"] * ind.atr(df["high"], df["low"], df["close"], 14).fillna(0.0)
        c, up, dn = df["close"], orh + buf, orl - buf
        ok = barn >= k                       # opening range fully formed
        le = (ok & (c > up) & (c.shift(1) <= up.shift(1))).fillna(False)
        se = (ok & (c < dn) & (c.shift(1) >= dn.shift(1))).fillna(False)
        nd = pd.Series(day, index=df.index).ne(pd.Series(day, index=df.index).shift(1))
        return positions_from_entries(df.index, le, nd, se, nd)  # flat at session roll


@register
class SessionVWAP(Strategy):
    key, name, category = "vwap", "Session VWAP", "intraday"
    params = [
        Param("k_atr", "float", 0.5, 3.0, 0.25, 1.5),
        Param("atr_n", "int", 7, 28, 1, 14),
        Param("mode", "categorical", choices=["fade", "trend"], default="fade"),
    ]

    def _signals(self, df, p):
        day = df.index.normalize()
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        vol = df["volume"].clip(lower=0.0)
        vwap = (tp * vol).groupby(day).cumsum() / vol.groupby(day).cumsum().replace(0.0, np.nan)
        dev = df["close"] - vwap
        band = p["k_atr"] * ind.atr(df["high"], df["low"], df["close"], p["atr_n"])
        if p["mode"] == "fade":              # stretch from VWAP -> revert to it
            le, lx = dev < -band, dev >= 0
            se, sx = dev > band, dev <= 0
        else:                                # decisive break -> ride that side
            le, lx = dev > band, dev < 0
            se, sx = dev < -band, dev > 0
        return positions_from_entries(df.index, le.fillna(False), lx.fillna(False),
                                      se.fillna(False), sx.fillna(False))


@register
class SqueezeBreakout(Strategy):
    key, name, category = "squeeze", "Squeeze Breakout", "breakout"
    params = [
        Param("n", "int", 12, 30, 1, 20),
        Param("bb_k", "float", 1.5, 2.5, 0.25, 2.0),
        Param("kc_k", "float", 1.0, 2.5, 0.25, 1.5),
        Param("mom_n", "int", 4, 24, 1, 12),
        Param("min_sq", "int", 3, 20, 1, 6),
    ]

    def _signals(self, df, p):
        _, up, lo, _ = ind.bollinger(df["close"], p["n"], p["bb_k"])
        _, kup, klo = ind.keltner(df["high"], df["low"], df["close"], p["n"], p["kc_k"])
        squeeze = (up < kup) & (lo > klo)    # BB inside Keltner = volatility coil
        sustained = squeeze.rolling(p["min_sq"]).sum() == p["min_sq"]
        fired = (~squeeze) & sustained.shift(1, fill_value=False)
        mom = df["close"] - df["close"].shift(p["mom_n"])
        le, se = fired & (mom > 0), fired & (mom < 0)
        return positions_from_entries(df.index, le.fillna(False), (mom < 0).fillna(False),
                                      se.fillna(False), (mom > 0).fillna(False))


# ---------------------------------------------------------------------------
# Cross-market: currency-correlation confirmation / lead-lag catch-up
# ---------------------------------------------------------------------------
# Economically-linked peers per symbol, with the expected correlation sign in
# the target's terms.  Chosen for structural reasons (shared legs, triangular
# identities, commodity blocs), not fitted:
#   EURUSD~GBPUSD share the anti-USD leg (+); USDCHF is EURUSD's near-mirror
#   through EURCHF stability (−); AUDUSD~NZDUSD is the strongest FX pair
#   correlation; XAUUSD~XAGUSD precious-metal bloc; USDCAD moves against the
#   commodity currencies; JPY crosses share the yen leg; EURGBP≈EURUSD/GBPUSD,
#   EURAUD≈EURUSD/AUDUSD, EURCHF≈EURUSD×USDCHF by triangular arithmetic.
# Peers missing from a dataset are skipped; a rolling-correlation gate drops
# any peer whose realized correlation stops behaving as expected, so the
# static map only proposes — the data disposes.
PEER_MAP: dict[str, list[tuple[str, int]]] = {
    "EURUSD": [("GBPUSD", 1), ("USDCHF", -1), ("AUDUSD", 1)],
    "GBPUSD": [("EURUSD", 1), ("USDCHF", -1), ("GBPJPY", 1)],
    "USDJPY": [("EURJPY", 1), ("GBPJPY", 1), ("USDCHF", 1)],
    "AUDUSD": [("NZDUSD", 1), ("XAUUSD", 1), ("USDCAD", -1)],
    "NZDUSD": [("AUDUSD", 1), ("USDCAD", -1), ("XAUUSD", 1)],
    "USDCAD": [("AUDUSD", -1), ("NZDUSD", -1), ("USDCHF", 1)],
    "USDCHF": [("EURUSD", -1), ("USDJPY", 1), ("EURCHF", 1)],
    "EURJPY": [("USDJPY", 1), ("GBPJPY", 1), ("EURUSD", 1)],
    "GBPJPY": [("USDJPY", 1), ("EURJPY", 1), ("GBPUSD", 1)],
    "XAUUSD": [("XAGUSD", 1), ("AUDUSD", 1), ("EURUSD", 1)],
    # MT5-dataset extras (skipped automatically where data is absent)
    "XAGUSD": [("XAUUSD", 1), ("AUDUSD", 1)],
    "XAUEUR": [("XAUUSD", 1), ("XAGUSD", 1)],
    "EURGBP": [("EURUSD", 1), ("GBPUSD", -1)],
    "EURAUD": [("EURUSD", 1), ("AUDUSD", -1)],
    "EURCHF": [("EURUSD", 1), ("USDCHF", 1)],
    "BTCUSD": [("NDAQ", 1)],
    "ESP35": [("NDAQ", 1)],
}
_PEER_ALIAS = {"XAUUSDS": "XAUUSD", "XAUUSDMICRO": "XAUUSD"}


def _peer_close(processed_dir: str, symbol: str, tf: str):
    """Peer close series from the same dataset/timeframe (cached, None if absent)."""
    from pathlib import Path
    key = (processed_dir, symbol, tf)
    if key not in _PEER_CLOSE_CACHE:
        p = Path(processed_dir) / f"{symbol}_{tf}.parquet"
        _PEER_CLOSE_CACHE[key] = (pd.read_parquet(p, columns=["close"])["close"]
                                  if p.exists() else None)
    return _PEER_CLOSE_CACHE[key]


_PEER_CLOSE_CACHE: dict = {}


def _roll_z(s: pd.Series, n: int) -> pd.Series:
    """Trailing z-score: distance from the rolling mean in rolling stds."""
    return (s - s.rolling(n).mean()) / s.rolling(n).std().replace(0.0, np.nan)


@register
class CrossPairConfirm(Strategy):
    """Confirm (or anticipate) a move using correlated peer pairs.

    A sign-adjusted basket of peers is built each bar: every peer is weighted
    by its realized rolling correlation with the target (zeroed below
    ``min_corr``), and its ``mom_n``-bar momentum z-score enters the basket in
    the target's terms.  Two modes:

    confirm — trade the target's own momentum only while the peer basket
              agrees (classic currency-correlation confirmation).
    catchup — when the basket has moved but the target lags (basket-vs-target
              z gap), enter in the basket's direction and hold until the gap
              converges (lead-lag anticipation: the peers *forecast* the pair).

    The pair/dataset context arrives via ``df.attrs`` (set by the data
    loaders); without it — or without peers in the dataset — the strategy
    stays flat.
    """
    key, name, category = "corr_confirm", "Cross-Pair Confirmation", "cross-market"
    params = [
        Param("mom_n", "int", 4, 48, 2, 12),
        Param("corr_n", "int", 60, 400, 20, 200),
        Param("min_corr", "float", 0.2, 0.7, 0.05, 0.4),
        Param("z_enter", "float", 0.5, 2.5, 0.25, 1.0),
        Param("z_exit", "float", 0.0, 0.75, 0.25, 0.25),
        Param("mode", "categorical", choices=["confirm", "catchup"],
              default="confirm"),
    ]

    def _signals(self, df, p):
        pair = df.attrs.get("pair")
        pdir = df.attrs.get("processed_dir")
        tf = df.attrs.get("timeframe")
        peers = PEER_MAP.get(_PEER_ALIAS.get(pair, pair), [])
        flat = pd.Series(0.0, index=df.index)
        if not (pair and pdir and tf and peers):
            return flat

        n, m = p["corr_n"], p["mom_n"]
        tgt_ret1 = df["close"].pct_change()
        z_tgt = _roll_z(df["close"].pct_change(m), n).fillna(0.0)

        num = pd.Series(0.0, index=df.index)
        den = pd.Series(0.0, index=df.index)
        for sym, sign in peers:
            if sym == pair:
                continue
            cl = _peer_close(pdir, sym, tf)
            if cl is None:
                continue
            # align on the *given* window's index only — peer bars beyond the
            # last visible target bar are dropped, so truncated walk-forward
            # views can never see the future through a peer
            aligned = cl.reindex(df.index).ffill()
            w = (tgt_ret1.rolling(n).corr(aligned.pct_change()) * sign)
            w = w.where(w >= p["min_corr"], 0.0).fillna(0.0)
            z_peer = (_roll_z(aligned.pct_change(m), n) * sign).fillna(0.0)
            num += w * z_peer
            den += w
        if not (den > 0).any():
            return flat
        basket = num / den.replace(0.0, np.nan)
        z_bkt = _roll_z(basket, n).fillna(0.0)

        ze = p["z_enter"]
        zx = min(p["z_exit"], 0.8 * ze)   # exit must sit inside the entry band
        if p["mode"] == "confirm":
            le = (z_tgt > ze) & (z_bkt > ze)
            se = (z_tgt < -ze) & (z_bkt < -ze)
            lx = np.minimum(z_tgt, z_bkt) < zx     # confirmation lost
            sx = np.maximum(z_tgt, z_bkt) > -zx
        else:  # catchup: peers moved, target lags -> trade the convergence
            gap = z_bkt - z_tgt
            le = (gap > ze) & (z_bkt > 0)
            se = (gap < -ze) & (z_bkt < 0)
            lx = gap < zx
            sx = gap > -zx
        return positions_from_entries(df.index, le, lx, se, sx)


# ---------------------------------------------------------------------------
# Machine-learning direct-prediction strategies (blank slate — no rules).
# The model trains walk-forward INSIDE _signals (only on bars before each block),
# so the positions it returns are leak-free for any slice the app hands it. The
# app then optimises its hyper-params, walk-forward-validates, ML-filters, and
# stress-audits it exactly like any rules strategy.
# ---------------------------------------------------------------------------
_ML_PROBA_CACHE: dict = {}
_ML_INITIAL_FRAC = 0.40   # first 40% trains the first model; predict the rest WF
_ML_FOLDS = 4


def _ml_features(df):
    try:
        from ..optimize.features import build_features, FEATURE_COLS
    except ImportError:
        from optimize.features import build_features, FEATURE_COLS
    return build_features(df)[FEATURE_COLS]


def _ml_triple_barrier(df, atr, h, k):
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


def _ml_walkforward_proba(df, horizon, label_mode, tb_k):
    """P(up) over the walk-forward region (NaN before the first model). Cached by
    (slice signature, horizon, mode, tb_k) so changing only the band is free."""
    sig = (len(df), int(df.index[0].value), int(df.index[-1].value),
           int(horizon), label_mode, round(float(tb_k), 3))
    hit = _ML_PROBA_CACHE.get(sig)
    if hit is not None:
        return hit
    import lightgbm as lgb
    feats = _ml_features(df)
    close = df["close"]
    if label_mode == "triple":
        atr = ind.atr(df["high"], df["low"], df["close"], 14)
        tb = _ml_triple_barrier(df, atr, horizon, tb_k)
        label = np.where(tb > 0, 1, 0)
        valid = (tb != 0) & ~np.isnan(tb)
    else:
        fwd = close.shift(-int(horizon)) / close - 1.0
        label = (fwd > 0).astype(int).values
        valid = fwd.notna().values
    X = feats.values
    med = np.nan_to_num(feats.median().values)
    fvalid = ~np.isnan(X).any(axis=1)
    n = len(df)
    proba = np.full(n, np.nan)
    start = int(n * _ML_INITIAL_FRAC)
    bounds = np.linspace(start, n, _ML_FOLDS + 1).astype(int)
    for k in range(_ML_FOLDS):
        te0, te1 = bounds[k], bounds[k + 1]
        trm = fvalid & valid
        trm[max(te0 - int(horizon), 0):] = False        # purge + only past bars
        if trm.sum() < 400 or len(np.unique(label[trm])) < 2:
            continue
        Xtr = np.where(np.isnan(X[trm]), med, X[trm])
        model = lgb.LGBMClassifier(
            n_estimators=120, num_leaves=15, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.8, min_child_samples=40, class_weight="balanced",
            random_state=42, verbosity=-1)
        model.fit(Xtr, label[trm])
        te = np.arange(te0, te1)
        Xte = np.where(np.isnan(X[te]), med, X[te])
        proba[te] = model.predict_proba(Xte)[:, 1]
    ps = pd.Series(proba, index=df.index)
    if len(_ML_PROBA_CACHE) > 48:
        _ML_PROBA_CACHE.clear()
    _ML_PROBA_CACHE[sig] = ps
    return ps


def _ml_positions(df, proba, band):
    p = proba.values
    pos = np.where(p > 0.5 + band, 1.0, np.where(p < 0.5 - band, -1.0, 0.0))
    pos[np.isnan(p)] = 0.0
    return pd.Series(pos, index=df.index)


@register
class MLDirection(Strategy):
    key, name, category = "ml_direction", "ML Direction (walk-forward)", "ml"
    params = [
        Param("horizon", "int", 3, 24, 1, 6),
        Param("band", "float", 0.0, 0.15, 0.01, 0.04),
    ]

    def _signals(self, df, p):
        proba = _ml_walkforward_proba(df, int(p["horizon"]), "direction", 1.0)
        return _ml_positions(df, proba, float(p["band"]))


@register
class MLTripleBarrier(Strategy):
    key, name, category = "ml_triple", "ML Triple-Barrier (walk-forward)", "ml"
    params = [
        Param("horizon", "int", 3, 24, 1, 6),
        Param("band", "float", 0.0, 0.15, 0.01, 0.04),
        Param("tb_k", "float", 0.5, 2.0, 0.1, 1.0),
    ]

    def _signals(self, df, p):
        proba = _ml_walkforward_proba(df, int(p["horizon"]), "triple", float(p["tb_k"]))
        return _ml_positions(df, proba, float(p["band"]))


# ===========================================================================
# Strategies ported from the SMC project (2026-09-15) so the ML app's stage-2
# ML entry filter can be applied to them too. Verbatim from Quant Research SMC
# library.py: SMC price-action (bos/choch/liq_pool_sweep/ote_zone/breaker_block),
# volume (vol_climax/vol_breakout/effort_result/obv_trend), forecast, and the
# adaptive-Bollinger regime switcher. Indicators + helpers already present here.
# ===========================================================================

def _swing_points(df, k):
    """Confirmed swing highs/lows via a centred window, available k bars after
    the fact (the confirmation lag every SMC strategy below respects to avoid
    look-ahead — identical to SwingSR's approach)."""
    win = 2 * k + 1
    is_sh = (df["high"] == df["high"].rolling(win, center=True).max()).values
    is_sl = (df["low"] == df["low"].rolling(win, center=True).min()).values
    return is_sh, is_sl


@register
class AdaptiveBollinger(Strategy):
    """Bollinger strategy that reads the market regime every bar and switches
    between three modes, applying whichever is most applicable:

      * reversion (weak trend, ADX < adx_lo): fade the bands back toward the mid.
      * breakout  (just after a Bollinger-in-Keltner volatility squeeze releases):
                  trade the direction of the band break.
      * trend     (strong trend, ADX >= adx_hi): ride the trend off the mid band,
                  taking the +DI/-DI side.

    Regime comes from ADX (trend strength) plus a squeeze detector (a volatility
    coil, BB inside Keltner), so the active mode follows the market rather than a
    fixed guess. Between the two ADX thresholds with no recent squeeze it holds
    (manages any open position back to the mid, opens nothing new).
    """
    key, name, category = ("bollinger_adaptive",
                           "Adaptive Bollinger (regime-switch)", "adaptive")
    params = [
        Param("n", "int", 10, 40, 1, 20),
        Param("k", "float", 1.5, 3.0, 0.1, 2.0),
        Param("kc_mult", "float", 1.0, 2.5, 0.1, 1.5),
        Param("adx_n", "int", 7, 30, 1, 14),
        Param("adx_lo", "float", 15.0, 30.0, 1.0, 20.0),
        Param("adx_hi", "float", 25.0, 45.0, 1.0, 30.0),
    ]
    BRK_HOLD = 3   # bars the breakout mode stays active after a squeeze fires

    def _signals(self, df, p):
        n = int(p["n"])
        mid, up, lo, _ = ind.bollinger(df["close"], n, p["k"])
        _, kup, klo = ind.keltner(df["high"], df["low"], df["close"], n, p["kc_mult"])
        adx, pdi, mdi = ind.adx(df["high"], df["low"], df["close"], int(p["adx_n"]))
        c = df["close"].values
        mid = mid.values; up = up.values; lo = lo.values
        kup = kup.values; klo = klo.values
        adx = adx.values; pdi = pdi.values; mdi = mdi.values
        adx_lo = float(p["adx_lo"]); adx_hi = float(p["adx_hi"]); brk = self.BRK_HOLD
        pos = np.zeros(len(df))
        cur = 0.0; sq_prev = False; since = 10 ** 9
        for i in range(len(df)):
            if (mid[i] != mid[i] or up[i] != up[i] or lo[i] != lo[i]
                    or adx[i] != adx[i] or kup[i] != kup[i] or klo[i] != klo[i]):
                cur = 0.0; sq_prev = False; since = 10 ** 9
                pos[i] = 0.0
                continue
            sq = (up[i] < kup[i]) and (lo[i] > klo[i])
            fired = (not sq) and sq_prev
            since = 0 if fired else since + 1
            a = adx[i]; px = c[i]
            if a >= adx_hi:                                    # trend-following
                if px > mid[i] and pdi[i] > mdi[i]:
                    tgt = 1.0
                elif px < mid[i] and mdi[i] > pdi[i]:
                    tgt = -1.0
                else:
                    tgt = 0.0
            elif since <= brk:                                 # breakout
                if px > up[i]:
                    tgt = 1.0
                elif px < lo[i]:
                    tgt = -1.0
                else:
                    tgt = cur
            elif a < adx_lo:                                   # reversion (fade)
                if cur <= 0 and px < lo[i]:
                    tgt = 1.0
                elif cur >= 0 and px > up[i]:
                    tgt = -1.0
                elif cur > 0 and px >= mid[i]:
                    tgt = 0.0
                elif cur < 0 and px <= mid[i]:
                    tgt = 0.0
                else:
                    tgt = cur
            else:                                              # ambiguous: manage to mid
                if cur > 0 and px >= mid[i]:
                    tgt = 0.0
                elif cur < 0 and px <= mid[i]:
                    tgt = 0.0
                else:
                    tgt = cur
            cur = tgt
            sq_prev = sq
            pos[i] = cur
        return pd.Series(pos, index=df.index)


@register
class BreakOfStructure(Strategy):
    """Break of Structure (BOS) — trend continuation.

    Tracks confirmed swing highs/lows. A bullish BOS fires when price closes
    beyond the last swing high while the structure was already making higher
    lows (an uptrend confirming itself); a bearish BOS mirrors it on swing
    lows during a downtrend. This is the "keep going" signal in SMC market-
    structure analysis, as opposed to CHoCH (below), which is the "reverse"
    signal on the same swing-point mechanics.
    """
    key, name, category = "bos", "Break of Structure", "price-action"
    params = [
        Param("k", "int", 2, 15, 1, 5),
        Param("hold_n", "int", 4, 72, 2, 24),
    ]

    def _signals(self, df, p):
        k = p["k"]
        c = df["close"].values
        n = len(df)
        is_sh, is_sl = _swing_points(df, k)

        long_ev = np.zeros(n, dtype=bool)
        short_ev = np.zeros(n, dtype=bool)
        long_stop = np.full(n, np.nan)
        short_stop = np.full(n, np.nan)

        last_sh = prev_sh = last_sl = prev_sl = np.nan
        above_sh = below_sl = False

        for i in range(n):
            j = i - k
            if j >= 0:
                if is_sh[j]:
                    prev_sh, last_sh = last_sh, df["high"].values[j]
                    above_sh = False
                if is_sl[j]:
                    prev_sl, last_sl = last_sl, df["low"].values[j]
                    below_sl = False

            if last_sh == last_sh and not above_sh and c[i] > last_sh:
                above_sh = True
                if last_sl == last_sl and prev_sl == prev_sl and last_sl > prev_sl:
                    long_ev[i], long_stop[i] = True, last_sl
            if last_sl == last_sl and not below_sl and c[i] < last_sl:
                below_sl = True
                if last_sh == last_sh and prev_sh == prev_sh and last_sh < prev_sh:
                    short_ev[i], short_stop[i] = True, last_sh

        return _event_positions(df.index, long_ev, short_ev, long_stop,
                                short_stop, c, p["hold_n"])


@register
class ChangeOfCharacter(Strategy):
    """Change of Character (CHoCH) — trend reversal.

    The mirror of BOS on the same swing mechanics: fires when price breaks a
    swing point AGAINST the prevailing structure — closing above the last
    swing high while the market had been making lower highs (downtrend), or
    below the last swing low while it had been making higher lows (uptrend).
    That contradiction is the SMC "character change" signal — the first sign
    the prevailing trend may be over.
    """
    key, name, category = "choch", "Change of Character", "price-action"
    params = [
        Param("k", "int", 2, 15, 1, 5),
        Param("hold_n", "int", 4, 72, 2, 20),
    ]

    def _signals(self, df, p):
        k = p["k"]
        c = df["close"].values
        n = len(df)
        is_sh, is_sl = _swing_points(df, k)

        long_ev = np.zeros(n, dtype=bool)
        short_ev = np.zeros(n, dtype=bool)
        long_stop = np.full(n, np.nan)
        short_stop = np.full(n, np.nan)

        last_sh = prev_sh = last_sl = prev_sl = np.nan
        above_sh = below_sl = False

        for i in range(n):
            j = i - k
            if j >= 0:
                if is_sh[j]:
                    prev_sh, last_sh = last_sh, df["high"].values[j]
                    above_sh = False
                if is_sl[j]:
                    prev_sl, last_sl = last_sl, df["low"].values[j]
                    below_sl = False

            # break above the last (lower) swing high while making lower
            # highs -> downtrend's structure just broke -> reversal long
            if last_sh == last_sh and not above_sh and c[i] > last_sh:
                above_sh = True
                if last_sh == last_sh and prev_sh == prev_sh and last_sh < prev_sh:
                    long_ev[i] = True
                    long_stop[i] = last_sl if last_sl == last_sl else df["low"].values[i]
            # break below the last (higher) swing low while making higher
            # lows -> uptrend's structure just broke -> reversal short
            if last_sl == last_sl and not below_sl and c[i] < last_sl:
                below_sl = True
                if last_sl == last_sl and prev_sl == prev_sl and last_sl > prev_sl:
                    short_ev[i] = True
                    short_stop[i] = last_sh if last_sh == last_sh else df["high"].values[i]

        return _event_positions(df.index, long_ev, short_ev, long_stop,
                                short_stop, c, p["hold_n"])


@register
class LiquidityPoolSweep(Strategy):
    """Liquidity Pool Sweep — equal highs / equal lows.

    Distinct from the plain ``liq_sweep`` strategy (which reacts to any
    n-bar rolling extreme): this specifically hunts for a *pool* — two swing
    points sitting within a tight tolerance of each other, the textbook
    "obvious" resting-stop cluster — then trades the sweep-and-reverse when
    price wicks beyond the pool and closes back inside it.
    """
    key, name, category = "liq_pool_sweep", "Liquidity Pool Sweep", "price-action"
    params = [
        Param("k", "int", 2, 12, 1, 4),
        Param("lookback", "int", 20, 150, 5, 60),
        Param("tol_atr", "float", 0.05, 0.6, 0.05, 0.15),
        Param("hold_n", "int", 2, 48, 2, 12),
    ]

    def _signals(self, df, p):
        k = p["k"]
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        a = ind.atr(df["high"], df["low"], df["close"], 14).values
        n = len(df)
        is_sh, is_sl = _swing_points(df, k)

        long_ev = np.zeros(n, dtype=bool)
        short_ev = np.zeros(n, dtype=bool)
        long_stop = np.full(n, np.nan)
        short_stop = np.full(n, np.nan)

        recent_sh: list[tuple[int, float]] = []
        recent_sl: list[tuple[int, float]] = []
        pool_hi = pool_lo = np.nan
        pool_hi_live = pool_lo_live = False

        for i in range(n):
            j = i - k
            if j >= 0:
                tol = p["tol_atr"] * a[j] if a[j] == a[j] else 0.0
                if is_sh[j]:
                    recent_sh = [(ii, pp) for ii, pp in recent_sh
                                if j - ii <= p["lookback"]]
                    match = next((pp for ii, pp in recent_sh
                                 if abs(pp - h[j]) <= tol), None)
                    if match is not None:
                        pool_hi, pool_hi_live = max(match, h[j]), True
                    recent_sh.append((j, h[j]))
                if is_sl[j]:
                    recent_sl = [(ii, pp) for ii, pp in recent_sl
                                if j - ii <= p["lookback"]]
                    match = next((pp for ii, pp in recent_sl
                                 if abs(pp - l[j]) <= tol), None)
                    if match is not None:
                        pool_lo, pool_lo_live = min(match, l[j]), True
                    recent_sl.append((j, l[j]))

            if pool_hi_live and pool_hi == pool_hi:
                if h[i] > pool_hi and c[i] < pool_hi:
                    short_ev[i], short_stop[i], pool_hi_live = True, h[i], False
                elif c[i] > pool_hi:
                    pool_hi_live = False
            if pool_lo_live and pool_lo == pool_lo:
                if l[i] < pool_lo and c[i] > pool_lo:
                    long_ev[i], long_stop[i], pool_lo_live = True, l[i], False
                elif c[i] < pool_lo:
                    pool_lo_live = False

        return _event_positions(df.index, long_ev, short_ev, long_stop,
                                short_stop, c, p["hold_n"])


@register
class PremiumDiscountOTE(Strategy):
    """Premium/Discount Zone — Optimal Trade Entry.

    Defines the active swing leg from the last two confirmed swing points and
    only trades inside its 62-79% Fibonacci retracement (the SMC "OTE" zone):
    the discount zone of an up-leg for longs, the premium zone of a down-leg
    for shorts. The zone is invalidated (no trade) if price breaks back
    through the leg's origin before retracing into it.
    """
    key, name, category = "ote_zone", "Premium/Discount OTE Zone", "price-action"
    params = [
        Param("k", "int", 2, 12, 1, 4),
        Param("ote_lo", "float", 0.55, 0.70, 0.01, 0.618),
        Param("ote_hi", "float", 0.72, 0.90, 0.01, 0.786),
        Param("hold_n", "int", 4, 72, 2, 20),
    ]

    def _signals(self, df, p):
        k = p["k"]
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        is_sh, is_sl = _swing_points(df, k)

        long_ev = np.zeros(n, dtype=bool)
        short_ev = np.zeros(n, dtype=bool)
        long_stop = np.full(n, np.nan)
        short_stop = np.full(n, np.nan)

        last_sh = last_sl = np.nan
        sh_time = sl_time = -1
        leg_dir = 0            # +1 = up-leg (sl -> sh); -1 = down-leg (sh -> sl)
        zone_used = True

        for i in range(n):
            j = i - k
            if j >= 0:
                if is_sh[j]:
                    last_sh, sh_time = h[j], j
                    if sl_time >= 0:
                        leg_dir, zone_used = 1, False
                if is_sl[j]:
                    last_sl, sl_time = l[j], j
                    if sh_time >= 0:
                        leg_dir, zone_used = -1, False

            valid_range = (last_sh == last_sh and last_sl == last_sl
                          and last_sh > last_sl)
            if leg_dir == 1 and valid_range and not zone_used:
                rng = last_sh - last_sl
                retr = (last_sh - c[i]) / rng
                if c[i] < last_sl:
                    zone_used = True
                elif p["ote_lo"] <= retr <= p["ote_hi"]:
                    long_ev[i], long_stop[i], zone_used = True, last_sl, True
            if leg_dir == -1 and valid_range and not zone_used:
                rng = last_sh - last_sl
                retr = (c[i] - last_sl) / rng
                if c[i] > last_sh:
                    zone_used = True
                elif p["ote_lo"] <= retr <= p["ote_hi"]:
                    short_ev[i], short_stop[i], zone_used = True, last_sh, True

        return _event_positions(df.index, long_ev, short_ev, long_stop,
                                short_stop, c, p["hold_n"])


@register
class BreakerBlock(Strategy):
    """Breaker Block — a failed order block, retested from the other side.

    Builds a candidate order block exactly like ``order_block`` (last
    opposite-coloured candle before a displacement move), but instead of
    trading a retest of the still-valid block, waits for the block to be
    INVALIDATED (price closes back through it) — at which point its polarity
    flips (former demand becomes supply, or vice versa) — and trades the
    retest of that flipped zone. A distinct SMC concept from a plain order
    block: it's a *failure* pattern, not a continuation pattern.
    """
    key, name, category = "breaker_block", "Breaker Block", "price-action"
    params = [
        Param("disp_mult", "float", 0.5, 3.0, 0.1, 1.0),
        Param("disp_win", "int", 2, 10, 1, 5),
        Param("max_age", "int", 10, 100, 5, 50),
        Param("hold_n", "int", 4, 72, 2, 24),
    ]

    def _signals(self, df, p):
        o = df["open"].values
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        a = ind.atr(df["high"], df["low"], df["close"], 14).values
        n = len(df)

        long_ev = np.zeros(n, dtype=bool)
        short_ev = np.zeros(n, dtype=bool)
        long_stop = np.full(n, np.nan)
        short_stop = np.full(n, np.nan)

        bc = sc = -1
        bconf = sconf = np.nan
        bhi = blo = np.nan
        shi = slo = np.nan
        bob_active = sob_active = False
        brk_bear_hi = brk_bear_lo = np.nan
        brk_bull_hi = brk_bull_lo = np.nan
        brk_bear_born = brk_bull_born = -1

        for i in range(n):
            if c[i] < o[i]:
                bc, bconf = i, h[i] + p["disp_mult"] * a[i]
            elif c[i] > o[i]:
                sc, sconf = i, l[i] - p["disp_mult"] * a[i]

            if bc >= 0 and i - bc <= p["disp_win"] and c[i] > bconf:
                bhi, blo, bob_active, bc = h[bc], l[bc], True, -1
            elif bc >= 0 and i - bc > p["disp_win"]:
                bc = -1
            if sc >= 0 and i - sc <= p["disp_win"] and c[i] < sconf:
                shi, slo, sob_active, sc = h[sc], l[sc], True, -1
            elif sc >= 0 and i - sc > p["disp_win"]:
                sc = -1

            if bob_active and c[i] < blo:                 # bull OB fails -> bearish breaker
                brk_bear_hi, brk_bear_lo, brk_bear_born = bhi, blo, i
                bob_active = False
            if sob_active and c[i] > shi:                 # bear OB fails -> bullish breaker
                brk_bull_hi, brk_bull_lo, brk_bull_born = shi, slo, i
                sob_active = False

            if brk_bear_born >= 0:
                if i - brk_bear_born > p["max_age"]:
                    brk_bear_born = -1
                elif i > brk_bear_born and h[i] >= brk_bear_lo and c[i] <= brk_bear_hi:
                    short_ev[i], short_stop[i], brk_bear_born = True, brk_bear_hi, -1
                elif i > brk_bear_born and c[i] > brk_bear_hi:
                    brk_bear_born = -1
            if brk_bull_born >= 0:
                if i - brk_bull_born > p["max_age"]:
                    brk_bull_born = -1
                elif i > brk_bull_born and l[i] <= brk_bull_hi and c[i] >= brk_bull_lo:
                    long_ev[i], long_stop[i], brk_bull_born = True, brk_bull_lo, -1
                elif i > brk_bull_born and c[i] < brk_bull_lo:
                    brk_bull_born = -1

        return _event_positions(df.index, long_ev, short_ev, long_stop,
                                short_stop, c, p["hold_n"])


@register
class VolumeClimaxReversal(Strategy):
    """Volume Climax Reversal — exhaustion at an extreme.

    A *selling climax* is a new local low on abnormally high tick volume where
    price still closes in the upper half of the bar (participation spiked but
    sellers couldn't hold it down — buyers absorbed). Fade it long; mirror for
    a buying climax. Volume-triggered, not price-triggered — distinct from the
    price-only mean-reversion strategies.
    """
    key, name, category = "vol_climax", "Volume Climax Reversal", "volume"
    params = [
        Param("vol_n", "int", 10, 100, 5, 30),
        Param("vol_mult", "float", 1.5, 5.0, 0.25, 2.5),
        Param("ext_n", "int", 5, 60, 1, 20),
        Param("hold_n", "int", 2, 48, 2, 12),
    ]

    def _signals(self, df, p):
        h, l, c = df["high"], df["low"], df["close"]
        vol = df["volume"]
        rel = vol / vol.rolling(p["vol_n"]).mean()
        spike = (rel > p["vol_mult"]).fillna(False)
        new_low = (l <= l.rolling(p["ext_n"]).min().shift(1)).fillna(False)
        new_high = (h >= h.rolling(p["ext_n"]).max().shift(1)).fillna(False)
        rng = (h - l).replace(0, np.nan)
        close_pos = ((c - l) / rng).fillna(0.5)
        long_ev = (spike & new_low & (close_pos > 0.5)).values
        short_ev = (spike & new_high & (close_pos < 0.5)).values
        return _event_positions(df.index, long_ev, short_ev, l.values, h.values,
                                c.values, p["hold_n"])


@register
class VolumeBreakout(Strategy):
    """Volume-Confirmed Breakout — only trust breakouts backed by participation.

    A Donchian-style break of the prior ``entry_n``-bar high/low, but taken
    ONLY when the breakout bar's tick volume exceeds ``vol_mult`` × its rolling
    average. Directly attacks the false-breakout problem plain Donchian suffers:
    a break on thin volume is ignored.
    """
    key, name, category = "vol_breakout", "Volume Breakout", "volume"
    params = [
        Param("entry_n", "int", 10, 80, 2, 20),
        Param("vol_n", "int", 10, 100, 5, 30),
        Param("vol_mult", "float", 1.0, 3.0, 0.1, 1.5),
        Param("hold_n", "int", 4, 72, 2, 24),
    ]

    def _signals(self, df, p):
        h, l, c = df["high"], df["low"], df["close"]
        up = h.rolling(p["entry_n"]).max().shift(1)
        dn = l.rolling(p["entry_n"]).min().shift(1)
        vol = df["volume"]
        hivol = (vol > p["vol_mult"] * vol.rolling(p["vol_n"]).mean()).fillna(False)
        long_ev = ((c > up) & hivol).fillna(False).values
        short_ev = ((c < dn) & hivol).fillna(False).values
        return _event_positions(df.index, long_ev, short_ev, dn.values, up.values,
                                c.values, p["hold_n"])


@register
class EffortVsResult(Strategy):
    """Effort vs Result — Wyckoff absorption.

    High *effort* (volume z-score above ``vol_z``) that produces little *result*
    (bar-range z-score below ``rng_z``) means a lot of participation was absorbed
    without moving price — a turning tell. Direction is taken from where the bar
    closed within its range (buyers vs sellers absorbing). A microstructure
    divergence signal with no price-geometry analogue.
    """
    key, name, category = "effort_result", "Effort vs Result", "volume"
    params = [
        Param("n", "int", 20, 120, 5, 50),
        Param("vol_z", "float", 1.0, 3.0, 0.25, 1.5),
        Param("rng_z", "float", -2.0, 0.0, 0.25, -0.5),
        Param("hold_n", "int", 2, 48, 2, 12),
    ]

    def _signals(self, df, p):
        h, l, c = df["high"], df["low"], df["close"]
        vol = df["volume"]
        n = p["n"]
        vz = (vol - vol.rolling(n).mean()) / vol.rolling(n).std(ddof=1)
        rng = (h - l)
        rz = (rng - rng.rolling(n).mean()) / rng.rolling(n).std(ddof=1)
        absorption = (vz > p["vol_z"]) & (rz < p["rng_z"])
        close_pos = ((c - l) / rng.replace(0, np.nan)).fillna(0.5)
        long_ev = (absorption & (close_pos > 0.5)).fillna(False).values
        short_ev = (absorption & (close_pos < 0.5)).fillna(False).values
        return _event_positions(df.index, long_ev, short_ev, l.values, h.values,
                                c.values, p["hold_n"])


@register
class OBVTrend(Strategy):
    """On-Balance Volume Trend — trade the volume-flow, not the price.

    OBV accumulates each bar's tick volume signed by the close-to-close
    direction, turning participation into a running flow series. Trading a
    fast/slow EMA crossover OF THAT SERIES rides accumulation/distribution —
    a trend signal derived from volume flow rather than price level.
    """
    key, name, category = "obv_trend", "OBV Trend", "volume"
    params = [
        Param("fast", "int", 5, 40, 1, 12),
        Param("slow", "int", 20, 120, 5, 40),
        Param("mode", "categorical", choices=["trend", "reversion"], default="trend"),
    ]

    def _signals(self, df, p):
        c = df["close"]
        vol = df["volume"]
        direction = np.sign(c.diff().fillna(0.0))
        obv = (direction * vol).cumsum()
        fast = min(p["fast"], p["slow"] - 1)
        obv_f = ind.ema(obv, fast)
        obv_s = ind.ema(obv, p["slow"])
        sig = pd.Series(np.where(obv_f > obv_s, 1.0, -1.0), index=df.index)
        return -sig if p["mode"] == "reversion" else sig


@register
class DailyForecast(Strategy):
    """Daily Forecast (linear-trend) — forecast the day's direction from the
    recent INTRADAY price action, take one position for the day, re-forecast at
    the next day's open.

    Crucially the forecast reads the finer timeframe the strategy runs on (the
    last ``lr_n`` *intraday bars* leading into the day), not a coarse string of
    daily closes — that's how a real "where's the day headed" call is made, from
    the momentum going in. Run it on 1h / 30m / 15m and the forecast genuinely
    differs by timeframe. The LR slope is the classic linear-extrapolation
    forecast; an ATR "confidence" filter stays flat when the read is too weak;
    ``fade`` mode tests reversion instead of continuation.

    Honest note: daily direction forecasting on liquid markets is close to
    random — this goes through the same walk-forward + Stress Lab as everything
    else, and is not assumed to have an edge until it clears them.
    """
    key, name, category = "forecast", "Daily Forecast (LR)", "forecast"
    params = [
        Param("lr_n", "int", 6, 120, 2, 24),        # lookback in INTRADAY BARS
        Param("thresh_atr", "float", 0.0, 1.5, 0.05, 0.2),
        Param("mode", "categorical", choices=["trend", "fade"], default="trend"),
    ]

    def _signals(self, df, p):
        n = int(p["lr_n"])
        c = df["close"].values
        a = ind.atr(df["high"], df["low"], df["close"], 14).values
        day_ids = df.index.floor("D").astype(np.int64).values   # server-day id per bar
        w = np.arange(n) - (n - 1) / 2.0
        denom = float((w * w).sum()) or 1.0
        thr_mult = float(p["thresh_atr"])
        fade = p["mode"] == "fade"
        pos = np.zeros(len(df))
        cur_day = None
        day_dir = 0.0
        for i in range(len(df)):
            if day_ids[i] != cur_day:              # first bar of a new day
                cur_day = day_ids[i]
                # forecast from the last n INTRADAY closes leading into the day
                if i >= n - 1 and a[i] == a[i]:
                    y = c[i - n + 1:i + 1]
                    slope = float(w @ y) / denom
                    day_dir = (1.0 if slope > 0 else -1.0) \
                        if abs(slope) >= thr_mult * a[i] else 0.0
                    if fade:
                        day_dir = -day_dir
                else:
                    day_dir = 0.0
            pos[i] = day_dir                        # hold the forecast all day
        return pd.Series(pos, index=df.index)


# ---------------------------------------------------------------------------
# PB EMA (Multi-Time-Frame) — approximation of @FFriZz's protected TradingView
# indicator "PB EMA (MTF view)". The MA (EMA / double / triple) is computed on a
# HIGHER timeframe (every htf_mult current bars aggregated) and stepped onto the
# current chart using only COMPLETED higher-TF bars (no look-ahead). Trade the
# price vs that line: long above, short below ("buy above the line, sell below").
# ---------------------------------------------------------------------------
@register
class PBEmaMTF(Strategy):
    key, name, category = "pb_ema_mtf", "PB EMA (MTF trend)", "trend"
    params = [
        Param("ema_n", "int", 5, 100, 1, 20),      # MA length (on the higher TF)
        Param("htf_mult", "int", 2, 12, 1, 4),     # higher TF = htf_mult x current
        Param("ma_type", "categorical", choices=["ema", "dema", "tema"],
              default="ema"),
    ]

    @staticmethod
    def _ma(s, span, kind):
        e1 = ind.ema(s, span)
        if kind == "ema":
            return e1
        e2 = ind.ema(e1, span)
        if kind == "dema":
            return 2 * e1 - e2
        e3 = ind.ema(e2, span)
        return 3 * e1 - 3 * e2 + e3                 # tema

    def _signals(self, df, p):
        c = df["close"].values
        n = len(df)
        mult = max(2, int(p["htf_mult"]))
        gid = np.arange(n) // mult                  # higher-TF block id per bar
        complete = n // mult
        if complete < 3:
            return pd.Series(np.zeros(n), index=df.index)
        # higher-TF close = last close of each COMPLETED block
        htf_close = pd.Series([c[(g + 1) * mult - 1] for g in range(complete)],
                              dtype=float)
        mav = self._ma(htf_close, int(p["ema_n"]), p["ma_type"]).values
        prev = gid - 1                              # last COMPLETED block (no look-ahead)
        line = np.full(n, np.nan)
        ok = (prev >= 0) & (prev < len(mav))
        line[ok] = mav[prev[ok]]
        pos = np.where(c > line, 1.0, np.where(c < line, -1.0, 0.0))
        pos[np.isnan(line)] = 0.0
        return pd.Series(pos, index=df.index)


# ---------------------------------------------------------------------------
# Time-of-Day Seasonality — learns which intraday clock-time "slots" (same time
# each day, any timeframe) have a persistent directional bias, from PAST data
# only, and trades them forward. If the bar at e.g. 12:00 has historically moved
# up with a high win rate, go long into it. Multiple biased slots per day => it
# can trade more than once a day. Leak-free: a slot's stats only include its own
# past completed bars; the move being bet on is never in the stats.
# ---------------------------------------------------------------------------
@register
class TimeOfDaySeasonality(Strategy):
    key, name, category = "tod_season", "Time-of-Day Seasonality", "seasonality"
    params = [
        Param("hold", "int", 1, 12, 1, 1),            # bars to hold after entry
        Param("lookback", "int", 20, 200, 5, 60),     # recent same-slot days used (ADAPTS)
        Param("min_samples", "int", 10, 120, 2, 20),  # min occurrences in window before trusting
        Param("wr_thr", "float", 0.52, 0.72, 0.01, 0.56),  # win-rate gate for the bias
        Param("mode", "categorical", choices=["tod", "dow_tod"], default="tod"),
    ]

    def _signals(self, df, p):
        from collections import defaultdict, deque
        c = df["close"].values
        n = len(df)
        if n < 50:
            return pd.Series(np.zeros(n), index=df.index)
        hold = max(1, int(p["hold"]))
        lookback = int(p["lookback"])
        minp = min(int(p["min_samples"]), lookback)
        wr_thr = float(p["wr_thr"])
        mins = df.index.hour.to_numpy() * 60 + df.index.minute.to_numpy()
        if p["mode"] == "dow_tod":
            slot = (df.index.dayofweek.to_numpy() * 1440 + mins).astype(np.int64)
        else:
            slot = mins.astype(np.int64)
        ret = np.zeros(n)
        ret[1:] = np.where(c[:-1] != 0.0, c[1:] / c[:-1] - 1.0, 0.0)
        # ADAPTIVE: per-slot ROLLING window of the last `lookback` occurrences, so a
        # slot that changes behaviour sheds its old days and follows the new pattern.
        dqs = defaultdict(deque); wsum = defaultdict(float); wwin = defaultdict(int)
        pos = np.zeros(n)
        for i in range(n - 1):
            s_next = slot[i + 1]                      # slot whose move pos[i] will capture
            w = dqs.get(s_next)
            cnt = len(w) if w is not None else 0
            if cnt >= minp:
                mean = wsum[s_next] / cnt
                wr = wwin[s_next] / cnt
                if mean > 0 and wr >= wr_thr:
                    pos[i:min(i + hold, n)] = 1.0
                elif mean < 0 and (1.0 - wr) >= wr_thr:
                    pos[i:min(i + hold, n)] = -1.0
            si = slot[i]; r = ret[i]                  # roll THIS bar into its slot's window
            dq = dqs[si]
            if len(dq) >= lookback:
                old = dq.popleft(); wsum[si] -= old
                if old > 0:
                    wwin[si] -= 1
            dq.append(r); wsum[si] += r
            if r > 0:
                wwin[si] += 1
        return pd.Series(pos, index=df.index)
