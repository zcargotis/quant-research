"""Generate a precise MetaTrader 5 (MQL5) Expert-Advisor specification prompt
for a given strategy configuration, so the `ea-builder` skill can produce an EA
that reproduces the research backtest as closely as possible.

The prompt encodes: exact indicator math + optimised parameters, the entry/exit
rules, the execution model (bar-close signal / next-open fill, one position,
reverse on opposite), risk & sizing, costs, and validation targets.
"""
from __future__ import annotations

try:
    from ..config import PIP_SIZE, SPREAD_PIPS, COST_MODEL_SLIPPAGE_PIPS, INITIAL_CAPITAL
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import PIP_SIZE, SPREAD_PIPS, COST_MODEL_SLIPPAGE_PIPS, INITIAL_CAPITAL

TF_MAP = {"1h": "PERIOD_H1", "1d": "PERIOD_D1", "15min": "PERIOD_M15",
          "30min": "PERIOD_M30", "4h": "PERIOD_H4"}

# Broker symbol hints (gold symbol varies by broker).
SYMBOL_HINT = {
    "XAUUSD": 'XAUUSD  (use your broker\'s gold symbol: "XAUUSD", "GOLD" or "XAUUSD.")',
}


def _p(params, k, d=None):
    return params.get(k, d)


def _split_composite_params(p: dict):
    pa = {k[3:]: v for k, v in p.items() if k.startswith("a__")}
    pb = {k[3:]: v for k, v in p.items() if k.startswith("b__")}
    return pa, pb


def _logic(key: str, p: dict) -> str:
    """Return the exact indicator + entry/exit description for a strategy."""
    # ---- composites (mix_a__b = confluence, flt_a__b = regime gate) ----
    if key[:4] in ("mix_", "flt_") and "__" in key:
        try:
            from ..strategies.composite import FILTER_MODE
        except ImportError:
            from strategies.composite import FILTER_MODE
        form, rest = key.split("_", 1)
        a_key, b_key = rest.split("__", 1)
        pa, pb = _split_composite_params(p)
        mode = "agree" if form == "mix" else FILTER_MODE.get(b_key, "active")
        head = ("This is a CONFLUENCE strategy: two signal blocks are evaluated on every "
                "completed bar;\neach yields a desired state LONG / SHORT / FLAT.\n"
                "COMBINED position rule:\n"
                "  If block A and block B agree (both LONG, or both SHORT) -> hold that position\n"
                "  Otherwise -> be FLAT (close any open position)"
                if mode == "agree" else
                "This is a REGIME-GATED strategy: block A gives the trade direction, block B "
                "is an on/off gate.\nCOMBINED position rule (every completed bar):\n"
                "  If block B is ACTIVE  -> hold block A's desired state (LONG/SHORT/FLAT)\n"
                "  If block B is INACTIVE -> be FLAT (close any open position)")
        return f"""{head}

IMPORTANT: each block below describes a desired per-bar STATE, not direct orders.
Blocks written with open/close language track their own virtual state internally;
only the COMBINED rule above places real orders. Inputs for block A are prefixed
`a__`, block B `b__`.

--- Signal block A ---
{_logic(a_key, pa)}

--- Signal block B ---
{_logic(b_key, pb)}"""

    # ---- regime gates (only appear inside composites) ----
    if key == "f_adx":
        return f"""Gate: adx = iADX(sym, tf, {_p(p,'n')}) main line[1]
ACTIVE when adx > {_p(p,'thr')}; INACTIVE otherwise (no direction of its own)."""
    if key == "f_trend":
        return f"""Directional gate: ema = iMA(sym, tf, {_p(p,'n')}, 0, MODE_EMA, PRICE_CLOSE)[1]
Desired state: Close[1] > ema -> LONG;  Close[1] < ema -> SHORT."""
    if key == "f_volq":
        return f"""Volatility band gate:
  atrp = iATR(sym, tf, 14)[1] / Close[1]
  rank = percentile rank (0..1) of atrp within the last 250 completed bars (inclusive)
ACTIVE when {_p(p,'q_lo')} <= rank <= {_p(p,'q_hi')}; INACTIVE otherwise."""

    if key == "ma_crossover":
        mode = "MODE_EMA" if _p(p, "ma_type", "ema") == "ema" else "MODE_SMA"
        return f"""Indicators (on PRICE_CLOSE):
  fastMA = iMA(sym, tf, {_p(p,'fast')}, 0, {mode}, PRICE_CLOSE)
  slowMA = iMA(sym, tf, {_p(p,'slow')}, 0, {mode}, PRICE_CLOSE)
Always in the market:
  If fastMA[1] > slowMA[1]  -> desired = LONG
  Else                      -> desired = SHORT
On each new bar, if desired differs from current position, reverse to it."""

    if key == "rsi_reversal":
        return f"""Indicator: rsi = iRSI(sym, tf, {_p(p,'n')}, PRICE_CLOSE)
Entry/exit (flat between signals; may flip directly):
  If flat and rsi[1] < {_p(p,'oversold')}   -> open LONG
  If long and rsi[1] > 50                    -> close LONG
  If flat and rsi[1] > {_p(p,'overbought')} -> open SHORT
  If short and rsi[1] < 50                   -> close SHORT
If an opposite entry condition triggers while in a trade, close and open the opposite."""

    if key == "macd":
        return f"""Indicator: iMACD(sym, tf, {_p(p,'fast')}, {_p(p,'slow')}, {_p(p,'signal')}, PRICE_CLOSE)
  main   = MACD main line[1];  signal = MACD signal line[1]
Always in the market:
  If main > signal -> LONG else SHORT (reverse on change)."""

    if key == "bollinger":
        return f"""Indicators: iBands(sym, tf, {_p(p,'n')}, 0, {_p(p,'k')}, PRICE_CLOSE)
  upper[1], mid[1] (SMA), lower[1];  c = Close[1]
Mean-reversion:
  If flat and c < lower  -> open LONG;   if long and c >= mid  -> close LONG
  If flat and c > upper  -> open SHORT;  if short and c <= mid -> close SHORT"""

    if key == "donchian":
        return f"""Custom Donchian channels (no built-in). Using completed bars:
  entryUpper = Highest(High, {_p(p,'entry_n')}, shift 1)
  entryLower = Lowest(Low,  {_p(p,'entry_n')}, shift 1)
  exitUpper  = Highest(High, {_p(p,'exit_n')}, shift 1)
  exitLower  = Lowest(Low,  {_p(p,'exit_n')}, shift 1)
  c = Close[1]
Breakout:
  If flat and c > entryUpper -> open LONG;   if long and c < exitLower -> close LONG
  If flat and c < entryLower -> open SHORT;  if short and c > exitUpper -> close SHORT"""

    if key == "stochastic":
        return f"""Indicator: iStochastic(sym, tf, {_p(p,'k')}, {_p(p,'d')}, 1, MODE_SMA, STO_LOWHIGH)
  K = %K[1], D = %D[1];  Kprev = %K[2], Dprev = %D[2]
  crossUp   = (K > D) and (Kprev <= Dprev)
  crossDown = (K < D) and (Kprev >= Dprev)
  If flat and crossUp and K < {_p(p,'oversold')+15 if _p(p,'oversold') is not None else '(oversold+15)'}   -> open LONG
  If long and K > 50   -> close LONG
  If flat and crossDown and K > {_p(p,'overbought')-15 if _p(p,'overbought') is not None else '(overbought-15)'} -> open SHORT
  If short and K < 50  -> close SHORT"""

    if key == "adx_trend":
        return f"""Indicator: iADX(sym, tf, {_p(p,'n')})
  adx = ADX main[1];  plusDI = +DI[1];  minusDI = -DI[1]
Trend, flat when weak:
  If adx > {_p(p,'adx_thresh')} and plusDI > minusDI  -> desired = LONG
  Elif adx > {_p(p,'adx_thresh')} and minusDI > plusDI -> desired = SHORT
  Else -> desired = FLAT (close any position)"""

    if key == "ichimoku":
        return f"""Indicator: iIchimoku(sym, tf, {_p(p,'conv')}, {_p(p,'base')}, {_p(p,'span_b')})
  conv = Tenkan[1]; base = Kijun[1]; spanA = SenkouA[1]; spanB = SenkouB[1]
  cloudTop = max(spanA, spanB); cloudBot = min(spanA, spanB); c = Close[1]
  If c > cloudTop and conv > base -> desired = LONG
  Elif c < cloudBot and conv < base -> desired = SHORT
  Else -> FLAT"""

    if key == "zscore":
        return f"""Custom z-score of Close over {_p(p,'n')} bars:
  mean = iMA(sym, tf, {_p(p,'n')}, 0, MODE_SMA, PRICE_CLOSE)[1]
  sd   = iStdDev(sym, tf, {_p(p,'n')}, 0, MODE_SMA, PRICE_CLOSE)[1]
  z    = (Close[1] - mean) / sd
Mean-reversion:
  If flat and z < {-_p(p,'entry') if _p(p,'entry') is not None else '-entry'} -> open LONG;  if long and z >= 0 -> close LONG
  If flat and z > {_p(p,'entry')} -> open SHORT; if short and z <= 0 -> close SHORT"""

    if key == "supertrend":
        return f"""Custom SuperTrend, ATR period {_p(p,'n')}, multiplier {_p(p,'mult')}:
  atr = iATR(sym, tf, {_p(p,'n')})[1];  hl2 = (High[1]+Low[1])/2
  basicUpper = hl2 + {_p(p,'mult')}*atr;  basicLower = hl2 - {_p(p,'mult')}*atr
  finalUpper = (Close[2] <= finalUpper_prev) ? min(basicUpper, finalUpper_prev) : basicUpper
  finalLower = (Close[2] >= finalLower_prev) ? max(basicLower, finalLower_prev) : basicLower
  If Close[1] > finalUpper_prev -> dir = +1 (LONG)
  Elif Close[1] < finalLower_prev -> dir = -1 (SHORT)
  Else dir = previous dir.   Always in market; reverse on dir change.
(Maintain finalUpper/finalLower and dir as persistent series across bars.)"""

    if key == "keltner":
        return f"""Custom Keltner channel:
  mid   = iMA(sym, tf, {_p(p,'n')}, 0, MODE_EMA, PRICE_CLOSE)[1]
  atr   = iATR(sym, tf, {_p(p,'n')})[1]
  upper = mid + {_p(p,'mult')}*atr;  lower = mid - {_p(p,'mult')}*atr;  c = Close[1]
Breakout:
  If flat and c > upper -> open LONG;  if long and c < mid -> close LONG
  If flat and c < lower -> open SHORT; if short and c > mid -> close SHORT"""

    if key == "cci":
        return f"""Indicator: cci = iCCI(sym, tf, {_p(p,'n')}, PRICE_TYPICAL)[1]
Mean-reversion:
  If flat and cci < {-_p(p,'thresh') if _p(p,'thresh') is not None else '-thresh'} -> open LONG;  if long and cci > 0 -> close LONG
  If flat and cci > {_p(p,'thresh')} -> open SHORT; if short and cci < 0 -> close SHORT"""

    if key == "williams_r":
        return f"""Indicator: wpr = iWPR(sym, tf, {_p(p,'n')})[1]   (ranges -100..0)
Mean-reversion:
  If flat and wpr < {_p(p,'oversold')} -> open LONG;  if long and wpr > -50 -> close LONG
  If flat and wpr > {_p(p,'overbought')} -> open SHORT; if short and wpr < -50 -> close SHORT"""

    if key == "vortex":
        return f"""Custom Vortex indicator, period {_p(p,'n')}:
  TR = max(High-Low, |High-Close_prev|, |Low-Close_prev|)
  VMplus  = |High - Low_prev|;  VMminus = |Low - High_prev|
  VIplus  = Sum(VMplus, {_p(p,'n')}) / Sum(TR, {_p(p,'n')})
  VIminus = Sum(VMminus, {_p(p,'n')}) / Sum(TR, {_p(p,'n')})   (evaluate at shift 1)
Always in market:
  If VIplus > VIminus -> LONG else SHORT (reverse on change)."""

    if key == "psar":
        return f"""Indicator: sar = iSAR(sym, tf, {_p(p,'af_step')}, {_p(p,'af_max')})[1]
Always in market:
  If Close[1] > sar -> LONG else SHORT (reverse on change)."""

    if key == "tsmom":
        return f"""Time-series momentum, lookback {_p(p,'n')} bars:
  r = Close[1] / Close[{1 + (_p(p,'n') or 0)}] - 1
  If r >  {_p(p,'thresh')} -> desired = LONG
  If r < -{_p(p,'thresh')} -> desired = SHORT
  Else -> FLAT (close any position)."""

    if key == "ema_ribbon":
        return f"""Three EMAs on PRICE_CLOSE (periods clamped so fast < mid < slow):
  slowN = {_p(p,'slow')};  midN = min({_p(p,'mid')}, slowN-1);  fastN = min({_p(p,'fast')}, midN-1)
  fast = iMA(sym, tf, fastN, 0, MODE_EMA, PRICE_CLOSE)[1]
  mid  = iMA(sym, tf, midN,  0, MODE_EMA, PRICE_CLOSE)[1]
  slow = iMA(sym, tf, slowN, 0, MODE_EMA, PRICE_CLOSE)[1]
  If fast > mid > slow -> LONG;  if fast < mid < slow -> SHORT;  else FLAT."""

    if key == "heikin_ashi":
        sm = _p(p, "smooth_n", 1)
        pre = (f"first smooth each of O/H/L/C with EMA({sm}), then " if (sm or 1) > 1
               else "")
        return f"""Heikin-Ashi colour flip with confirmation ({_p(p,'n_confirm')} bars):
  {pre}compute per completed bar:
  haClose = (O + H + L + C) / 4
  haOpen  = (haOpen_prev + haClose_prev) / 2      (persistent series; seed with first haClose)
  green   = haClose > haOpen
  If the last {_p(p,'n_confirm')} completed bars are ALL green -> desired = LONG
  If the last {_p(p,'n_confirm')} completed bars are ALL red   -> desired = SHORT
  Otherwise keep the previous desired state (always-in after the first confirmation)."""

    if key == "fvg":
        return f"""Fair Value Gap (3-candle imbalance), evaluated on completed bars:
  atr = iATR(sym, tf, 14)[1]
  Bullish FVG forms at bar t when  Low[t] - High[t+2] > {_p(p,'min_gap_atr')} * atr
    (using MT5 series indexing, High[t+2] is two bars OLDER than Low[t]);
    gap zone = [ High[t+2] .. Low[t] ]  (lower .. upper edge)
  Bearish FVG forms when  Low[t+2] - High[t] > {_p(p,'min_gap_atr')} * atr;
    gap zone = [ High[t] .. Low[t+2] ]
Keep only the MOST RECENT zone per side; a zone expires {_p(p,'max_age')} bars after forming.
Entry (first touch only, one trade per zone):
  LONG  when price dips into a live bullish zone (Low <= zone upper edge) AND the
        bar CLOSES at/above the zone lower edge. Protective level = zone lower edge.
  SHORT mirror image on a bearish zone. Protective level = zone upper edge.
  A zone is also cancelled untraded if price CLOSES beyond its far edge.
Exit (whichever comes first):
  a) bar CLOSES beyond the protective level (no intrabar stop order);
  b) time stop: {_p(p,'hold_n')} bars in the trade;
  c) an opposite entry signal (close and reverse)."""

    if key == "order_block":
        return f"""Order Block with displacement confirmation, completed bars only:
  atr = iATR(sym, tf, 14)[1]
  Bullish OB candidate: any bearish candle (Close < Open) — remember its High/Low.
  The block CONFIRMS if, within {_p(p,'disp_win')} bars, a bar CLOSES above
  candidateHigh + {_p(p,'disp_mult')} * atr(candidate bar)  (the displacement).
  Confirmed zone = [candidateLow .. candidateHigh]; newest candidate wins; a
  confirmed zone expires {_p(p,'max_age')} bars after confirming.
  Bearish OB is the mirror image (bullish candle, displacement below Low - mult*atr).
Entry (first touch only, one trade per zone):
  LONG  when price trades back into a live bullish zone (Low <= zone high) AND the
        bar CLOSES at/above the zone low. Protective level = zone low.
  SHORT mirror image. Protective level = zone high.
  A zone dies untraded if price CLOSES through its far edge.
Exit (whichever comes first):
  a) bar CLOSES beyond the protective level;  b) time stop {_p(p,'hold_n')} bars;
  c) opposite entry signal (close and reverse)."""

    if key == "liq_sweep":
        return f"""Liquidity sweep / stop-hunt reversal, completed bars only:
  priorLow  = Lowest(Low,  {_p(p,'n')}, shift 2)   (the {_p(p,'n')}-bar low BEFORE the signal bar)
  priorHigh = Highest(High, {_p(p,'n')}, shift 2)
  LONG  when Low[1] < priorLow  AND Close[1] > priorLow   (wick swept the lows,
        close recovered back above). Protective level = Low[1].
  SHORT when High[1] > priorHigh AND Close[1] < priorHigh. Protective level = High[1].
Exit (whichever comes first):
  a) bar CLOSES beyond the protective level;  b) time stop {_p(p,'hold_n')} bars;
  c) opposite entry signal (close and reverse)."""

    if key == "engulfing":
        mode = _p(p, "mode", "trend")
        direction = ("only in the DIRECTION of the EMA trend (long above, short below)"
                     if mode == "trend" else
                     "only AGAINST the EMA trend (long below the EMA, short above)")
        return f"""Engulfing bar with EMA({_p(p,'trend_n')}) filter, completed bars only:
  atr = iATR(sym, tf, 14)[1];  ema = iMA(sym, tf, {_p(p,'trend_n')}, 0, MODE_EMA, PRICE_CLOSE)[1]
  Bullish engulfing at bar 1: Close[1] > Open[1], Close[2] < Open[2],
    Close[1] >= Open[2], Open[1] <= Close[2], |Close[1]-Open[1]| > {_p(p,'min_body_atr')} * atr
  Bearish engulfing is the mirror image.
  Mode = "{mode}": take signals {direction}.
  LONG on bullish engulfing (protective level = Low[1]);
  SHORT on bearish engulfing (protective level = High[1]).
Exit (whichever comes first):
  a) bar CLOSES beyond the protective level;  b) time stop {_p(p,'hold_n')} bars;
  c) opposite entry signal (close and reverse)."""

    if key == "pivot_sr":
        lv = _p(p, "levels", "pivot")
        mode = _p(p, "mode", "fade")
        lv_txt = ("resistance = R1 = 2*PP - prevLow;  support = S1 = 2*PP - prevHigh"
                  if lv == "pivot" else
                  "resistance = prevHigh;  support = prevLow")
        mode_txt = (f"""Mode "fade" (mean-revert at the levels):
  LONG  when Low[1] <= support AND Close[1] >= support (touch & hold). Protective level = Low[1].
  SHORT when High[1] >= resistance AND Close[1] <= resistance. Protective level = High[1]."""
                    if mode == "fade" else
                    f"""Mode "break" (trade through the levels):
  LONG  on the FIRST bar closing above resistance (previous bar closed at/below its level).
        Protective level = the broken resistance (a close back below it exits).
  SHORT mirror image through support. Protective level = the broken support.""")
        return f"""Session pivot levels from the PREVIOUS COMPLETED session
(H1 chart -> previous trading day, UTC; D1 chart -> previous week):
  prevHigh / prevLow / prevClose = that session's High / Low / Close
  PP = (prevHigh + prevLow + prevClose) / 3
  {lv_txt}
Levels update once per session and stay fixed for every bar inside it.
{mode_txt}
Exit (whichever comes first):
  a) bar CLOSES beyond the protective level;  b) time stop {_p(p,'hold_n')} bars;
  c) opposite entry signal (close and reverse)."""

    if key == "swing_sr":
        k = _p(p, "k")
        mode = _p(p, "mode", "bounce")
        mode_txt = (f"""Mode "bounce":
  LONG  when Low[1] <= support + tol AND Close[1] >= support. Protective level = Low[1].
  SHORT when High[1] >= resistance - tol AND Close[1] <= resistance. Protective level = High[1]."""
                    if mode == "bounce" else
                    f"""Mode "break":
  LONG  on the first close above resistance + tol since last being at/below it.
        Protective level = the broken resistance.
  SHORT on the first close below support - tol since last being at/above it.
        Protective level = the broken support.""")
        return f"""Swing (fractal) support/resistance, wing k = {k}:
  Bar t is a SWING HIGH if High[t] is the maximum of the {2 * (k or 0) + 1}-bar window centred
  on it; it becomes USABLE only {k} bars later (when the right wing completes — no
  look-ahead). Swing lows are the mirror image.
  resistance = most recent usable swing high;  support = most recent usable swing low
  tol = {_p(p,'tol_atr')} * iATR(sym, tf, 14)[1]
{mode_txt}
Exit (whichever comes first):
  a) bar CLOSES beyond the protective level;  b) time stop {_p(p,'hold_n')} bars;
  c) opposite entry signal (close and reverse)."""

    if key == "round_sr":
        return f"""Round-number (psychological) levels on an auto-scaled grid:
  base = 10 ^ (floor(log10(median Close of the backtest window)) - 3)
         (~10 pips for FX pairs, ~$1 for gold — compute once for the symbol)
  grid = {_p(p,'g')} * base;  levels sit at every integer multiple of grid
  support    = floor(Close[1] / grid) * grid      (nearest level at/below price)
  resistance = ceil(Close[1] / grid) * grid       (nearest level at/above price)
  tol = {_p(p,'tol_atr')} * iATR(sym, tf, 14)[1]
Bounce entries:
  LONG  when Low[1] <= support + tol AND Close[1] > support. Protective level = Low[1].
  SHORT when High[1] >= resistance - tol AND Close[1] < resistance. Protective level = High[1].
Exit (whichever comes first):
  a) bar CLOSES beyond the protective level;  b) time stop {_p(p,'hold_n')} bars;
  c) opposite entry signal (close and reverse)."""

    return f"Parameters: {p}\n(Describe entry/exit from the strategy name.)"


def build_ea_prompt(row: dict, params: dict, pair: str, tf: str,
                    metrics: dict, risk: dict, oos_period: str = "") -> str:
    """Assemble the full EA-builder prompt string."""
    name = row.get("strategy_name") or row.get("name", "Strategy")
    key = row.get("strategy") or row.get("key", "")
    category = row.get("category", "")
    mt5_tf = TF_MAP.get(tf, "PERIOD_H1")
    symbol_line = SYMBOL_HINT.get(pair, pair)
    pip = PIP_SIZE.get(pair, 0.0001)
    spread_pips = SPREAD_PIPS.get(pair, 1.0)
    slip = COST_MODEL_SLIPPAGE_PIPS
    points_per_pip = 10  # 5-digit FX / 3-digit gold: 1 pip = 10 points

    inputs = "\n".join(f"  input {'double' if isinstance(v, float) else 'int' if isinstance(v, int) else 'string'} "
                       f"Inp_{k} = {v};" for k, v in params.items())

    # Risk block
    stop_m = risk.get("stop_mult", 0.0)
    tgt_m = risk.get("target_mult", 0.0)
    volt = risk.get("vol_target")
    atr_n = risk.get("atr_n", 14)
    if stop_m or tgt_m:
        sl = f"Stop-loss  = {stop_m} × ATR({atr_n})" if stop_m else "Stop-loss  = none"
        tp = f"Take-profit = {tgt_m} × ATR({atr_n})" if tgt_m else "Take-profit = none"
        mm = (f"Volatility-targeted sizing: size the lot so the position's annualised\n"
              f"  volatility ≈ {volt:.0%} (lot ∝ VolTarget / (ATR%/price × sqrt(bars_per_year)), "
              f"capped at {risk.get('max_leverage',3)}× leverage)."
              if volt else
              f"Risk-based sizing: risk 1% of equity per trade, position size derived from "
              f"the stop distance ({stop_m}×ATR).")
        risk_block = f"{sl}\n{tp}\n{mm}\nApply the stop/target as broker orders; also exit on the rule-based exit above."
    else:
        risk_block = ("No hard stop/target (the research result you are matching is rules-only).\n"
                      "Sizing: fixed-fractional — reinvest equity at ~1× notional (constant exposure).\n"
                      "For a simpler start use a fixed lot; note the equity curve scale will differ but "
                      "the trade timing and profit factor will match.")

    pf = metrics.get("profit_factor")
    tpw = metrics.get("trades_per_week")
    wr = metrics.get("win_rate")
    mdd = metrics.get("max_drawdown")
    nt = metrics.get("num_trades")

    def fnum(x, fmt):
        return "n/a" if x is None else format(x, fmt)

    return f"""Use the **ea-builder** skill to create a MetaTrader 5 Expert Advisor (MQL5) that
reproduces the strategy below as closely as possible. Match the entry/exit TIMING and
PROFIT FACTOR first; the absolute equity scale may differ with lot sizing.

# EA: {name} — {pair} {tf}

## Instrument & timeframe
- Symbol: {symbol_line}
- Timeframe: {mt5_tf}
- Trade long AND short. Maximum ONE position at a time; no averaging/pyramiding.

## Strategy logic — {name}  ({category})
{_logic(key, params)}

## Execution model (critical for matching results)
- Act only on a NEW completed bar. Read indicator/price values at shift 1 (the just-closed bar).
- On a signal, enter at market at the new bar's open. On the opposite/exit signal, close (and
  reverse if it's an opposite entry). This mirrors the research engine (signal on close of bar t,
  position held for the t→t+1 return).
- One trade at a time; use a unique MagicNumber; label order comment "{key}".

## Risk & position sizing
{risk_block}

## Costs (set in Strategy Tester to match)
- Spread ≈ {spread_pips} pips (≈ {int(spread_pips*points_per_pip)} points). Add ~{slip} pip slippage/side.
- Use "Real ticks" or "1-minute OHLC" modelling. Point size = {pip}.

## Optimised inputs (defaults)
{inputs}

## Validation targets — Python backtest, {pair} {mt5_tf}{(' · ' + oos_period) if oos_period else ''}
- Profit factor ≈ {fnum(pf, '.2f')}
- Trades/week ≈ {fnum(tpw, '.2f')}  (≈ {nt if nt is not None else '?'} trades total)
- Win rate ≈ {fnum(wr, '.1%')} · Max drawdown ≈ {fnum(mdd, '.1%')}
Aim to land near these on the same symbol/timeframe/period. Exact match is impossible
(different broker data, spread, and fill model) — target the trade frequency and profit factor.

## Fidelity notes
- These are single, fixed, full-sample-optimised parameters. The research also used walk-forward
  re-optimisation (parameters drift over time) and a LightGBM ML entry filter. This EA is RULES-ONLY,
  so expect results near the "params-only" curve rather than the ML-filtered one.
- To replicate the ML filter precisely, export the trained LightGBM model to ONNX and load it in
  MQL5 via the ONNX runtime (OnnxCreate/OnnxRun), feeding it the same 26 features. This is optional
  and advanced — ask for it separately if you want it.
"""
