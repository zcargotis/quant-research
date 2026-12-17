"""Risk-managed, event-based simulation: ATR stop-loss / take-profit plus
volatility-targeted position sizing.

The vectorised :func:`run_backtest` is used *inside* optimisation because it's
fast. This simulator is applied *after* a configuration is chosen, to report how
it behaves with real risk controls:

* **ATR stop / target** — a trade is closed intrabar if the bar's low/high
  breaches an ATR-based stop or take-profit level (filled at that level).
* **Volatility targeting** — position size scales inversely with recent ATR so
  every trade risks a comparable fraction of equity, capped by ``max_leverage``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from ..config import PIP_SIZE, SPREAD_PIPS, COST_MODEL_SLIPPAGE_PIPS, INITIAL_CAPITAL
    from ..indicators import atr as atr_ind
    from .metrics import compute_metrics, periods_per_year
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import PIP_SIZE, SPREAD_PIPS, COST_MODEL_SLIPPAGE_PIPS, INITIAL_CAPITAL
    from indicators import atr as atr_ind
    from backtest.metrics import compute_metrics, periods_per_year


@dataclass
class RiskConfig:
    atr_n: int = 14
    stop_mult: float = 2.0        # stop distance in ATRs (0 disables)
    target_mult: float = 4.0      # take-profit distance in ATRs (0 disables)
    vol_target: float = 0.15      # annualised vol target for sizing (None = 1x)
    max_leverage: float = 3.0


def simulate_risk(df: pd.DataFrame, position: pd.Series, pair: str,
                  cfg: RiskConfig | None = None,
                  initial_capital: float = INITIAL_CAPITAL):
    cfg = cfg or RiskConfig()
    df = df.loc[position.index]
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    pos = position.reindex(df.index).fillna(0.0).clip(-1, 1).values
    idx = df.index

    atr = atr_ind(df["high"], df["low"], df["close"], cfg.atr_n).values
    pip_size = PIP_SIZE.get(pair, 0.0001)
    avg_price = float(np.nanmedian(close))
    cost_frac = (SPREAD_PIPS.get(pair, 1.0) + COST_MODEL_SLIPPAGE_PIPS) * pip_size / avg_price
    ppy = periods_per_year(idx)
    ann = np.sqrt(ppy)

    bar_ret = np.zeros(len(df))
    trades = []
    cur = 0
    entry_px = stop = target = size = 0.0
    entry_i = 0

    def _size(i):
        if cfg.vol_target is None or not np.isfinite(atr[i]) or atr[i] <= 0:
            return 1.0
        atr_pct = atr[i] / close[i]
        s = cfg.vol_target / (atr_pct * ann)
        return float(np.clip(s, 0.0, cfg.max_leverage))

    def _open(i, d):
        nonlocal cur, entry_px, stop, target, size, entry_i
        cur, entry_i, entry_px = d, i, close[i]
        a = atr[i] if np.isfinite(atr[i]) else 0.0
        stop = entry_px - d * cfg.stop_mult * a if cfg.stop_mult else np.nan
        target = entry_px + d * cfg.target_mult * a if cfg.target_mult else np.nan
        size = _size(i)
        bar_ret[i] -= size * cost_frac  # entry cost

    def _close(i, exit_px, reason):
        nonlocal cur
        d = cur
        gross = d * (exit_px / entry_px - 1.0) * size
        bar_ret[i] += -size * cost_frac  # exit cost (price move handled below)
        trades.append({
            "entry_time": idx[entry_i], "exit_time": idx[i], "direction": int(d),
            "entry_price": entry_px, "exit_price": exit_px, "size": round(size, 3),
            "bars_held": i - entry_i, "reason": reason,
            "return": gross - 2 * size * cost_frac, "pnl": gross - 2 * size * cost_frac,
            "pips": d * (exit_px - entry_px) / pip_size,
        })
        cur = 0

    for i in range(1, len(df)):
        if cur != 0:
            # mark-to-market from previous close to this close
            bar_ret[i] += cur * size * (close[i] / close[i - 1] - 1.0)
            hit = None
            exit_px = close[i]
            if cur == 1:
                if cfg.stop_mult and low[i] <= stop:
                    hit, exit_px = "stop", stop
                elif cfg.target_mult and high[i] >= target:
                    hit, exit_px = "target", target
            else:
                if cfg.stop_mult and high[i] >= stop:
                    hit, exit_px = "stop", stop
                elif cfg.target_mult and low[i] <= target:
                    hit, exit_px = "target", target
            if hit:
                # correct this bar's MTM to the fill level, then close
                bar_ret[i] += cur * size * (exit_px / close[i] - 1.0)
                _close(i, exit_px, hit)

        # signal-driven transitions (evaluated on the bar the target changes)
        if cur == 0 and pos[i] != 0:
            _open(i, int(pos[i]))
        elif cur != 0 and pos[i] != cur:
            _close(i, close[i], "signal")
            if pos[i] != 0:
                _open(i, int(pos[i]))

    if cur != 0:
        _close(len(df) - 1, close[-1], "eod")

    bar_ret_s = pd.Series(bar_ret, index=idx)
    equity = initial_capital * (1.0 + bar_ret_s).cumprod()
    trades_df = pd.DataFrame(trades)
    metrics = compute_metrics(equity, bar_ret_s, trades_df, idx)
    metrics["stop_rate"] = float((trades_df["reason"] == "stop").mean()) if len(trades_df) else 0.0
    metrics["target_rate"] = float((trades_df["reason"] == "target").mean()) if len(trades_df) else 0.0
    metrics["avg_leverage"] = float(trades_df["size"].mean()) if len(trades_df) else 0.0
    return equity, bar_ret_s, trades_df, metrics
