"""Vectorised long/short backtest engine with realistic transaction costs.

Execution model (no look-ahead): a target position decided on bar *t* earns the
return from bar *t* to *t+1*, i.e. ``strategy_ret[t] = position.shift(1) * ret``.
Transaction costs are charged on every change in position, sized from the pair's
spread + slippage in pips. Exposure is a constant 1x notional while in a position
so strategies are compared on equal footing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from ..config import (INITIAL_CAPITAL, PIP_SIZE, SPREAD_PIPS,
                          COST_MODEL_SLIPPAGE_PIPS)
    from .metrics import compute_metrics
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import (INITIAL_CAPITAL, PIP_SIZE, SPREAD_PIPS,
                        COST_MODEL_SLIPPAGE_PIPS)
    from backtest.metrics import compute_metrics


@dataclass
class BacktestResult:
    equity: pd.Series
    bar_returns: pd.Series
    position: pd.Series
    trades: pd.DataFrame
    metrics: dict

    @property
    def pf(self) -> float:
        return self.metrics["profit_factor"]


def _extract_trades(df, position, side_cost, pip_size):
    """Turn a position series into a per-trade DataFrame.

    ``side_cost`` is the per-bar fractional cost of one crossing (array
    aligned to df) — constant under the flat model, bar-specific when real
    spread data is available."""
    pos = position.values
    close = df["close"].values
    idx = df.index
    trades = []
    entry_i = None
    for i in range(1, len(pos)):
        prev, cur = pos[i - 1], pos[i]
        if cur != prev:
            # close any open trade at this bar's close
            if prev != 0 and entry_i is not None:
                direction = prev
                entry_px = close[entry_i]
                exit_px = close[i]
                gross = direction * (exit_px / entry_px - 1.0)
                cost = side_cost[entry_i] + side_cost[i]  # entry + exit crossing
                net = gross - cost
                trades.append({
                    "entry_time": idx[entry_i], "exit_time": idx[i],
                    "direction": int(direction), "entry_price": entry_px,
                    "exit_price": exit_px, "bars_held": i - entry_i,
                    "return": net, "pnl": net,
                    "pips": direction * (exit_px - entry_px) / pip_size,
                })
                entry_i = None
            if cur != 0:
                entry_i = i
    # close trailing open position at the last bar
    if entry_i is not None and pos[-1] != 0:
        direction = pos[-1]
        entry_px = close[entry_i]
        exit_px = close[-1]
        gross = direction * (exit_px / entry_px - 1.0)
        net = gross - (side_cost[entry_i] + side_cost[-1])
        trades.append({
            "entry_time": idx[entry_i], "exit_time": idx[-1],
            "direction": int(direction), "entry_price": entry_px,
            "exit_price": exit_px, "bars_held": len(pos) - 1 - entry_i,
            "return": net, "pnl": net,
            "pips": direction * (exit_px - entry_px) / pip_size,
        })
    return pd.DataFrame(trades)


def run_backtest(df: pd.DataFrame, position: pd.Series, pair: str,
                 initial_capital: float = INITIAL_CAPITAL) -> BacktestResult:
    df = df.loc[position.index]
    pip_size = PIP_SIZE.get(pair, 0.0001)
    avg_price = float(df["close"].median())
    cost_pips = SPREAD_PIPS.get(pair, 1.0) + COST_MODEL_SLIPPAGE_PIPS
    flat_side = cost_pips * pip_size / avg_price   # fractional cost per side

    if "spread" in df.columns:
        # REAL per-bar cost: half the recorded spread at this bar (price
        # units) + slippage, FLOORED by the flat model. The floor keeps
        # untracked frictions (commission, minimum realistic costs) priced in
        # so results can only get more conservative — while spread blowouts
        # (rollover, news, thin hours) are finally charged what they cost.
        # This kills the sub-hourly mean-reversion false positives that
        # "earn" their PF at 100-300-point rollover spreads.
        slip_price = COST_MODEL_SLIPPAGE_PIPS * pip_size
        spread_px = df["spread"].astype(float)
        spread_px = spread_px.fillna(spread_px.median())
        per_side = ((spread_px * 0.5 + slip_price) / df["close"]).clip(lower=flat_side)
    else:
        per_side = pd.Series(flat_side, index=df.index)

    pos = position.reindex(df.index).fillna(0.0).clip(-1, 1)
    asset_ret = df["close"].pct_change().fillna(0.0)

    # position decided at t applies to t->t+1 return
    gross_ret = pos.shift(1).fillna(0.0) * asset_ret
    turnover = pos.diff().abs().fillna(pos.abs())
    cost_ret = turnover * per_side
    strat_ret = gross_ret - cost_ret

    equity = initial_capital * (1.0 + strat_ret).cumprod()
    trades = _extract_trades(df, pos, per_side.to_numpy(), pip_size)
    metrics = compute_metrics(equity, strat_ret, trades, df.index)
    return BacktestResult(equity, strat_ret, pos, trades, metrics)
