"""Performance metrics computed from a trade list and a per-bar return series."""
from __future__ import annotations

import numpy as np
import pandas as pd


def periods_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 3:
        return 252.0
    span_years = max((index[-1] - index[0]).total_seconds() / (365.25 * 86400), 1e-9)
    return len(index) / span_years


def span_weeks(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 1.0
    return max((index[-1] - index[0]).total_seconds() / (7 * 86400), 1e-9)


def max_drawdown(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    return float(dd.min())


def compute_metrics(equity: pd.Series, bar_returns: pd.Series,
                    trades: pd.DataFrame, index: pd.DatetimeIndex) -> dict:
    ppy = periods_per_year(index)
    weeks = span_weeks(index)
    r = bar_returns.fillna(0.0)

    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0) if len(equity) else 0.0
    years = max((index[-1] - index[0]).days / 365.25, 1e-9)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) if len(equity) else 0.0

    std = r.std()
    sharpe = float(r.mean() / std * np.sqrt(ppy)) if std > 0 else 0.0
    downside = r[r < 0].std()
    sortino = float(r.mean() / downside * np.sqrt(ppy)) if downside > 0 else 0.0
    mdd = max_drawdown(equity)
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0

    n = len(trades)
    if n:
        pnl = trades["pnl"].values
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        gross_profit = wins.sum()
        gross_loss = -losses.sum()
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else float("inf")
        win_rate = float(len(wins) / n)
        avg_win = float(wins.mean()) if len(wins) else 0.0
        avg_loss = float(losses.mean()) if len(losses) else 0.0
        expectancy = float(pnl.mean())
        avg_dur = float(trades["bars_held"].mean())
    else:
        profit_factor = win_rate = avg_win = avg_loss = expectancy = avg_dur = 0.0

    trades_per_week = float(n / weeks)
    exposure = float((r != 0).mean())

    return {
        "total_return": total_return,
        "cagr": cagr,
        "profit_factor": profit_factor,
        "win_rate": win_rate,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": mdd,
        "num_trades": int(n),
        "trades_per_week": trades_per_week,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "avg_bars_held": avg_dur,
        "exposure": exposure,
        "final_equity": float(equity.iloc[-1]) if len(equity) else 0.0,
    }
