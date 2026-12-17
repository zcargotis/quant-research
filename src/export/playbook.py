"""Human-followable trading playbook for a researched strategy — every variable
printed at full precision so the strategy can be followed exactly as backtested.
"""
from __future__ import annotations

from datetime import datetime, timezone

try:
    from ..config import PIP_SIZE, SPREAD_PIPS, COST_MODEL_SLIPPAGE_PIPS
    from .mt5_prompt import _logic, TF_MAP
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import PIP_SIZE, SPREAD_PIPS, COST_MODEL_SLIPPAGE_PIPS
    from export.mt5_prompt import _logic, TF_MAP


def _fmt(v) -> str:
    # repr() keeps every decimal of a float (e.g. 2.3000000000000003) on purpose.
    return repr(v) if isinstance(v, float) else str(v)


def _pct(x, d=1):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def build_playbook(row: dict, params: dict, pair: str, tf: str, metrics: dict,
                   risk: dict | None = None, oos_period: str = "",
                   n_folds: int = 4) -> str:
    """Assemble the playbook markdown for one strategy configuration.

    ``metrics`` should be the rules-only walk-forward OOS metrics — the honest
    expectation for someone actually following these rules.
    """
    name = row.get("strategy_name") or row.get("name", "Strategy")
    key = row.get("strategy") or row.get("key", "")
    category = row.get("category", "")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    pip = PIP_SIZE.get(pair, 0.0001)
    spread = SPREAD_PIPS.get(pair, 1.0)
    gold_note = (" — research data used the COMEX gold future GC=F as the XAUUSD proxy"
                 if pair == "XAUUSD" else "")

    params_block = "\n".join(f"  {k:<24s} = {_fmt(v)}" for k, v in params.items()) \
        or "  (this strategy has no tunable parameters)"

    if risk and (risk.get("stop_mult") or risk.get("target_mult")):
        atr_n = risk.get("atr_n", 14)
        vt = risk.get("vol_target")
        risk_block = f"""Overlay used (apply as real orders at entry):
  Stop-loss    = {_fmt(risk.get('stop_mult', 0.0))} x ATR({atr_n}) below/above entry
  Take-profit  = {_fmt(risk.get('target_mult', 0.0))} x ATR({atr_n})
  Sizing       = {"volatility-targeted: notional = " + _fmt(vt) + " / (ATR(" + str(atr_n) + ")/price x sqrt(bars-per-year)), capped at " + _fmt(risk.get('max_leverage', 3.0)) + "x leverage" if vt else "risk 1% of equity per trade based on the stop distance"}
Note: the expectation numbers in section 7 are for the RULES-ONLY backtest; the
overlay changes the equity path (usually smaller drawdown, similar timing)."""
    else:
        risk_block = """The evidence below was produced with constant ~1x notional exposure
(no stop-loss / take-profit orders — exits come only from the signal rules).
If you want ATR stops/targets and volatility-targeted sizing, use the dashboard's
risk manager to pick the numbers, then regenerate this playbook including them."""

    pf = metrics.get("profit_factor")
    tpw = metrics.get("trades_per_week")
    nt = metrics.get("num_trades")
    wr = metrics.get("win_rate")
    mdd = metrics.get("max_drawdown")
    ret = metrics.get("total_return")

    return f"""# 📜 Trading Playbook — {name} · {pair} {tf}

Generated {today} · category: {category or 'n/a'} · strategy id: `{key}`
Evidence basis: **anchored walk-forward out-of-sample, rules only**{(' · ' + oos_period) if oos_period else ''}
Follow this document EXACTLY — every number below is the number the backtest used.

## 1 · Market
- Instrument: **{pair}**{gold_note}
- Chart timeframe: **{tf}** ({TF_MAP.get(tf, tf)}), bar timestamps in **UTC**
- Pip size used throughout: {pip}

## 2 · Exact settings — every variable, full precision
```
{params_block}
```
Floats are printed with every decimal on purpose (optimiser output) — use them as-is.

## 3 · Signal rules (evaluate on CLOSED bars only)
{_logic(key, params)}

## 4 · Execution protocol — follow mechanically
1. Wait for the {tf} bar to CLOSE. Evaluate all rules on closed-bar values only.
2. If the desired state (LONG / SHORT / FLAT) differs from your current position,
   act at the OPEN of the next bar with a market order.
3. Exactly ONE position at a time. No pyramiding, no partial closes, no averaging.
4. A reversal is one step: close the old position and open the opposite one.
5. Never skip a signal, never take a trade the rules didn't give, never move exits
   by hand. Discretion is what breaks the correspondence with the backtest.

## 5 · Risk & position sizing
{risk_block}

## 6 · Costs the research assumed
- Round-trip spread ~{spread} pips + {COST_MODEL_SLIPPAGE_PIPS} pip slippage per side.
- If your live spread is materially worse, the profit factor below WILL shrink —
  re-check the strategy on your broker's feed before committing.

## 7 · What the evidence says to expect (walk-forward OOS, rules only)
- Profit factor **{f"{pf:.2f}" if pf is not None else "n/a"}** · {f"{tpw:.2f}" if tpw is not None else "n/a"} trades/week ({nt if nt is not None else "?"} trades)
- Win rate {_pct(wr)} · max drawdown {_pct(mdd)} · total return {_pct(ret)}
- These are out-of-sample numbers from parameters re-fit {n_folds}x through time —
  the honest estimate, NOT the (higher) full-sample fit.

## 8 · Maintenance & honesty rules
- Parameters decay. The research re-optimised them {n_folds} times across the sample;
  plan to re-run the optimiser on recent data at a similar cadence (roughly every
  couple of months on hourly data) instead of keeping these numbers forever.
- If live performance degrades well beyond the max drawdown above, STOP trading it
  and re-validate before continuing.
- A LightGBM entry filter exists for this strategy in the research stack; it cannot
  be followed by hand. To use it live, build the EA and ask for the ONNX model export.
- Research tooling, not financial advice. Past performance ≠ future results.
"""
