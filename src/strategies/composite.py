"""Composite strategies — the building blocks of the brute-force strategy hunter.

Two forms, both created on the fly from already-registered strategies:

  mix_<a>__<b>   confluence  — hold a position only while BOTH strategies agree
                               on direction; flat the moment they disagree.
  flt_<a>__<b>   regime gate — strategy <a> provides the direction, <b> switches
                               trading on/off (or, for directional gates like the
                               EMA trend filter, must agree on direction).

Composite parameters are the union of both parts' parameters, prefixed ``a__`` /
``b__``, so Optuna optimises the whole thing jointly. Keys are resolved lazily by
``strategies.base.get_strategy``, so a key like ``mix_donchian__psar`` stored in
results/summary.json works anywhere (pipeline, dashboard, exports) without
pre-registration.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

try:
    from .. import indicators as ind
    from . import base as _base
    from .base import Param, Strategy, register
except ImportError:  # running as a script
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import indicators as ind
    from strategies import base as _base
    from strategies.base import Param, Strategy, register


# ---------------------------------------------------------------------------
# Regime gates (not tradeable alone — excluded from the single-strategy grid)
# ---------------------------------------------------------------------------
@register
class ADXGate(Strategy):
    key, name, category = "f_adx", "ADX gate", "filter"
    is_filter = True
    params = [
        Param("n", "int", 7, 30, 1, 14),
        Param("thr", "int", 15, 40, 1, 25),
    ]

    def _signals(self, df, p):
        adx_line, _, _ = ind.adx(df["high"], df["low"], df["close"], p["n"])
        return pd.Series(np.where(adx_line > p["thr"], 1.0, 0.0), index=df.index)


@register
class TrendGate(Strategy):
    key, name, category = "f_trend", "EMA trend gate", "filter"
    is_filter = True
    params = [Param("n", "int", 20, 200, 5, 100)]

    def _signals(self, df, p):
        e = ind.ema(df["close"], p["n"])
        return pd.Series(np.where(df["close"] > e, 1.0, -1.0), index=df.index)


@register
class VolBandGate(Strategy):
    key, name, category = "f_volq", "Volatility band gate", "filter"
    is_filter = True
    WINDOW = 250  # bars used for the ATR%-of-price percentile rank
    params = [
        Param("q_lo", "float", 0.0, 0.4, 0.05, 0.10),
        Param("q_hi", "float", 0.6, 1.0, 0.05, 0.90),
    ]

    def _signals(self, df, p):
        atrp = ind.atr(df["high"], df["low"], df["close"], 14) / df["close"]
        rank = atrp.rolling(self.WINDOW, min_periods=50).rank(pct=True)
        ok = (rank >= p["q_lo"]) & (rank <= p["q_hi"])
        return pd.Series(np.where(ok, 1.0, 0.0), index=df.index)


FILTER_KEYS = ["f_adx", "f_trend", "f_volq"]
# How each gate combines with the primary signal: "active" = trade only while the
# gate is non-flat; "agree" = the gate is directional and must agree with it.
FILTER_MODE = {"f_adx": "active", "f_trend": "agree", "f_volq": "active"}


# ---------------------------------------------------------------------------
# Composite
# ---------------------------------------------------------------------------
class Composite(Strategy):
    is_composite = True

    def __init__(self, a_key: str, b_key: str, form: str):
        self._a = _base.get_strategy(a_key)
        self._b = _base.get_strategy(b_key)
        self.a_key, self.b_key, self.form = a_key, b_key, form
        self.mode = "agree" if form == "mix" else FILTER_MODE.get(b_key, "active")
        self.key = composite_key(a_key, b_key, form)
        if form == "mix":
            self.name = f"{self._a.name} + {self._b.name}"
            self.category = "confluence"
        else:
            self.name = f"{self._a.name} [{self._b.name}]"
            self.category = "regime-gated"
        self.params = (
            [replace(p, name=f"a__{p.name}") for p in self._a.params]
            + [replace(p, name=f"b__{p.name}") for p in self._b.params])

    def _signals(self, df, p):
        pa = {k[3:]: v for k, v in p.items() if k.startswith("a__")}
        pb = {k[3:]: v for k, v in p.items() if k.startswith("b__")}
        sa = self._a.generate(df, **pa)
        sb = self._b.generate(df, **pb)
        if self.mode == "agree":
            out = np.where(sa.values == sb.values, sa.values, 0.0)
        else:  # "active": trade A's direction only while the gate is on
            out = np.where(sb.values != 0.0, sa.values, 0.0)
        return pd.Series(out, index=df.index)


def composite_key(a_key: str, b_key: str, form: str) -> str:
    return f"{form}_{a_key}__{b_key}"


def make_composite(a_key: str, b_key: str, form: str = "mix") -> str:
    """Build & register a composite (idempotent); returns its key."""
    key = composite_key(a_key, b_key, form)
    if key not in _base._REGISTRY:
        _base._REGISTRY[key] = Composite(a_key, b_key, form)
    return key


# ---------------------------------------------------------------------------
# Three-way composite ("combined strategies of 3")
# ---------------------------------------------------------------------------
class TripleComposite(Strategy):
    """A combination of three components. Two forms:

      mix3_<a>__<b>__<c>  confluence  — hold only while ALL THREE signals agree
                                        on direction; flat otherwise.
      mixg_<a>__<b>__<c>  gated conf. — <a> and <b> must agree (confluence); <c>
                                        is a regime gate that switches that
                                        combined signal on/off (or, for a
                                        directional gate, must agree with it).

    Parameters are the union of the three parts, prefixed a__ / b__ / c__, so
    Optuna optimises the whole thing jointly. Component keys are singles (they
    never contain "__"), so the key round-trips cleanly.
    """
    is_composite = True

    def __init__(self, keys, form: str):
        self._parts = [_base.get_strategy(k) for k in keys]
        self.keys = list(keys)
        self.form = form
        self.key = triple_key(keys, form)
        names = [pp.name for pp in self._parts]
        if form == "mix3":
            self.name = " + ".join(names)
            self.category = "confluence-3"
        else:  # mixg
            self.name = f"{names[0]} + {names[1]} [{names[2]}]"
            self.category = "regime-gated-3"
        prefixes = ("a__", "b__", "c__")
        self.params = []
        for pref, part in zip(prefixes, self._parts):
            self.params += [replace(p, name=f"{pref}{p.name}") for p in part.params]

    def _signals(self, df, p):
        pa = {k[3:]: v for k, v in p.items() if k.startswith("a__")}
        pb = {k[3:]: v for k, v in p.items() if k.startswith("b__")}
        pc = {k[3:]: v for k, v in p.items() if k.startswith("c__")}
        sa = self._parts[0].generate(df, **pa).values
        sb = self._parts[1].generate(df, **pb).values
        sc = self._parts[2].generate(df, **pc).values
        if self.form == "mix3":                       # all three agree
            out = np.where((sa == sb) & (sb == sc), sa, 0.0)
        else:                                         # a & b agree, gated by c
            base_sig = np.where(sa == sb, sa, 0.0)
            if FILTER_MODE.get(self.keys[2], "active") == "agree":
                out = np.where(sc == base_sig, base_sig, 0.0)
            else:                                     # "active": trade while gate on
                out = np.where(sc != 0.0, base_sig, 0.0)
        return pd.Series(out, index=df.index)


def triple_key(keys, form: str) -> str:
    return f"{form}_" + "__".join(keys)


def make_triple(keys, form: str = "mix3") -> str:
    """Build & register a 3-way composite (idempotent); returns its key."""
    key = triple_key(keys, form)
    if key not in _base._REGISTRY:
        _base._REGISTRY[key] = TripleComposite(keys, form)
    return key


# ---------------------------------------------------------------------------
# Regime router — switch between different base strategies by market regime.
# Unlike mix3/mixg (which require agreement), this SELECTS one sub-strategy's
# signal per bar depending on the regime, generalising `bollinger_adaptive`.
# ---------------------------------------------------------------------------
_REGIME_PARAMS = [
    Param("adx_n", "int", 7, 30, 1, 14),
    Param("adx_lo", "float", 15.0, 30.0, 1.0, 20.0),
    Param("adx_hi", "float", 25.0, 45.0, 1.0, 30.0),
    Param("kc_mult", "float", 1.0, 2.5, 0.1, 1.5),
]


class RegimeRouter(Strategy):
    """Route to ONE sub-strategy per bar, chosen by the market regime:

      regime2_<trend>__<range>          trend strat when ADX >= adx_hi;
                                        range strat when ADX < adx_lo.
      regime3_<trend>__<range>__<brk>   adds a breakout strat for BRK_HOLD bars
                                        after a Bollinger-in-Keltner squeeze fires.

    Between the ADX thresholds with no recent squeeze it stays flat (no mode
    applies). Each sub-strategy already emits a position series; the router just
    picks which one is live. Params: regime controls (prefixed r__) plus each
    sub-strategy's own params (a__ / b__ / c__), all optimised jointly.
    """
    is_composite = True
    BRK_HOLD = 3

    def __init__(self, keys, form: str):
        self._parts = [_base.get_strategy(k) for k in keys]
        self.keys = list(keys)
        self.form = form
        self.key = router_key(keys, form)
        names = [pp.name for pp in self._parts]
        self.name = " / ".join(names) + " (regime)"
        self.category = "regime-router"
        self.params = [replace(p, name=f"r__{p.name}") for p in _REGIME_PARAMS]
        for pref, part in zip(("a__", "b__", "c__"), self._parts):
            self.params += [replace(p, name=f"{pref}{p.name}") for p in part.params]

    def _signals(self, df, p):
        rp = {k[3:]: v for k, v in p.items() if k.startswith("r__")}
        pa = {k[3:]: v for k, v in p.items() if k.startswith("a__")}
        pb = {k[3:]: v for k, v in p.items() if k.startswith("b__")}
        sa = self._parts[0].generate(df, **pa).values
        sb = self._parts[1].generate(df, **pb).values
        three = self.form == "regime3"
        if three:
            pc = {k[3:]: v for k, v in p.items() if k.startswith("c__")}
            sc = self._parts[2].generate(df, **pc).values
        adx, _, _ = ind.adx(df["high"], df["low"], df["close"], int(rp["adx_n"]))
        _, bup, blo, _ = ind.bollinger(df["close"], 20, 2.0)
        _, kup, klo = ind.keltner(df["high"], df["low"], df["close"], 20,
                                  float(rp["kc_mult"]))
        adx = adx.values
        bup = bup.values; blo = blo.values; kup = kup.values; klo = klo.values
        adx_lo = float(rp["adx_lo"]); adx_hi = float(rp["adx_hi"]); brk = self.BRK_HOLD
        pos = np.zeros(len(df)); sq_prev = False; since = 10 ** 9
        for i in range(len(df)):
            if adx[i] != adx[i]:
                sq_prev = False; since = 10 ** 9; pos[i] = 0.0
                continue
            if (bup[i] == bup[i] and blo[i] == blo[i]
                    and kup[i] == kup[i] and klo[i] == klo[i]):
                sq = (bup[i] < kup[i]) and (blo[i] > klo[i])
            else:
                sq = False
            fired = (not sq) and sq_prev
            since = 0 if fired else since + 1
            a = adx[i]
            if a >= adx_hi:
                pos[i] = sa[i]
            elif three and since <= brk:
                pos[i] = sc[i]
            elif a < adx_lo:
                pos[i] = sb[i]
            else:
                pos[i] = 0.0
            sq_prev = sq
        return pd.Series(pos, index=df.index)


def router_key(keys, form: str) -> str:
    return f"{form}_" + "__".join(keys)


def make_router(keys, form: str = "regime2") -> str:
    """Build & register a regime router (idempotent); returns its key."""
    key = router_key(keys, form)
    if key not in _base._REGISTRY:
        _base._REGISTRY[key] = RegimeRouter(keys, form)
    return key


def resolve(key: str) -> Strategy:
    """Reconstruct a composite from its key (``mix_a__b`` / ``flt_a__b`` /
    ``mix3_a__b__c`` / ``mixg_a__b__c`` / ``regime2_a__b`` / ``regime3_a__b__c``)."""
    if key in _base._REGISTRY:
        return _base._REGISTRY[key]
    form, _, rest = key.partition("_")
    if form in ("regime2", "regime3"):
        parts = rest.split("__")
        if len(parts) != (2 if form == "regime2" else 3):
            raise KeyError(key)
        return _base._REGISTRY[make_router(parts, form)]
    if form in ("mix3", "mixg"):
        parts = rest.split("__")
        if len(parts) != 3:
            raise KeyError(key)
        return _base._REGISTRY[make_triple(parts, form)]
    if form not in ("mix", "flt") or "__" not in rest:
        raise KeyError(key)
    a_key, b_key = rest.split("__", 1)
    return _base._REGISTRY[make_composite(a_key, b_key, form)]
