"""Strategy base class and parameter-space plumbing.

A strategy maps an OHLCV DataFrame to a *position* series taking values in
{-1, 0, +1} (short / flat / long), one value per bar. The backtest engine is
responsible for turning position changes into trades, so strategies never look
ahead: the position at bar *t* is executed at bar *t+1*'s open by the engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass
class Param:
    """One tunable parameter and its Optuna search space."""
    name: str
    kind: str            # "int" | "float" | "categorical"
    low: float = 0.0
    high: float = 1.0
    step: float | None = None
    default: Any = None
    choices: list | None = None

    def suggest(self, trial):
        if self.kind == "int":
            return trial.suggest_int(self.name, int(self.low), int(self.high),
                                     step=int(self.step or 1))
        if self.kind == "float":
            return trial.suggest_float(self.name, self.low, self.high, step=self.step)
        return trial.suggest_categorical(self.name, self.choices)


def positions_from_entries(index, long_entry, long_exit, short_entry, short_exit):
    """Build a {-1,0,1} position series from boolean entry/exit signals.

    A long position is held from a long_entry until a long_exit or a short_entry;
    symmetrically for shorts. Vectorised via a single forward-fill pass.
    """
    pos = np.zeros(len(index))
    le = np.asarray(long_entry, dtype=bool)
    lx = np.asarray(long_exit, dtype=bool)
    se = np.asarray(short_entry, dtype=bool)
    sx = np.asarray(short_exit, dtype=bool)
    cur = 0
    for i in range(len(index)):
        if cur == 1 and (lx[i] or se[i]):
            cur = 0
        elif cur == -1 and (sx[i] or le[i]):
            cur = 0
        if cur == 0:
            if le[i]:
                cur = 1
            elif se[i]:
                cur = -1
        pos[i] = cur
    return pd.Series(pos, index=index)


class Strategy:
    key: str = "base"
    name: str = "Base"
    category: str = "generic"
    is_filter: bool = False      # regime gate — not tradeable on its own
    is_composite: bool = False   # built on the fly by strategies.composite
    params: list[Param] = []

    def default_params(self) -> dict:
        return {p.name: p.default for p in self.params}

    def merge_params(self, overrides: dict | None) -> dict:
        d = self.default_params()
        if overrides:
            d.update({k: v for k, v in overrides.items() if k in d})
        return d

    def generate(self, df: pd.DataFrame, **overrides) -> pd.Series:
        p = self.merge_params(overrides)
        sig = self._signals(df, p).reindex(df.index).fillna(0.0)
        return sig.clip(-1, 1)

    def _signals(self, df: pd.DataFrame, p: dict) -> pd.Series:  # pragma: no cover
        raise NotImplementedError


_REGISTRY: dict[str, Strategy] = {}


def register(cls):
    inst = cls()
    _REGISTRY[inst.key] = inst
    return cls


def get_strategy(key: str) -> Strategy:
    if key not in _REGISTRY and key.split("_", 1)[0] in (
            "mix", "flt", "mix3", "mixg", "regime2", "regime3"):
        from . import composite  # lazy: registers gates + rebuilds composites
        return composite.resolve(key)
    return _REGISTRY[key]


def all_strategies(include_special: bool = False) -> dict[str, Strategy]:
    """Registered strategies; by default hides regime gates and composites so
    the standard pipeline grid stays the 15 tradeable singles."""
    return {k: s for k, s in _REGISTRY.items()
            if include_special or not (s.is_filter or s.is_composite)}
