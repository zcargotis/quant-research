"""One-off maintenance: downsample oversized equity-curve parquets.

The 1m/5m combos stored full-resolution equity curves (up to ~1.2M rows each),
ballooning results_*/equity[_wf]/ to ~38 GB and filling the disk. No consumer
needs that resolution: charts render a few thousand points, and the robustness
scorer only reads fold-segment endpoints. This script rewrites any curve with
more than MAX_ROWS rows down to ~TARGET evenly-spaced rows, always keeping the
first and last row. Atomic per-file (tmp + os.replace), safe to re-run.

    python src/compact_equity.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / "results_mt5", ROOT / "results_mt5_sharpe"]
SUBS = ["equity", "equity_wf"]
MAX_ROWS = 50_000
TARGET = 8_000


def main() -> None:
    t0 = time.time()
    before = after = 0
    n_shrunk = n_kept = n_err = 0
    for base in DIRS:
        for sub in SUBS:
            d = base / sub
            if not d.exists():
                continue
            files = sorted(d.glob("*.parquet"))
            print(f"== {d}  ({len(files)} files)", flush=True)
            for i, p in enumerate(files, 1):
                size = p.stat().st_size
                before += size
                if size < 400_000:          # < ~0.4 MB can't exceed MAX_ROWS
                    after += size
                    n_kept += 1
                    continue
                try:
                    df = pd.read_parquet(p)
                    n = len(df)
                    if n <= MAX_ROWS:
                        after += size
                        n_kept += 1
                        continue
                    step = max(1, n // TARGET)
                    keep = df.iloc[::step]
                    if (n - 1) % step:
                        keep = pd.concat([keep, df.iloc[[-1]]])
                    tmp = p.with_suffix(".tmp.parquet")
                    keep.to_parquet(tmp)
                    os.replace(tmp, p)
                    after += p.stat().st_size
                    n_shrunk += 1
                except Exception as e:  # noqa: BLE001
                    print(f"  ERR {p.name}: {e}", flush=True)
                    after += size
                    n_err += 1
                if i % 300 == 0:
                    print(f"  {i}/{len(files)}  freed so far "
                          f"{(before - after) / 1e9:.1f} GB", flush=True)
    print(f"DONE in {time.time() - t0:.0f}s: {n_shrunk} shrunk, {n_kept} kept, "
          f"{n_err} errors — {before / 1e9:.1f} GB -> {after / 1e9:.1f} GB "
          f"(freed {(before - after) / 1e9:.1f} GB)", flush=True)


if __name__ == "__main__":
    main()
