"""Section 104.9 check: rebuilt b0 seed-0 tables equal the 10/07 v3 forward tables on every column."""
import numpy as np
import pandas as pd

from ero import config as C
from scripts.s104_base import S

ok = True
for name in ("train", "valid"):
    a = pd.read_parquet(S / "b0_s0" / f"{name}.parquet")
    b = pd.read_parquet(C.PROCESSED / "v3" / f"{name}.parquet")
    print(f"{name}: rows {len(a):,} vs {len(b):,}; columns equal {list(a.columns) == list(b.columns)}", flush=True)
    if len(a) != len(b) or list(a.columns) != list(b.columns):
        ok = False
        continue
    bad = []
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        same = (x == y) | (pd.isna(x) & pd.isna(y))
        if not same.all():
            d = np.nanmax(np.abs(x.astype(float) - y.astype(float)))
            bad.append(f"{c} ({(~same).mean():.2%} rows, max |diff| {d:.3g})")
    print(f"  differing columns: {bad or 'none'}", flush=True)
    ok &= not bad
print("TABCHECK OK" if ok else "TABCHECK FAILED", flush=True)
