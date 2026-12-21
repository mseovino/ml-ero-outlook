"""Section 190b: replication of section 190 on Oct-May 2021-10..2025-05 (operational GEFS mean, Day 4) vs PP v5-ext, and the pooled bound.
    python -m scripts.s190b_pnw_soil"""
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

from scripts.s190_pnw_soil import region, table


def bounds(n):
    out = []
    for sd in (0, 1):
        g = np.random.default_rng(sd)
        t = np.array([n[g.integers(0, len(n), len(n))].sum(0) for _ in range(2000)], float)
        out.append(np.nanpercentile((t[:, 1] / t[:, 0]) / np.where(t[:, 3] > 0, t[:, 3] / t[:, 2], np.nan), 97.5))
    return out


def seasons(y, w, h):
    return np.array([[(~w & (y == s)).sum(), (h & ~w & (y == s)).sum(), (w & (y == s)).sum(), (h & w & (y == s)).sum()] for s in np.unique(y)])


def main():
    R = region()
    q = ds.dataset("data/processed/dataset_d15m.parquet").to_table(
        columns=["qpf_mean24", "soilw", "iy", "ix", "day", "valid"],
        filter=(pc.field("day") == 4) & (pc.field("iy") <= 10) & (pc.field("ix") <= 10)).to_pandas()
    q["v"] = q["valid"].astype(str).str.replace("-", "").str[:8].astype(int)
    mo = q.v // 100 % 100
    q = q[((mo >= 10) | (mo <= 5)) & (q.v >= 20211001) & (q.v <= 20250531) & np.isfinite(q.soilw) & R[q.iy.astype(int), q.ix.astype(int)]].copy()
    z = np.load("data/processed/pp_v5ext.npz")
    idx = {int(d): k for k, d in enumerate(z["dates"])}
    q = q[q.v.isin(list(idx))]
    c = z["cat"]
    pp = c[q.v.map(idx).values, q.iy.astype(int), q.ix.astype(int)]
    q["pp"] = np.where(pp > 4, 0, pp)
    q["wet"] = q.soilw >= q.groupby(["iy", "ix"]).soilw.transform(lambda s: s.quantile(.7))
    print("days", q.v.nunique(), "cells per day", round(len(q) / q.v.nunique(), 1))
    k = q[q.qpf_mean24 >= 25.4]
    y, w = (k.v // 10000 + (k.v // 100 % 100 >= 10)).values, k.wet.values
    H = table()
    r0 = H[:, 6] == 1
    for lab, cat in (("SLGT+", 2), ("MRGL+", 1)):
        h = k.pp.values >= cat
        a, b = h[~w].mean(), h[w].mean()
        n1, n0 = seasons(y, w, h), seasons(H[:, 1], r0, H[:, 4] >= cat)
        print(f"190b {lab}: not wet {a:.2%} of {(~w).sum()} | wet {b:.2%} of {w.sum()} | ratio {a / b if b else np.nan:.2f} | hits on wet {h[w].sum()}/{h.sum()} | storm days {k.v.values[h].size and len(np.unique(k.v.values[h]))}")
        print("   seasons", dict(zip(np.unique(y).tolist(), [f"{c[1]}/{c[0]} v {c[3]}/{c[2]}" for c in n1])))
        n = np.vstack([n0, n1])
        t = n.sum(0)
        print(f"   pooled ratio {(t[1] / t[0]) / (t[3] / t[2]):.2f}, upper bounds", [round(float(x), 2) for x in bounds(n)])


if __name__ == "__main__":
    main()
