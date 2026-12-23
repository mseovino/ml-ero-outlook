"""Section 235 (a): how often is REFS P(rain > FFG) missing (guidance absent, coded -10; tiny negatives are packing noise) and read as zero odds?  python -m scripts.s235_missing"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, grid
from scripts import s114_scorecard as G7

L = grid.land_mask()
PR = C.PROCESSED


def one(a):
    s, h, lo, hi = a
    for d in ("refs", "refs_s215", "refs_s221"):
        p = PR / d / f"refs_{s}{h}.npz"
        if p.exists():
            with np.load(p, allow_pickle=True) as z:
                K = set(z.files)
                x = [z[k] for n in (3, 6) for t in range(lo, hi - n + 1, 3) if (k := f"ffri|ppffg|{t}-{t + n}|{n * 1000}|max") in K]
                r = z[f"ffri|tp|{lo}-{hi}|10000|max"] if f"ffri|tp|{lo}-{hi}|10000|max" in K else None
            if x:
                x = np.stack(x).astype(float)
                return s, h, lo, np.nanmin(x[:, L]), (~np.isfinite(x) | (x <= -5))[:, L].mean(0), None if r is None else np.nan_to_num(r)[L]
    return s, h, lo, None, None, None


if __name__ == "__main__":
    D = sorted({p.stem[5:13] for d in ("refs", "refs_s215") for p in (PR / d).glob("refs_2026*.npz")})
    with ProcessPoolExecutor(6) as ex:
        R = [r for r in ex.map(one, [(s, h, lo, lo + 24) for s in D for h, lo in (("00", 12), ("00", 36), ("12", 0), ("12", 24))], chunksize=8) if r[4] is not None]
    g = G7.regions().astype(str)[L]
    for h, lo in (("00", 12), ("00", 36), ("12", 0), ("12", 24)):
        X = [r for r in R if r[1] == h and r[2] == lo]
        full = np.stack([r[4] >= .999 for r in X])
        print(f"{h}Z f{lo}-{lo + 24}: {len(X)} runs, lowest coded value {min(r[3] for r in X):.0f}; land cells with every window missing: " +
              ", ".join(f"{n} {full[:, g == n].mean():.1%}" for n in np.unique(g) if n) + f"; some window missing {np.stack([r[4] > 0 for r in X]).mean():.1%}")
        for r, f in zip(X, full):
            wet = f & (r[5] >= 5)                             # guidance missing where REFS gives a 10-yr 24-h rain at least 5%
            if f.mean() > .02 or wet.sum() >= 5:
                print(f"   {r[0]}: missing " + ", ".join(f"{n} {f[g == n].mean():.0%}" for n in np.unique(g) if n and f[g == n].mean() > .01) + f"; missing cells with real rain odds {int(wet.sum())} of {int((r[5] >= 5).sum())}")
