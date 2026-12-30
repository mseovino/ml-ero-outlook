"""Sections 321b / 321c: the REFS step with the members' rain share against live (VALIDATION.md, pre-registered).
    V2A_TAG=2run python -m scripts.s321b_score [own]      -> output/s321b.txt; own = 321c, the box's own share after the smoothing -> output/s321c.txt"""
import datetime as dt
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C, grid
from scripts import refs_last as R
from scripts.frozen_mask import cell_frozen
from scripts.s200_score import truth
from scripts.s253_ne_moderates import full_truth

L, E6, D = grid.land_mask(), 1e-6, C.PROCESSED / "s321"
RUNS = {"d1": ("overnight Day 1", 0, 0), "o2": ("overnight Day 2", 0, 1), "u1": ("Day 1 update", 12, 0), "m2": ("Day 2 update", 12, 1)}
cat = lambda x: (x >= .05 - E6).astype(int) + (x >= .15 - E6)
csi = lambda t: t[0] / max(t.sum(), 1)


def share(raw, rain, snow):
    """Rain share of the box itself (321c)."""
    raw, ok = np.nan_to_num(raw), np.isfinite(raw) & (np.nan_to_num(raw) >= .02)
    return np.where(ok, np.clip(np.nan_to_num(rain) / np.maximum(raw, .02), 0, 1), np.clip(1 - np.nan_to_num(snow), 0, 1))


def own(*a, w, **k):
    """refs_last.apply with the smoothed signal times w."""
    f = R._smooth
    R._smooth = lambda g: f(g) * w[L]
    try:
        return R.apply(*a, **k)
    finally:
        R._smooth = f


def fields(r, v):
    _, h, k = RUNS[r]
    f = D / f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=k):%Y%m%d}{h:02d}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        return tuple(z[f"{r}_{n}"].astype(float) for n in ("raw", "rain", "snow"))


def main(mine=False):
    out, (_, UR, W), P, M = [], truth(), full_truth(), np.load(R.MODEL)
    low, same, worst, fz = np.zeros(4), np.zeros(3), 0.0, {}
    for r, (lab, *_) in RUNS.items():
        with np.load(R.PART / f"part_{r}.npz") as z:
            rows = [(int(v), p, f) for v, p, f in zip(z["V"], z["P"], z["F"]) if v >= 20261001 and int(v) in UR and int(v) in W and int(v) in P]
        T, n, nl, gap = np.zeros((2, 2, 3, 3)), 0, 0, []
        for v, x, y in rows:
            q = fields(r, v)
            if q is None:
                continue
            n += 1
            p, f = (np.zeros(L.shape) for _ in range(2))
            p[L], f[L] = x, y
            raw, rain, snow = q
            ok = np.isfinite(raw) & (raw > .005)
            gap.append(np.abs(raw - f)[ok & L].max() if (ok & L).any() else 0)
            g = f * np.where(ok, np.clip(rain / np.maximum(raw, .005), 0, 1), 1)      # boxes filled from the RRFS keep their signal
            a, b = R.apply(r, p, f, v, model=M), own(r, p, f, v, model=M, w=share(raw, rain, snow)) if mine else R.apply(r, p, g, v, model=M)
            u, w = UR[v].astype(bool), W[v].astype(bool)
            if v not in fz:
                fz[v] = np.nan_to_num(cell_frozen(dt.datetime.strptime(str(v), "%Y%m%d").date()))
            d, s = (cat(b) < cat(a)) & L, (cat(b) == cat(a)) & (cat(a) > 0) & L
            nl += d.sum()
            low += d.sum(), (d & u).sum(), (d & w).sum(), (d & (fz[v] < .5)).sum()
            same += s.sum(), (s & u).sum(), (s & w).sum()
            for j, m in enumerate((a, b)):
                for c, t in enumerate((.05, .15)):
                    k = (m >= t - E6) & L
                    for i, o in enumerate((u, w, P[v] >= c + 1)):
                        T[j, c, i] += (k & o).sum(), (k & ~o).sum(), (~k & o & L).sum()
        out.append(f"{lab}: {n} of {len(rows)} days, {nl} boxes lowered; saved and new signal differ by at most {np.median(gap):.3f} (median day), {max(gap):.3f} (worst)")
        for i, o in enumerate(("UFVS + reports", "warnings", "PP")):
            q = [[csi(T[j, c, i]) for j in (0, 1)] for c in (0, 1)]
            worst = min(worst, *(b - a for a, b in q))
            out.append(f"   {o}: MRGL+ {q[0][0]:.3f} -> {q[0][1]:.3f}, SLGT+ {q[1][0]:.3f} -> {q[1][1]:.3f}")
    k = max(low[0], 1)
    out += [f"lowered boxes: {low[0]:.0f}; flooded or reported {low[1] / k:.0%}, warned {low[2] / k:.0%}, radar mostly rain {low[3] / k:.0%} ({low[3]:.0f})",
            f"boxes left alone (Marginal+): {same[0]:.0f}; flooded or reported {same[1] / same[0]:.0%}, warned {same[2] / same[0]:.0%}",
            f"mark 1 (largest loss {-worst:.4f} <= .003): {worst >= -.003}", f"mark 2: {bool(low[1] / k < same[1] / same[0] and low[2] / k < same[2] / same[0])}", f"mark 3: {bool(low[3] / k <= 1 / 3)}"]
    (C.OUTPUT / ("s321c.txt" if mine else "s321b.txt")).write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:] == ["own"])
