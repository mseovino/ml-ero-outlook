"""Section 198 (f), checks on the replay: day bootstrap, leave-one-event-out, and by area (exploratory detail).
    V2A_TAG=2run python -m scripts.s198e_replay_check"""
import datetime as dt
import json

import numpy as np

from ero import config as C, grid
from ero.categories import cat_of
from scripts.s198_flash_refit import D, flash_grids

L = grid.land_mask()
LAT, LON = grid.LAT2D, grid.LON2D
mdl = json.loads((C.MODELS / "impact_overlay.json").read_text())
REG = np.array(mdl["cell_region"], object).reshape(L.shape).astype(str)
BOX = {"PNW box": L & (LAT >= 45) & (LON <= -120), "N CA": L & (LAT >= 37.5) & (LAT < 42) & (LON <= -120)}
BOX.update({r: L & (REG == r) for r in np.unique(REG) if r})
FL, U, PP = flash_grids(), {}, {}
for f in sorted((D / "season").glob("ufvs_2026*.npz")):
    with np.load(f) as z:
        U.update({int(k): z[k].astype(bool) | FL.get(int(k), np.zeros_like(L)) for k in z.files})
for f in (C.PROCESSED / "pp_live").glob("2026*.npz"):
    with np.load(f) as z:
        PP[int(f.stem)] = np.where(z["cat"] > 4, 0, z["cat"])
rows = []
for p in sorted((D / "replay" / "B3").iterdir()):
    for d in range(1, 6):
        v = int((dt.datetime.strptime(p.name, "%Y%m%d") + dt.timedelta(days=d - 1)).strftime("%Y%m%d"))
        k = [np.where(L, cat_of(np.nan_to_num(np.load(D / "replay" / a / p.name / f"day{d}_impactov.npz")["prob"])), 0) for a in ("LIVE", "B3")]
        rows.append((v, d, *k))
print("last training valid day:", max(int(np.load(D / f"rows{d}.npz")["valid"].max()) for d in range(1, 6)), "| replay valid days", min(r[0] for r in rows), max(r[0] for r in rows))


def counts(c, truth, box=L):
    o = {}
    for v, d, a, b in rows:
        t = ((PP[v] >= c) if truth == "PP" else U[v]) & box
        q = o.setdefault(v, np.zeros((2, 3)))
        for i, g in enumerate((a, b)):
            f = (g >= c) & box
            q[i] += (f & t).sum(), f.sum(), t.sum()
    return o


csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
rng = np.random.default_rng(0)
for truth in ("PP", "UFVS"):
    for c in (1, 2, 3):
        o = counts(c, truth)
        A = np.stack([o[v] for v in sorted(o)])
        nb = len(A) // 3 + 1   # 3-day blocks
        diffs = []
        for _ in range(2000):
            i = np.concatenate([(s + np.arange(3)) % len(A) for s in rng.integers(0, len(A), nb)])
            x = csi(A[i].sum(0))
            diffs.append(x[1] - x[0])
        x = csi(A.sum(0))
        loo = [np.diff(csi(np.delete(A, [j for j in range(len(A)) if abs(j - k) <= 1], 0).sum(0)))[0] for k in range(len(A))]
        print(f"{truth:4s} cat{c}+: {x[0]:.3f} -> {x[1]:.3f} ({x[1] - x[0]:+.3f}, 95% {np.percentile(diffs, 2.5):+.3f}..{np.percentile(diffs, 97.5):+.3f}, P(better) {np.mean(np.array(diffs) > 0):.0%}); smallest gain with any 3 days removed {min(loo):+.3f}")
for n, b in BOX.items():
    s = []
    for truth in ("PP", "UFVS"):
        q = sum(counts(2, truth, b).values())
        x = csi(q)
        s.append(f"{truth} CSI {x[0]:.3f} -> {x[1]:.3f}, share right {q[0, 0] / max(q[0, 1], 1):.0%} -> {q[1, 0] / max(q[1, 1], 1):.0%} (obs {int(q[0, 2])})")
    m = [int(sum(((r[i] >= 3) & b).sum() for r in rows)) for i in (2, 3)]
    print(f"{n:12s} SLGT+ cells {int(q[0, 1])} -> {int(q[1, 1])}; MDT+ {m[0]} -> {m[1]} | " + " | ".join(s))
