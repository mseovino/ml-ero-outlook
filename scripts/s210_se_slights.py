"""Section 210: the 193b Southeast Oct-May Slight factors on UFVS with reports, warnings and events (VALIDATION.md 210).
    V2A_TAG=2run python -m scripts.s210_se_slights"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt

import numpy as np

from ero import config as C
from scripts import s114_scorecard as G7
from scripts.s124_pp import pp_backtest
from scripts.s198_flash_refit import D
from scripts.s200_score import REP, truth
from scripts.s201_score import day
from scripts.s206_unseen_fall import F, L, pps

K, M, out = {1: 1.25, 2: 1.25, 3: 1.5, 4: 1.75, 5: 1.75}, L & (G7.regions().astype(str) == "SE"), []
_, UR, W = truth()
z, bk = np.load(D / "maps.npz"), {}
for n in z.files:
    if n.startswith("LIVE_"):
        v, d = int(n.split("_")[1]), int(n[-1])
        if 20251001 <= v <= 20260531:
            bk[v, d] = np.nan_to_num(z[n])
fa, y = {}, np.load(F)
for q in sorted(REP.iterdir()):
    for d in K:
        p = q / f"day{d}_impactov.npz"
        if p.exists() and q.name >= "20261014":
            fa[day(q.name, d - 1), d] = np.nan_to_num(np.load(p)["prob"])
for n in y.files:
    if n.startswith("LIVE_impactov_"):
        s, d = n.split("_")[2:]
        fa[day(s, int(d) - 1), int(d)] = np.nan_to_num(y[n])
PB = {int(k): np.where(x > 4, 0, x) for k, x in pp_backtest(sorted({k[0] for k in bk})).items()}
csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
res = []
for nm, G, P in (("last season Oct-May", bk, PB), ("this season 10/14-12/19", {k: g for k, g in fa.items() if k[0] <= 20261219}, pps())):
    ks = sorted(k for k in G if k[0] in P and k[0] in UR and k[0] in W)
    T = {"PP": lambda v: P[v] >= 2, "UFVS+reports": lambda v: UR[v].astype(bool), "warnings": lambda v: W[v].astype(bool)}
    A, add = np.zeros((len(ks), 2, 3, 3)), np.zeros((len(ks), 8))
    for i, (v, d) in enumerate(ks):
        f = G[v, d]
        g = np.where(M & (f >= .05) & (f < .40), np.clip(f * K[d], .05, .39), f)
        a, b = (f >= .15) & M, (g >= .15) & M
        for j, t in enumerate(T.values()):
            o = t(v) & M
            A[i, 0, j], A[i, 1, j] = ((a & o).sum(), a.sum(), o.sum()), ((b & o).sum(), b.sum(), o.sum())
        x, u = b & ~a, UR[v].astype(bool)
        add[i] = x.sum(), (x & u).sum(), (x & (P[v] >= 2)).sum(), (x & (P[v] >= 1)).sum(), (x & W[v].astype(bool)).sum(), a.sum(), (a & u).sum(), (a & (P[v] >= 2)).sum()
    od = np.array([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() for v, _ in ks])
    b = np.unique(od // 3, return_inverse=True)[1]
    Y = csi(np.stack([A[b == j].sum(0) for j in range(b.max() + 1)])[np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))].sum(1))
    t, pb, pw = A.sum(0), (Y[:, 1] > Y[:, 0]).mean(0), (Y[:, 1] < Y[:, 0]).mean(0)
    out.append(f"{nm}: {len(ks)} grids")
    for j, n in enumerate(T):
        out.append(f"  SLGT+ vs {n:13s} CSI {csi(t)[0, j]:.3f} -> {csi(t)[1, j]:.3f}, P(better) {pb[j]:.0%}, P(worse) {pw[j]:.0%}; right/drawn {t[0, j, 0]:.0f}/{t[0, j, 1]:.0f} -> {t[1, j, 0]:.0f}/{t[1, j, 1]:.0f}, observed {t[0, j, 2]:.0f}")
    dd = np.array([k[1] for k in ks])
    for ln, m in (("Days 1-2", dd <= 2), ("Day 3", dd == 3), ("Days 4-5", dd >= 4)):
        q, s = A[m].sum(0), add[m].sum(0)
        out.append(f"    {ln}: PP {csi(q)[0, 0]:.3f} -> {csi(q)[1, 0]:.3f}, UFVS+reports {csi(q)[0, 1]:.3f} -> {csi(q)[1, 1]:.3f}, warnings {csi(q)[0, 2]:.3f} -> {csi(q)[1, 2]:.3f}; added {s[0]:.0f}, of these PP Slight {s[2] / max(s[0], 1):.0%}")
    s = add.sum(0)
    ra, r0 = s[1] / s[0], s[6] / s[5]
    out.append(f"  added cells {s[0]:.0f}: UFVS+reports {ra:.0%} (drawn now {r0:.0%}), PP Slight or higher {s[2] / s[0]:.0%} (now {s[7] / s[5]:.0%}), PP Marginal or higher {s[3] / s[0]:.0%}, warned {s[4] / s[0]:.0%}")
    act = np.unique(od[(A[:, :, 0, 1].sum(1) > 0) | (A[:, 0, 0, 2] > 0)])
    ev, r = np.split(act, np.flatnonzero(np.diff(act) > 1) + 1), []
    for e in ev:
        q = csi(A[np.isin(od, e)].sum(0))[:, 0]
        r.append(np.sign(round(q[1] - q[0], 4)))
    r = np.array(r)
    out.append(f"  events {len(ev)}: better {(r > 0).sum()}, worse {(r < 0).sum()}, same {(r == 0).sum()}")
    R = {"a": pb[1] >= .9 and csi(t)[1, 1] > csi(t)[0, 1], "b": pw[2] < .5, "c": ra >= .15 and ra >= .5 * r0, "d": (r > 0).sum() >= 2 * (r < 0).sum()}
    res.append(all(R.values()))
    out.append(f"  { {k: bool(x) for k, x in R.items()} }")
out.append("PASS" if all(res) else "FAIL")
print("\n".join(out))
(C.OUTPUT / "s210.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
