"""Section 292: a look at the practically perfect maps themselves (PP v5.4; VALIDATION.md 292, descriptive).
    V2A_TAG=2run python -m scripts.s292_pp_audit build      -> data/processed/s292/days.npz (evidence and PP by day)
    V2A_TAG=2run python -m scripts.s292_pp_audit layers     -> data/processed/s292/layers.npz (UFVS layers by day)
    V2A_TAG=2run python -m scripts.s292_pp_audit report     -> output/s292.txt"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s124_pp as Q

L, D, B1 = Q.L, C.PROCESSED / "s292", np.ones((3, 3))
KEYS = ("ffw", "flash", "rep", "con", "cat", "s2")


def _pp(a):
    v, x = a
    ffw, fl, rep, con, cat, s2 = x
    strict = ffw | fl
    return v, Q.pp_v5((strict | rep) & L, strict & L, con & L, cat & L, rep & L, s2 & L)[1].astype(np.uint8)


def pts(g):
    return grid.points_within(g.lat.values.astype(float), g.lon.values.astype(float)) if len(g) else np.zeros_like(L)


def build():
    D.mkdir(exist_ok=True)
    z0, zt, F = np.zeros_like(L), np.load(C.PROCESSED / "ffw_timing_lost_ext.npz"), np.load(C.PROCESSED / "ffw_truth.npz")
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    r = r[r.cause.isin(["flash_rain", "flood_rain"])]
    by = dict(tuple(r.groupby("eroday")))
    lost, obs, TG = {int(v): a.astype(bool) for v, a in zip(zt["dates"], zt["lost"])}, F["obs"], Q.tags()
    X, V = [], []
    for i, v in enumerate(F["dates"].tolist()):
        if v in TG:
            k, g = ~lost.get(v, z0) & L, by.get(v)
            p = lambda m: (pts(g[m(g)]) & L) if g is not None else z0
            X.append([obs[i].astype(bool) & k, p(lambda q: q.cause == "flash_rain"), p(lambda q: q.cause == q.cause), TG[v][0] & k, TG[v][1] & k, p(lambda q: q.sev == 2)])
            V.append(v)
    Q.con_weight()
    with ProcessPoolExecutor(4) as ex:
        R = dict(ex.map(_pp, zip(V, X), chunksize=40))
    X = np.array(X)
    np.savez_compressed(D / "days.npz", v=np.array(V), pp=np.array([R[v] for v in V]), **{k: X[:, i] for i, k in enumerate(KEYS)})
    print(f"{len(V)} days {V[0]}..{V[-1]}")


def _lay(v):
    from ero import ufvs
    d = dt.date(v // 10000, v // 100 % 100, v % 100)
    x = [ufvs._rasterize_day(d, [k]) for k in ("ST4gFFG", "ST4gARI", "USGS", "LSRREG")]
    return v, None if any(k is None for k in x) else np.array(x).astype(bool) & L


def layers():
    V = np.load(D / "days.npz")["v"].tolist()
    with ProcessPoolExecutor(4) as ex:
        R = [(v, x) for v, x in ex.map(_lay, V, chunksize=20) if x is not None]
    np.savez_compressed(D / "layers.npz", v=np.array([v for v, _ in R]), x=np.array([x for _, x in R]))
    print(f"{len(R)} days with UFVS layers {R[0][0]}..{R[-1][0]}")


def report():
    import json
    out = []
    say = lambda *a: (print(*a), out.append(" ".join(str(q) for q in a)))
    z, y = np.load(D / "days.npz"), np.load(D / "layers.npz")
    V, pp, X = z["v"], z["pp"], {k: z[k].astype(bool) for k in KEYS}
    imp = (X["ffw"] | X["rep"]) & L
    m = json.loads((C.MODELS / "impact_overlay.json").read_text())
    reg = np.array(m["cell_region"], object).reshape(L.shape).astype(str)
    pnw = (grid.LAT2D >= 41.5) & (grid.LON2D <= -117)
    A = {"Pacific NW": pnw & L, "California": np.isin(reg, ["Pacific"]) & ~pnw & L, "Rest of West": (Q.WEST & ~pnw & (reg != "Pacific")), "Plains": (reg == "PLAINS") & ~Q.WEST, "Midwest": (reg == "MDWST") & ~Q.WEST, "Southeast": (reg == "SE") & ~Q.WEST, "Northeast": (reg == "NE") & ~Q.WEST}
    warm = np.isin(V // 100 % 100, (6, 7, 8, 9))
    S = {"Oct-May": ~warm, "Jun-Sep": warm}
    yr = len(V) / 365.25
    say(f"{len(V)} days, {V[0]}..{V[-1]}")
    # 3. reliability of the categories
    at = {int(v): i for i, v in enumerate(V)}
    li = np.array([at[int(v)] for v in y["v"]])
    rain = y["x"][:, 0] | y["x"][:, 1]
    say("", f"3. share of boxes with an impact (warning or report); in brackets impact or UFVS rain layer on the {len(li)} days that have them. Lines 5 / 15 / 40 / 70%")
    for sn, sm in S.items():
        for an, a in A.items():
            r = []
            for c, nm in ((0, "outside"), (1, "MRGL"), (2, "SLGT"), (3, "MDT"), (4, "HIGH")):
                k = (pp == c) & a & sm[:, None, None]
                k2 = k[li]
                r.append(f"{nm} {imp[k].mean():.1%} [{(imp[li] | rain)[k2].mean():.1%}]" if k.sum() > 30 else f"{nm} few")
            say(f"   {sn} {an:13s} " + " | ".join(r))
    # 4. impacts outside every area
    say("", "4. impact boxes outside every PP area, share of all: flash flood or flood reports / serious reports / warnings only")
    for sn, sm in S.items():
        for an, a in A.items():
            f = lambda q: (q & a & sm[:, None, None])
            g = [f(X["rep"]), f(X["s2"]), f(X["ffw"] & ~X["rep"])]
            say(f"   {sn} {an:13s} " + " / ".join(f"{(k & (pp == 0)).sum()} of {k.sum()} ({(k & (pp == 0)).sum() / max(k.sum(), 1):.0%})" for k in g))
    # 5. rain layers outside PP
    say("", "5. UFVS rain layers (above FFG or the 5-year amount), days that have them: share of these boxes with no impact in the box / outside every PP area; rain boxes without an impact per impact box")
    for sn, sm in S.items():
        for an, a in A.items():
            k = rain & a & sm[li][:, None, None]
            i = imp[li] & a & sm[li][:, None, None]
            say(f"   {sn} {an:13s} rain boxes {k.sum()}, no impact {(k & ~i).sum() / k.sum():.0%}, outside PP {(k & (pp[li] == 0)).sum() / k.sum():.0%}; {(k & ~i).sum() / i.sum():.1f} per impact box")
    # 6. what the areas rest on
    say("", "6. PP Slight-or-higher areas (connected, at least 5 boxes) and Moderate-or-higher areas: what is inside or within one box")
    for lev, nm in ((2, "Slight+"), (3, "Moderate+")):
        T = {}
        for i in np.flatnonzero((pp >= lev).any((1, 2))):
            lab, n = ndi.label(pp[i] >= lev, B1)
            for j in range(1, n + 1):
                b = lab == j
                if b.sum() < 5:
                    continue
                w = ndi.binary_dilation(b, B1)
                a = max(A, key=lambda q: (b & A[q]).sum())
                T.setdefault((("Jun-Sep" if warm[i] else "Oct-May"), a), []).append((int(b.sum()), int((w & X["ffw"][i]).sum()), int((w & X["rep"][i]).sum()), int((w & X["s2"][i]).sum()), int((w & X["con"][i]).sum()), int((w & X["cat"][i]).sum()), int(V[i])))
        for sn in S:
            for an in A:
                t = np.array(T.get((sn, an), np.zeros((0, 7))), float)
                if len(t):
                    say(f"   {nm} {sn} {an:13s} {len(t) / yr:5.1f} a year, median {np.median(t[:, 0]):.0f} boxes; no report at all {np.mean(t[:, 2] == 0):.0%}; no warning {np.mean(t[:, 1] == 0):.0%}; no serious report {np.mean(t[:, 3] == 0):.0%}; no serious report and no tag {np.mean((t[:, 3] == 0) & (t[:, 4] + t[:, 5] == 0)):.0%}; serious boxes 1-3 (one or two reports) {np.mean((t[:, 3] > 0) & (t[:, 3] <= 3)):.0%}; catastrophic {np.mean(t[:, 5] > 0):.0%}")
    (C.OUTPUT / "s292.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "layers": layers, "report": report}[sys.argv[1]]()
