"""Displacement check (2026-10-15, measurement only; WPC 2023 deck: WPC Slight centroids most often NE of the observed
practically-perfect centroid, central US).

For each valid day and lead (Days 1-3): SLGT+ objects (connected >= 15% / WPC SLGT+, >= 5 land cells) of our deployed
first guess (out of sample) and of WPC 08Z, matched to the observed object (practically perfect from truth v2w,
>= 15%) with the largest overlap, else the nearest centroid within 300 km. Displacement = forecast centroid minus
observed centroid (km east / north); also area ratio. Unmatched objects counted.
    python -m scripts.displacement   -> output/displacement.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "displacement.txt"
MIN_CELLS, MAX_KM = 5, 300.0


def objects(mask):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    return [lab == k for k in range(1, n + 1) if (lab == k).sum() >= MIN_CELLS]


def centroid(m):
    return float(grid.LAT2D[m].mean()), float(grid.LON2D[m].mean())


def main():
    from scripts.early_detect import CACHE
    from scripts.fit_v12r import group_of
    from scripts.habit_layer import deployed_base
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.truth_v2w_maps import truth_labels
    L = grid.land_mask()
    GRP = group_of(grid.LAT2D, grid.LON2D)
    norm = ndi.gaussian_filter(L.astype(float), PP_SIGMA)
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    base = deployed_base(fr, z, yw)
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    df = pd.DataFrame({k: z[k] for k in ("day", "valid", "iy", "ix")})
    recs = []
    pos = np.flatnonzero((df.day <= 3).to_numpy())  # .indices are positions in the filtered frame
    for (v, d), j in df.iloc[pos].groupby(["valid", "day"]).indices.items():
        idx = pos[j]
        if int(v) not in U or (int(v), int(d)) not in W:
            continue
        pp = ndi.gaussian_filter(np.where(L, U[int(v)].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        obs = objects((pp >= 0.15) & L)
        g = np.zeros((grid.NY, grid.NX), np.float32)
        g[df.iy.values[idx], df.ix.values[idx]] = np.nan_to_num(base[idx])
        for prod, m in (("first guess", (g >= 0.15) & L), ("WPC 08Z", (W[(int(v), int(d))] >= 2) & L)):
            for f in objects(m):
                fl = centroid(f)
                best, bo = None, 0
                for o in obs:
                    ov = int((f & o).sum())
                    if ov > bo:
                        best, bo = o, ov
                if best is None and obs:
                    dist = [np.hypot((centroid(o)[1] - fl[1]) * 111.32 * np.cos(np.radians(fl[0])), (centroid(o)[0] - fl[0]) * 110.57) for o in obs]
                    k = int(np.argmin(dist))
                    if dist[k] <= MAX_KM:
                        best = obs[k]
                reg = pd.Series(GRP[f]).mode().iloc[0]
                if best is None:
                    recs.append(dict(prod=prod, day=int(d), region=reg, matched=False, cells=int(f.sum())))
                    continue
                ol = centroid(best)
                recs.append(dict(prod=prod, day=int(d), region=reg, matched=True, cells=int(f.sum()),
                                 dx=(fl[1] - ol[1]) * 111.32 * np.cos(np.radians((fl[0] + ol[0]) / 2)), dy=(fl[0] - ol[0]) * 110.57,
                                 ratio=f.sum() / max(best.sum(), 1)))
    t = pd.DataFrame(recs)
    lines = ["Displacement of SLGT+ objects vs the observed practically-perfect object (truth v2w, >= 15%), Days 1-3.",
             "dx/dy = forecast centroid minus observed centroid (km; + = forecast east / north of observed)."]
    for prod in ("first guess", "WPC 08Z"):
        lines.append(f"\n== {prod}")
        for d in (1, 2, 3):
            q = t[(t["prod"] == prod) & (t.day == d)]
            m = q[q.matched]
            quad = lambda a, b: np.mean((np.sign(m.dx) == a) & (np.sign(m.dy) == b))
            lines.append(f"   Day {d}: objects {len(q)}, matched {len(m)} ({len(m) / max(len(q), 1):.0%}); median dx {m.dx.median():+.0f} km, "
                         f"dy {m.dy.median():+.0f} km; NE {quad(1, 1):.0%} NW {quad(-1, 1):.0%} SE {quad(1, -1):.0%} SW {quad(-1, -1):.0%}; "
                         f"median area ratio {m.ratio.median():.2f}")
        m = t[(t["prod"] == prod) & t.matched]
        for reg, q in m.groupby("region"):
            lines.append(f"      {reg:7s} n={len(q):4d}: median dx {q.dx.median():+.0f} dy {q.dy.median():+.0f} km; area ratio {q.ratio.median():.2f}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
