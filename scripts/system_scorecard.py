"""System-based (object-based) verification: score each weather system on its own, not CONUS-wide.

Per valid day, systems = connected areas (8-neighbour, after a 60 km buffer so nearby blobs of one system merge) of
the union of: first guess Day 1 >= 5%, WPC 08Z Day 1 >= MRGL, observed practically perfect (UFVS masked, 2.5-cell
Gaussian) >= 5%. Each system is scored for the first guess (v2.0 base Days 1-3, v1.2 Days 4-5; Model B HIGH gate) and
WPC at every lead inside its footprint: peak category drawn vs observed peak category, Brier score, area at each level.
Out-of-sample predictions 2025-26 (scripts/early_detect.py cache). -> output/systems.csv, output/system_scorecard.txt
    V2A_TAG=2run python -m scripts.system_scorecard
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid
from ero.verify import WPC_NOMINAL
from scripts import early_detect as E
from scripts.fit_v12r import group_of

L = grid.land_mask()
THR = np.array([0.05, 0.15, 0.40, 0.70])
CAT = ["none", "MRGL", "SLGT", "MDT", "HIGH"]
BUFFER_KM = 60.0
GRP = group_of(grid.LAT2D, grid.LON2D)


def cat_of(p):
    return int(np.searchsorted(THR, p, side="right"))


def systems_for(v, pp, fc, W):
    fg1 = fg_grid(fc.get(1))
    w1 = W.get((v, 1))
    union = (pp >= 0.05) & L
    if fg1 is not None:
        union |= (fg1 >= 0.05) & L
    if w1 is not None:
        union |= (w1 >= 1) & L
    if not union.any():
        return []
    buf = grid.points_within(grid.LAT2D[union], grid.LON2D[union], km=BUFFER_KM) & L
    lab, n = ndi.label(buf, structure=np.ones((3, 3)))
    out = []
    for k in range(1, n + 1):
        foot = (lab == k) & union
        if foot.sum() >= 3:
            out.append(foot)
    return out


def fg_grid(f):
    if not f:
        return None
    g = f[0]
    return g.get("FG-v20", g.get("FG-v12"))


def main():
    stats, first, cands, rows_by_v, run = E.phase_b(run_default=False)
    u = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    recs = []
    for v, (pp, fc) in sorted(rows_by_v.items()):
        obs = U[v] & L
        for sid, foot in enumerate(systems_for(v, pp, fc, W)):
            iy, ix = np.nonzero(foot)
            lat, lon = grid.LAT2D[foot].mean(), grid.LON2D[foot].mean()
            grp = pd.Series(GRP[foot]).mode().iloc[0]
            r = dict(valid=v, sys=sid, lat=round(float(lat), 2), lon=round(float(lon), 2), region=grp, month=(v // 100) % 100,
                     cells=int(foot.sum()), obs_peak=CAT[cat_of(float(pp[foot].max()))], obs_pp_max=round(float(pp[foot].max()), 3),
                     obs_cov=round(float(obs[foot].mean()), 3))
            for d in (1, 2, 3, 4, 5):
                g = fg_grid(fc.get(d))
                if g is not None:
                    r[f"fg_peak_d{d}"] = CAT[cat_of(float(g[foot].max()))]
                    r[f"fg_max_d{d}"] = round(float(g[foot].max()), 3)
                    r[f"fg_bs_d{d}"] = float(np.mean((g[foot] - obs[foot]) ** 2))
                    r[f"fg_a25_d{d}"] = int((g[foot] >= 0.25).sum())
                w = W.get((v, d))
                if w is not None:
                    r[f"wpc_peak_d{d}"] = CAT[int(w[foot].max())]
                    r[f"wpc_bs_d{d}"] = float(np.mean((WPC_NOMINAL[w[foot]] - obs[foot]) ** 2))
            recs.append(r)
    df = pd.DataFrame(recs)
    df.to_csv(C.OUTPUT / "systems.csv", index=False)
    lines = [f"System scorecard: {len(df)} systems on {df.valid.nunique()} valid days (2025-26 out-of-sample). "
             f"Observed peak = practically perfect category inside the system.", ""]
    order = {c: i for i, c in enumerate(CAT)}
    for d in (1, 3, 5):
        s = df.dropna(subset=[f"fg_peak_d{d}", f"wpc_peak_d{d}"])
        o = s.obs_peak.map(order)
        fgp, wp = s[f"fg_peak_d{d}"].map(order), s[f"wpc_peak_d{d}"].map(order)
        lines.append(f"Day {d} ({len(s)} systems): peak category exactly right — first guess {np.mean(fgp == o):.0%}, WPC "
                     f"{np.mean(wp == o):.0%}; within one category — {np.mean(abs(fgp - o) <= 1):.0%} vs {np.mean(abs(wp - o) <= 1):.0%}; "
                     f"too high — {np.mean(fgp > o):.0%} vs {np.mean(wp > o):.0%}; too low — {np.mean(fgp < o):.0%} vs {np.mean(wp < o):.0%}; "
                     f"system Brier: first guess better on {np.mean(s[f'fg_bs_d{d}'] < s[f'wpc_bs_d{d}']):.0%} of systems")
        for peak in ("MRGL", "SLGT", "MDT", "HIGH"):
            q = s[s.obs_peak == peak]
            if len(q):
                lines.append(f"   observed {peak:4s} systems (n={len(q):4d}): first guess peak right {np.mean(q[f'fg_peak_d{d}'] == peak):.0%}, "
                             f"WPC {np.mean(q[f'wpc_peak_d{d}'] == peak):.0%}; first guess >= {peak} {np.mean(q[f'fg_peak_d{d}'].map(order) >= order[peak]):.0%}, "
                             f"WPC >= {peak} {np.mean(q[f'wpc_peak_d{d}'].map(order) >= order[peak]):.0%}")
    lines.append("")
    s = df.dropna(subset=["fg_peak_d1", "wpc_peak_d1"])
    wonly = s[(s.wpc_peak_d1 != "none") & (s.fg_peak_d1 == "none")]
    fonly = s[(s.fg_peak_d1 != "none") & (s.wpc_peak_d1 == "none")]
    for name, q in (("Day 1 systems WPC drew (MRGL+) and the first guess did not", wonly),
                    ("Day 1 systems the first guess drew (5%+) and WPC did not", fonly)):
        lines.append(f"{name}: {len(q)}; observed peak: " + ", ".join(f"{k} {v}" for k, v in q.obs_peak.value_counts().items())
                     + f"; mean observed coverage {q.obs_cov.mean():.0%}")
    lines.append("")
    lines.append("By region, Day 1 (systems with an observed peak of SLGT or higher): first guess vs WPC peak category right / system Brier better")
    big = s[s.obs_peak.isin(["SLGT", "MDT", "HIGH"])]
    for reg, q in big.groupby("region"):
        lines.append(f"   {reg:10s} n={len(q):4d}: peak right {np.mean(q.fg_peak_d1 == q.obs_peak):.0%} vs {np.mean(q.wpc_peak_d1 == q.obs_peak):.0%}; "
                     f"first guess Brier better {np.mean(q.fg_bs_d1 < q.wpc_bs_d1):.0%}")
    lines.append("By season, Day 1 (same systems):")
    seas = big.month.map(lambda m: "DJF" if m in (12, 1, 2) else "MAM" if m in (3, 4, 5) else "JJA" if m in (6, 7, 8) else "SON")
    for se, q in big.groupby(seas):
        lines.append(f"   {se}: n={len(q):4d}: peak right {np.mean(q.fg_peak_d1 == q.obs_peak):.0%} vs {np.mean(q.wpc_peak_d1 == q.obs_peak):.0%}; "
                     f"first guess Brier better {np.mean(q.fg_bs_d1 < q.wpc_bs_d1):.0%}")
    (C.OUTPUT / "system_scorecard.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
