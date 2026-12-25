"""Section 253: Northeast cool-season Moderates, one CAPE / rain rule for Days 1-3 (VALIDATION.md 253). Research only.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s253_ne_moderates   -> output/s253.txt"""
import os
import datetime as dt
import glob
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

EDGES = (1.5, 2., 2.5, 3., 4., 99.)
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


def table(lab, r, cape, near, incell, day):
    """Share of low-CAPE boxes with a PP Moderate, by rain class, with a day-block 95% range."""
    S = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        k = (r >= a) & (r < b) & (cape < 150)
        if not k.any():
            say(f"  {lab} {a}-{b} in: no boxes")
            S.append(np.nan)
            continue
        D, ix = np.unique(day[k], return_inverse=True)
        n, h = np.bincount(ix), np.bincount(ix, near[k])
        j = np.random.default_rng(0).integers(0, len(D), (3000, len(D)))
        q = np.quantile(h[j].sum(1) / n[j].sum(1), [.025, .975])
        S.append(near[k].mean())
        say(f"  {lab} {a}-{b if b < 99 else '+'} in: {k.sum()} boxes, {len(D)} days, PP Moderate in or next to it {near[k].mean():.0%} ({q[0]:.0%}-{q[1]:.0%}), in the box {incell[k].mean():.0%}")
    return S


def full_truth():
    """PP by day for the whole country. The 251 truth file is blank between 2021-10 and 2025-06 on days without anything on the West Coast: those days come from
    pp_v5ext (on the days both have, Slight or higher outside the West Coast differs by 0.3%)."""
    from scripts import s251_west_coast as W
    t, (_, PF), o = np.load(W.D / "truth.npz"), W._falls(), np.load(C.PROCESSED / "pp_v5ext.npz")
    P = {**{int(v): c for v, c in zip(t["dates"], t["cat"]) if v < 20261014}, **PF}
    for v, c in zip(o["dates"].astype(int).tolist(), o["cat"]):
        if v < 20250702 and not (v in P and P[v].any()):
            P[v] = np.where(c > 4, 0, c).astype(np.uint8)
    f = C.PROCESSED / "s292" / "days.npz"                # 2026-12-24 (section 292): the lines above gave 1,048 days of 2021-10..2025-06 the wider Marginal halo of v5 and left
    if os.environ.get("PP_TRUTH") != "old":              # 2026-10-01..09 and 10-13 blank; both come from a v5.4 rebuild now (s292_pp_audit build). PP_TRUTH=old gives the state before.
        z = np.load(f)
        for v, c in zip(z["v"].tolist(), z["pp"]):
            if v < 20250702 or v > 20260930:
                P[v] = c
    from scripts.pp_west import archive                  # 2026-12-24 (section 293): PP v5.5, west of 104W only; PP_TRUTH=v54 gives v5.4
    P.update(archive())
    return P


def main():
    m = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ne = (np.array(m["cell_region"], object).reshape(53, 119).astype(str) == "NE") & grid.land_mask()
    P = full_truth()
    say(f"Northeast land boxes {ne.sum()}; PP days {min(P)} - {max(P)}")
    cool = lambda v: v // 100 % 100 not in (6, 7, 8, 9)

    def rows(it):
        q = []
        for v, r, c in it:
            p = P[v] >= 3
            k = ne & (r >= 1.5) & np.isfinite(c)
            q.append(np.column_stack([r[k], c[k], ndi.maximum_filter(p, 3)[k], p[k], np.full(k.sum(), v)]))
        return np.concatenate(q).T

    def old():
        for f in sorted(glob.glob(str(C.PROCESSED / "s189_refcst" / "*.npz"))):
            z = np.load(f)
            for k in z.files:
                v = int(k[:8])
                if k.endswith("_apcp") and f"{v}_cape" in z.files and v in P and cool(v):
                    yield v, z[k] / 25.4, z[f"{v}_cape"]

    say("\nStep 1: 2007-2019, Day 3 control member, CAPE below 150")
    S = table("2007-19", *rows(old()))
    R = next((a for i, a in enumerate(EDGES[:-1]) if all(s >= .30 for s in S[i:] if np.isfinite(s)) and np.isfinite(S[i])), np.inf)
    say(f"  chosen R = {R}")

    def new(d):
        for v in sorted(P):
            if not (20211001 <= v <= 20250531 and cool(v)):
                continue
            s = f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(d - 1):%Y%m%d}"
            a, b = C.PROCESSED / "sev5_inputs" / f"{s}.npz", C.PROCESSED / "gefs_refcst_ingr" / f"opi_{s}.npz"
            if not (a.exists() and b.exists()):
                continue
            with np.load(a) as z:
                r = np.nan_to_num(z[f"{d}_g5_mean24_in"].astype(float))
            if not (ne & (r >= 1.5)).any():
                continue
            with np.load(b) as z:
                yield v, r, z["fields"][[str(n) for n in z["names"]].index("cape"), [2 * d - 2, 2 * d - 1]].astype(float).max(0)

    for d in (1, 2):
        say(f"\nStep 2: 2021-10 to 2025-05, Day {d}, GEFS mean rain, CAPE below 150")
        q = rows(new(d))
        table(f"Day {d}", *q)
        lo, k = q[1] < 150, q[0] >= R
        say(f"  below R {q[2][lo & ~k].mean():.0%} of {(lo & ~k).sum()} boxes; at or above R {q[2][lo & k].mean() if (lo & k).any() else np.nan:.0%} of {(lo & k).sum()}")
        for v in (20231218, 20240109, 20240110):
            s = q[4] == v
            say(f"  {v}: boxes 1.5 in+ {s.sum()}, max rain {q[0][s].max() if s.any() else 0:.1f} in, CAPE below 150 {int((s & lo).sum())}, at or above R {int((s & k).sum())}, PP Moderate boxes in the Northeast {int(((P[v] >= 3) & ne).sum()) if v in P else -1}")
    (C.OUTPUT / "s253.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
