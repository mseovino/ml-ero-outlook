"""Section 250: what counts as a "serious" flood report in PP v5.3 (draft options, look-only; the locked PP is not changed).
Option A: drop false keyword matches (negated words, place and agency names, livestock, "dead end" ...), nationwide.
Option B: A, and drop reports that are only a traffic collision or a rock slide, nationwide.
Option C: B, and a western Moderate that rests on one lone serious report (no other serious report, warning or flash flood
          report within 2 cells) becomes a Slight.  C_CA = northern / central California only, C_W = all of the West.
    python -m scripts.s250_pp_serious run     -> data/processed/s250/pp.npz + output/s250.txt
    python -m scripts.s250_pp_serious maps    -> output/s250_maps.png
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s124_pp as Q
from scripts.s124_lsr import S2

L, LA, LO = Q.L, grid.LAT2D, grid.LON2D
OUT = C.PROCESSED / "s250"
B1 = np.ones((3, 3))
CA = L & (LA >= 36) & (LA <= 41.5) & (LO <= -120)
REG = {"N/C California": CA, "S California": L & (LA < 36) & (LO <= -117), "Pacific NW": L & (LA > 41.5) & (LO <= -117),
       "Interior West": L & (LO > -117) & (LO <= -104), "East": L & (LO > -104)}
WORD = r"(injur\w*|fatal\w*|deaths?|rescu\w*|evacuat\w*|trapped|missing)"
FALSE = re.compile(rf"\b(no|non|not|without|zero|unknown)\b[\s-]*(\w+[\s,/-]+){{0,3}}?{WORD}|\bdead[\s-]?end|\bdead (tree|batter|shrub)\w*|"
                   r"missing (sign|pavement|asphalt|manhole|section|guard)|body of water|body shop|"
                   r"death valley|deatherage|\bdead (river|creek|creak|run|colt|man'?s?)\b|"               # place names
                   r"\bfire\s*(and|&|/|-)?\s*rescue\b", re.I)                                            # agency names
STOCK = re.compile(rf"\b(cattle|cows?|livestock|horses?|goats?)\b (\w+ ){{0,2}}{WORD}", re.I)              # animals only
PEOPLE = re.compile(r"\b(people|persons?|adults?|child\w*|campers?|residents?|drivers?|occupants?|motorists?|man|men|woman|women)\b", re.I)
HW = r"(homes?|houses?|residences?|apartments?|business\w*|buildings?|structures?|trailers?)"
FW = r"(flood\w*|water|damag\w*|affect\w*|inundat\w*|evacuat\w*)"
HOMES = re.compile(rf"\b{HW}\b.{{0,40}}\b{FW}|\b{FW}\b.{{0,40}}\b{HW}\b|escape (the )?flood", re.I)
CRASH = re.compile(r"collision|collided|crash|hydroplan|spun out|rock ?slides?|rocks on", re.I)
WATER = re.compile(r"rescu|evacuat|trapped|swept|drown|submerged|homes? flooded", re.I)


def serious(remark, crash):
    """Still serious after the option's filter. A false match stays serious when homes or buildings were affected."""
    t = FALSE.sub(" ", remark)
    t = t if PEOPLE.search(t) else STOCK.sub(" ", t)
    if S2.search(t) is None:
        return bool(HOMES.search(remark))
    return not (crash and CRASH.search(t) and not WATER.search(t))


def pts(g):
    return grid.points_within(g.lat.values.astype(float), g.lon.values.astype(float)) if len(g) else np.zeros_like(L)


def lone(c, s2, reps, other, cat, where):
    """Moderate cells within 1 cell of only one serious report, with no warning / flash report / tag within 2 cells -> Slight."""
    n = np.zeros(L.shape, int)
    for la, lo in {(round(a, 1), round(b, 1)) for a, b in zip(reps.lat, reps.lon)}:
        n += ndi.binary_dilation(grid.points_within(np.array([la], float), np.array([lo], float)), B1, iterations=2)
    near = ndi.binary_dilation((other | cat) & L, B1, iterations=2)
    return np.where(where & (c == 3) & (n <= 1) & ~near, 2, c)


def day(a):
    v, ffw, fl, rep, con, cat, r = a
    strict = (ffw | fl) & L
    f = lambda s2: Q.pp_v5((strict | rep) & L, strict, con & L, cat & L, rep & L, s2 & L)[1]
    rb = r[r.kb]
    out = [f(pts(r)), f(pts(r[r.ka])), f(pts(rb))]
    west = Q.WEST
    return v, np.array(out + [lone(out[2], pts(rb), rb, strict, cat, CA), lone(out[2], pts(rb), rb, strict, cat, west)], np.uint8)


NM = ("now", "A", "B", "C_CA", "C_W")


def run():
    df = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    s = df[(df.sev == 2) & df.cause.isin(["flash_rain", "flood_rain"])].copy()
    s["ka"] = [serious(t, False) for t in s.remark]
    s["kb"] = [serious(t, True) for t in s.remark]
    z0, fl = np.zeros_like(L), Q.iem_flash()
    zt, F = np.load(C.PROCESSED / "ffw_timing_lost_ext.npz"), np.load(C.PROCESSED / "ffw_truth.npz")
    lost = {int(v): a.astype(bool) for v, a in zip(zt["dates"], zt["lost"])}
    obs, fi, TG, RP = F["obs"], {int(v): i for i, v in enumerate(F["dates"])}, Q.tags(), Q.reports()
    need = set(s.eroday[~s.kb]) | set(s.eroday[s.lon <= -103])
    jobs = []
    for v in sorted(need):
        if v in fi and v in TG:
            k = ~lost.get(v, z0)
            jobs.append((v, obs[fi[v]].astype(bool) & k, fl.get(v, z0), RP.get(v, (z0, z0))[0], TG[v][0] & k, TG[v][1] & k,
                         s.loc[s.eroday == v, ["lat", "lon", "ka", "kb"]]))
    Q.con_weight()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(day, jobs, chunksize=20))
    vs = sorted(res)
    G = np.array([res[v] for v in vs])
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "pp.npz", dates=np.array(vs), pp=G)
    o = [f"{len(vs)} days recomputed ({vs[0]}..{vs[-1]}): every day with a serious report in the West, or one that changes anywhere",
         f"serious reports {len(s)}; dropped by A {int((~s.ka).sum())}, by B {int((~s.kb).sum())}", "",
         f"{'region':16s}{'':10s}" + "".join(f"{n:>8s}" for n in NM)]
    for n, m in REG.items():
        x = (G >= 3) & m
        o.append(f"{n:16s}{'MDT days':10s}" + "".join(f"{int(k):8d}" for k in x.any(axis=(2, 3)).sum(0)))
        o.append(f"{'':16s}{'MDT cells':10s}" + "".join(f"{int(k):8d}" for k in x.sum(axis=(0, 2, 3))))
        y = (G >= 4) & m
        o.append(f"{'':16s}{'HIGH cells':10s}" + "".join(f"{int(k):8d}" for k in y.sum(axis=(0, 2, 3))))
    for n in ("N/C California", "Pacific NW", "S California", "Interior West", "East"):
        o += ["", f"days that change, {n} (MDT+ cells {' / '.join(NM)}):"]
        for i, v in enumerate(vs):
            k = ((G[i] >= 3) & REG[n]).sum(axis=(1, 2))
            if len(set(k)) > 1:
                o.append(f"  {v}  " + " / ".join(str(int(q)) for q in k))
    (C.OUTPUT / "s250.txt").write_text("\n".join(o) + "\n", encoding="utf-8")
    print("\n".join(o))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
