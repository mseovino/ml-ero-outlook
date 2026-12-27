"""Section 318, reading: do the categories flood as often as they say when only flooding that somebody saw counts? October-May, Days 1-3, the days and maps of the Scores page.
any = the page's yardstick (UFVS); seen = a flood report of either label caused by rain, or a gauge, within 40 km; warned = seen or a flash flood warning. Busy = the half of the boxes with the most people in the region.
    V2A_TAG=2run S251_DIR=s251d python -m scripts.s318_seen        -> output/s318.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts import score_record as R
from scripts.s200_score import truth
from scripts.s220_misses import population
from scripts.s253_ne_moderates import full_truth

L = R.L


def main():
    (U, _, W), P, (O, X) = truth(), full_truth(), R.maps()
    z = np.load(C.PROCESSED / "s307" / "s314_parts.npz")
    D = dict(zip(z["v"].tolist(), z["g"]))                                         # rain > FFG, rain > 5-year, reports, gauges
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet", columns=["eroday", "lat", "lon", "cause"])
    last = int(r.eroday.max())
    r = r[r.cause.isin(["flash_rain", "flood_rain"])]
    I = {int(v): grid.points_within(g.lat.to_numpy(float), g.lon.to_numpy(float)) for v, g in r.groupby("eroday")}
    none, area, pop, out = np.zeros_like(L), R.pieces(), population(), []
    say = lambda *a: (print(*a), out.append(" ".join(str(q) for q in a)))
    ks = sorted(k for k in O if k in X and k[0] in P and k[0] in U and k[0] in D and k[1] <= 3)
    vs = sorted({v for v, _ in ks})
    say(f"{len(vs)} days {vs[0]} to {vs[-1]}, {len(ks)} maps; own report file ends {last}, after it the reports of the UFVS file only")
    S = {v: (D[v][2] | D[v][3] | I.get(v, none)) & L for v in vs}
    say(f"{'':34s}{'':10s}{'first guess':>38s}{'WPC':>44s}\n{'':44s}" + f"{'boxes':>8s}{'any':>6s}{'seen':>6s}{'busy':>6s}{'warned':>8s}{'PP same+':>10s}" * 2)
    names = [(n, area == i) for i, n in enumerate(R.PIECES)] + [("Everywhere", L)]
    for n, a in names:
        busy = a & (pop >= np.median(pop[a & L]))
        for c, cn in ((1, "Marginal"), (2, "Slight"), (3, "Moderate")):
            row = []
            for M, cat in ((O, R.T.cats), (X, lambda g: np.minimum(g, 4))):
                t = np.zeros(7)
                for v, d in ks:
                    b = (cat(M[v, d]) == c) & a & L
                    if b.any():
                        w = W[v] > 0 if v in W else none
                        q = b & busy
                        t += [b.sum(), (U[v] & b).sum(), (S[v] & b).sum(), (S[v] & q).sum(), q.sum(), ((S[v] | w) & b).sum(), ((P[v] >= c) & b).sum()]
                f = lambda x, y=t[0]: f"{x / y:.0%}" if y else "-"
                row.append(f"{int(t[0]):8d}{f(t[1]):>6s}{f(t[2]):>6s}{f(t[3], t[4]):>6s}{f(t[5]):>8s}{f(t[6]):>10s}" if t[0] >= 60 else f"{int(t[0]):8d}" + " " * 36)
            say(f"{n:34s}{cn:10s}" + "".join(row))
    say("\nOf the boxes where rain passed a 5-year amount, October-May since 2024-10: how many had flooding somebody saw (all boxes, busy half)")
    for n, a in names:
        busy = a & (pop >= np.median(pop[a & L]))
        t = np.zeros(4)
        for v, g in D.items():
            if v <= vs[-1]:
                s = (g[2] | g[3] | I.get(v, none)) & L
                q = (g[1] > 0) & a & L
                t += [q.sum(), (q & s).sum(), (q & busy).sum(), (q & busy & s).sum()]
        say(f"   {n:24s} {int(t[0]):6d} boxes, seen {t[1] / max(t[0], 1):4.0%} | busy half {t[3] / max(t[2], 1):4.0%}")
    (C.OUTPUT / "s318.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
