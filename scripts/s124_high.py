"""Section 124.9 (descriptive): every PP-IS v3 HIGH area on the backtest, with what triggered it and what WPC had.
    python -m scripts.s124_high [v4]   -> output/s124_high.txt (v3) / s124_high_v4.txt
"""
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s124_pp import L, pp_v3, pp_v4, reports, tags

OUTF = str(C.OUTPUT / "s124_high{}.txt")
N = ["-", "MRGL", "SLGT", "MDT", "HIGH"]


def main(ver="v3"):
    pp = pp_v4 if ver == "v4" else pp_v3
    dates, T, _ = S.load_truth()
    TG, RP, W = tags(), reports(), S.wpc_grids()
    near = lambda m, k: ndi.binary_dilation(m, structure=np.ones((3, 3)), iterations=k) & L
    rows, nd = [], 0
    for i, v in enumerate(dates):
        if v not in TG:
            continue
        nd += 1
        con, cat = TG[v]
        rep, s2 = RP.get(v, (np.zeros_like(L), np.zeros_like(L)))
        I = T["I"][i].astype(bool) & L
        p, c = pp(I, con, cat, rep, s2)
        lab, n = ndi.label(c == 4, structure=np.ones((3, 3)))
        w = W.get((v, 1))
        for k in range(1, n + 1):
            m = lab == k
            z = near(m, 2)
            pure = int((m & (p >= 0.70)).sum())
            rows.append(dict(
                v=v, cells=int(m.sum()), lat=grid.LAT2D[m].mean(), lon=grid.LON2D[m].mean(), pmax=p[m].max(),
                trig="impacts" if pure == m.sum() else ("CAT tag" if pure == 0 else "both"),
                cat=int((cat & L & z).sum()), s2=int((s2 & z).sum()), rep=int(((I | rep) & z).sum()),
                wmax=N[int(w[m].max())] if w is not None else "n/a",
                wzone=N[int(w[near(m, 3)].max())] if w is not None else "n/a"))
    days = sorted({r["v"] for r in rows})
    out = [f"Section 124.9/124.10: PP-IS {ver} HIGH areas on the backtest (descriptive). {len(rows)} areas on {len(days)} of {nd} days "
           f"({len(days) / nd:.1%}).",
           "trigger: impacts = every cell has PP-I >= .70; CAT tag = HIGH only via the catastrophic-tag route; both = mixed.",
           "cat / s2 / impact = cells with a CATASTROPHIC tag / serious (S2) report / any impact within 2 cells (~100 km) of the area.",
           "WPC = WPC Day 1 08Z max category inside the area, and within 3 cells (~150 km).", "",
           f"{'day':9s} {'cells':>5s} {'lat':>5s} {'lon':>7s} {'PPmax':>5s} {'trigger':8s} {'cat':>4s} {'s2':>4s} {'imp':>4s}  WPC in / near"]
    for r in rows:
        out.append(f"{r['v']:9d} {r['cells']:5d} {r['lat']:5.1f} {r['lon']:7.1f} {r['pmax']:5.2f} {r['trig']:8s} "
                   f"{r['cat']:4d} {r['s2']:4d} {r['rep']:4d}  {r['wmax']} / {r['wzone']}")
    R = rows
    sm = lambda f: sum(1 for r in R if f(r))
    out += ["", f"by trigger: " + ", ".join(f"{t} {sm(lambda r, t=t: r['trig'] == t)}" for t in ("impacts", "CAT tag", "both")),
            f"area < 6 cells: {sm(lambda r: r['cells'] < 6)}; no S2 report nearby: {sm(lambda r: r['s2'] == 0)}; "
            f"CAT-only with < 6 cells and no S2: {sm(lambda r: r['trig'] == 'CAT tag' and r['cells'] < 6 and r['s2'] == 0)}",
            "WPC max inside area: " + ", ".join(f"{k} {sm(lambda r, k=k: r['wmax'] == k)}" for k in N + ["n/a"] if sm(lambda r, k=k: r['wmax'] == k)),
            "WPC max within 150 km: " + ", ".join(f"{k} {sm(lambda r, k=k: r['wzone'] == k)}" for k in N + ["n/a"] if sm(lambda r, k=k: r['wzone'] == k))]
    C.Path(OUTF.format("" if ver == "v3" else "_v4")).write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "v3")
