"""Section 292, second part: what PP v5.4's Moderates rest on, set beside the issued Day 1 outlook (context only), and options to look at with the forecaster. Nothing here changes PP.
    V2A_TAG=2run python -m scripts.s292b_pp_cases moderates | options | areal | ow_areal | people | southwest | maps    -> output/s292b_<name>.txt, output/s292_cases.png"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s124_pp as Q

D, L, WEST, B1 = C.PROCESSED / "s292", Q.L, Q.WEST, np.ones((3, 3))
_z = np.load(D / "days.npz")
V, PP = _z["v"], _z["pp"]
X = {k: _z[k].astype(bool) for k in ("ffw", "flash", "rep", "con", "cat", "s2")}
WARM = np.isin(V // 100 % 100, (6, 7, 8, 9))
SEAS = (("Oct-May", ~WARM), ("Jun-Sep", WARM))
_w = np.load(C.PROCESSED / "wpc_ero_d15.npz")
WP = {int(v): np.where(c > 4, 0, c) for v, d, c in zip(_w["valid"], _w["day"], _w["cat"]) if d == 1}
REG = np.array(json.loads((C.MODELS / "impact_overlay.json").read_text())["cell_region"], object).reshape(L.shape).astype(str)
PNW = (grid.LAT2D >= 41.5) & (grid.LON2D <= -117)
A = {"Pacific NW": PNW & L, "California": (REG == "Pacific") & ~PNW & L, "Rest of West": WEST & ~PNW & (REG != "Pacific"), "Plains": (REG == "PLAINS") & ~WEST,
     "Midwest": (REG == "MDWST") & ~WEST, "Southeast": (REG == "SE") & ~WEST, "Northeast": (REG == "NE") & ~WEST}
YR = len(V) / 365.25
OUT = []


def say(*a):
    print(*a)
    OUT.append(" ".join(str(q) for q in a))


def serious():
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    r = r[r.cause.isin(["flash_rain", "flood_rain"]) & (r.sev == 2)]
    iy = np.rint((r.lat - grid.LATS[0]) / (grid.LATS[1] - grid.LATS[0])).astype(int)
    ix = np.rint((r.lon - grid.LONS[0]) / .5).astype(int)
    ok = (iy >= 0) & (iy < L.shape[0]) & (ix >= 0) & (ix < L.shape[1])
    return dict(tuple(r.assign(iy=iy, ix=ix)[ok].groupby("eroday")))


def places(g, near):
    """Separate places (0.2 degree) with a serious report inside `near`."""
    return set() if g is None else {(round(a * 5), round(o * 5)) for a, o, y, x in zip(g.lat, g.lon, g.iy, g.ix) if near[y, x]}


def moderates():
    days = [i for i, v in enumerate(V) if v < 20261001]                    # a day missing from the archive = nothing issued (all but two of them have no PP Moderate either); October 2026 is incomplete
    yr, none = len(days) / 365.25, np.zeros(L.shape, int)
    say(f"{len(days)} days, {sum(int(V[i]) not in WP for i in days)} of them with nothing issued on Day 1. Days a year with a Moderate or higher (3+ boxes in the area) and boxes a year: PP | issued Day 1 | both")
    for sn, s in SEAS:
        for an, a in A.items():
            p, q = (np.array([(m & a).sum() if s[i] else 0 for i, m in t]) for t in ([(i, PP[i] >= 3) for i in days], [(i, WP.get(int(V[i]), none) >= 3) for i in days]))
            say(f"   {sn} {an:13s} {(p >= 3).sum() / yr:5.1f} ({p.sum() / yr:4.0f}) | {(q >= 3).sum() / yr:5.1f} ({q.sum() / yr:4.0f}) | {((p >= 3) & (q >= 3)).sum() / yr:4.1f}")
    by, rows = serious(), []
    for i in np.flatnonzero((PP >= 3).any((1, 2))):
        lab, n = ndi.label(PP[i] >= 3, B1)
        for j in range(1, n + 1):
            b = lab == j
            if b.sum() < 3:
                continue
            near = ndi.binary_dilation(b, B1)
            k = len(places(by.get(int(V[i])), near))
            kind = "catastrophic tag" if (near & X["cat"][i]).any() else "tags only" if k == 0 else f"{min(k, 3)} place" + ("s+" if k > 2 else "s" if k == 2 else "")
            c = WP.get(int(V[i]))
            rows.append((int(V[i]), "Jun-Sep" if WARM[i] else "Oct-May", max(A, key=lambda q: (b & A[q]).sum()), int(b.sum()), kind, int(c[near].max()) if c is not None else -1))
    d = pd.DataFrame(rows, columns="day season area boxes kind issued".split())
    d["side"] = np.where(d.area.isin(list(A)[:3]), "West", "East")
    say("", "Moderate areas (3+ boxes) by the number of places with a serious report inside or next to them")
    say(pd.crosstab([d.season, d.area], d.kind).to_string())
    say(pd.crosstab(d.side, d.kind, margins=True).to_string())
    k = d[d.issued >= 0]
    say("", "Highest issued Day 1 category touching them (0 none .. 4 High)", "\n" + pd.crosstab([k.side, k.kind], k.issued).to_string())


def options():
    """West only: a Moderate area needs two places with a serious report / one is enough where impacts are dense (p >= .25, the eastern line)."""
    by, R = serious(), np.repeat(PP[:, None], 3, 1)
    for i in np.flatnonzero(((PP == 3) & WEST).any((1, 2))):
        imp, st = (X["ffw"][i] | X["rep"][i]) & L, (X["ffw"][i] | X["flash"][i]) & L
        p = Q.gauss(np.where(WEST & st & ~X["rep"][i], .5, 1.) * imp, 2.5)
        lab, n = ndi.label(PP[i] >= 3, B1)
        for j in range(1, n + 1):
            b = lab == j
            near = ndi.binary_dilation(b, B1)
            if (b & ~WEST).any() or (PP[i][b] >= 4).any() or (near & X["cat"][i]).any() or len(places(by.get(int(V[i])), near)) > 1:
                continue
            R[i, 1][b] = 2
            if p[b].max() < .25:
                R[i, 2][b] = 2
    kd, none = V < 20261001, np.zeros(L.shape, int)
    say("Moderate days a year (3+ boxes) and boxes a year: PP now | two places needed | one place enough where impacts are dense (p >= .25) | issued Day 1")
    for sn, s in SEAS:
        for an in list(A)[:3]:
            t = [((R[:, k] >= 3) & A[an])[s].sum((1, 2)) for k in range(3)] + [np.array([((WP.get(int(v), none) >= 3) & A[an]).sum() for v in V[s & kd]])]
            say(f"   {sn} {an:13s} " + " | ".join(f"{(q >= 3).sum() / y:5.1f} ({q.sum() / y:4.0f})" for q, y in zip(t, (YR, YR, YR, kd.sum() / 365.25))))
    for k, nm in ((1, "two places"), (2, "dense")):
        say(f"   {nm}: {int(((PP >= 3) & (R[:, k] < 3)).any((1, 2)).sum())} days change; western Moderate boxes before and after on known cases:",
            {v: tuple(int((R[int(np.flatnonzero(V == v)[0]), q] >= 3)[WEST].sum()) for q in (0, k)) for v in (20220805, 20221231, 20230110, 20230820, 20241121, 20250717, 20251224, 20260104, 20260711)})


def areal():
    f = np.load(C.PROCESSED / "fa_truth.npz")
    at = {int(v): i for i, v in enumerate(f["dates"])}
    FA, imp = np.array([f["obs"][at[int(v)]] for v in V]).astype(bool) & L, (X["ffw"] | X["rep"]) & L
    say("Areal flood warnings (PP does not read them): boxes, share with no impact in the box, share outside every PP area, boxes per impact box")
    for sn, s in SEAS:
        for an, a in A.items():
            k = FA & a & s[:, None, None]
            say(f"   {sn} {an:13s} {k.sum():5d} {(k & ~imp).sum() / k.sum():4.0%} {(k & (PP == 0)).sum() / k.sum():4.0%} {k.sum() / (imp & a & s[:, None, None]).sum():4.1f}")
    say("", "If an areal flood warning counted like a flash flood warning (West: half weight): days a year with a Slight or higher of 3+ boxes, now -> then (probability line only, no new Moderates)")
    P2 = PP.copy()
    for i in np.flatnonzero(FA.any((1, 2))):
        I = imp[i] | FA[i]
        p = Q.gauss(np.where(WEST & I & ~X["rep"][i], .5, 1.) * I, 2.5)
        P2[i] = np.maximum(PP[i], np.where((p >= .15) & L, 2, 0))
    for sn, s in SEAS:
        say("   " + sn + " " + "; ".join(f"{an} {(((PP >= 2) & a)[s].sum((1, 2)) >= 3).sum() / YR:.1f} -> {(((P2 >= 2) & a)[s].sum((1, 2)) >= 3).sum() / YR:.1f}" for an, a in A.items()))
    n = [int(V[i]) for i in np.flatnonzero(~WARM) if ((P2[i] >= 2) & A["Pacific NW"]).sum() >= 3 and ((PP[i] >= 2) & A["Pacific NW"]).sum() < 3]
    say("   Pacific NW Oct-May days that would gain one:", n)


def ow_areal():
    """The live Oregon / Washington Slight rule (251g) was judged on PP, which has no areal flood warnings: were they out where the rule takes a Slight away? (S251_DIR=s251d)"""
    import datetime as dt
    from scripts import s251_west_coast as S, west_area as WA
    F, G, PR = dict(np.load(WA.FIT)), S._bases(), C.PROCESSED
    z, t, f = np.load(S.D / "package.npz"), np.load(S.D / "truth.npz"), np.load(PR / "fa_truth.npz")
    P, FA = {int(v): c for v, c in zip(t["dates"], t["cat"])}, {int(v): (o > 0) & L for v, o in zip(f["dates"], f["obs"])}
    q, days, miss = {}, {}, 0
    for v, d in sorted(G):
        if d > 3 or not 20251001 <= v <= 20261029 or v // 100 % 100 in (6, 7, 8, 9) or f"MH_{v}_{d}" not in z.files or v not in P:
            continue
        g = z[f"MH_{v}_{d}"].astype(float)
        sl = (g >= .15 - 1e-6) & (g < .40 - 1e-6) & (F["area"].reshape(L.shape) >= 6)
        if not sl.any():
            continue
        s = f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(d - 1):%Y%m%d}"
        f5 = next((p for p in (PR / "sev5_inputs" / f"{s}.npz", S.D / "sev5" / f"{s}.npz") if p.exists()), None)
        fi = PR / "gefs_refcst_ingr" / f"opi_{s}.npz"
        if f5 is None or not fi.exists():
            miss += 1
            continue
        A5, ok = WA.features(d, v, dict(np.load(f5)), dict(np.load(fi)), WA.recent_rain(s, PR / "st4_cell_daily.npz"), F)
        x = WA.ow_slights(g, G[v, d][1], d, A5, ok, F)[0]
        near, fa = ndi.maximum_filter(P[v] >= 2, 3), ndi.maximum_filter(FA[v], 3)
        for nm, b in (("kept", sl & (x >= .15 - 1e-6)), ("cut", sl & (x < .15 - 1e-6))):
            r = q.setdefault(("winter 2025-26" if v < 20260601 else "October 2026", nm), np.zeros(4, int))
            r += (b.sum(), (b & near).sum(), (b & ~near & fa).sum(), (b & ~near & ~fa).sum())
            if nm == "cut" and (b & ~near & fa).any():
                days[v, d] = int((b & ~near & fa).sum())
    say("Oregon / Washington Slight boxes, Days 1-3: boxes | a PP Slight in or next to them | none, but an areal flood warning in or next to them | neither")
    for k, r in sorted(q.items()):
        say("  ", *k, *r)
    say(f"   maps without inputs {miss}; cut boxes with an areal flood warning by valid day and lead:", days)


def people():
    U = np.load(C.PROCESSED / "urban_frac.npz")["u_frac"]
    y = np.load(D / "layers.npz")
    at = {int(v): i for i, v in enumerate(V)}
    li, rain = np.array([at[int(v)] for v in y["v"]]), (y["x"][:, 0] | y["x"][:, 1]).astype(bool)
    say("Boxes where rain passed flash flood guidance or the 5-year amount, by urban share (emptiest to most built up)")
    for nm, a in (("East", L & ~WEST), ("West", L & WEST)):
        b = np.digitize(U, np.quantile(U[a], [.25, .5, .75, .9]))
        for k in range(5):
            r = rain & a & (b == k)
            if r.any():
                f = lambda q: f"{(q & r).sum() / r.sum():.1%}"
                say(f"   {nm} group {k} ({r.sum()} boxes): report {f(X['rep'][li])}, warning {f(X['ffw'][li])}, serious report {f(X['s2'][li])}, PP Slight+ {f(PP[li] >= 2)}, PP Moderate+ {f(PP[li] >= 3)}")
    rows = []
    for i, v in enumerate(V):
        if int(v) in WP:
            a, b = (PP[i] >= 3) & L, (WP[int(v)] >= 3) & L
            if (a | b).any():
                big = a if a.sum() >= b.sum() else b
                rows.append((int(v), int(a.sum()), int(b.sum()), int((a & b).sum()), max(A, key=lambda q: (big & A[q]).sum()), *(int(X[k][i].sum()) for k in ("ffw", "rep", "s2", "con"))))
    d = pd.DataFrame(rows, columns="day PP issued both area warned reports serious considerable".split())
    say("", "PP Moderate, hardly any issued on Day 1", "\n" + d[d.both <= .1 * d.PP].sort_values("PP", ascending=False).head(15).to_string(index=False))
    say("", "Issued Moderate, hardly any in PP", "\n" + d[d.both <= .1 * d.issued].sort_values("issued", ascending=False).head(15).to_string(index=False))


def southwest():
    a = WEST & L & (grid.LAT2D < 41.5) & (grid.LON2D > -117)
    say("Jun-Sep, West east of 117W and south of 41.5N. Days with at least 40 warned boxes: warned, with a considerable tag, serious-report boxes, PP Moderate boxes, issued Day 1 Moderate boxes")
    t = []
    for i in np.flatnonzero(WARM):
        k = [int((X[q][i] & a).sum()) for q in ("ffw", "con", "s2")]
        if k[0] >= 40:
            w = WP.get(int(V[i]))
            t.append((int(V[i]), *k, int(((PP[i] >= 3) & a).sum()), int(((w >= 3) & a).sum()) if w is not None else -1))
    d = pd.DataFrame(t, columns="day warned considerable serious PP issued".split())
    say(f"{len(d)} days; no PP Moderate on {(d.PP == 0).sum()}; {((d.PP == 0) & (d.considerable >= 20)).sum()} of those have 20+ boxes with a considerable tag", "\n" + d.sort_values("warned", ascending=False).to_string(index=False))


def maps():
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    col, by = ["#ffffff", "#8fd694", "#ffe066", "#f07f7f", "#e58af0"], serious()
    days = ((20260711, "one rescue spot in Tucson"), (20250717, "one hiker rescue in SW Utah, several in Ruidoso"), (20220819, "61 boxes warned, one serious report"), (20220913, "46 boxes warned, no serious report"))
    fig, ax = plt.subplots(2, 2, figsize=(11, 9.6), subplot_kw=dict(projection=ccrs.PlateCarree()), dpi=120)
    e = lambda q: np.append(q - .25, q[-1] + .25)
    lat = grid.LATS
    for q, (v, t) in zip(ax.flat, days):
        i = int(np.flatnonzero(V == v)[0])
        q.set_extent((-118.5, -102.5, 30.5, 41.5))
        q.pcolormesh(e(np.asarray(grid.LONS)), np.append(lat - (lat[1] - lat[0]) / 2, lat[-1] + (lat[1] - lat[0]) / 2), np.where(L, PP[i], 0), cmap=ListedColormap(col), vmin=-.5, vmax=4.5)
        q.add_feature(cf.STATES.with_scale("50m"), lw=.6, edgecolor="#555")
        q.add_feature(cf.COASTLINE.with_scale("50m"), lw=.8)
        k = X["ffw"][i] & L
        q.plot(grid.LON2D[k], grid.LAT2D[k], "s", ms=3.2, mfc="#2b5fa8", mec="none")
        if (WP[v] >= 3).any():
            q.contour(grid.LON2D, grid.LAT2D, (WP[v] >= 3).astype(float), [.5], colors="#7a0019", linewidths=2.2)
        g = by.get(v)
        if g is not None:
            q.plot(g.lon, g.lat, "o", ms=7, mfc="black", mec="white", mew=1)
        q.set_title(f"{str(v)[4:6]}/{str(v)[6:]}/{str(v)[:4]}: {t}", fontsize=10, loc="left", fontweight="bold")
    h = [Patch(fc=c, ec="#777", label=n) for c, n in zip(col[1:4], ("PP Marginal", "PP Slight", "PP Moderate"))]
    h += [Line2D([], [], ls="", marker="s", ms=5, mfc="#2b5fa8", mec="none", label="flash flood warning"), Line2D([], [], ls="", marker="o", ms=7, mfc="black", mec="white", label="serious report"),
          Line2D([], [], color="#7a0019", lw=2.2, label="issued Day 1 Moderate")]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, fontsize=10)
    fig.suptitle("Practically perfect in the West: a Moderate follows the rescue report, not the size of the event", fontsize=13, x=.02, ha="left")
    fig.subplots_adjust(left=.02, right=.98, top=.92, bottom=.06, wspace=.04, hspace=.1)
    fig.savefig(C.OUTPUT / "s292_cases.png")


if __name__ == "__main__":
    n = sys.argv[1]
    {"moderates": moderates, "options": options, "areal": areal, "ow_areal": ow_areal, "people": people, "southwest": southwest, "maps": maps}[n]()
    if OUT:
        (C.OUTPUT / f"s292b_{n}.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
