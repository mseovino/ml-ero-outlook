"""Section 299: draft PP v5.6 (VALIDATION.md 299): a High needs evidence of its own (s124_pp.high_ok). Not in use until the forecaster has seen the maps.
    V2A_TAG=2run python -m scripts.s299_pp_high build             -> data/processed/s299/high.npz (the archive days that change), output/s299.txt
    V2A_TAG=2run python -m scripts.s299_pp_high fall SITE_MAP     -> every High since 2026-10-14 from the site's map/<run>.json files (folder SITE_MAP), what keeps it
    V2A_TAG=2run python -m scripts.s299_pp_high maps SITE_MAP     -> output/s299_before_after.png"""
import base64
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s124_pp as Q

L, D, K = Q.L, C.PROCESSED / "s299", np.ones((3, 3))
KEYS = ("ffw", "flash", "rep", "con", "cat", "s2")


def _pp(a):
    v, x, firm, fa, spots = a
    ffw, fl, rep, con, cat, s2 = x
    strict = ffw | fl
    return v, spots is not None, Q.pp_v5((strict | rep) & L, strict & L, con & L, cat & L, rep & L, s2 & L, firm=firm, areal=fa, spots=spots)[1].astype(np.uint8)


def points():
    """{valid (int): (lat, lon) of its serious reports} on the archive."""
    from scripts.s292b_pp_cases import serious
    return {int(v): (g.lat.values.astype(float), g.lon.values.astype(float)) for v, g in serious().items()}


def areas(c, spots, cat, con):
    """One line per High area: boxes, centre, serious reports located inside, in or next to it, emergency boxes in or next to it, considerable boxes inside."""
    lab, n = ndi.label(c >= 4, K)
    out, la, lo = [], np.asarray(spots[0], float), np.asarray(spots[1], float)
    s2 = np.zeros(L.shape, int)
    if len(la):
        np.add.at(s2, (np.clip(np.rint((50 - la) / .5).astype(int), 0, L.shape[0] - 1), np.clip(np.rint((lo + 125) / .5).astype(int), 0, L.shape[1] - 1)), 1)
    for j in range(1, n + 1):
        m = lab == j
        d = ndi.binary_dilation(m, K)
        out.append(dict(boxes=int(m.sum()), lat=round(float(grid.LAT2D[m].mean()), 1), lon=round(float(grid.LON2D[m].mean()), 1), serious_in=int(s2[m].sum()),
                        serious_near=int(s2[d].sum()), emergency=int((cat & d).sum()), considerable=int((con & m).sum())))
    return out


def build():
    D.mkdir(exist_ok=True)
    z, y, say = np.load(C.PROCESSED / "s292" / "days.npz"), np.load(C.PROCESSED / "s293" / "days.npz"), []
    p = lambda *a: (print(*a), say.append(" ".join(str(q) for q in a)))
    V, X, firm, fa, old = z["v"], np.array([z[k].astype(bool) for k in KEYS]).swapaxes(0, 1), y["firm"], y["fa"], y["new"]
    assert (V == y["v"]).all()
    Q.con_weight()
    E = (np.zeros(0), np.zeros(0))
    PT = points()
    hi = {int(v) for v, c in zip(V, old) if (c >= 4).any()}
    with ProcessPoolExecutor(4) as ex:
        R = {(v, n): c for v, n, c in ex.map(_pp, [(int(v), X[i], firm[i], fa[i], PT.get(int(v), E) if n else None) for i, v in enumerate(V) for n in ((True, False) if int(v) in hi else (True,))], chunksize=60)}
    p(len(V), "days,", len(hi), "with a High")
    p("rule off = v5.5 on the High days, boxes that differ:", sum(int((R[int(v), False] != old[i]).sum()) for i, v in enumerate(V) if int(v) in hi))
    ch = [i for i, v in enumerate(V) if (R[int(v), True] != old[i]).any()]
    p("days that change:", [int(V[i]) for i in ch], "| all of them had a High:", all(int(V[i]) in hi for i in ch))
    n = lambda c: "/".join(str(int(((c == k) & L).sum())) for k in (1, 2, 3, 4))
    for i in ch:
        new = R[int(V[i]), True]
        p(f"{V[i]}: boxes Marginal/Slight/Moderate/High {n(old[i])} -> {n(new)}")
        for a in areas(old[i], PT.get(int(V[i]), E), X[i][4], X[i][3]):
            p("   v5.5 High area", a)
    p("High areas", sum(len(areas(old[i], PT.get(int(v), E), X[i][4], X[i][3])) for i, v in enumerate(V) if int(v) in hi), "->", sum(len(areas(R[int(v), True], PT.get(int(v), E), X[i][4], X[i][3])) for i, v in enumerate(V) if int(v) in hi))
    np.savez_compressed(D / "high.npz", v=V[ch], cat=np.array([R[int(V[i]), True] for i in ch]))
    (C.OUTPUT / "s299.txt").write_text("\n".join(say) + "\n", encoding="utf-8")


def site_days(folder):
    """{valid (int): dict(cat, strict, rep, con, catg, s2, s2 points, status)} from the site's run files, newest file wins."""
    g = lambda f: (lambda m: (m.__setitem__(tuple(np.array([(int(round((50 - y) / .5)), int(round((x + 125) / .5))) for q in f for x, y in q["geometry"]["coordinates"]]).T), True), m)[1] if f else m)(np.zeros(L.shape, bool))
    out = {}
    for f in sorted(Path(folder).glob("2*.json")):
        for q in json.loads(f.read_text(encoding="utf-8"))["days"].values():
            p = q.get("pp")
            if p:
                pt = np.array(p["s2"], float).reshape(-1, 2)
                out[int(str(q["valid"]).replace("-", ""))] = dict(cat=np.frombuffer(base64.b64decode(p["grid"]), np.uint8).reshape(L.shape), strict=g(p["imp"]), rep=g(p["rep"]), con=g(p["con"]), catg=g(p["cat"]),
                                                                    s2=grid.points_within(pt[:, 1], pt[:, 0]) & L if len(pt) else np.zeros_like(L), pt=pt, status=p["status"])
    return out


def redo(d, new):
    """PP from the evidence stored on the site. East of 104W it is the live map; in the West the site does not keep which serious reports stand by themselves."""
    return _pp((0, (d["strict"], np.zeros_like(L), d["rep"], d["con"] | d["catg"], d["catg"], d["s2"]), np.zeros_like(L), np.zeros_like(L), (d["pt"][:, 1], d["pt"][:, 0]) if new else None))[2]


def fall(folder):
    S, say = site_days(folder), ["", "Since 2026-10-14, from the site"]
    say.append(f"{len(S)} finished days {min(S)} - {max(S)}, {sum((d['cat'] >= 4).any() for d in S.values())} with a High")
    for v, d in sorted(S.items()):
        if (d["cat"] >= 4).any():
            a, b = redo(d, False), redo(d, True)
            lab, n = ndi.label(d["cat"] >= 4, K)
            for j, q in enumerate(areas(d["cat"], (d["pt"][:, 1], d["pt"][:, 0]), d["catg"], d["con"])):
                say.append(f"{v} {d['status']}: {q} -> {'stays' if Q.high_ok(lab == j + 1, d['catg'], d['pt'][:, 1], d['pt'][:, 0]) else 'MODERATE'}")
            e = ~Q.WEST & L
            say.append(f"   rebuilt from the site's evidence, rule off: boxes that differ east {int(((a != d['cat']) & e).sum())}, west {int(((a != d['cat']) & Q.WEST).sum())}; "
                       + "Marginal/Slight/Moderate/High " + "/".join(str(int(((d["cat"] == k) & L).sum())) for k in (1, 2, 3, 4)) + " -> " + "/".join(str(int(((b == k) & L).sum())) for k in (1, 2, 3, 4)))
    print("\n".join(say))
    with open(C.OUTPUT / "s299.txt", "a", encoding="utf-8") as f:
        f.write("\n".join(say) + "\n")


def backtest():
    """The same question for 2025-07-02 to 2026-09-30, where the scoring scripts take PP from s124_pp.pp_backtest (its own report layer)."""
    P, PT, E, say = Q.pp_backtest([int(v) for v in np.load(C.PROCESSED / "s292" / "days.npz")["v"] if 20250702 <= v <= 20260930]), points(), (np.zeros(0), np.zeros(0)), []
    TG, n = Q.tags_v5(), 0
    for v, c in sorted(P.items()):
        lab, k = ndi.label(c >= 4, K)
        n += k
        say += [f"   fails: {v} area {j} of {k}, {int((lab == j).sum())} boxes" for j in range(1, k + 1) if not Q.high_ok(lab == j, TG[v][1] & L, *PT.get(v, E))]
    say = ["", f"pp_backtest, 2025-07-02 to 2026-09-30: {len(P)} days, {n} High areas, {len(say)} fail"] + say
    print("\n".join(say))
    with open(C.OUTPUT / "s299.txt", "a", encoding="utf-8") as f:
        f.write("\n".join(say) + "\n")


def maps(folder):
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    z, y, h, PT, d = np.load(C.PROCESSED / "s292" / "days.npz"), np.load(C.PROCESSED / "s293" / "days.npz"), np.load(D / "high.npz"), points(), site_days(folder)[20261224]
    i = {v: z["v"].tolist().index(v) for v in (20230310, 20240618)}
    new = dict(zip(h["v"].tolist(), h["cat"]))
    cols = [("12/24/2026 (preliminary)", (-80, -66.5, 38.5, 47.5), d["cat"], redo(d, True), d["con"], (d["pt"][:, 1], d["pt"][:, 0]))]
    cols += [(t, e, y["new"][i[v]], new[v], z["con"][i[v]] & L, PT[v]) for v, t, e in ((20230310, "3/10/2023", (-124.5, -116, 33, 39.5)), (20240618, "6/18/2024", (-97.5, -87, 44, 49.6)))]
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 8.6), subplot_kw=dict(projection=ccrs.PlateCarree()), dpi=130)
    e, lat, col = lambda q: np.append(q - .25, q[-1] + .25), np.asarray(grid.LATS), ["#ffffff", "#8fd694", "#ffe066", "#f07f7f", "#d95bea"]
    for j, (t, ext, a, b, con, pt) in enumerate(cols):
        for r, c in enumerate((a, b)):
            q = ax[r, j]
            q.set_extent(ext)
            q.pcolormesh(e(np.asarray(grid.LONS)), np.append(lat - (lat[1] - lat[0]) / 2, lat[-1] + (lat[1] - lat[0]) / 2), np.where(L, c, 0), cmap=ListedColormap(col), vmin=-.5, vmax=4.5)
            q.add_feature(cf.STATES.with_scale("50m"), lw=.7, edgecolor="#555")
            q.add_feature(cf.COASTLINE.with_scale("50m"), lw=.8)
            q.add_feature(cf.BORDERS.with_scale("50m"), lw=.8)
            q.plot(grid.LON2D[con], grid.LAT2D[con], "s", ms=4, mfc="#2b3f8a", mec="none")
            q.plot(pt[1], pt[0], "o", ms=7, mfc="black", mec="white", mew=1)
            q.set_title(("Now: " if r == 0 else "New: ") + t, fontsize=11.5, loc="left", fontweight="bold")
    k = [Patch(fc=c, ec="#777", label=n) for c, n in zip(col[1:], ("Marginal", "Slight", "Moderate", "High"))]
    k += [Line2D([], [], ls="", marker="s", ms=5, mfc="#2b3f8a", mec="none", label="considerable warning"), Line2D([], [], ls="", marker="o", ms=7, mfc="black", mec="white", label="serious report")]
    fig.legend(handles=k, loc="lower center", ncol=6, frameon=False, fontsize=11)
    fig.subplots_adjust(left=.02, right=.98, top=.95, bottom=.07, wspace=.05, hspace=.1)
    fig.savefig(C.OUTPUT / "s299_before_after.png")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
