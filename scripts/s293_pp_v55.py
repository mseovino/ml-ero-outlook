"""Section 293: PP v5.5 (VALIDATION.md 293; live since 2026-12-24 through scripts/pp_live.py) beside v5.4 on the archive, valid 2021-09 to 2026-10-13.
    V2A_TAG=2run python -m scripts.s293_pp_v55 build | report | maps | fall <folder> | truth    -> data/processed/s293/{days,fa}.npz, output/s293.txt, output/s293_<name>.png"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, grid
from scripts import pp_west, s124_pp as Q

L, D = Q.L, C.PROCESSED / "s293"
KEYS = ("ffw", "flash", "rep", "con", "cat", "s2")


def _pp(a):
    v, x, pair, fa, arm = a
    ffw, fl, rep, con, cat, s2 = x
    strict = ffw | fl
    return arm, v, Q.pp_v5((strict | rep) & L, strict & L, con & L, cat & L, rep & L, s2 & L, firm=pair if arm == "ABC" else None, areal=fa)[1].astype(np.uint8)


def build():
    from scripts.build_ffw_truth import records
    from scripts.s292b_pp_cases import serious
    D.mkdir(exist_ok=True)
    z = np.load(C.PROCESSED / "s292" / "days.npz")
    V, X, by = z["v"], np.array([z[k].astype(bool) for k in KEYS]).swapaxes(0, 1), serious()
    FA = pp_west.areal((x for x in records(C.RAW / "fa_iem", "FA") if x[0]["POLY_BEG"] >= "20210801"), 20210901, 20261029)
    W = {v: pp_west.wet(v) for v in FA}
    fa = np.array([FA[int(v)] & W[int(v)] if W.get(int(v)) is not None else np.zeros(L.shape, bool) for v in V])
    raw = np.array([FA.get(int(v), np.zeros(L.shape, bool)) for v in V])
    pair = np.zeros_like(fa)
    for i, v in enumerate(V):
        g = by.get(int(v))
        if g is not None:
            pair[i] = pp_west.firm(g.lat.values, g.lon.values, g.remark)
    Q.con_weight()
    with ProcessPoolExecutor(4) as ex:
        R = {(a, v): c for a, v, c in ex.map(_pp, [(int(v), X[i], pair[i], fa[i], a) for a in ("C", "ABC") for i, v in enumerate(V)], chunksize=80)}
    np.savez_compressed(D / "days.npz", v=V, old=z["pp"], C=np.array([R["C", int(v)] for v in V]), new=np.array([R["ABC", int(v)] for v in V]), fa=fa, fa_raw=raw, firm=pair)
    print(len(V), "days; areal boxes", int(raw.sum()), "with rain", int(fa.sum()))


def report():
    from scripts import s292b_pp_cases as S
    from scripts.lsr_serious import why
    z, out = np.load(D / "days.npz"), []
    V, o, n, c, X = z["v"], z["old"], z["new"], z["C"], S.X
    say = lambda *a: (print(*a), out.append(" ".join(str(q) for q in a)))
    say("east of 104W changed boxes:", int(((o != n) & L & ~Q.WEST).sum()))
    say("Days a year with 3+ boxes (boxes a year), v5.4 -> v5.5, issued Day 1 for context")
    for sn, s in S.SEAS:
        for an in list(S.A)[:3]:
            a, r = S.A[an], []
            for k, nm in ((2, "Slight+"), (3, "Moderate+"), (4, "High")):
                f = lambda g: ((g >= k) & a)[s].sum((1, 2))
                r.append(f"{nm} {(f(o) >= 3).sum() / S.YR:.1f} ({f(o).sum() / S.YR:.0f}) -> {(f(n) >= 3).sum() / S.YR:.1f} ({f(n).sum() / S.YR:.0f})")
            w = np.array([((S.WP.get(int(v), np.zeros(L.shape, int)) >= 3) & a).sum() for v in V[s]])
            say(f"   {sn} {an:13s} " + " | ".join(r) + f" | issued Moderate+ {(w >= 3).sum() / S.YR:.1f} ({w.sum() / S.YR:.0f})")
    m = lambda g: ((g >= 3) & Q.WEST).sum((1, 2))
    lost, new = ((o >= 3) & (n < 3) & Q.WEST).sum((1, 2)), ((n >= 3) & (o < 3) & Q.WEST).sum((1, 2))
    say(f"Western Moderate days (any box): {(m(o) > 0).sum()} -> {(m(n) > 0).sum()}; days that lose boxes {(lost > 0).sum()}, days that gain {(new > 0).sum()}")
    by = S.serious()
    say("", "Gains: day, Moderate boxes before, after, warned boxes in the West, issued Day 1 Moderate boxes in the West")
    for i in np.flatnonzero(new):
        say("  ", int(V[i]), int(m(o)[i]), int(m(n)[i]), int((X["ffw"][i] & Q.WEST).sum()), int(((S.WP.get(int(V[i]), np.zeros(L.shape, int)) >= 3) & Q.WEST).sum()))
    say("", "Losses: day, boxes before, after, issued Day 1 Moderate boxes in the West, the reports next to the lost boxes")
    from scipy import ndimage as ndi
    kinds = {}
    for i in np.flatnonzero(lost):
        near = ndi.binary_dilation((o[i] >= 3) & (n[i] < 3) & Q.WEST, np.ones((3, 3)))
        g = by.get(int(V[i]))
        r = [] if g is None else [(why(t), t[:120].replace("\n", " ")) for y, x, t in zip(g.iy, g.ix, g.remark) if near[y, x]]
        k = "homes or evacuation" if any(q in w for w, _ in r for q in ("home", "house", "resid", "busin", "build", "evacu", "struct", "apart")) else "rescue or people only"
        kinds.setdefault(k, []).append(int(V[i]))
        say("  ", int(V[i]), int(m(o)[i]), int(m(n)[i]), int(((S.WP.get(int(V[i]), np.zeros(L.shape, int)) >= 3) & Q.WEST).sum()), "|", k, "|", " || ".join(t for _, t in r[:2]))
    say("", {k: len(v) for k, v in kinds.items()}, "homes or evacuation:", kinds.get("homes or evacuation"))
    a = S.A["Pacific NW"]
    say("", "Pacific Northwest days the areal warnings change: day, warned boxes with rain, boxes Marginal+/Slight+/Moderate+ before -> after, issued Day 1 maximum")
    for i in np.flatnonzero(((c != o) & a).any((1, 2))):
        q = lambda g: "/".join(str(int(((g[i] >= k) & a).sum())) for k in (1, 2, 3))
        w = S.WP.get(int(V[i]))
        say("  ", int(V[i]), int(z["fa"][i].sum()), q(o), "->", q(n), "issued", "none" if w is None else int(w[a].max()))
    (C.OUTPUT / "s293.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def maps():
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scripts import s292b_pp_cases as S
    z, by, col = np.load(D / "days.npz"), S.serious(), ["#ffffff", "#8fd694", "#ffe066", "#f07f7f", "#e58af0"]
    days = ((20260711, "one rescue, Tucson", (-118, -103, 30.5, 41.5)), (20250717, "one rescue Utah, several NM", (-118, -103, 30.5, 41.5)),
            (20220819, "widespread, no rescue", (-118, -103, 30.5, 41.5)), (20220228, "areal warnings, Pacific NW", (-125.5, -115, 41, 49.5)))
    fig, ax = plt.subplots(2, 4, figsize=(14, 7.6), subplot_kw=dict(projection=ccrs.PlateCarree()), dpi=120)
    e, lat = lambda q: np.append(q - .25, q[-1] + .25), grid.LATS
    for j, (v, t, ext) in enumerate(days):
        i = int(np.flatnonzero(z["v"] == v)[0])
        for r, k in enumerate(("old", "new")):
            q = ax[r, j]
            q.set_extent(ext)
            q.pcolormesh(e(np.asarray(grid.LONS)), np.append(lat - (lat[1] - lat[0]) / 2, lat[-1] + (lat[1] - lat[0]) / 2), np.where(L, z[k][i], 0), cmap=ListedColormap(col), vmin=-.5, vmax=4.5)
            q.add_feature(cf.STATES.with_scale("50m"), lw=.6, edgecolor="#555")
            q.add_feature(cf.COASTLINE.with_scale("50m"), lw=.8)
            m, f = S.X["ffw"][i] & L, z["fa"][i]
            q.plot(grid.LON2D[m], grid.LAT2D[m], "s", ms=2.6, mfc="#2b5fa8", mec="none")
            q.plot(grid.LON2D[f], grid.LAT2D[f], "D", ms=3.4, mfc="none", mec="#2b5fa8", mew=1)
            if v in S.WP and (S.WP[v] >= 3).any():
                q.contour(grid.LON2D, grid.LAT2D, (S.WP[v] >= 3).astype(float), [.5], colors="#7a0019", linewidths=2)
            g = by.get(v)
            if g is not None:
                q.plot(g.lon, g.lat, "o", ms=6, mfc="black", mec="white", mew=1, transform=ccrs.PlateCarree())
            q.set_title(f"{str(v)[4:6]}/{str(v)[6:]}/{str(v)[:4]} {'now' if r == 0 else 'new'}" + (f"\n{t}" if r == 0 else ""), fontsize=10, loc="left", fontweight="bold")
    h = [Patch(fc=c, ec="#777", label=n) for c, n in zip(col[1:4], ("Marginal", "Slight", "Moderate"))]
    h += [Line2D([], [], ls="", marker="s", ms=5, mfc="#2b5fa8", mec="none", label="flash flood warning"), Line2D([], [], ls="", marker="D", ms=5, mfc="none", mec="#2b5fa8", label="areal flood warning with rain"),
          Line2D([], [], ls="", marker="o", ms=7, mfc="black", mec="white", label="serious report"), Line2D([], [], color="#7a0019", lw=2, label="issued Day 1 Moderate")]
    fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, fontsize=10)
    fig.suptitle("Practically perfect now (top) and with the three changes (bottom)", fontsize=13, x=.02, ha="left")
    fig.subplots_adjust(left=.02, right=.98, top=.88, bottom=.07, wspace=.04, hspace=.12)
    fig.savefig(C.OUTPUT / "s293_before_after.png")


def fall(folder):
    """data/processed/s293/fall.npz: the days from 2026-10-14 on, from files written by pp_live.build (v5.5)."""
    from pathlib import Path
    R = {int(f.stem): np.load(f) for f in sorted(Path(folder).glob("2*.npz"))}
    assert all(str(z["pp_version"]) == "v5.5" for z in R.values())
    np.savez_compressed(D / "fall.npz", v=np.array(sorted(R)), cat=np.stack([R[v]["cat"] for v in sorted(R)]))
    print("fall:", len(R), "days", min(R), max(R))
    f = C.PROCESSED / "s205" / "fall.npz"     # its PP was older than v5.4 (12/1 had 38 western Moderate boxes, not 50); first copy: backup_pp_v54/fall_s205.npz
    with np.load(f) as z:
        T = {k: z[k] for k in z.files}
    k = [v for v in R if f"PP_{v}" in T]
    T.update({f"PP_{v}": R[v]["cat"] for v in k})
    np.savez_compressed(f, **T)
    print("fall table:", len(k), "PP days replaced")


def truth():
    """Put v5.5 into the truth files of section 251 (s251, s251c, s251d). The v5.4 files are in data/processed/backup_pp_v54."""
    new = pp_west.archive()
    v = np.load(C.PROCESSED / "backup_pp_v54" / "truth_s251d.npz")["dates"]
    new.update({int(k): np.where(c > 4, 0, c).astype(np.uint8) for k, c in Q.pp_backtest([int(k) for k in v if 20250702 <= k <= 20260930]).items()})
    for d in ("s251", "s251c", "s251d"):
        z = np.load(C.PROCESSED / "backup_pp_v54" / f"truth_{d}.npz")
        c, k = z["cat"].copy(), [i for i, v in enumerate(z["dates"]) if int(v) in new]
        for i in k:
            c[i] = new[int(z["dates"][i])]
        np.savez_compressed(C.PROCESSED / d / "truth.npz", dates=z["dates"], cat=c)
        ch = (c != z["cat"]).reshape(len(c), *L.shape)
        print(d, len(k), "of", len(c), "days from v5.5; changed boxes west", int((ch & Q.WEST).sum()), "east", int((ch & ~Q.WEST).sum()))


if __name__ == "__main__":
    {"build": build, "report": report, "maps": maps, "fall": fall, "truth": truth}[sys.argv[1]](*sys.argv[2:])
