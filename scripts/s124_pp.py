"""Section 124.2-124.4: practically perfect (PP) impact maps (draft definitions) and a descriptive FFW damage-tag check.
Look-only (VALIDATION.md section 124).
    python -m scripts.s124_pp SITE_DIR   -> output/s124_pp.txt, output/s124_review/*.png + index.html
    python -m scripts.s124_pp review2    -> output/s124_review_v2/s124_review_v2.pdf (round-2 review, PP-IS v2)
    python -m scripts.s124_pp review3    -> output/s124_review_v3/s124_review_v3.pdf (round-3 review, PP-IS v3 + IEM reports)
    python -m scripts.s124_pp review4    -> output/s124_review_v4/s124_review_v4.pdf (locked v4 vs v3, WPC, shadow; legend, 150 dpi)
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S

L = grid.land_mask()
OUTF = C.OUTPUT / "s124_pp.txt"
REV = C.OUTPUT / "s124_review"
NAMES = ["none", "MRGL", "SLGT", "MDT", "HIGH"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def gauss(m, sigma):
    norm = ndi.gaussian_filter(L.astype(float), sigma)
    return np.where(L, ndi.gaussian_filter(np.where(L, m.astype(float), 0.0), sigma) / np.maximum(norm, 1e-6), 0.0)


def pp_maps(I, con, cat):
    """(PP-I probability, PP-I cat, PP-I s1.5 cat, PP-IS cat); cats 0..4 on land."""
    I, tg, ca = I & L, (con | cat) & L, cat & L
    p = gauss(I, 2.5)
    ci = S.cat_of(p)
    c15 = S.cat_of(gauss(I, 1.5))
    cs = ci.copy()
    cs = np.where(gauss(tg, 2.5) >= 0.15, np.maximum(cs, 3), cs)
    near = ndi.binary_dilation(ca, structure=np.ones((3, 3))) & L
    cs = np.where(near, np.maximum(cs, 3), cs)
    cs = np.where((p >= 0.70) | (near & (p >= 0.40)), 4, cs)
    for c in (ci, c15, cs):
        c[~L] = 0
    return p, ci, c15, cs


def pp_v2(I, con, cat):
    """PP-IS v2 (forecaster review round 1, 2026-11-30; VALIDATION 124.5): (PP-I probability, category 0..4)."""
    return _pp_core(I, con | cat, cat)


def reports():
    """{ERO day: (rain-driven report cells, S2 report cells)} from the IEM LSR build (124.7), within 40 km."""
    z = np.load(C.PROCESSED / "iem_lsr_cells.npz")
    return {int(v): (a.astype(bool), b.astype(bool)) for v, a, b in zip(z["dates"], z["rain_driven"], z["s2"])}


def pp_v3(I, con, cat, rep, s2):
    """PP-IS v3 (round 3, 2026-11-30; VALIDATION 124.8): impacts = FFW/UFVS truth | IEM rain-driven reports;
    severity evidence = damage tags | S2 reports; HIGH evidence stays CATASTROPHIC tags."""
    return _pp_core(I | rep, con | cat | s2, cat)


def pp_v4(I, con, cat, rep, s2):
    """PP-IS v4 (forecaster 2026-11-30; VALIDATION 124.10): v3, but the CATASTROPHIC-tag HIGH route needs >= 3 CAT-tag
    cells within 2 cells of the HIGH area, and every HIGH area needs >= 3 cells (no PP-I >= .70 exemption)."""
    return _pp_core(I | rep, con | cat | s2, cat, v4=True)


# ---------------------------------------------------------------- PP-IS v5 (forecaster review, 2026-12-01; VALIDATION 128)
WEST = (grid.LON2D <= -104) & L
TIMING = C.PROCESSED / "ffw_timing_lost.npz"
TRUTH_V5 = C.PROCESSED / "s114_truth_v5.npz"
_WCON = []
WCON_FILE = C.ROOT / "models" / "pp_v5_con_weight.npz"   # written by `python -m scripts.s124_pp wcon` (VALIDATION 128)


def con_weight():
    """CONSIDERABLE counts only where it is selective: weight = clip((0.70 - habit) / 0.40, 0, 1), habit = share of
    FFW-covered cell-days carrying CONSIDERABLE (all tag-era days), both counts smoothed sigma 2 cells."""
    if not _WCON and WCON_FILE.exists():   # precomputed copy (static bundle; the cloud has no tag / FFW archive)
        _WCON.append(np.load(WCON_FILE)["wcon"].astype(float))
    if not _WCON:
        F, TZ = np.load(C.PROCESSED / "ffw_truth.npz"), np.load(C.PROCESSED / "ffw_tags.npz")
        ti = {int(v): i for i, v in enumerate(TZ["dates"])}
        k = [i for i, v in enumerate(F["dates"]) if int(v) in ti]
        obs = F["obs"][k].astype(float).sum(0)
        con_n = TZ["con"][[ti[int(F["dates"][i])] for i in k]].astype(float).sum(0)
        habit = np.where(obs > 0, ndi.gaussian_filter(con_n, 2) / np.maximum(ndi.gaussian_filter(obs, 2), 1e-6), 0)
        _WCON.append(np.clip((0.70 - habit) / 0.40, 0, 1))
    return _WCON[0]


def build_timing(d0=20250702, d1=20261004, out=None):
    """Majority-of-duration warning timing: a warning counts only for the ERO day (12Z-12Z) holding the largest part of
    its duration. Saves, per ERO day, the FFW cells that only came from warnings counted on another day."""
    from collections import defaultdict
    from shapely import STRtree, box
    from shapely.geometry import shape
    from shapely.validation import make_valid
    from scripts.build_ffw_truth import records
    t = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M")
    tree = STRtree([box(lo - .25, la - .25, lo + .25, la + .25) for la, lo in zip(grid.LAT2D.ravel(), grid.LON2D.ravel())])
    cur, maj = defaultdict(set), defaultdict(set)
    for rec, shp in records():
        try:
            b, e = t(rec["POLY_BEG"]), t(rec["POLY_END"])
        except Exception:
            continue
        d, ov = (b - dt.timedelta(hours=12)).date(), {}
        while dt.datetime.combine(d, dt.time(12)) < e:
            w0 = dt.datetime.combine(d, dt.time(12))
            h = (min(e, w0 + dt.timedelta(days=1)) - max(b, w0)).total_seconds() / 3600
            if h > 0:
                ov[int(f"{d:%Y%m%d}")] = h
            d += dt.timedelta(days=1)
        if not any(d0 <= k <= d1 for k in ov):
            continue
        try:
            cells = set(tree.query(make_valid(shape(shp.__geo_interface__)), predicate="intersects").tolist())
        except Exception:
            continue
        best = max(ov, key=ov.get)
        for k in ov:
            cur[k] |= cells
        maj[best] |= cells
    ks = sorted(k for k in cur if d0 <= k <= d1)
    lost = np.array([np.isin(np.arange(grid.NY * grid.NX), sorted(cur[k] - maj[k])).reshape(grid.NY, grid.NX) for k in ks])
    np.savez_compressed(out or TIMING, dates=np.array(ks), lost=lost)
    print(f"timing: {int(lost.sum())} of {sum(len(cur[k]) for k in ks)} FFW cell-days move off their day", flush=True)


_OOS_LOST = {}   # out-of-sample days, filled by products_oos under v5


def timing_lost():
    z = np.load(TIMING)
    return {**{int(v): a.astype(bool) for v, a in zip(z["dates"], z["lost"])}, **_OOS_LOST}


def truth_v5():
    """Section 114 truth rebuilt with majority-of-duration warning timing; builds on first use."""
    if not TIMING.exists():
        build_timing()
    if not TRUTH_V5.exists():
        S.build_truth(TRUTH_V5, timing_lost())
    return S.load_truth(TRUTH_V5)


def tags_v5():
    """Damage tags on the same timing: a tag cell is dropped where its FFW cell moved to another day."""
    LO = timing_lost()
    return {v: (a & ~LO.get(v, False), b & ~LO.get(v, False)) for v, (a, b) in tags().items()}


MRGL_HALO = (3.0, 0.05)   # v5.2 (VALIDATION 151): MRGL halo sigma 3 (v5 / v5.1: (4.0, 0.05))
WEST_FULL = True   # v5.2 (VALIDATION 151): West HIGH density on unweighted impacts (v5 / v5.1: False)
HIGH_SEV = 0.15   # v5.1 (VALIDATION 149); None reproduces the locked v5 (128)


def high_ok(m, ca, lat, lon):
    """v5.6 (VALIDATION 299): does the HIGH area m have evidence of its own? A CATASTROPHIC tag in it or in a box next to it, or a serious report located inside it,
    or serious reports from three places at least 10 km apart in it or in the boxes next to it."""
    d = ndi.binary_dilation(m, np.ones((3, 3)))
    if (ca & d).any():
        return True
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if not len(lat):
        return False
    iy = np.clip(np.rint((lat - grid.LATS[0]) / (grid.LATS[1] - grid.LATS[0])).astype(int), 0, L.shape[0] - 1)
    ix = np.clip(np.rint((lon - grid.LONS[0]) / .5).astype(int), 0, L.shape[1] - 1)
    if m[iy, ix].any():
        return True
    x, k = grid.to_xyz(lat, lon) * 6371.0, []
    for i in np.flatnonzero(d[iy, ix]):
        if all(np.linalg.norm(x[i] - x[j]) >= 10 for j in k):
            k.append(i)
    return len(k) >= 3


def pp_v5(I, Istrict, con, cat, rep, s2, west=WEST, wcon=None, high_sev="default", west_full="default", firm=None, areal=None, spots=None):
    """PP-IS v5 (forecaster review 2026-12-01; VALIDATION 128). Inputs on majority-of-duration timing (truth_v5, tags_v5).
    v4 plus: (1) CONSIDERABLE weighted by con_weight(); (2) West of 104W warning-only impact cells count half;
    (3) West: MDT only within 1 cell of a serious report or CATASTROPHIC tag, and always there when PP-I >= .15;
    (4) East: MDT needs severity evidence (>= .5) within 2 cells and an impact within 1 cell (dense warnings alone = SLGT).
    v5.1 (forecaster call on 2026-12-06, VALIDATION 149): a HIGH cluster reached by impact density alone (fewer than 3
    CATASTROPHIC tags within 2 cells) also needs the smoothed severity field (same gauss(sev, 2.5) as the MDT route) to
    reach HIGH_SEV = .15 somewhere in the cluster; otherwise those cells are MDT. HIGH_SEV = None is v5.
    v5.2 (forecaster decisions 2026-12-09, VALIDATION 151): MRGL halo gauss(I, 3.0) >= .05 (was sigma 4.0); West HIGH
    density uses unweighted impacts (warning-only cells at full weight, HIGH check only; MRGL-MDT keep the half weight).
    MRGL_HALO = (4.0, .05), WEST_FULL = False, HIGH_SEV = None reproduce v5.
    v5.5 (forecaster decisions 2026-12-24, VALIDATION 293; on only when `firm` is given = boxes of serious reports that stand by themselves: another one at a
    different spot 1.5-40 km away, or several rescues / homes / an evacuation in one report): in the West any other serious report
    anchors a MDT only with p >= .25 in or next to its box; a MDT also where 60% of the boxes around are warned or have a flash flood report
    (gauss of Istrict, unweighted). areal = Pacific Northwest boxes under a rain-caused areal flood warning: counted like a warning, but
    not for that last rule.
    v5.6 (VALIDATION 299; only when `spots` = (lat, lon) of the serious reports is given): a HIGH cluster stays only if high_ok(); otherwise all of it is a MDT.
    Istrict = FFW | UFVS Z[2]; I adds rain-confirmed LSRREG reports."""
    wcon = con_weight() if wcon is None else wcon
    hs = HIGH_SEV if high_sev == "default" else high_sev
    wf = WEST_FULL if west_full == "default" else west_full
    own = Istrict & L
    if areal is not None:
        I, Istrict = I | areal, Istrict | areal
    Iall = (I | rep) & L
    sev = np.maximum((con & L) * wcon, ((s2 | cat) & L).astype(float))
    wI = np.where(west & Istrict & ~rep, 0.5, 1.0) * Iall
    ca = cat & L
    p = gauss(wI, 2.5)
    c = S.cat_of(p)
    if MRGL_HALO is not None:   # MRGL halo (v5.2: sigma 3.0, >= .05)
        c = np.where((gauss(Iall, MRGL_HALO[0]) >= MRGL_HALO[1]) & (c == 0), 1, c)
    c = np.where((gauss(sev, 2.5) >= 0.15) & (p >= 0.25), np.maximum(c, 3), c)
    c = np.where(ndi.binary_dilation(ca, np.ones((3, 3))) & L, np.maximum(c, 3), c)
    pH = np.where(west, gauss(Iall.astype(float), 2.5), p) if wf else p   # v5.2: West HIGH density unweighted
    h = ((pH >= 0.70) | (ndi.binary_dilation(ca, np.ones((3, 3)), iterations=2) & (p >= 0.40))) & L
    lab, n = ndi.label(h, np.ones((3, 3)))
    gs, dem = gauss(sev, 2.5), np.zeros_like(h)
    for j in range(1, n + 1):
        m = lab == j
        if (ca & ndi.binary_dilation(m, np.ones((3, 3)), iterations=2) & L).sum() < 3:
            h[m & (pH < 0.70)] = False
            if hs is not None and gs[m].max() < hs:   # v5.1: density-only HIGH needs severity, else MDT
                dem |= m & (p >= 0.70)
                h[m] = False
    lab, n = ndi.label(h, np.ones((3, 3)))
    for j in range(1, n + 1):
        if (lab == j).sum() < 3:
            h[lab == j] = False
        elif spots is not None and not high_ok(lab == j, ca, *spots):
            dem |= lab == j   # v5.6: dense considerable warnings alone are a MDT
            h[lab == j] = False
    c = np.minimum(c, 3)
    solid = s2 if firm is None else s2 & (firm | (ndi.maximum_filter(np.where(L, p, 0), 3) >= 0.25))   # v5.5: a lone serious report needs something else
    anchor = ndi.binary_dilation((solid | cat) & L, np.ones((3, 3)))
    if firm is not None:   # v5.5: very widespread
        wide = west & L & (gauss(own.astype(float), 2.5) >= 0.60)
        anchor |= wide
        c = np.where(wide, np.maximum(c, 3), c)
    c = np.where(west & (c == 3) & ~anchor, 2, c)
    c = np.where(west & anchor & L & (p >= 0.15), np.maximum(c, 3), c)
    ev = ndi.binary_dilation(sev >= 0.5, np.ones((3, 3)), iterations=2)
    im = ndi.binary_dilation(Iall, np.ones((3, 3)))
    c = np.where(~west & (c == 3) & ~(ev & im), 2, c)
    c = np.where(dem, np.maximum(c, 3), c)   # v5.1: a demoted density HIGH stays at least MDT
    c = np.where(h, 4, c)
    c[~L] = 0
    return p, nest(c)


PPV = "v4" if __import__("os").environ.get("PP_VERSION", "v5") == "v4" else "v5"   # section 128: v5 default; PP_VERSION=v4 reproduces 125-127


FLASH_SRC = "iem"   # v5.3 (2026-12-09): warning-level impacts = FFW | rain-driven IEM flash-flood LSRs (v5-ext source,
#                     section 137) instead of the UFVS LSRFLASH layer, which WPC serves as a copy of the USGS gauge layer.
#                     "ufvs" reproduces v5.2.


# v5.4 (2026-12-24, VALIDATION 250b): serious reports (s2) come from scripts/lsr_serious.py instead of a bare keyword search.
# v5.5 (2026-12-24, VALIDATION 293): western rules in pp_v5, evidence from scripts/pp_west.py. PP_TRUTH=v54 gives v5.4 in the scoring scripts.
# v5.6 (2026-12-27, VALIDATION 299): a HIGH needs an emergency or serious reports of its own (high_ok). PP_TRUTH=v55 gives v5.5.


def iem_flash():
    """{ERO day: rain-driven IEM flash-flood LSR cells (within 40 km)} from the 124.7 build."""
    import pandas as pd
    df = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    fl = df[df.cause == "flash_rain"]
    return {int(d): grid.points_within(g.lat.values.astype(float), g.lon.values.astype(float)) for d, g in fl.groupby("eroday")}


def v53_inputs(v, I, Istrict, ffw, flash):
    """(I, I-strict) on v5.3 sources: the UFVS LSRFLASH cells are replaced by IEM flash-flood LSR cells. ffw: the day's
    FFW cells on the same timing. Report-only cells (I without I-strict, rain-checked LSRREG) are kept."""
    strict = (ffw | flash.get(v, np.zeros_like(L))) & L
    return (strict | (I & ~Istrict)) & L, strict


def pp_backtest(vs, flash_src=None):
    """{valid date: nested PP category grid} for backtest dates vs, on the PP version chosen by PP_VERSION (default v4)."""
    z0, RP, out = np.zeros_like(L), reports(), {}
    dates, T, _ = truth_v5() if PPV == "v5" else S.load_truth()
    TG = tags_v5() if PPV == "v5" else tags()
    di = {v: i for i, v in enumerate(dates)}
    src = flash_src or FLASH_SRC
    if PPV == "v5" and src == "iem":
        FL_, F = iem_flash(), np.load(C.PROCESSED / "ffw_truth.npz")
        fi, LO = {int(v): i for i, v in enumerate(F["dates"])}, timing_lost()
    W5 = {}
    if PPV == "v5" and src == "iem" and flash_src is None:   # v5.5 (2026-12-24, VALIDATION 293): evidence for the western rules; PP_TRUTH=v54 gives v5.4
        from scripts.pp_west import evidence
        W5 = evidence()
    for v in vs:
        if v in TG and v in di:
            con, cat = TG[v]
            rep, s2 = RP.get(v, (z0, z0))
            I = T["I"][di[v]].astype(bool) & L
            Is = T["I-strict"][di[v]].astype(bool) & L
            if PPV == "v5" and src == "iem":
                ffw = (F["obs"][fi[v]].astype(bool) & ~LO.get(v, z0)) if v in fi else z0
                I, Is = v53_inputs(v, I, Is, ffw, FL_)
            out[v] = (pp_v5(I, Is, con, cat, rep, s2, **W5.get(int(v), {})) if PPV == "v5" else pp_v4(I, con, cat, rep, s2))[1]
    return out


def pp_oos(I, con, cat, rep, s2):
    """Out-of-sample PP (live truth: FFW | LSRFLASH | LSRREG, any-overlap timing, no strict split)."""
    return pp_v5(I, I, con, cat, rep, s2) if PPV == "v5" else pp_v4(I, con, cat, rep, s2)


def ppv(s):
    return s.replace("PP-IS v4 (locked, 124.11)", "PP-IS v5 (locked, 128)").replace("PP-IS v4", f"PP-IS {PPV}").replace("PP v4", f"PP {PPV}") if PPV == "v5" else s


def _pp_core(I, sev, cat, v4=False):
    I, tg, ca = I & L, sev & L, cat & L
    p = gauss(I, 2.5)
    c = S.cat_of(p)
    c = np.where((gauss(I, 4.0) >= 0.05) & (c == 0), 1, c)                      # wider MRGL halo (~200 km)
    c = np.where((gauss(tg, 2.5) >= 0.15) & (p >= 0.25), np.maximum(c, 3), c)   # tag-density MDT only on upper-SLGT impacts
    c = np.where(ndi.binary_dilation(ca, structure=np.ones((3, 3))) & L, np.maximum(c, 3), c)
    h = (p >= 0.70) | (ndi.binary_dilation(ca, structure=np.ones((3, 3)), iterations=2) & L & (p >= 0.40))
    if v4:                                                                       # count land cells only; CAT route needs >= 3 CAT cells nearby
        h &= L
        lab, n = ndi.label(h, structure=np.ones((3, 3)))
        for k in range(1, n + 1):
            m = lab == k
            near = ndi.binary_dilation(m, structure=np.ones((3, 3)), iterations=2) & L
            if (ca & near).sum() < 3:
                h[m & (p < 0.70)] = False
    lab, n = ndi.label(h, structure=np.ones((3, 3)))
    for k in range(1, n + 1):                                                    # no HIGH area under 3 cells unless PP-I >= .70
        if (lab == k).sum() < 3 and (v4 or p[lab == k].max() < 0.70):
            h[lab == k] = False
    if v4:                                                                       # HIGH only through the rule above
        c = np.minimum(c, 3)
    c = np.where(h, 4, c)
    c[~L] = 0
    return p, nest(c)


def nest(c):
    """Nested categories, as an issued ERO (124.6): every land cell next to (8-neighbour) a category-k cell is at
    least k-1, applied from HIGH down, so no area skips a category at its edge."""
    c = c.copy()
    for k in (4, 3, 2):
        ring = ndi.binary_dilation(c >= k, structure=np.ones((3, 3))) & L
        c = np.where(ring, np.maximum(c, k - 1), c)
    c[~L] = 0
    return c


def review2(P, Y_of, TG, days, v3=False, v4=False):
    """Round-2 review set: same days, PP-IS v2 (nested) vs PP-I impacts only vs WPC vs shadow, drawn as 0.5-deg cell blocks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from PIL import Image, ImageDraw
    v3 = v3 or v4
    from ero import plot
    out = C.OUTPUT / ("s124_review_v4" if v4 else "s124_review_v3" if v3 else "s124_review_v2")
    out.mkdir(parents=True, exist_ok=True)
    pdfw = PdfPages(out / f"{out.name}.pdf") if v4 else None
    RP = reports() if v3 else {}
    if v3:
        import pandas as pd
        dfr = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
        dfr = dfr[dfr.cause.isin(["flash_rain", "flood_rain"]) & (dfr.sev == 2)]
    out.mkdir(parents=True, exist_ok=True)
    cmap = ListedColormap(["#ffffff00", "#8fd18f", "#f2e35e", "#e5534b", "#e043d1"])
    dl = 0.25
    ex = np.r_[grid.LONS - dl, grid.LONS[-1] + dl], np.r_[grid.LATS - dl, grid.LATS[-1] + dl]
    pages = []
    for grp, vv in days:
        for v in vv:
            con, cat = TG[v]
            I = Y_of(v) & L
            if v3:
                z0 = np.zeros_like(L)
                rep, s2 = RP.get(v, (z0, z0))
                if v4:
                    _, c2 = pp_v4(I, con, cat, rep, s2)
                    _, c1 = pp_v3(I, con, cat, rep, s2)
                else:
                    _, c2 = pp_v3(I, con, cat, rep, s2)
                    _, c1 = pp_v2(I, con, cat)
                I = (I | rep) & L
                s2pts = dfr[dfr.eroday == v]
            else:
                _, c2 = pp_v2(I, con, cat)
                c1 = nest(S.cat_of(gauss(I, 2.5)))  # impacts only (PP-I, nested), to show what the severity floors add
                c1[~L] = 0
            w = P["WPC"].get((v, 1))
            sh = P["shadow"].get((v, 1))
            panels = [("PP-IS v4 (locked truth)", c2), ("PP-IS v3 (previous draft)", c1)] if v4 else [("PP-IS v3 (draft: + IEM reports)", c2), ("PP-IS v2 (previous draft)", c1)] if v3 else [("PP-IS v2 (draft)", c2), ("PP-I impacts only (no severity floors)", c1)]
            panels += [
                      ("WPC Day 1 (08Z)", w.astype(int) if w is not None else None),
                      ("Shadow v3.3 Day 1", catgrid(sh) if sh is not None else None)]
            fig, axs = plt.subplots(2, 2, figsize=(15, 9.5), subplot_kw=dict(projection=plot.PC))
            for ax, (t, c) in zip(axs.ravel(), panels):
                plot._base(ax, f"{t} - valid {v}")
                if c is None:
                    ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, ha="center")
                    continue
                ax.pcolormesh(ex[0], ex[1], np.ma.masked_where((c == 0) | ~L, c), cmap=cmap, vmin=-0.5, vmax=4.5,
                              transform=plot.PC, alpha=0.85, edgecolors="none")
                iy, ix = np.where(I)
                ax.scatter(grid.LONS[ix], grid.LATS[iy], s=4, c="k", transform=plot.PC, zorder=5)
                iy, ix = np.where(con & ~cat & L)
                ax.scatter(grid.LONS[ix], grid.LATS[iy], s=22, marker="s", facecolors="none", edgecolors="#d96f00",
                           linewidths=0.9, transform=plot.PC, zorder=6)
                iy, ix = np.where(cat & L)
                ax.scatter(grid.LONS[ix], grid.LATS[iy], s=40, marker="x", c="k", linewidths=1.3, transform=plot.PC, zorder=7)
                if v3 and len(s2pts):
                    ax.scatter(s2pts.lon.values, s2pts.lat.values, s=30, marker="^", c="#1f5fd1", edgecolors="w", linewidths=0.4,
                               transform=plot.PC, zorder=8)
            n2 = np.bincount(c2[L], minlength=5)
            nw = np.bincount(w[L].astype(int), minlength=5) if w is not None else np.zeros(5, int)
            if v4:
                hd = [Patch(color=cmap(i), label=n) for i, n in ((1, "Marginal"), (2, "Slight"), (3, "Moderate"), (4, "High"))]
                hd += [Line2D([], [], ls="", marker="o", ms=3, c="k", label="Impact cell (FFW/UFVS or rain-driven report)"),
                       Line2D([], [], ls="", marker="s", ms=7, mfc="none", mec="#d96f00", mew=1, label="CONSIDERABLE tag"),
                       Line2D([], [], ls="", marker="x", ms=7, c="k", mew=1.3, label="CATASTROPHIC tag"),
                       Line2D([], [], ls="", marker="^", ms=7, c="#1f5fd1", mec="w", label="Serious report (rescue, homes, injury/death)")]
                fig.legend(handles=hd, loc="lower center", ncol=8, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
                fig.suptitle(f"{grp} - valid {v}:  {int(I.sum())} impact cells, {int((con & L).sum())} CONSIDERABLE, {int((cat & L).sum())} CATASTROPHIC.  "
                             f"Cells MRGL/SLGT/MDT/HIGH: v4 {n2[1]}/{n2[2]}/{n2[3]}/{n2[4]}, WPC {nw[1]}/{nw[2]}/{nw[3]}/{nw[4]}", fontsize=11)
                fig.tight_layout(rect=(0, 0.04, 1, 0.97))
                fig.savefig(out / f"{v}.png", dpi=150)
                pdfw.savefig(fig)
                plt.close(fig)
                continue
            fig.tight_layout()
            fig.savefig(out / f"{v}.png", dpi=70)
            plt.close(fig)
            cap = (f"{grp} - {v}: {int(I.sum())} impact cells, {int((con & L).sum())} CONSIDERABLE, {int((cat & L).sum())} CATASTROPHIC; "
                   f"cells MRGL/SLGT/MDT/HIGH  {'v3' if v3 else 'v2'} {n2[1]}/{n2[2]}/{n2[3]}/{n2[4]}  WPC {nw[1]}/{nw[2]}/{nw[3]}/{nw[4]}")
            im = Image.open(out / f"{v}.png").convert("RGB")
            pg = Image.new("RGB", (im.width, im.height + 40), "white")
            pg.paste(im, (0, 40))
            ImageDraw.Draw(pg).text((10, 12), cap, fill="black")
            pages.append(pg)
    if v4:
        pdfw.close()
        print(f"wrote {out / (out.name + '.pdf')}")
        return
    pdf = out / f"{out.name}.pdf"
    pages[0].save(pdf, save_all=True, append_images=pages[1:])
    print(f"wrote {pdf} ({len(pages)} pages)")


def tags():
    z = np.load(C.PROCESSED / "ffw_tags.npz")
    return {int(v): (a.astype(bool), b.astype(bool)) for v, a, b in zip(z["dates"], z["con"], z["cat"])}


def products_backtest():
    from scripts.s115_overlay import rows as srows, to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s115l_rules import chain
    dates, T, _ = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    R = srows(ML, dates, T, S.regions())
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = {k: a for k, a in to_grids(R, zc["p"], ML).items() if k[1] <= 3}
    AI, SV = aifs_grids(list(GC)), sev_grids()
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    G = {k: chain(a, ML[k], AI.get(k), SV.get(k), k[1], model, "K2", False) for k, a in GC.items()}
    di = {v: i for i, v in enumerate(dates)}
    return dates, (lambda v: T["I"][di[v]].astype(bool)), {"WPC": W, "first_guess": ML, "shadow": G}


def products_oos(site):
    from scripts.s115l_truth import truth as truth_oos
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
    P = {"WPC": {}, "first_guess": {}, "shadow": {}}
    for s in sorted(r["init"] for r in json.loads((site / "inits.json").read_text())["runs"]):
        rec = json.loads((site / f"{s}.json").read_text())
        for d, dd in rec["days"].items():
            d = int(d)
            if d > 3:
                continue
            v = int(f"{dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=d - 1):%Y%m%d}")
            if "fg_imp" in dd.get("fields", {}):
                P["shadow"][(v, d)] = prob(dd["fields"]["fg_imp"])
            if isinstance(dd.get("fg"), dict):
                P["first_guess"][(v, d)] = prob(dd["fg"])
            w = dd.get("wpc", {}).get("08Z")
            if w:
                P["WPC"][(v, d)] = dec(w["grid"]).astype(np.uint8)
    od, Y = [], {}
    vs = [dt.date(2026, 10, 14) + dt.timedelta(days=k) for k in range(60)]
    MJ = {}
    if PPV == "v5":                                                     # section 128: majority-of-duration timing
        from scripts.live_twotruth import ffw_majority
        MJ = ffw_majority([v for v in vs if (C.PROCESSED / "ffw_live" / f"{v:%Y%m%d}.npz").exists()])
        for v, (a, m) in MJ.items():
            _OOS_LOST[int(f"{v:%Y%m%d}")] = a & ~m
    for v in vs:
        y, tag = truth_oos(v, MJ[v][1] if v in MJ else None)
        if y is not None and tag.startswith("final"):
            od.append(int(f"{v:%Y%m%d}"))
            Y[od[-1]] = y.astype(bool)
    return od, Y.get, P


def catgrid(a):
    if a.dtype.kind == "f":
        c = S.cat_of(np.nan_to_num(a, nan=0.0))
        c[~np.isfinite(a)] = 0
        return c
    return a.astype(int)


def analyse(label, dates, Y_of, P, TG):
    log(f"\n=================== {label} ===================")
    rows = [v for v in dates if Y_of(v) is not None and v in TG]
    log(f"valid days with truth and tags: {len(rows)} ({rows[0]}..{rows[-1]})")
    PPS = {}
    # 124.2 PP climatology
    cnt = {k: np.zeros(5) for k in ("PP-I", "PP-I s1.5", "PP-IS")}
    days = {k: np.zeros(5) for k in ("PP-I", "PP-I s1.5", "PP-IS", "WPC D1")}
    inside = {k: np.zeros((5, 2)) for k in ("PP-I", "PP-I s1.5", "PP-IS")}
    for v in rows:
        con, cat = TG[v]
        I = Y_of(v) & L
        p, ci, c15, cs = pp_maps(I, con, cat)
        PPS[v] = (p, ci, c15, cs, I, con & L, cat & L)
        for k, c in (("PP-I", ci), ("PP-I s1.5", c15), ("PP-IS", cs)):
            for j in range(1, 5):
                m = (c == j) & L
                cnt[k][j] += m.sum()
                inside[k][j] += (I[m].sum(), m.sum())
                days[k][j] += bool((c >= j).any())
        w = P["WPC"].get((v, 1))
        if w is not None:
            for j in range(1, 5):
                days["WPC D1"][j] += bool((w[L] >= j).any())
    nw = sum(1 for v in rows if (v, 1) in P["WPC"])
    log("124.2 PP climatology: share of days with category >= X anywhere (MRGL / SLGT / MDT / HIGH), mean cells per day at X")
    for k in days:
        n = nw if k == "WPC D1" else len(rows)
        log(f"  {k:10s}: days >= " + " / ".join(f"{days[k][j] / n:.0%}" for j in range(1, 5))
            + ("" if k == "WPC D1" else "; cells/day " + " / ".join(f"{cnt[k][j] / n:.1f}" for j in range(1, 5))))
    log("  impact frequency inside each PP category (MRGL / SLGT / MDT / HIGH):")
    for k in inside:
        log(f"  {k:10s}: " + " / ".join(f"{inside[k][j, 0] / max(inside[k][j, 1], 1):.2f}" for j in range(1, 5)))
    # 124.3 (a) area verification
    log("124.3 (a) area verification, Days 1-3 pooled: per product x category, cells; share I / CON|CAT / CAT")
    for name, G in P.items():
        acc = np.zeros((5, 4))
        for (v, d), a in G.items():
            if d > 3 or v not in PPS:
                continue
            c = catgrid(a)
            _, _, _, _, I, con, cat = PPS[v]
            for j in range(1, 5):
                m = (c == j) & L
                acc[j] += (m.sum(), I[m].sum(), (con | cat)[m].sum(), cat[m].sum())
        log(f"  {name:12s}: " + "; ".join(f"{NAMES[j]} n {int(acc[j, 0])} I {acc[j, 1] / max(acc[j, 0], 1):.2f} "
                                         f"tag {acc[j, 2] / max(acc[j, 0], 1):.3f} CAT {acc[j, 3] / max(acc[j, 0], 1):.4f}"
                                         for j in range(1, 5) if acc[j, 0]))
    # 124.3 (b) events
    log("124.3 (b) tagged clusters (CON|CAT, 8-connected) and CAT events: share whose highest product category on the cluster is SLGT+ / MDT+ / HIGH")
    ev = []
    for v in rows:
        _, _, _, _, I, con, cat = PPS[v]
        lab, n = ndi.label(con | cat, structure=np.ones((3, 3)))
        for k in range(1, n + 1):
            ev.append((v, lab == k, bool((cat & (lab == k)).any()), int((lab == k).sum())))
    for evl, sel in (("tagged clusters", lambda e: True), ("tagged clusters >= 3 cells", lambda e: e[3] >= 3),
                     ("CAT events", lambda e: e[2])):
        E = [e for e in ev if sel(e)]
        out = []
        for name, G in P.items():
            for d in (1, 2, 3):
                mx = [int(catgrid(G[(v, d)])[m].max()) for v, m, _, _ in E if (v, d) in G]
                if mx:
                    mx = np.array(mx)
                    out.append(f"{name} D{d} (n {len(mx)}): {np.mean(mx >= 2):.0%} / {np.mean(mx >= 3):.0%}"
                               + (f" / {np.mean(mx >= 4):.0%}" if name == "WPC" else ""))
        log(f"  {evl} ({len(E)}):")
        for o in out:
            log(f"    {o}")
    # 124.3 (c) Day 1 contingency vs PP-IS
    log("124.3 (c) Day 1 cells: product category (rows) vs PP-IS category (columns none..HIGH), share of each row")
    for name, G in P.items():
        M = np.zeros((5, 5))
        for v in rows:
            if (v, 1) in G:
                c = catgrid(G[(v, 1)])
                cs = PPS[v][3]
                np.add.at(M, (c[L], cs[L]), 1)
        log(f"  {name}:")
        for j in range(5):
            if M[j].sum():
                log(f"    {NAMES[j]:5s} (n {int(M[j].sum()):7d}): " + " ".join(f"{x / M[j].sum():.3f}" for x in M[j]))
    return PPS


def review(PPS, P, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ero import plot
    REV.mkdir(parents=True, exist_ok=True)
    vs = sorted(PPS)
    nI = {v: int(PPS[v][4].sum()) for v in vs}
    nC = {v: int(PPS[v][6].sum()) for v in vs}
    top = sorted(vs, key=lambda v: (-nI[v], v))[:6]
    cat = [v for v in sorted(vs, key=lambda v: (-nC[v], v)) if nC[v] > 0 and v not in top][:6]
    pool = [v for v in vs if 20 <= nI[v] <= 60 and v not in top and v not in cat]
    rnd = sorted(np.random.default_rng(124).choice(pool, size=min(6, len(pool)), replace=False).tolist())
    VAL = np.array([0.0, 0.10, 0.25, 0.50, 0.80])
    lv = [0.05, 0.15, 0.40, 0.70, 1.01]
    html = [f"<html><head><meta charset='utf-8'><title>PP review</title></head><body style='font-family:sans-serif'>"
            f"<h2>Section 124 review set ({label}): practically perfect impact maps vs WPC and the shadow, Day 1</h2>"
            "<p>Dots: impact cells (FFW / flash LSR / rain-driven flood LSR). Orange squares: CONSIDERABLE-tag FFW cells. "
            "Black X: CATASTROPHIC. PP-I = impacts smoothed (sigma 2.5 cells); PP-IS = PP-I + severity floors (draft).</p>"]
    for grp, vv in (("Most impact cells", top), ("Most CATASTROPHIC cells", cat), ("Random 20-60 impact cells", rnd)):
        html.append(f"<h3>{grp}</h3>")
        for v in vv:
            p, ci, c15, cs, I, con, ca = PPS[v]
            panels = [("PP-I", VAL[ci]), ("PP-IS (draft)", VAL[cs])]
            w = P["WPC"].get((v, 1))
            panels.append(("WPC Day 1 (08Z)", VAL[w.astype(int)] if w is not None else None))
            sh = P["shadow"].get((v, 1))
            panels.append(("Shadow v3.3 Day 1", np.nan_to_num(sh, nan=0.0) if sh is not None else None))
            fig, axs = plt.subplots(2, 2, figsize=(15, 9.5), subplot_kw=dict(projection=plot.PC))
            for ax, (t, f) in zip(axs.ravel(), panels):
                plot._base(ax, f"{t} - valid {v}")
                if f is None:
                    ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, ha="center")
                    continue
                plot._draw_categories(ax, np.where(L, f, 0.0), lv)
                iy, ix = np.where(I)
                ax.scatter(grid.LONS[ix], grid.LATS[iy], s=4, c="k", transform=plot.PC, zorder=5)
                iy, ix = np.where(con & ~ca)
                ax.scatter(grid.LONS[ix], grid.LATS[iy], s=22, marker="s", facecolors="none", edgecolors="#d96f00",
                           linewidths=0.9, transform=plot.PC, zorder=6)
                iy, ix = np.where(ca)
                ax.scatter(grid.LONS[ix], grid.LATS[iy], s=40, marker="x", c="k", linewidths=1.3, transform=plot.PC, zorder=7)
                if v3 and len(s2pts):
                    ax.scatter(s2pts.lon.values, s2pts.lat.values, s=30, marker="^", c="#1f5fd1", edgecolors="w", linewidths=0.4,
                               transform=plot.PC, zorder=8)
            fig.tight_layout()
            fn = f"{v}.png"
            fig.savefig(REV / fn, dpi=70)
            plt.close(fig)
            html.append(f"<p><b>{v}</b>: {nI[v]} impact cells, {int(con.sum())} CONSIDERABLE, {nC[v]} CATASTROPHIC; "
                        f"PP-IS max {NAMES[int(cs.max())]}, WPC D1 max {NAMES[int(w.max())] if w is not None else '-'}<br>"
                        f"<img src='{fn}' style='max-width:100%'></p>")
    (REV / "index.html").write_text("\n".join(html) + "</body></html>", encoding="utf-8")
    log(f"124.4 review set -> {REV / 'index.html'}: top {top}; CAT {cat}; random {rnd}")


def main():
    if sys.argv[1] == "wcon":   # freeze the v5 CONSIDERABLE weight map for the cloud (scripts/pp_live.py)
        if WCON_FILE.exists():
            raise SystemExit(f"{WCON_FILE} exists; it is part of the approved static bundle - remove it deliberately first")
        _WCON.clear()
        w = con_weight()
        np.savez_compressed(WCON_FILE, wcon=w.astype(np.float64))
        print(f"wrote {WCON_FILE}: weight range {w.min():.2f}..{w.max():.2f}")
        return
    if sys.argv[1] in ("review2", "review3", "review4"):
        TG = tags()
        d, Y, P = products_backtest()
        days = [("Most impact cells", [20260721, 20260718, 20250731, 20260811, 20260728, 20260813]),
                ("Most CATASTROPHIC cells", [20250704, 20260716, 20260715, 20250705, 20260618, 20260717]),
                ("Random 20-60 impact cells", [20260509, 20260725, 20260730, 20260821, 20260828, 20260924])]
        review2(P, Y, TG, days, v3=sys.argv[1] == "review3", v4=sys.argv[1] == "review4")
        return
    site = Path(sys.argv[1])
    TG = tags()
    log(f"Section 124 practically perfect + damage-tag check, {dt.datetime.now():%Y-%m-%d %H:%M}")
    d, Y, P = products_backtest()
    PPS = analyse("BACKTEST 2025-07-02..2026-10-04", d, Y, P, TG)
    review(PPS, P, "backtest")
    d, Y, P = products_oos(site)
    analyse("OUT OF SAMPLE 2026-10-14.. (published grids, final truth)", d, Y, P, TG)
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
