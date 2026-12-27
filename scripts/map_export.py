"""Interactive map (user request 2026-10-30, after section 70): per run, GeoJSON category bands and raw grids for the
first guess, the model before the low-CAPE doctrine cap, the capped cells, WPC's issuances, verification and 30-day
rain vs normal; a Leaflet page (scripts/map_page.html) shows them as toggleable layers.
    python -m scripts.map_export [n_inits]   -> output/viewer/map/{index.html, inits.json, <init>.json}
The pre-cap field comes from day{N}_modelb20.npz (saved by live_modelb since 2026-10-30); older runs are recomputed with
live_modelb.run into data/processed/map_precap and used only if that recomputation reproduces the archived first guess.
"""
import base64
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from shapely import set_precision
from shapely.geometry import Polygon, box, mapping
from shapely.ops import unary_union

from ero import config as C, grid, plot, provisional, wpc
from ero.categories import EDGES, enh_low
from scripts import ffg80, support72

LIVE = C.OUTPUT / "live"
OUT = C.OUTPUT / "viewer" / "map"
PRECAP = C.PROCESSED / "map_precap"
PAGE = Path(__file__).with_name("map_page.html")
ASSETS = ("base.json", "bounds.json", "cities.json", "counties.json", "cwa.json", "score_record.json")   # the last one: scripts/score_record.py
PROB_LEVELS = [0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01]
CAT_LEVELS = EDGES  # ERO category lines (ero/categories.py) (smoothing floors only at these, not at the .25/.55 color bands)
QPF_LEVELS = [0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 1e9]  # as QPF in refs_layers.py and RQ in map_page.html; readout to 12.7 in
WET_LEVELS = [1.5, 2.0, 3.0, 5.0, 1e9]  # 30-day rain as a multiple of normal
L = grid.land_mask()


def _rings_to_polys(rings):
    """Even-odd nesting: rings inside an even number of other rings are exteriors, the rest holes of their parent."""
    ps = [Polygon(r) for r in rings]
    ps = [p if p.is_valid else p.buffer(0) for p in ps]
    ps = [p for p in ps if not p.is_empty and p.area > 1e-6]
    order = sorted(range(len(ps)), key=lambda i: -ps[i].area)
    ps = [ps[i] for i in order]
    pts = [p.representative_point() for p in ps]
    depth, parent = [0] * len(ps), [None] * len(ps)
    for i in range(len(ps)):
        for j in range(i):
            if ps[j].area > ps[i].area and ps[j].contains(pts[i]):
                depth[i] += 1
                if parent[i] is None or depth[j] > depth[parent[i]]:
                    parent[i] = j
    out = {}
    for i in range(len(ps)):
        if depth[i] % 2 == 0:
            out[i] = ps[i]
    for i in range(len(ps)):
        if depth[i] % 2 == 1 and parent[i] in out:
            out[parent[i]] = out[parent[i]].difference(ps[i])
    return list(out.values())


def bands(field, levels, tol=0.01, prec=0.001):
    """Bands of a continuous field (QPF, CAPE, ...): bilinear 0.1-deg upsampling of the offshore-extended field,
    clipped to the coastline. Probability / category layers use cat_bands."""
    if field is None or not np.isfinite(field).any():
        return []
    lons, lats, _ = plot._fine()
    f = plot.upsample_exact(_extend(np.nan_to_num(field.astype(float), nan=0.0)))
    if not np.nanmax(f) >= levels[0]:
        return []
    return [{"type": "Feature", "properties": {"band": i, "lo": levels[i]}, "geometry": mapping(g)}
            for i, g in _contour_polys(lons, lats, f, levels, tol, prec).items()]


# ---- category fills (2026-12-01, forecaster): smooth edges drawn from the category masks themselves, so no category
# area is created, lost or shifted; values extended offshore before contouring and clipped to the real coastline, so
# coastal areas reach the shore. The exact 0.5-deg cells stay available ("Exact 0.5-deg cells" toggle).
CAT_SIGMA = 2.0     # fine pixels (0.1 deg): rounds corners and stair steps; <= 2.1 keeps an isolated single cell visible
EXT_CELLS = 2       # extend land values this many cells offshore before contouring (clipped to the coast after)
NEST_DEG = 0.25     # display ring of the next category down around each category (issued-ERO style nesting)
CLOSE_DEG = 0.12    # closing radius (deg): fills small notches so edges read as smooth curves
GROW_MAX = 0.15     # most a piece is grown (deg, per step) to match its cells' area (_true_size)
_LAND = []


def _land_poly():
    if not _LAND:
        from shapely import prepare
        g = grid._us_lower48().simplify(0.01)
        prepare(g)
        _LAND.append(g)
    return _LAND[0]


def _extend(a):
    """Land values copied to non-land cells within EXT_CELLS (nearest land cell); further out 0."""
    from scipy import ndimage as _ndi
    d, (iy, ix) = _ndi.distance_transform_edt(~L, return_indices=True)
    return np.where(L, a, np.where(d <= EXT_CELLS, a[iy, ix], 0.0))


def _fine_grid():
    lons, lats, _ = plot._fine()
    ri = np.clip(np.rint(np.arange(len(lats)) / plot.ZOOM).astype(int), 0, grid.NY - 1)
    rj = np.clip(np.rint(np.arange(len(lons)) / plot.ZOOM).astype(int), 0, grid.NX - 1)
    return lons, lats, ri, rj


def _contour_polys(lons, lats, g, lo_hi, tol, prec, clip=True):
    """{band index: geometry (clipped to the coastline unless clip=False)} for contourf(g, lo_hi)."""
    fig, ax = plt.subplots()
    cs = ax.contourf(lons, lats, g, levels=lo_hi)
    out, land = {}, _land_poly()
    for i, path in enumerate(cs.get_paths()):
        rings = [r for r in path.to_polygons() if len(r) >= 4]
        if not rings:
            continue
        geo = unary_union(_rings_to_polys(rings))
        if clip:
            geo = set_precision(geo.simplify(tol).intersection(land), prec)
        if not geo.is_empty:
            out[i] = geo
    plt.close(fig)
    return out


def _true_size(geo, mask):
    """Grow each separate piece of a smoothed area until its land area matches the exact 0.5-deg cells it covers:
    blur-and-threshold shrinks small compact areas (a lone HIGH or a 2-3 cell MDT) much more than large ones."""
    from shapely import contains_xy
    land = _land_poly()
    iy, ix = np.where(mask)
    if not len(iy):
        return geo
    x, y = grid.LONS[ix], grid.LATS[iy]
    parts = []
    for p in getattr(geo, "geoms", [geo]):
        inside = contains_xy(p, x, y)
        if not inside.any():
            parts.append(p)
            continue
        want = unary_union([box(a - 0.25, b - 0.25, a + 0.25, b + 0.25) for a, b in zip(x[inside], y[inside])]).intersection(land).area
        q = p
        for _ in range(3):                                  # perimeter-based step, a few refinements
            pl = q.intersection(land)
            gap = want - pl.area
            if gap <= 0.02 * want or pl.length == 0:
                break
            q = q.buffer(min(gap / pl.length, GROW_MAX), quad_segs=8)
        parts.append(q)
    return unary_union(parts)


DRAW = os.environ.get("ERO_MAP_DRAW", "contour")  # "contour" (2026-12-02, default), "curve" or "blur" (earlier styles)
CONTOUR_SIGMA = 1.5  # fine pixels (0.1 deg): light smoothing of the bilinear surface through the grid-point values
NUDGE = 0.2          # each grid value is moved at least this share of its band's width inside its own band (no change of
                     # category), so contours pass between grid points rather than through points sitting on a threshold
CURVE_SIMP = 0.20   # deg: straighten the cell staircase into the line a forecaster would draw through it
CURVE_ITER = 4      # Chaikin corner-cutting passes (each pass rounds every corner further)


def _chaikin(coords, it):
    p = np.asarray(coords, float)[:-1]
    for _ in range(it):
        q = np.roll(p, -1, axis=0)
        p = np.column_stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q]).reshape(-1, 2)
    return np.vstack([p, p[:1]])


def _curve(geo):
    """Hand-drawn-style outline of a union of cells: simplify (staircase -> straight runs), then Chaikin smoothing."""
    parts = []
    for p in getattr(geo, "geoms", [geo]):
        s = p.simplify(CURVE_SIMP, preserve_topology=True)
        if s.is_empty or s.geom_type != "Polygon":
            s = p
        holes = [_chaikin(h.coords, CURVE_ITER) for h in s.interiors if Polygon(h).area > 0.3]
        q = Polygon(_chaikin(s.exterior.coords, CURVE_ITER), holes)
        parts.append(q if q.is_valid else q.buffer(0))
    return unary_union(parts)


def _cells_geo(m):
    iy, ix = np.where(m)
    return unary_union([box(grid.LONS[j] - 0.25, grid.LATS[i] - 0.25, grid.LONS[j] + 0.25, grid.LATS[i] + 0.25)
                        for i, j in zip(iy, ix)]) if len(iy) else None


def _nudged(a, levels):
    """Grid values moved inside their own band (share NUDGE of the band width from each edge); categories unchanged."""
    lv = np.asarray(levels, float)
    k = np.searchsorted(lv, a, side="right")                 # band index: 0 below the first level
    lo = np.where(k > 0, lv[np.clip(k - 1, 0, len(lv) - 1)], 0.0)
    nxt = np.append(lv, lv[-1] + (lv[-1] - (lv[-2] if len(lv) > 1 else 0.0)))
    hi = nxt[np.clip(k, 0, len(lv))]
    m = NUDGE * (hi - lo)
    return np.where(k > 0, np.clip(a, lo + m, hi - m), np.minimum(a, lv[0] - NUDGE * lv[0]))


def contour_surface(field, levels):
    """Smooth surface through the (nudged) grid-point values on the 0.1-deg grid: bilinear, then light smoothing."""
    from scipy import ndimage as _ndi
    a0 = _extend(np.nan_to_num(np.asarray(field, float), nan=0.0))
    lv = np.asarray(levels, float)
    want = np.searchsorted(lv, a0, side="right")              # each grid point's own band
    a = _nudged(a0, levels)
    lons, lats, _ = plot._fine()
    for _ in range(8):   # push points the smoothing moved out of their band back in, until every point is in its band
        g = _ndi.gaussian_filter(plot.upsample_exact(a), CONTOUR_SIGMA, mode="nearest")
        node = g[::plot.ZOOM, ::plot.ZOOM][: grid.NY, : grid.NX]
        got = np.searchsorted(lv, node, side="right")
        bad = got != want
        if not bad.any():
            break
        lo = np.where(want > 0, lv[np.clip(want - 1, 0, len(lv) - 1)], -np.inf)
        hi = np.where(want < len(lv), lv[np.clip(want, 0, len(lv) - 1)], np.inf)
        step = np.where(got < want, (lo - node) + 0.02, np.where(got > want, (hi - node) - 0.02, 0.0))
        a = a + np.where(bad, 1.5 * step, 0.0)
    return lons, lats, g, a


def cat_regions(field, levels, tol=0.01, prec=0.001):
    """[geometry of the smoothed area field >= level, per level]: the blurred indicator (field >= level) on the 0.1-deg
    grid, contoured at 0.5. Indicators are nested, so the areas nest (each level inside the one below)."""
    from scipy import ndimage as _ndi
    a = _extend(np.nan_to_num(np.asarray(field, float), nan=0.0))
    lons, lats, ri, rj = _fine_grid()
    out = []
    if DRAW == "contour":
        clon, clat, G, _ = contour_surface(a, levels)
    for lv in levels:
        m = a >= lv
        if not (m & L).any():
            out.append(None)
            continue
        if DRAW == "contour":   # contour of the smooth surface, each piece grown to its cells' true size
            geo = _contour_polys(clon, clat, G, [lv, max(float(np.nanmax(G)), lv) + 1.0], tol, prec, clip=False).get(0)
            out.append(_true_size(geo, m & L) if geo is not None else _true_size(_cells_geo(m).buffer(0), m & L))
            continue
        if DRAW == "curve":
            out.append(_true_size(_curve(_cells_geo(m)), m & L))
            continue
        g = _ndi.gaussian_filter(m[np.ix_(ri, rj)].astype(float), CAT_SIGMA)
        P = _contour_polys(lons, lats, g, [0.5, 2.0], tol, prec, clip=False)
        geo = P.get(0)
        out.append(_true_size(geo.buffer(CLOSE_DEG).buffer(-CLOSE_DEG), m & L) if geo is not None else None)
    # nest like an issued ERO (display only): each ERO category sits inside the next category down with a ring of at
    # least NEST_DEG, so no category touches one two levels lower; the 25% / 55% shades only nest (no ring)
    for i in range(len(levels) - 2, -1, -1):
        hi = next((h for h in out[i + 1:] if h is not None), None)
        if hi is None:
            continue
        ring = hi.buffer(NEST_DEG) if levels[i] in CAT_LEVELS else hi
        out[i] = ring if out[i] is None else out[i].union(ring)
    land = _land_poly()
    res = []
    for g in out:
        if g is not None:
            g = set_precision(g.simplify(tol).intersection(land), prec)
        res.append(None if g is None or g.is_empty else g)
    return res


def cat_bands(field, levels, tol=0.01, prec=0.001):
    """Smooth category bands (band i = levels[i] .. levels[i+1]) as differences of the nested cat_regions."""
    lv = [x for x in levels if abs(x) < 1e8]
    R = cat_regions(field, lv, tol, prec)
    feats = []
    for i, g in enumerate(R):
        if g is None:
            continue
        nxt = next((h for h in R[i + 1:] if h is not None), None)
        b = g.difference(nxt) if nxt is not None else g
        if not b.is_empty:
            feats.append({"type": "Feature", "properties": {"band": i, "lo": levels[i]}, "geometry": mapping(set_precision(b, prec))})
    return feats


def cat_lines(field, levels=(0.05, 0.15, 0.40, 0.70), all_levels=None):
    """Smooth outlines of field >= each level (category 1..4); the same areas as cat_bands."""
    lv = [x for x in (all_levels or levels) if abs(x) < 1e8]
    R = dict(zip(lv, cat_regions(field, lv)))          # same areas (and nesting) as the fills built on all_levels
    feats = []
    for c, x in enumerate(levels, 1):
        if R.get(x) is not None:
            feats.append({"type": "Feature", "properties": {"cat": c}, "geometry": mapping(R[x])})
    return feats


def cell_bands(field, levels):
    """Exact 0.5-deg cells per band (band i = levels[i] .. levels[i+1])."""
    a = np.nan_to_num(np.asarray(field, float), nan=0.0)
    lv = list(levels)
    feats = []
    for i in range(len(lv) - 1):
        f = cells((a >= lv[i]) & ~(a >= lv[i + 1]))
        for x in f:
            x["properties"] = {"band": i, "lo": lv[i]}
        feats += f
    return feats


def cell_lines(field, levels=(0.05, 0.15, 0.40, 0.70)):
    a = np.nan_to_num(np.asarray(field, float), nan=0.0)
    feats = []
    for c, x in enumerate(levels, 1):
        for f in cells(a >= x):
            f["properties"] = {"cat": c}
            feats.append(f)
    return feats


SMOOTH_SIGMA = 0.75  # cells (0.5 deg): display-only smoothing for the "Smooth fills" toggle


def smooth(field, levels=(0.05, 0.15, 0.40, 0.70)):
    """Category-preserving smoothing (display only): land-normalized Gaussian, then every cell kept at no less than the
    bottom of its own band, so smoothing rounds edges but never shrinks or removes a category area (e.g. a MDT made of
    cells at exactly .40)."""
    from scipy import ndimage as _ndi
    a = np.asarray(field, float)
    fin = np.isfinite(a) & L
    w = _ndi.gaussian_filter(fin.astype(float), SMOOTH_SIGMA)
    num = _ndi.gaussian_filter(np.where(fin, a, 0.0), SMOOTH_SIGMA)
    sm = np.where(fin, num / np.maximum(w, 1e-6), np.nan)
    lv = np.array([x for x in levels if abs(x) < 1e8], float)
    k = np.searchsorted(lv, np.nan_to_num(a, nan=-1e9), side="right")
    floor = np.where(k > 0, lv[np.clip(k - 1, 0, len(lv) - 1)], -np.inf)
    return np.where(fin, np.maximum(sm, floor), np.nan)


def lines(field, levels=(0.05, 0.15, 0.40, 0.70)):
    """Outlines of field >= each level (category 1..4) - for overlays drawn as lines; smooth category edges
    (cat_lines, the same surface as the probability fills when levels are the ERO categories)."""
    return cat_lines(field, levels, PROB_LEVELS if tuple(levels) == CAT_LEVELS else None)


def cells(mask):
    """Union of 0.5-deg cell squares where mask (land only)."""
    m = mask & L
    if not m.any():
        return []
    sq = [box(grid.LONS[ix] - 0.25, grid.LATS[iy] - 0.25, grid.LONS[ix] + 0.25, grid.LATS[iy] + 0.25) for iy, ix in zip(*np.where(m))]
    return [{"type": "Feature", "properties": {}, "geometry": mapping(set_precision(unary_union(sq), 0.001))}]


def points(mask):
    m = mask & L
    if not m.any():
        return []
    xy = [[round(float(grid.LONS[ix]), 2), round(float(grid.LATS[iy]), 2)] for iy, ix in zip(*np.where(m))]
    return [{"type": "Feature", "properties": {}, "geometry": {"type": "MultiPoint", "coordinates": xy}}]


PP_DIR = C.PROCESSED / "pp_live"   # scripts/pp_live.py


def pp_layer(valid):
    """Practically perfect ERO (PP-IS v5) overlay for a finished valid day: category outlines plus the evidence
    markers (warning-impact cells, report-only cells, CONSIDERABLE, CATASTROPHIC, serious reports). None if not built."""
    f = PP_DIR / f"{valid:%Y%m%d}.npz"
    if not f.exists():
        return None
    try:
        with np.load(f) as z:
            c = z["cat"].astype(float)
            out = {"lines": lines(c, (0.5, 1.5, 2.5, 3.5)), "grid": b64(z["cat"].astype(np.uint8)),
                   "imp": points(z["imp"].astype(bool)), "rep": points(z["rep"].astype(bool)),
                   "con": points(z["con"].astype(bool)), "cat": points(z["catg"].astype(bool)),
                   "s2": [[round(float(x), 3), round(float(y), 3)] for x, y in zip(z["s2_lon"], z["s2_lat"])],
                   "status": str(z["status"])}
        return out
    except Exception:
        traceback.print_exc()
        return None


def b64(a):
    """uint8 grid (255 = missing), row-major NY x NX, base64."""
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def below_level(enc, a, levels, s=0.01, o=0.0):
    """Keep rounding from lifting a value over a contour level it does not reach (e.g. the small-area rule's 0.049
    would round to 5 and read as MRGL on hover while the bands, drawn from the true value, show nothing)."""
    enc = enc.copy()
    for lv in levels:
        t = (lv - o) / s
        m = np.isfinite(a) & (a < lv) & (enc >= t) & (enc != 255)
        enc[m] = np.ceil(t) - 1
    return enc


def pct(p):
    p = np.asarray(p, float)
    return below_level(np.where(np.isfinite(p), np.clip(np.rint(p * 100), 0, 100), 255), p, PROB_LEVELS)


def precap_for(s, day, z):
    """(precap, capped) from the archived npz, else from a verified recomputation (None if neither)."""
    if "precap" in z.files and "capped" in z.files:
        return z["precap"].astype(float), z["capped"].astype(bool), "run"
    d = PRECAP / s
    f = d / f"day{day}_modelb20.npz"
    recent = (dt.datetime.now(dt.timezone.utc).date() - dt.datetime.strptime(s, "%Y%m%d").date()).days <= 2
    if not f.exists() and not (d / "FAILED").exists() and (recent or not os.environ.get("GITHUB_ACTIONS")):  # cloud keeps 2 days of inputs
        try:
            from scripts import live_modelb
            d.mkdir(parents=True, exist_ok=True)
            live = LIVE / s
            old = s < "20261031"  # runs before D2b used the 0.14 cap: reproduce them as they were
            if old:
                os.environ["ERO_NO_CEILING"] = "1"
            try:
                live_modelb.run(dt.datetime.strptime(s, "%Y%m%d"), d, v12_dir=live, base="v20", v20_dir=live)
            finally:
                os.environ.pop("ERO_NO_CEILING", None)
            for k in range(1, 6):  # keep only verified days: the recomputed first guess must equal the archived one
                a, b = LIVE / s / f"day{k}_modelb20.npz", d / f"day{k}_modelb20.npz"
                if a.exists() and b.exists():
                    with np.load(a) as za, np.load(b) as zb:
                        ok = za["prob"].shape == zb["prob"].shape and float(np.abs(za["prob"] - zb["prob"]).max()) < 1e-6
                    if not ok:
                        b.unlink()
            for p in d.glob("*.png"):
                p.unlink()
        except Exception:
            traceback.print_exc()
            (d / "FAILED").write_text("recomputation failed")
    if f.exists():
        with np.load(f) as zz:
            return zz["precap"].astype(float), zz["capped"].astype(bool), "recomputed (matches the archived first guess)"
    return None, None, None


_WPC = {}


def wpc_cycles(s):
    """{(cycle, day): category grid}: archived cycles, refreshed from IEM for the last 3 inits (all issuances of that date)."""
    if s in _WPC:
        return _WPC[s]
    got = {}
    f = C.PROCESSED / "wpc_cycles" / f"wpc_{s}.npz"
    if f.exists():
        with np.load(f) as z:
            for k in z.files:
                c, d = k.split("_")
                got[(int(c[1:]), int(d[1:]))] = z[k]
    d0 = dt.datetime.strptime(s, "%Y%m%d").date()
    if (dt.datetime.now(dt.timezone.utc).date() - d0).days <= 2:
        try:
            got.update(wpc.issued_all(d0) or {})
        except Exception:
            traceback.print_exc()
    _WPC[s] = got
    return got


# Guidance / context layers (filled-field options on the map). levels: band edges in display units (last = open top);
# enc: grid bytes = round((value - o) / s), 255 = missing. Colors live in the page (by "pal").
FIELDS = {
    "chg": dict(label="Change since previous run", group="Outlook", unit="pts", pal="div", fmt="pp",
                levels=[-1, -0.25, -0.1, -0.03, 0.03, 0.1, 0.25, 1.01], s=0.01, o=-1.27, center=3),
    "imp": dict(label="Impact layer (display only)", group="Outlook", unit="%", pal="prob", fmt="pct",
                levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "p_ffg": dict(label="Chance of rain > FFG within 25 mi (experimental decision support; calibrated on 2025-26 history, not yet verified live)", group="Outlook", unit="%", pal="prob",
                  fmt="pct", levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "fg_ffg": dict(label="FFG-scale first guess (shadow, experimental)", group="Outlook", unit="%", pal="prob", fmt="pct",
                   levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "fg_imp": dict(label="Impact-scale first guess (v3.3; outlines = categories)",
                   group="Outlook", unit="%", pal="prob", fmt="pct", levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "fg_imp_pre": dict(label="Impact-scale shadow, calibration only (before all rules)",
                       group="Outlook", unit="%", pal="prob", fmt="pct", levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "fg_imp_upd": dict(label="Impact-scale update (v3.3; Day 1 ~16Z: 06Z + 12Z HRRR, informal; Days 2-3 ~17Z: 12Z GEFS + 06Z AI, experimental)",
                       group="Outlook", unit="%", pal="prob", fmt="pct", levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "fg_imp_norefs": dict(label="Impact-scale first guess without the REFS step (as made until 12/23; for comparison)",
                          group="Outlook", unit="%", pal="prob", fmt="pct", levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "fg_imp_upd_norefs": dict(label="Impact-scale update without the REFS step (for comparison)",
                              group="Outlook", unit="%", pal="prob", fmt="pct", levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "fg_u20": dict(label="Days 2-3 update, ~17Z (experimental: 12Z GEFS + 06Z AI; outlines = categories, verified sections 87/87b)",
                   group="Outlook", unit="%", pal="prob", fmt="pct", levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "q_aigefs": dict(label="AIGEFS mean 24-h QPF", group="Rainfall guidance", unit="in", pal="qpf", fmt="in",
                     levels=QPF_LEVELS, s=0.05, o=0),
    "q_aifs": dict(label="AIFS 24-h QPF", group="Rainfall guidance", unit="in", pal="qpf", fmt="in",
                   levels=QPF_LEVELS, s=0.05, o=0),
    "q_gefs": dict(label="GEFS mean 24-h QPF", group="Rainfall guidance", unit="in", pal="qpf", fmt="in",
                   levels=QPF_LEVELS, s=0.05, o=0),
    "q_hrrr": dict(label="HRRR 24-h QPF (Day 1)", group="Rainfall guidance", unit="in", pal="qpf", fmt="in",
                   levels=QPF_LEVELS, s=0.05, o=0),
    "p_refs_ffg": dict(label="REFS max P(rain > FFG), 1 / 3 / 6-h windows (00Z REFS; display only)", group="Rainfall guidance",
                       unit="%", pal="seq", fmt="pct", levels=[0.1, 0.3, 0.5, 0.7, 0.9, 1.01], s=0.01, o=0),
    "p_refs_ari5": dict(label="REFS max P(rain > 5-yr ARI), 1-24-h windows (00Z REFS; display only)", group="Rainfall guidance",
                        unit="%", pal="seq", fmt="pct", levels=[0.1, 0.3, 0.5, 0.7, 0.9, 1.01], s=0.01, o=0),
    "p_ens1": dict(label="AIFS ENS P(24-h >= 1 in)", group="Rainfall guidance", unit="%", pal="seq", fmt="pct",
                   levels=[0.1, 0.3, 0.5, 0.7, 0.9, 1.01], s=0.01, o=0),
    "r_pk6": dict(label="Peak 6-h AI rain / 6-h FFG", group="Hydrology & instability", unit="x FFG", pal="ratio", fmt="x",
                  levels=[0.25, 0.5, 0.75, 1, 1.5, 1e9], s=0.01, o=0),
    "ffg6": dict(label="6-h flash flood guidance", group="Hydrology & instability", unit="in", pal="ffg", fmt="in",
                 levels=[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 1e9], s=0.02, o=0),
    "cape": dict(label="GEFS max CAPE", group="Hydrology & instability", unit="J/kg", pal="cape", fmt="int",
                 levels=[50, 100, 250, 500, 1000, 2000, 1e9], s=20, o=0),
    "pwat": dict(label="GEFS mean precipitable water", group="Hydrology & instability", unit="in", pal="pw", fmt="in",
                 levels=[0.5, 0.75, 1, 1.25, 1.5, 1.75, 1e9], s=0.01, o=0),
}


def field(key, arr):
    """Bands + encoded grid for one guidance field (arr in display units, NaN = missing)."""
    sp = FIELDS[key]
    a = np.asarray(arr, float)
    if not np.isfinite(a[L]).any():
        return None
    enc = np.where(np.isfinite(a), np.clip(np.rint((a - sp["o"]) / sp["s"]), 0, 254), 255)
    enc = below_level(enc, a, [lv for lv in sp["levels"] if abs(lv) < 1e8], sp["s"], sp["o"])
    fill = sp["levels"][0] - abs(sp["levels"][0]) - 1 if key == "chg" else 0.0
    if key == "chg":
        bd = bands_div(a, sp["levels"])
    elif sp.get("pal") == "prob":   # smooth category edges; exact 0.5-deg cells behind the toggle
        bd = cat_bands(np.where(np.isfinite(a), a, 0.0), sp["levels"], 0.01, 0.001)
    else:
        bd = bands(np.where(np.isfinite(a), a, fill), sp["levels"], 0.03, 0.01)
    out = {"bands": bd, "grid": b64(enc)}
    if sp.get("pal") == "prob":
        out["bands_s"] = cell_bands(np.where(np.isfinite(a), a, 0.0), sp["levels"])
    return out


def bands_div(a, levels):
    """Diverging field: bands of a (NaN -> 0, which falls in the neutral middle band, dropped)."""
    f = bands(np.where(np.isfinite(a), a, 0.0) + 0.0, levels, 0.03, 0.01)
    mid = FIELDS["chg"]["center"]
    return [x for x in f if x["properties"]["band"] != mid]


def guidance(s, day, raw=None):
    """{key: field} available for this run and day (each piece optional); raw (dict) receives the arrays."""
    from scripts.ne_fix import OUT_DIR as INGR
    from scripts.build_d45_inputs import OUT as D45
    out, mm = {}, 1 / 25.4
    init = dt.datetime.strptime(s, "%Y%m%d")
    def tryload(p):
        try:
            return np.load(p) if Path(p).exists() else None
        except Exception:
            return None
    v = tryload(C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz")
    if v is not None:
        g = lambda k: v[f"{day}_{k}"].astype(float) if f"{day}_{k}" in v.files else None
        if g("aifs_tot") is not None:
            out["q_aifs"] = g("aifs_tot") * mm
        if g("hrrr_tot") is not None:
            out["q_hrrr"] = g("hrrr_tot") * mm
        if g("ffg6") is not None:
            out["ffg6"] = g("ffg6") * mm
        rr = [x for x in (g("r_ag_pk6"), g("r_aifs_pk6")) if x is not None]
        if rr:
            out["r_pk6"] = np.fmax.reduce(rr) if len(rr) > 1 else rr[0]
    ag = tryload(C.DATA / "ai" / f"aigefs_{s}00.npz")
    if ag is not None:
        fh = list(ag["fhrs"])
        need = [12 + 24 * (day - 1) + h for h in (6, 12, 18, 24)]
        if all(h in fh for h in need):
            out["q_aigefs"] = ag["mem_apcp"][:, [fh.index(h) for h in need]].sum(1).mean(0) * mm
    ae = tryload(C.DATA / "ai" / f"aifsens_ep_{s}00.npz")
    if ae is not None and day in list(ae["days"]) and 25 in list(ae["thresholds_mm"]):
        out["p_ens1"] = ae["prob"][list(ae["thresholds_mm"]).index(25), list(ae["days"]).index(day)] / 100.0
    # REFS flash-flood guidance (forecaster 2026-11-04, display only; not a model input): 00Z REFS of the run date,
    # max over the cell (0.5-degree max of REFS's neighbourhood probabilities) and over every window inside the
    # 12Z-12Z valid period (Day 1 = f12-36, Day 2 = f36-60); <= -5 is REFS fill (a fixed set of ~23 coastal / lakeshore
    # cells) -> missing, values in (-5, 0) are packing noise around zero -> 0
    rf = tryload(C.PROCESSED / "refs" / f"refs_{s}00.npz")
    if rf is not None and day <= 2:
        lo_h, hi_h = 12 + 24 * (day - 1), 36 + 24 * (day - 1)

        def refs_max(prefix, thresholds):
            vals = []
            for kk in rf.files:
                parts = kk.split("|")
                if kk.startswith(prefix) and kk.endswith("|max") and parts[3] in thresholds:
                    a, b = (int(x) for x in parts[2].split("-"))
                    if lo_h <= a and b <= hi_h:
                        vals.append(np.where(rf[kk] <= -5, np.nan, np.maximum(rf[kk], 0)))  # -10 = fill; small negatives = packing noise at 0
            if not vals:
                return None
            with np.errstate(all="ignore"):
                return np.fmax.reduce(vals) / 100.0
        q_ = refs_max("ffri|ppffg|", ("1000", "3000", "6000"))
        if q_ is not None:
            out["p_refs_ffg"] = q_
        q_ = refs_max("ffri|tp|", ("5000",))
        if q_ is not None:
            out["p_refs_ari5"] = q_
    s5 = tryload(C.PROCESSED / "sev5_inputs" / f"{s}.npz")
    if s5 is not None and f"{day}_g5_mean24_in" in s5.files:
        out["q_gefs"] = s5[f"{day}_g5_mean24_in"].astype(float)
    ig = tryload(INGR / f"{s}.npz") if day <= 3 else tryload(D45 / f"{s}.npz")
    if ig is not None and f"{day}_cape_max" in ig.files:
        out["cape"] = ig[f"{day}_cape_max"].astype(float)
    if ig is not None and f"{day}_pwat_mean" in ig.files:
        out["pwat"] = ig[f"{day}_pwat_mean"].astype(float) * mm
    imp = tryload(LIVE / s / f"day{day}_impact.npz")
    if imp is not None:
        out["imp"] = imp["prob"].astype(float)
    prev = tryload(LIVE / f"{init - dt.timedelta(days=1):%Y%m%d}" / f"day{day + 1}_modelb20.npz") if day < 5 else None
    cur = tryload(LIVE / s / f"day{day}_modelb20.npz")
    if prev is not None and cur is not None:
        out["chg"] = np.where(L, cur["prob"].astype(float) - prev["prob"].astype(float), np.nan)
    if raw is not None:
        raw.update(out)
    res = {}
    for k, a in out.items():
        try:
            f = field(k, a)
            if f is not None:
                res[k] = f
        except Exception:
            traceback.print_exc()
    return res


_WET = []


def wet_ratio(s):
    try:
        if not _WET:
            from scripts.cap70 import Wet
            _WET.append(Wet())
        r = _WET[0].raw(int(s))[30]
        s30, n30 = r
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(np.isfinite(s30) & np.isfinite(n30), (s30 + 5.0) / (n30 + 5.0), np.nan)
        return ratio, s30, n30
    except Exception:
        traceback.print_exc()
        return None, None, None


def export(s):
    init = dt.datetime.strptime(s, "%Y%m%d")
    live = LIVE / s
    meta = {}
    mf = live / "meta_modelb20.json"
    if mf.exists():
        meta = json.loads(mf.read_text()).get("days", {})
    ratio, s30, n30 = wet_ratio(s)
    W = wpc_cycles(s)
    rec = {"init": s, "lat0": float(grid.LATS[0]), "lon0": float(grid.LONS[0]), "dlat": float(grid.LATS[1] - grid.LATS[0]),
           "dlon": float(grid.LONS[1] - grid.LONS[0]), "ny": grid.NY, "nx": grid.NX, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
           "wet": None, "days": {}, "specs": {k: {kk: vv for kk, vv in v.items()} for k, v in FIELDS.items()}}
    # D2b consequence note scope (doctrine proposal v2, forecaster 2026-11-04; display only, forecaster readout):
    # Plains (NGP, SGP), Midwest, Northeast and West east of 117W, all seasons; no Southeast, no Pacific
    reg = grid.region_of(grid.LAT2D, grid.LON2D)
    scope = np.isin(reg, ["NGP", "SGP", "MDWST", "NE"]) | (np.isin(reg, ["ROCK", "SW"]) & (grid.LON2D >= -117))
    rec["note_scope"] = b64((scope & L).astype(np.uint8))
    hc = imp_hindcast(s)
    if hc:  # shadow added afterwards by scripts/shadow_hindcast.py: say so on the layer names
        tag = "CORRECTED" if hc.get("corrected") else "HINDCAST"  # all hindcast runs are after the fit sample (ends 10/04)
        for k in ("fg_imp", "fg_imp_pre"):
            rec["specs"][k]["label"] = rec["specs"][k]["label"].replace("Impact-scale ", f"Impact-scale ({tag}) ", 1)
        rec["imp_hindcast"] = hc.get("corrected") or ("hindcast: current shadow v3.2 applied to the first guess as issued; "
                                                      "out of sample (the shadow was fitted on valid days to 10/04)")
    rs = {k: refs_step(p) for k, p in (("fg_imp", LIVE / s), ("16z", C.OUTPUT / "updates" / f"{s}_16z"), ("u20", C.OUTPUT / "updates" / f"{s}_u20"))}
    if rs["fg_imp"]:   # section 237: REFS / RRFS step on Days 1-3
        rec["specs"]["fg_imp"]["label"] = rec["specs"]["fg_imp"]["label"].replace("(v3.3;", "(v3.3 + REFS on Days 1-3;", 1)
    if rs["16z"] or rs["u20"]:
        rec["specs"]["fg_imp_upd"]["label"] = rec["specs"]["fg_imp_upd"]["label"].replace("(v3.3;", "(v3.3 + REFS;", 1)
    if ratio is not None and np.isfinite(ratio[L]).any():
        rec["wet"] = {"bands": bands(np.where(L, ratio, 0), WET_LEVELS),
                      "grid": b64(np.where(np.isfinite(ratio), np.clip(np.rint(ratio * 10), 0, 254), 255)),
                      "mm": b64(np.where(np.isfinite(s30), np.clip(np.rint(s30 / 2), 0, 254), 255)),
                      "note": "30-day Stage IV ending 12Z the day before the run vs the 2002-2024 normal"}
    for day in range(1, 6):
        f = live / f"day{day}_modelb20.npz"
        if not f.exists():
            continue
        with np.load(f) as z:
            fg = z["prob"].astype(float)
            pre, capped, src = precap_for(s, day, z)
        valid = (init + dt.timedelta(days=day - 1)).date()
        fgl = np.where(L, fg, 0.0)
        dd = {"valid": f"{valid:%Y-%m-%d}", "fg": {"bands": cat_bands(fgl, PROB_LEVELS), "lines": lines(fgl), "grid": b64(pct(fg)),
                                                    "bands_s": cell_bands(fgl, PROB_LEVELS), "lines_s": cell_lines(fgl)},
              "meta": (meta.get(str(day)) or {}).get("doctrine_gate") if isinstance(meta.get(str(day)), dict) else None}
        if enh_low() is not None:   # Enhanced band outline (ero/categories.py); absent while Enhanced is off
            fe = cat_lines(fgl, (enh_low(),))
            for x in fe:
                x["properties"] = {"enh": True, "lo": enh_low()}
            dd["fg"]["lines_enh"] = fe
        if pre is not None:
            dd["pre"] = {"bands": cat_bands(np.where(L, pre, 0.0), PROB_LEVELS), "grid": b64(pct(pre)), "source": src}
            d2b = "D2b" in str(dd["meta"] or "")  # section 71: Days 1-3 limited to Slight since 2026-10-30; else the 0.14 cap
            dd["capped"] = {"cells": cells(capped), "grid": b64(capped.astype(np.uint8)), "n": int((capped & L).sum()),
                            "rule": "d2b" if d2b else "cap14"}
        # issuances for this valid period: 08Z/16Z/20Z dated the run day; the Day 1 01Z update is dated the NEXT day
        cyc = {c: W[(c, d)] for c, d in W if d == day and c in (8, 16, 20)}  # IEM also lists odd cycles (e.g. -1)
        if day == 1:
            nxt = wpc_cycles(f"{init + dt.timedelta(days=1):%Y%m%d}")
            if (1, 1) in nxt:
                cyc[25] = nxt[(1, 1)]  # sorts after 20Z; shown as 01Z
        dd["wpc"] = {f"{c % 24:02d}Z": {"lines": lines(g.astype(float), (0.5, 1.5, 2.5, 3.5)), "grid": b64(g)} for c, g in sorted(cyc.items())}
        try:
            t = provisional.truth(valid)
        except Exception:
            traceback.print_exc()
            t = None
        if t is not None:
            dd["obs"] = {"points": points(t["obs"]), "grid": b64(t["obs"].astype(np.uint8)), "source": t["source"]}
        pp = pp_layer(valid)
        if pp is not None:
            dd["pp"] = pp
        raw = {}
        dd["fields"] = guidance(s, day, raw)
        if day <= 3 and pre is not None:  # sections 80-81: FFG-calibrated probability and the shadow first guess (display only)
            try:
                sh, _, _ = ffg80.shadow81(day, fg, pre, capped)
                fp = ffg80.ffg_prob(day, pre)  # likelihood layer: uncapped (the D2b ceiling is category logic, shown in fg_ffg)
                for key, arr in (("p_ffg", fp), ("fg_ffg", sh)):
                    fld = field(key, np.where(L, arr, np.nan))
                    if fld is not None:
                        dd["fields"][key] = fld
            except Exception:
                traceback.print_exc()
        if day in (2, 3):  # Days 2-3 afternoon update, T1+Q (sections 86/87/87b; scripts/live_update20.py, ~16:50Z cloud run)
            fu = C.OUTPUT / "updates" / f"{s}_u20" / f"day{day}_modelb20.npz"
            try:
                if fu.exists():
                    mu = json.loads((fu.parent / "meta_update.json").read_text()) if (fu.parent / "meta_update.json").exists() else {}
                    with np.load(fu) as zu:
                        fld = field("fg_u20", np.where(L, zu["prob"].astype(float), np.nan))
                        if fld is not None and "qmap_sha256" in mu:  # categories only from runs with Q (sections 87 / 87b)
                            fld["lines"] = lines(np.where(L, zu["prob"].astype(float), 0.0))
                    if fld is not None:
                        dd["fields"]["fg_u20"] = fld
                    late = [f"{k}: {v[:12].strip()}" for k, v in mu.get("lagged_inputs", {}).items()]   # e.g. "aigefs_06z: lagged 18 h"
                    if late:
                        dd["upd_late"] = late
            except Exception:
                traceback.print_exc()
        if day <= 3:  # impact-scale v3.3 of the Day 1 16Z / Days 2-3 ~17Z update (live_impact_overlay update; display only)
            fu = C.OUTPUT / "updates" / f"{s}_{'16z' if day == 1 else 'u20'}" / f"day{day}_impactov.npz"
            try:
                if fu.exists():
                    with np.load(fu) as zu:
                        gu = np.where(L, zu["prob"].astype(float), np.nan)
                        gur = np.where(L, zu["pre_refs"].astype(float), np.nan) if "pre_refs" in zu.files else None
                    fld = field("fg_imp_upd", gu)
                    if fld is not None:
                        fld["lines"] = lines(np.nan_to_num(gu, nan=0.0))
                        fld["lines_s"] = cell_lines(np.nan_to_num(gu, nan=0.0))
                        dd["fields"]["fg_imp_upd"] = fld
                        no_refs(dd, "fg_imp_upd", gur, rs["16z" if day == 1 else "u20"].get(str(day)))
            except Exception:
                traceback.print_exc()
        fi = LIVE / s / f"day{day}_impactov.npz"  # impact-scale shadow (display only; scripts/live_impact_overlay.py)
        try:
            if fi.exists():
                with np.load(fi) as zi:
                    gi = np.where(L, zi["prob"].astype(float), np.nan)
                    gp = np.where(L, zi["pre"].astype(float), np.nan) if "pre" in zi.files else None
                    gr = np.where(L, zi["pre_refs"].astype(float), np.nan) if "pre_refs" in zi.files else None   # before the REFS step
                    ht = zi["hatch"].astype(bool) & L if "hatch" in zi.files else None   # section 187: higher-end potential
                fld = field("fg_imp", gi)
                if fld is not None:
                    fld["lines"] = lines(np.nan_to_num(gi, nan=0.0))
                    fld["lines_s"] = cell_lines(np.nan_to_num(gi, nan=0.0))
                    dd["fields"]["fg_imp"] = fld
                    no_refs(dd, "fg_imp", gr, rs["fg_imp"].get(str(day)))
                    if ht is not None and ht.any():
                        dd["hiend"] = {"cells": cells(ht), "n": int(ht.sum())}
                # change since the previous run, on the same scale as the main map (until 2026-12-23 it compared the coverage-scale maps)
                fv = LIVE / f"{init - dt.timedelta(days=1):%Y%m%d}" / f"day{day + 1}_impactov.npz"
                if day < 5 and fv.exists():
                    with np.load(fv) as zv:
                        fc = field("chg", gi - np.where(L, zv["prob"].astype(float), np.nan))
                    if fc is not None:
                        dd["fields"]["chg"] = fc
                fp_ = field("fg_imp_pre", gp) if gp is not None else None
                if fp_ is not None:
                    dd["fields"]["fg_imp_pre"] = fp_
        except Exception:
            traceback.print_exc()
        try:  # limited calibration support (display only; section 72 strata): probabilities and categories untouched
            sup = support72.layer(day, valid.month, pre if pre is not None else fg, raw.get("cape"), raw.get("r_pk6"))
        except Exception:
            traceback.print_exc()
            sup = None
        if sup is not None:
            flag, idx, recs = sup
            dd["support"] = {"cells": cells(flag), "grid": b64(idx), "strata": recs, "n": int((flag & L).sum())}
        rec["days"][str(day)] = dd
    return rec


def refs_step(folder):
    """{day: {"applied", "source" or "reason"}} of the REFS / RRFS step (scripts/live_refs.py) of a run; {} when the step was not in use."""
    try:
        r = json.loads((folder / "meta_impactov.json").read_text()).get("refs_step") or {}
    except Exception:
        return {}
    return {k: v for k, v in r.items() if isinstance(v, dict)}


def no_refs(dd, key, g, st):
    """Add the map without the REFS step (comparison layer) and the source line of the step for one day."""
    if st:
        dd.setdefault("refs", {})[key] = st["source"] if st.get("applied") else f"not applied ({st.get('reason', 'unknown')})"
    fld = field(f"{key}_norefs", g) if g is not None else None
    if fld is not None:
        fld["lines"], fld["lines_s"] = lines(np.nan_to_num(g, nan=0.0)), cell_lines(np.nan_to_num(g, nan=0.0))
        dd["fields"][f"{key}_norefs"] = fld


def imp_hindcast(s):
    """meta_impactov.json of a run whose shadow is a hindcast (scripts/shadow_hindcast.py), else None."""
    try:
        m = json.loads((LIVE / s / "meta_impactov.json").read_text())
    except Exception:
        return None
    return m if (m.get("hindcast") or m.get("corrected")) else None


def run_health(s):
    """Health of an archived run for the page (2026-11-09 audit): status + the first warnings; None for runs archived
    before run health existed (2026-10-24)."""
    try:
        h = json.loads((LIVE / s / "meta.json").read_text()).get("health")
    except Exception:
        return None
    if not h:
        return None
    bad = [f"{k}: {v}" for k, v in h.get("components", {}).items() if v != "ok" and not str(v).startswith("skipped")]
    try:   # steps of the impact chain that failed and were skipped (2026-12-24 audit)
        from scripts.live_impact_overlay import step_errors
        imp = [f"impact {e}" for e in step_errors(json.loads((LIVE / s / "meta_impactov.json").read_text()))]
    except FileNotFoundError:
        imp = ["impact chain: not made"]
    return {"status": "DEGRADED" if imp and h.get("status") == "COMPLETE" else h.get("status"),
            "notes": [str(w)[:160] for w in (imp + bad + h.get("warnings", []))[:4]]}


EARLY = C.OUTPUT / "early"  # early preliminary run (workflow mode early; display only, never archived or scored)


FREEZE_DAYS = 10  # a run this old has final verification (UFVS final posting is valid + 5 days; Day 5 = init + 4)
FROZEN = "map_frozen.json"  # stored inside the run's archive directory (carried in the cloud state)


def _run_key(s):
    """Changes when this exporter or any file of the run changes (e.g. a shadow hindcast or a listed fix), or when the
    practically perfect layer of one of its valid days is (re)built."""
    h = hashlib.sha256(Path(__file__).read_bytes())
    if enh_low() is not None:   # Enhanced on/off or a new edge rebuilds every run
        h.update(f"enh:{enh_low()}".encode())
    for p in sorted((LIVE / s).iterdir()):
        if p.is_file() and p.name != FROZEN:
            h.update(f"{p.name}:{p.stat().st_size}".encode())
    for kind in ("16z", "u20"):   # impact-scale update layers (may arrive after the run froze)
        for f in sorted((C.OUTPUT / "updates" / f"{s}_{kind}").glob("day*_impactov.npz")):
            h.update(f"{kind}/{f.name}:{f.stat().st_size}".encode())
    d0 = dt.datetime.strptime(s, "%Y%m%d").date()
    for k in range(5):
        f = PP_DIR / f"{d0 + dt.timedelta(days=k):%Y%m%d}.npz"
        if f.exists():
            h.update(f"{f.name}:{f.stat().st_size}".encode())
    return h.hexdigest()[:16]


def export_cached(s):
    """export(s), reusing the frozen copy for runs older than FREEZE_DAYS when nothing has changed."""
    old = (dt.datetime.now(dt.timezone.utc).date() - dt.datetime.strptime(s, "%Y%m%d").date()).days > FREEZE_DAYS
    f = LIVE / s / FROZEN
    if old:
        key = _run_key(s)
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
            if rec.get("_key") == key:
                return rec, True
        except Exception:
            pass
    rec = export(s)
    if old:
        rec["_key"] = key
        try:
            f.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
        except Exception:
            traceback.print_exc()
    return rec, False


def main(n=0):
    """n = number of newest archived runs to export; 0 = every run with the v2.0 first guess (from 2026-10-14)."""
    global LIVE
    OUT.mkdir(parents=True, exist_ok=True)
    runs = sorted((p.name for p in LIVE.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit()
                   and (p / "day1_modelb20.npz").exists()), reverse=True)[:n or None]
    early = sorted((p.name for p in EARLY.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit()
                    and (p / "day1_modelb20.npz").exists() and p.name not in runs and (not runs or p.name > runs[0])),
                   reverse=True)[:1] if EARLY.is_dir() else []
    done, bad = [], []
    for s in early + runs:
        is_early = s in early
        base = LIVE
        try:
            if is_early:
                LIVE = EARLY
                rec, cached = export(s), False
                rec["early"] = True
            else:
                rec, cached = export_cached(s)
            (OUT / f"{s}.json").write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
            done.append({"init": s, "days": sorted(rec["days"]), "health": run_health(s), **({"early": True} if is_early else {}),
                         **({"imp_hindcast": rec["imp_hindcast"]} if rec.get("imp_hindcast") else {})})
            print(f"map: {s} ({(OUT / f'{s}.json').stat().st_size / 1e3:.0f} kB{', frozen copy' if cached else ''})", flush=True)
        except Exception:
            traceback.print_exc()
            bad.append(s)
        finally:
            LIVE = base
    keep = {f"{d['init']}.json" for d in done}
    for p in OUT.glob("*.json"):
        if p.name[:1] == "2" and p.name not in keep:
            p.unlink()  # older exported runs (regenerable); the overlays and scores.json stay
    (OUT / "inits.json").write_text(json.dumps({"runs": done, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")}), encoding="utf-8")
    shutil.copy2(PAGE, OUT / "index.html")
    for a in ASSETS:  # static overlays (scripts/map_assets_build.py)
        shutil.copy2(PAGE.with_name("map_assets") / a, OUT / a)
    print(f"map: {len(done)} runs -> {OUT}")
    if bad:   # the others are written; the exit code puts "map" on the status report's list of failed steps
        raise SystemExit(f"map: {len(bad)} run(s) not exported: {', '.join(bad)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
