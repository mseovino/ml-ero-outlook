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
from shapely import set_precision
from shapely.geometry import Polygon, box, mapping
from shapely.ops import unary_union

from ero import config as C, grid, plot, provisional, wpc
from scripts import ffg80, support72

LIVE = C.OUTPUT / "live"
OUT = C.OUTPUT / "viewer" / "map"
PRECAP = C.PROCESSED / "map_precap"
PAGE = Path(__file__).with_name("map_page.html")
PROB_LEVELS = [0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01]
CAT_LEVELS = (0.05, 0.15, 0.40, 0.70)  # ERO category lines (smoothing floors only at these, not at the .25/.55 color bands)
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
    """Smoothed category bands as GeoJSON features (same upsampling and land mask as the PNG maps)."""
    if field is None or not np.isfinite(field).any():
        return []
    lons, lats, f = plot._upsample(np.nan_to_num(field.astype(float), nan=0.0))
    # cells set exactly ON a level by a rule (e.g. the shadow's .40 MDT floor, .15 SLGT floor, .05 MRGL line) would
    # contour as zero-width slivers (invisible); give each such cell its own footprint just above that level
    a = np.nan_to_num(np.asarray(field, float), nan=0.0)
    on = np.zeros_like(a)
    # one-sided: a rule's "just below" value (small-area caps .399 / .149 / .049) must NOT be lifted over the level
    for x in (v for v in levels if abs(v) < 1e8):
        on = np.where((a >= x) & (a - x < 1e-3), np.maximum(on, x + 1e-4), on)
    if on.any():
        ri = np.clip(np.rint(np.arange(len(lats)) / plot.ZOOM).astype(int), 0, grid.NY - 1)
        rj = np.clip(np.rint(np.arange(len(lons)) / plot.ZOOM).astype(int), 0, grid.NX - 1)
        f = np.where(np.isfinite(f), np.maximum(f, on[np.ix_(ri, rj)]), f)
    if not np.nanmax(f) >= levels[0]:
        return []
    fig, ax = plt.subplots()
    cs = ax.contourf(lons, lats, f, levels=levels)
    feats = []
    for i, path in enumerate(cs.get_paths()):
        rings = [r for r in path.to_polygons() if len(r) >= 4]
        if not rings:
            continue
        g = unary_union(_rings_to_polys(rings)).simplify(tol)
        if g.is_empty:
            continue
        g = set_precision(g, prec)
        feats.append({"type": "Feature", "properties": {"band": i, "lo": levels[i]}, "geometry": mapping(g)})
    plt.close(fig)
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
    """Outlines of field >= each level (category 1..4) - for overlays drawn as lines."""
    feats = []
    for c, lv in enumerate(levels, 1):
        for f in bands(field, [lv, 1e9]):
            f["properties"] = {"cat": c}
            feats.append(f)
    return feats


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
    "fg_u20": dict(label="Days 2-3 update, ~17Z (experimental: 12Z GEFS + 06Z AI; outlines = categories, verified sections 87/87b)",
                   group="Outlook", unit="%", pal="prob", fmt="pct", levels=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01], s=0.01, o=0),
    "q_aigefs": dict(label="AIGEFS mean 24-h QPF", group="Rainfall guidance", unit="in", pal="qpf", fmt="in",
                     levels=[0.1, 0.25, 0.5, 1, 1.5, 2, 3, 1e9], s=0.02, o=0),
    "q_aifs": dict(label="AIFS 24-h QPF", group="Rainfall guidance", unit="in", pal="qpf", fmt="in",
                   levels=[0.1, 0.25, 0.5, 1, 1.5, 2, 3, 1e9], s=0.02, o=0),
    "q_gefs": dict(label="GEFS mean 24-h QPF", group="Rainfall guidance", unit="in", pal="qpf", fmt="in",
                   levels=[0.1, 0.25, 0.5, 1, 1.5, 2, 3, 1e9], s=0.02, o=0),
    "q_hrrr": dict(label="HRRR 24-h QPF (Day 1)", group="Rainfall guidance", unit="in", pal="qpf", fmt="in",
                   levels=[0.1, 0.25, 0.5, 1, 1.5, 2, 3, 1e9], s=0.02, o=0),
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
    out = {"bands": bands(np.where(np.isfinite(a), a, fill), sp["levels"], 0.03, 0.01) if key != "chg" else bands_div(a, sp["levels"]),
           "grid": b64(enc)}
    if sp.get("pal") in ("prob", "qpf"):  # display-only smoothed fills ("Smooth fills" toggle); the grid stays exact
        out["bands_s"] = bands(np.nan_to_num(smooth(a, CAT_LEVELS if sp["pal"] == "prob" else sp["levels"]), nan=fill), sp["levels"], 0.03, 0.01)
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
        fgs = np.nan_to_num(smooth(np.where(L, fg, np.nan)), nan=0.0)
        dd = {"valid": f"{valid:%Y-%m-%d}", "fg": {"bands": bands(fg, PROB_LEVELS), "lines": lines(fg), "grid": b64(pct(fg)),
                                                    "bands_s": bands(fgs, PROB_LEVELS), "lines_s": lines(fgs)},
              "meta": (meta.get(str(day)) or {}).get("doctrine_gate") if isinstance(meta.get(str(day)), dict) else None}
        if pre is not None:
            dd["pre"] = {"bands": bands(pre, PROB_LEVELS), "grid": b64(pct(pre)), "source": src}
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
            except Exception:
                traceback.print_exc()
        fi = LIVE / s / f"day{day}_impactov.npz"  # impact-scale shadow (display only; scripts/live_impact_overlay.py)
        try:
            if fi.exists():
                with np.load(fi) as zi:
                    gi = np.where(L, zi["prob"].astype(float), np.nan)
                    gp = np.where(L, zi["pre"].astype(float), np.nan) if "pre" in zi.files else None
                fld = field("fg_imp", gi)
                if fld is not None:
                    fld["lines"] = lines(np.nan_to_num(gi, nan=0.0))
                    fld["lines_s"] = lines(np.nan_to_num(smooth(gi), nan=0.0))
                    dd["fields"]["fg_imp"] = fld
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
    return {"status": h.get("status"), "notes": [str(w)[:160] for w in (bad + h.get("warnings", []))[:4]]}


EARLY = C.OUTPUT / "early"  # early preliminary run (workflow mode early; display only, never archived or scored)


FREEZE_DAYS = 10  # a run this old has final verification (UFVS final posting is valid + 5 days; Day 5 = init + 4)
FROZEN = "map_frozen.json"  # stored inside the run's archive directory (carried in the cloud state)


def _run_key(s):
    """Changes when this exporter or any file of the run changes (e.g. a shadow hindcast or a listed fix)."""
    h = hashlib.sha256(Path(__file__).read_bytes())
    for p in sorted((LIVE / s).iterdir()):
        if p.is_file() and p.name != FROZEN:
            h.update(f"{p.name}:{p.stat().st_size}".encode())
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
    done = []
    for s in early + runs:
        is_early = s in early
        base = LIVE
        try:
            if is_early:
                LIVE = EARLY
            rec, cached = export(s), False
            if not is_early:
                rec, cached = export_cached(s)
            if is_early:
                rec["early"] = True
            (OUT / f"{s}.json").write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
            done.append({"init": s, "days": sorted(rec["days"]), "health": run_health(s), **({"early": True} if is_early else {}),
                         **({"imp_hindcast": rec["imp_hindcast"]} if rec.get("imp_hindcast") else {})})
            print(f"map: {s} ({(OUT / f'{s}.json').stat().st_size / 1e3:.0f} kB{', frozen copy' if cached else ''})", flush=True)
        except Exception:
            traceback.print_exc()
        finally:
            LIVE = base
    keep = {f"{d['init']}.json" for d in done}
    for p in OUT.glob("*.json"):
        if p.name != "inits.json" and p.name not in keep:
            p.unlink()  # older exported runs (regenerable)
    (OUT / "inits.json").write_text(json.dumps({"runs": done, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")}), encoding="utf-8")
    shutil.copy2(PAGE, OUT / "index.html")
    for a in ("bounds.json", "cities.json", "cwa.json"):  # static overlays (scripts/map_assets_build.py)
        shutil.copy2(PAGE.with_name("map_assets") / a, OUT / a)
    print(f"map: {len(done)} runs -> {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
