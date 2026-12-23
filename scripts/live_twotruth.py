"""Live two-truth scorecard (2026-10-15): first guess, impact layer and WPC 08Z on coverage and on impacts.

Coverage truth = the viewer's verification for the day (final or provisional UFVS, MRMS stand-in only when nothing is
posted — flagged). Impact truth = NWS flash flood warnings (IEM storm-based FF.W polygons valid in the 12Z-12Z window,
intersecting the 0.5-deg cell) OR UFVS report layers (LSR flash/regular, USGS) when posted. Days 1-3, rolling 7 and 30
valid days whose window is over. Metrics independent of nominal probabilities: category-resolution skill, POD and
precision at SLGT+ (15%) and MDT+ (40%). Look-only; official scores stay in scripts/score_live.py.
Called by scripts/viewer.py (table under the live reliability table). Cache: data/processed/ffw_live/<valid>.npz.
"""
import datetime as dt
import io
import zipfile

import numpy as np
import pandas as pd
import requests
import shapefile
from shapely import STRtree, box
from shapely.geometry import shape
from shapely.validation import make_valid

from ero.categories import EDGES
from ero import config as C, grid, ufvs

FFW_DIR = C.PROCESSED / "ffw_live"
MAJ_DIR = C.PROCESSED / "ffw_live_maj"
IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py"
THR = list(EDGES)                 # ero/categories.py
LIVE, SHADOW = C.OUTPUT / "live", C.OUTPUT
_TREE = None


def _tree():
    global _TREE
    if _TREE is None:
        _TREE = STRtree([box(lo - .25, la - .25, lo + .25, la + .25) for la, lo in zip(grid.LAT2D.ravel(), grid.LON2D.ravel())])
    return _TREE


def ffw_grids(valids):
    """{valid date: bool grid} of FFW-warned cells; finished days (window end + 1 day) are cached."""
    FFW_DIR.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    out, need = {}, []
    for v in valids:
        f = FFW_DIR / f"{v:%Y%m%d}.npz"
        if f.exists():
            out[v] = np.load(f)["obs"].astype(bool)
        else:
            need.append(v)
    if not need:
        return out
    g = _fetch(need)[0]
    for v in need:
        out[v] = g[v]
        if now > dt.datetime.combine(v, dt.time(12)) + dt.timedelta(days=2):  # warnings final: cache
            np.savez_compressed(FFW_DIR / f"{v:%Y%m%d}.npz", obs=g[v].astype(np.uint8))
    return out


def _fetch(need):
    """IEM FF.W polygons -> ({valid: any-overlap grid}, {valid: majority-of-duration grid}) for ERO days `need`.
    Majority (section 128): a warning counts only for the ERO day (12Z-12Z) holding the largest part of its duration."""
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    sts = dt.datetime.combine(min(need), dt.time(0)) - dt.timedelta(days=1)
    ets = min(now, dt.datetime.combine(max(need), dt.time(12)) + dt.timedelta(days=1))
    r = requests.get(IEM, params=dict(accept="shapefile", sts=f"{sts:%Y-%m-%dT%H:%MZ}", ets=f"{ets:%Y-%m-%dT%H:%MZ}",
                                      limitps=1, phenomena="FF", significance="W", limit1=1), timeout=(20, 600))
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    rd = shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), dbf=io.BytesIO(z.read(stem + ".dbf")),
                          shx=io.BytesIO(z.read(stem + ".shx")))
    names = [f[0] for f in rd.fields[1:]]
    t = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M")
    g = {v: np.zeros((grid.NY, grid.NX), bool) for v in need}
    gm = {v: np.zeros((grid.NY, grid.NX), bool) for v in need}
    tg = {v: (np.zeros((grid.NY, grid.NX), bool), np.zeros((grid.NY, grid.NX), bool)) for v in need}  # (CON, CAT), majority
    for sr in rd.iterShapeRecords():
        rec = dict(zip(names, sr.record))
        try:
            b, e = t(rec["POLY_BEG"]), t(rec["POLY_END"])
            idx = _tree().query(make_valid(shape(sr.shape.__geo_interface__)), predicate="intersects")
        except Exception:
            continue
        ov = {}
        d = (b - dt.timedelta(hours=12)).date()
        while dt.datetime.combine(d, dt.time(12)) < e:
            w0 = dt.datetime.combine(d, dt.time(12))
            h = (min(e, w0 + dt.timedelta(days=1)) - max(b, w0)).total_seconds() / 3600
            if h > 0:
                ov[d] = h
            d += dt.timedelta(days=1)
        best = max(ov, key=ov.get) if ov else None
        for v in need:
            ws = dt.datetime.combine(v, dt.time(12))
            if b < ws + dt.timedelta(days=1) and e > ws:
                g[v].flat[idx] = True
                if v == best:
                    gm[v].flat[idx] = True
                    tag = str(rec.get("DAMAGTAG") or "").upper()
                    if tag in ("CONSIDERABLE", "CATASTROPHIC"):
                        tg[v][tag == "CATASTROPHIC"].flat[idx] = True
    _fetch.tags = tg   # damage tags on the majority timing for the same days (section 128; scripts/pp_live.py)
    return g, gm


def ffw_majority(valids):
    """{valid date: (any-overlap grid, majority-timing grid)}; research scoring only (section 128), separate cache
    data/processed/ffw_live_maj so the live table's ffw_live cache is untouched. Finished days are cached."""
    MAJ_DIR.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    out, need = {}, []
    for v in valids:
        f = MAJ_DIR / f"{v:%Y%m%d}.npz"
        if f.exists():
            with np.load(f) as z:
                out[v] = (z["obs"].astype(bool), z["maj"].astype(bool))
        else:
            need.append(v)
    if need:
        g, gm = _fetch(need)
        for v in need:
            out[v] = (g[v], gm[v])
            if now > dt.datetime.combine(v, dt.time(12)) + dt.timedelta(days=2):
                np.savez_compressed(MAJ_DIR / f"{v:%Y%m%d}.npz", obs=g[v].astype(np.uint8), maj=gm[v].astype(np.uint8))
    return out


def report_grid(v):
    """UFVS report layers (LSR flash/regular, USGS) from the final or provisional posting, or None."""
    from ero import provisional
    for d in (ufvs.RAW_DIR, provisional.PRELIM_UFVS):
        saved, ufvs.RAW_DIR = ufvs.RAW_DIR, d
        try:
            rep = ufvs._rasterize_day(v, ["LSRFLASH", "LSRREG", "USGS"])
        finally:
            ufvs.RAW_DIR = saved
        if rep is not None:
            return rep
    return None


def _grid(paths, key="prob"):
    for p in paths:
        if p.exists():
            with np.load(p) as z:
                return z[key]
    return None


def forecasts(init, day, wpc_for):
    s = f"{init:%Y%m%d}"
    fg = _grid([LIVE / s / f"day{day}_modelb20.npz", SHADOW / "modelb_shadow" / s / f"day{day}_modelb20.npz"])
    imp = _grid([LIVE / s / f"day{day}_impact.npz", SHADOW / "impact_shadow" / s / f"day{day}_impact.npz"])
    w = wpc_for(s)
    return {"First guess": None if fg is None else np.searchsorted(THR, fg, side="right"),
            "Impact layer": None if imp is None else np.searchsorted(THR, imp, side="right"),
            "WPC 08Z": None if w is None or w.get(day) is None else w[day]}


def res_skill(cat, y):
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    t = pd.DataFrame({"c": cat, "y": y})
    o = t.groupby("c").y.transform("mean").to_numpy()
    return 1 - np.sum((o - y) ** 2) / np.sum((y.mean() - y) ** 2)


def table(obs_for, wpc_for, today=None, windows=(7, 30), data=None):
    """HTML table; obs_for(date) -> dict(obs, source, final) or None (the viewer's truth); wpc_for(init str).
    data: a list to fill with the same numbers (one dict per window, truth and product) for the site's Scores tab."""
    L = grid.land_mask()
    today = today or dt.datetime.now(dt.timezone.utc).date()
    valids = [today - dt.timedelta(days=k) for k in range(1, max(windows) + 2)]
    cov = {}
    for v in valids:
        t = obs_for(v)
        if t is not None:
            cov[v] = (t["obs"] & L, "MRMS" in t["source"])
    valids = sorted(cov)
    if not valids:
        return "<p class='m'>two-truth scorecard: no finished days yet</p>"
    ffw = ffw_grids(valids)
    imp = {}
    for v in valids:
        rep = report_grid(v)
        imp[v] = (ffw[v] | (rep if rep is not None else False)) & L
    recs = []
    for v in valids:
        for day in (1, 2, 3):
            init = dt.datetime.combine(v - dt.timedelta(days=day - 1), dt.time(0))
            F = forecasts(init, day, wpc_for)
            for prod, c in F.items():
                if c is None:
                    continue
                recs.append(dict(valid=v, day=day, prod=prod, cat=c[L], cov=cov[v][0][L], imp=imp[v][L]))
    have = {}
    for r in recs:
        have.setdefault((r["valid"], r["day"]), set()).add(r["prod"])
    common = {k for k, s in have.items() if len(s) == 3}  # compare products on the same day/lead pairs only
    recs = [r for r in recs if (r["valid"], r["day"]) in common]
    if not recs:
        return "<p class='m'>two-truth scorecard: no day/lead with all three products yet</p>"
    rows = []
    for w in windows:
        lo = today - dt.timedelta(days=w)
        n_mrms = sum(1 for v in valids if v >= lo and cov[v][1])
        for truth, nm in (("cov", "coverage (UFVS)"), ("imp", "impacts (FFW + reports)")):
            cells = []
            for prod in ("First guess", "Impact layer", "WPC 08Z"):
                q = [r for r in recs if r["prod"] == prod and r["valid"] >= lo]
                if not q:
                    cells.append("<td class='m'>-</td>")
                    continue
                cat = np.concatenate([r["cat"] for r in q]); y = np.concatenate([r[truth] for r in q]).astype(float)
                rs = res_skill(cat, y)
                part, num = [], {}
                for lv in (2, 3):
                    m = cat >= lv
                    pod = y[m].sum() / max(y.sum(), 1)
                    prec = y[m].mean() if m.any() else np.nan
                    part.append(f"{pod:.2f}/{'-' if np.isnan(prec) else f'{prec:.2f}'}")
                    num[lv] = [round(float(pod), 3), None if np.isnan(prec) else round(float(prec), 3)]   # caught, right when drawn
                nd = len({(r['valid'], r['day']) for r in q})
                if data is not None:
                    data.append(dict(days=w, truth=truth, prod=prod, slgt=num[2], mdt=num[3], n=nd, radar=n_mrms if truth == "cov" else 0))
                cells.append(f"<td>{'-' if np.isnan(rs) else f'{rs:.3f}'}<br><span class='m'>SLGT+ {part[0]} &middot; MDT+ {part[1]} &middot; {nd} day-leads</span></td>")
            note = f" <span class='m'>({n_mrms} d MRMS stand-in)</span>" if truth == "cov" and n_mrms else ""
            rows.append(f"<tr><th class='v'>last {w} days, {nm}{note}</th>{''.join(cells)}</tr>")
    return ("<h3 style='margin:18px 0 4px'>Two-truth scorecard (Days 1-3 pooled, look-only)</h3><div class='m' style='margin:0 0 6px;max-width:none'>"
            "Coverage = UFVS (provisional until final); impacts = flash flood warnings (IEM polygons in the 12Z-12Z window) or "
            "UFVS report layers. Top number: category-resolution skill (higher is better, independent of nominal probabilities); "
            "below: POD/precision at SLGT+ and MDT+ and day-leads scored (only valid day/lead pairs where all three products exist). "
            "First guess and impact layer as issued (backfilled before they went live).</div><table class='rel'><tr><th class='v'></th><th>First guess</th><th>Impact layer</th><th>WPC 08Z</th></tr>"
            + "".join(rows) + "</table>")


if __name__ == "__main__":
    from scripts import viewer as V
    print(table(V.obs_for, V.wpc_for).replace("<br>", "\n").replace("</tr>", "\n"))
