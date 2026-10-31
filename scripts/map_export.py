"""Interactive map (user request 2026-10-30, after section 70): per run, GeoJSON category bands and raw grids for the
first guess, the model before the low-CAPE doctrine cap, the capped cells, WPC's issuances, verification and 30-day
rain vs normal; a Leaflet page (scripts/map_page.html) shows them as toggleable layers.
    python -m scripts.map_export [n_inits]   -> output/viewer/map/{index.html, inits.json, <init>.json}
The pre-cap field comes from day{N}_modelb20.npz (saved by live_modelb since 2026-10-30); older runs are recomputed with
live_modelb.run into data/processed/map_precap and used only if that recomputation reproduces the archived first guess.
"""
import base64
import datetime as dt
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

LIVE = C.OUTPUT / "live"
OUT = C.OUTPUT / "viewer" / "map"
PRECAP = C.PROCESSED / "map_precap"
PAGE = Path(__file__).with_name("map_page.html")
PROB_LEVELS = [0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01]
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


def bands(field, levels):
    """Smoothed category bands as GeoJSON features (same upsampling and land mask as the PNG maps)."""
    if field is None or not np.isfinite(field).any():
        return []
    lons, lats, f = plot._upsample(np.nan_to_num(field.astype(float), nan=0.0))
    if not np.nanmax(f) >= levels[0]:
        return []
    fig, ax = plt.subplots()
    cs = ax.contourf(lons, lats, f, levels=levels)
    feats = []
    for i, path in enumerate(cs.get_paths()):
        rings = [r for r in path.to_polygons() if len(r) >= 4]
        if not rings:
            continue
        g = unary_union(_rings_to_polys(rings)).simplify(0.01)
        if g.is_empty:
            continue
        g = set_precision(g, 0.001)
        feats.append({"type": "Feature", "properties": {"band": i, "lo": levels[i]}, "geometry": mapping(g)})
    plt.close(fig)
    return feats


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


def pct(p):
    p = np.asarray(p, float)
    return np.where(np.isfinite(p), np.clip(np.rint(p * 100), 0, 100), 255)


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
            live_modelb.run(dt.datetime.strptime(s, "%Y%m%d"), d, v12_dir=live, base="v20", v20_dir=live)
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
           "wet": None, "days": {}}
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
        dd = {"valid": f"{valid:%Y-%m-%d}", "fg": {"bands": bands(fg, PROB_LEVELS), "lines": lines(fg), "grid": b64(pct(fg))},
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
        rec["days"][str(day)] = dd
    return rec


def main(n=7):
    OUT.mkdir(parents=True, exist_ok=True)
    runs = sorted((p.name for p in LIVE.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit()
                   and (p / "day1_modelb20.npz").exists()), reverse=True)[:n]
    done = []
    for s in runs:
        try:
            rec = export(s)
            (OUT / f"{s}.json").write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
            done.append({"init": s, "days": sorted(rec["days"])})
            print(f"map: {s} ({(OUT / f'{s}.json').stat().st_size / 1e3:.0f} kB)", flush=True)
        except Exception:
            traceback.print_exc()
    keep = {f"{d['init']}.json" for d in done}
    for p in OUT.glob("*.json"):
        if p.name != "inits.json" and p.name not in keep:
            p.unlink()  # older exported runs (regenerable)
    (OUT / "inits.json").write_text(json.dumps({"runs": done, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")}), encoding="utf-8")
    shutil.copy2(PAGE, OUT / "index.html")
    print(f"map: {len(done)} runs -> {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
