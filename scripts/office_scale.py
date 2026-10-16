"""Office-scale category check (2026-10-15, measurement only; WPC decks: "MRGL: ~75%+ never produce an LSR in the CWA;
SLGT: LSR in the CWA ~20-50%; MDT: almost all produce LSRs, usually with watches").

Per valid day, lead (Days 1-3) and NWS office (CWA, data/raw/nws_cwa/w_16ap26.zip): the product's highest category over
the 0.5-deg cells whose centres fall in the CWA (our deployed first guess, out of sample; WPC 08Z). Outcomes: any flood
or flash-flood LSR in the CWA (UFVS LSRFLASH / LSRREG points, 12Z-12Z), any flash-flood LSR, any flood watch (IEM
FA.A / FF.A issued by that WFO and valid in the window; data/raw/watch_iem).
    python -m scripts.office_scale   -> output/office_scale.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import io
import json
import zipfile

import numpy as np
import pandas as pd
import shapefile
from shapely import STRtree, points
from shapely.geometry import shape

from ero import config as C, grid, ufvs

REPORT = C.OUTPUT / "office_scale.txt"
THR = [0.05, 0.15, 0.40, 0.70]
CAT = ["none", "MRGL", "SLGT", "MDT", "HIGH"]


def cwas():
    z = zipfile.ZipFile(C.RAW / "nws_cwa" / "w_16ap26.zip")
    r = shapefile.Reader(shp=io.BytesIO(z.read("w_16ap26.shp")), dbf=io.BytesIO(z.read("w_16ap26.dbf")),
                         shx=io.BytesIO(z.read("w_16ap26.shx")))
    names = [f[0] for f in r.fields[1:]]
    out = []
    for sr in r.iterShapeRecords():
        rec = dict(zip(names, sr.record))
        g = shape(sr.shape.__geo_interface__)
        b = g.bounds
        if b[1] > 23 and b[3] < 51 and b[0] > -126 and b[2] < -65:
            out.append((rec["CWA"], g))
    return out


def lsr_points(v, layer):
    p = ufvs.RAW_DIR / f"{layer}_{v:%Y%m%d}.geojson"
    if not p.exists():
        return None
    pts = []
    for geom, _ in ufvs._geometries(json.loads(p.read_text())):
        if geom.get("type") == "MultiPoint":
            pts += geom["coordinates"]
        elif geom.get("type") == "Point":
            pts.append(geom["coordinates"])
    return np.array(pts, float).reshape(-1, 2)


def watch_days():
    """{(valid date, WFO)} with a flood / flash flood watch valid in the 12Z-12Z window."""
    t = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M")
    out = set()
    for p in sorted((C.RAW / "watch_iem").glob("watch_*.zip")):
        z = zipfile.ZipFile(p)
        stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
        r = shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), dbf=io.BytesIO(z.read(stem + ".dbf")),
                             shx=io.BytesIO(z.read(stem + ".shx")))
        names = [f[0] for f in r.fields[1:]]
        for rec in r.iterRecords():
            rec = dict(zip(names, rec))
            try:
                b, e = t(rec["ISSUED"]), t(rec["EXPIRED"])
            except Exception:
                continue
            d = (b - dt.timedelta(hours=12)).date()
            while dt.datetime.combine(d, dt.time(12)) < e:
                ws = dt.datetime.combine(d, dt.time(12))
                if b < ws + dt.timedelta(days=1) and e > ws:
                    out.add((d, rec["WFO"]))
                d += dt.timedelta(days=1)
    return out


def main():
    from scripts.early_detect import CACHE
    from scripts.habit_layer import deployed_base
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    C_ = cwas()
    tree = STRtree([g for _, g in C_])
    ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    pc = points(grid.LON2D.ravel(), grid.LAT2D.ravel())
    hit = tree.query(pc, predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    L = grid.land_mask()
    cell_cwa[~L] = ""
    z = np.load(CACHE)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    base = deployed_base(fr, z, yw)
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    watches = watch_days()
    df = pd.DataFrame({k: z[k] for k in ("day", "valid", "iy", "ix")})
    df["p"] = base
    rows = []
    pos = np.flatnonzero((df.day <= 3).to_numpy())  # .indices are positions in the filtered frame
    for (v, d), j in df.iloc[pos].groupby(["valid", "day"]).indices.items():
        idx = pos[j]
        vd = dt.datetime.strptime(str(v), "%Y%m%d").date()
        fl, ff = lsr_points(vd, "LSRREG"), lsr_points(vd, "LSRFLASH")
        if fl is None or ff is None or (int(v), int(d)) not in W:
            continue
        g = np.zeros((grid.NY, grid.NX), np.float32)
        g[df.iy.values[idx], df.ix.values[idx]] = np.nan_to_num(df.p.values[idx])
        ours = np.searchsorted(THR, g, side="right")
        wpc = W[(int(v), int(d))]
        lsr_c, flash_c = set(), set()
        for pts, s in ((fl, lsr_c), (ff, lsr_c), (ff, flash_c)):
            if len(pts):
                h = tree.query(points(pts[:, 0], pts[:, 1]), predicate="within")
                s.update(ids[k] for k in h[1])
        for c in set(cell_cwa.flat) - {""}:
            m = cell_cwa == c
            rows.append(dict(valid=vd, day=int(d), cwa=c, ours=int(ours[m].max()), pmax=float(g[m].max()), wpc=int(wpc[m].max()),
                             lsr=c in lsr_c, flash=c in flash_c, watch=(vd, c) in watches))
    t = pd.DataFrame(rows)
    lines = [f"Office-scale check: {t.valid.nunique()} valid days ({t.valid.min()}..{t.valid.max()}), {t.cwa.nunique()} CWAs, "
             "Days 1-3. Per category: CWA-days, share with any flood/flash LSR, any flash LSR, any flood watch.",
             "Doctrine (WPC decks): MRGL ~<=25% LSR; SLGT ~20-50%; MDT almost all; watches MRGL usually none, SLGT occasionally, MDT most."]
    for d in (1, 2, 3):
        lines.append(f"\n== Day {d}")
        q = t[t.day == d]
        for prod in ("ours", "wpc"):
            parts = []
            for k in range(0, 5):
                s = q[q[prod] == k]
                if len(s):
                    parts.append(f"{CAT[k]} n={len(s)} LSR {s.lsr.mean():.0%} flash {s.flash.mean():.0%} watch {s.watch.mean():.0%}")
            lines.append(f"   {'first guess' if prod == 'ours' else 'WPC 08Z':11s}: " + " | ".join(parts))
    lines.append("\nBy our CWA peak probability (Days 1-3 pooled; ours before the Model B HIGH gate): CWA-days, LSR, watch")
    for lo, hi in ((0.05, 0.15), (0.15, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 0.70), (0.70, 1.01)):
        s = t[(t.pmax >= lo) & (t.pmax < hi)]
        lines.append(f"   {lo:.2f}-{hi:.2f}: n={len(s)} LSR {s.lsr.mean():.0%} watch {s.watch.mean():.0%}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
