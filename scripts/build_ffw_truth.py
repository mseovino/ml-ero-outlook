"""Impact truth from NWS flash flood warnings (IEM storm-based FF.W polygons, 2021-09 .. 2026-10).

A 0.5-deg cell verifies for an ERO day (12Z-12Z) when any FFW polygon intersects the cell's box while the polygon is
valid (POLY_BEG < window end and POLY_END > window start). "sig" = only warnings with a CONSIDERABLE or CATASTROPHIC
damage tag. Source: data/raw/ffw_iem/ffw_<year>.zip (mesonet.agron.iastate.edu watchwarn.py, phenomena FF, sig W,
limit1 storm-based, downloaded 2026-10-14). -> data/processed/ffw_truth.npz (dates, obs, sig; uint8 [n, NY, NX])
    python -m scripts.build_ffw_truth
    python -m scripts.build_ffw_truth hist   # 2007-10-01 .. 2019-12-31 from data/raw/ffw_iem_hist -> ffw_truth_hist.npz
    python -m scripts.build_ffw_truth fa     # areal Flood Warnings (FA.W) from data/raw/fa_iem -> fa_truth(_hist).npz
"""
import datetime as dt
import io
import zipfile

import numpy as np
import shapefile
from shapely import STRtree, box
from shapely.geometry import shape
from shapely.validation import make_valid

from ero import config as C, grid

SRC = C.RAW / "ffw_iem"
OUT = C.PROCESSED / "ffw_truth.npz"


def records(src=SRC, phenom="FF"):
    for p in sorted(src.glob(f"{'ffw' if phenom == 'FF' else phenom.lower()}_*.zip")):
        z = zipfile.ZipFile(p)
        stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
        r = shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), dbf=io.BytesIO(z.read(stem + ".dbf")),
                             shx=io.BytesIO(z.read(stem + ".shx")))
        names = [f[0] for f in r.fields[1:]]
        for sr in r.iterShapeRecords():
            rec = dict(zip(names, sr.record))
            if rec["PHENOM"] != phenom or rec["SIG"] != "W" or rec["GTYPE"] != "P":
                continue
            yield rec, sr.shape


def main(src=SRC, out=OUT, d0=dt.date(2021, 9, 1), d1=dt.date(2026, 10, 13), phenom="FF"):
    t = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M")
    cells = [box(lo - 0.25, la - 0.25, lo + 0.25, la + 0.25) for la, lo in zip(grid.LAT2D.ravel(), grid.LON2D.ravel())]
    tree = STRtree(cells)
    hits = {}  # valid date -> (set of flat cells, set of sig cells)
    n = 0
    for rec, shp in records(src, phenom):
        try:
            g = make_valid(shape(shp.__geo_interface__))
            b, e = t(rec["POLY_BEG"]), t(rec["POLY_END"])
        except Exception:
            continue
        n += 1
        idx = tree.query(g, predicate="intersects")
        if not len(idx):
            continue
        sig = str(rec.get("DAMAGTAG") or "").upper() in ("CONSIDERABLE", "CATASTROPHIC")
        d = (b - dt.timedelta(hours=12)).date()  # first ERO day whose window contains the polygon start
        while dt.datetime.combine(d, dt.time(12)) < e:
            ws = dt.datetime.combine(d, dt.time(12))
            if b < ws + dt.timedelta(days=1) and e > ws:
                h = hits.setdefault(int(f"{d:%Y%m%d}"), (set(), set()))
                h[0].update(idx.tolist())
                if sig:
                    h[1].update(idx.tolist())
            d += dt.timedelta(days=1)
    dates = [int(f"{d0 + dt.timedelta(days=k):%Y%m%d}") for k in range((d1 - d0).days + 1)]
    obs = np.zeros((len(dates), grid.NY, grid.NX), np.uint8)
    sg = np.zeros_like(obs)
    for k, v in enumerate(dates):
        if v in hits:
            a, s = hits[v]
            obs[k].flat[list(a)] = 1
            sg[k].flat[list(s)] = 1
    L = grid.land_mask()
    np.savez_compressed(out, dates=np.array(dates), obs=obs, sig=sg)
    print(f"{out}: {n} polygons, {len(dates)} days, verified cell-days {int(obs[:, L].sum())} "
          f"(sig {int(sg[:, L].sum())}); days with any FFW {int((obs.reshape(len(dates), -1).max(1) > 0).sum())}")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["fa"]:  # areal Flood Warnings (FA.W; IEM, downloaded 2026-10-30, user OK) - truth-gap check
        main(C.RAW / "fa_iem", C.PROCESSED / "fa_truth.npz", dt.date(2021, 9, 1), dt.date(2026, 10, 29), "FA")
        main(C.RAW / "fa_iem", C.PROCESSED / "fa_truth_hist.npz", dt.date(2007, 10, 1), dt.date(2019, 12, 31), "FA")
    elif sys.argv[1:] == ["hist"]:
        main(C.RAW / "ffw_iem_hist", C.PROCESSED / "ffw_truth_hist.npz", dt.date(2007, 10, 1), dt.date(2019, 12, 31))
    else:
        main()
