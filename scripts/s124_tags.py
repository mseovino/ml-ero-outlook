"""Section 124.1: FFW damage tags per 0.5-deg cell and ERO day (12Z-12Z): CON (CONSIDERABLE), CAT (CATASTROPHIC).
Sep 2021 - 2026-10-13 from data/raw/ffw_iem (scripts/build_ffw_truth.records); 2026-10-01 - 2026-11-28 from one IEM fetch.
    python -m scripts.s124_tags   -> data/processed/ffw_tags.npz (dates, con, cat; uint8 [n, NY, NX])
"""
import datetime as dt
import io
import zipfile

import numpy as np
import requests
import shapefile
from shapely import STRtree, box
from shapely.geometry import shape
from shapely.validation import make_valid

from ero import config as C, grid
from scripts.build_ffw_truth import records

OUT = C.PROCESSED / "ffw_tags.npz"
IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py"
FETCH0, FETCH1 = dt.datetime(2026, 9, 30), dt.datetime(2026, 11, 29, 12)


def fetched():
    r = requests.get(IEM, params=dict(accept="shapefile", sts=f"{FETCH0:%Y-%m-%dT%H:%MZ}", ets=f"{FETCH1:%Y-%m-%dT%H:%MZ}",
                                      limitps=1, phenomena="FF", significance="W", limit1=1), timeout=600)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    stem = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    rd = shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), dbf=io.BytesIO(z.read(stem + ".dbf")),
                          shx=io.BytesIO(z.read(stem + ".shx")))
    names = [f[0] for f in rd.fields[1:]]
    for sr in rd.iterShapeRecords():
        rec = dict(zip(names, sr.record))
        if rec.get("PHENOM", "FF") == "FF" and rec.get("SIG", "W") == "W" and rec.get("GTYPE", "P") == "P":
            yield rec, sr.shape


def main():
    t = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M")
    tree = STRtree([box(lo - .25, la - .25, lo + .25, la + .25) for la, lo in zip(grid.LAT2D.ravel(), grid.LON2D.ravel())])
    d0, d1, cut = dt.date(2021, 9, 1), dt.date(2026, 11, 28), dt.date(2026, 10, 1)
    dates = [d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1)]
    di = {d: i for i, d in enumerate(dates)}
    con = np.zeros((len(dates), grid.NY, grid.NX), np.uint8)
    cat = np.zeros_like(con)
    n = {"raw": 0, "fetch": 0}
    for src, it in (("raw", records()), ("fetch", fetched())):
        for rec, shp in it:
            tag = str(rec.get("DAMAGTAG") or "").upper()
            if tag not in ("CONSIDERABLE", "CATASTROPHIC"):
                continue
            try:
                b, e = t(rec["POLY_BEG"]), t(rec["POLY_END"])
                idx = tree.query(make_valid(shape(shp.__geo_interface__)), predicate="intersects")
            except Exception:
                continue
            d = (b - dt.timedelta(hours=12)).date()
            while dt.datetime.combine(d, dt.time(12)) < e:
                # raw archive for days before the cut, the fetch from the cut on (no double source per day)
                if d in di and ((src == "raw") == (d < cut)):
                    (cat if tag == "CATASTROPHIC" else con)[di[d]].flat[idx] = 1
                    n[src] += 1
                d += dt.timedelta(days=1)
    np.savez_compressed(OUT, dates=np.array([int(f"{d:%Y%m%d}") for d in dates]), con=con, cat=cat)
    print(f"wrote {OUT}: {len(dates)} days, polygon-days {n}; CON cell-days {int(con.sum())}, CAT cell-days {int(cat.sum())}")
    # check vs ffw_truth(_ext) sig
    from scripts.s116_highend import sig_truth
    SIG = sig_truth()
    bad = tot = 0
    for d, i in di.items():
        v = int(f"{d:%Y%m%d}")
        if v in SIG:
            tot += 1
            bad += int(((con[i] | cat[i]).astype(bool) != SIG[v]).sum())
    print(f"check vs ffw_truth sig on {tot} overlapping days: {bad} differing cells")


if __name__ == "__main__":
    main()
