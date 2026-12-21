"""Section 197c (audit): does WPC's own practically perfect file react to flash flood reports that no served UFVS layer has?
Days with most flash flood reports more than 1 deg from every UFVS observation; controls = land cells just as far from both. Up to 24 days, about 1 minute.
    python -m scripts.s197c_wpc_pp_knows"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from scipy import ndimage as ndi
from shapely import contains_xy, make_valid
from shapely.geometry import shape

from ero import config as C, grid, ufvs
import datetime as dt


def pp(v):
    d = dt.datetime.strptime(str(v), "%Y%m%d").date()
    r = requests.get(ufvs._url("PP", d), timeout=40, headers={"User-Agent": "ero-briefing-client"})
    return v, r.json() if r.status_code == 200 else None


def field(j):
    g = np.zeros((grid.NY, grid.NX))
    for ge, pr in ufvs._geometries(j):
        try:
            lo = float(str(pr.get("title", "")).split("-")[0])
        except ValueError:
            continue
        for part in ([ge] if ge["type"] == "Polygon" else [{"type": "Polygon", "coordinates": c} for c in ge.get("coordinates", [])]):
            try:
                m = contains_xy(make_valid(shape(part)), grid.LON2D, grid.LAT2D)
            except Exception:
                m = contains_xy(shape(part).buffer(0), grid.LON2D, grid.LAT2D)
            g[m] = np.maximum(g[m], lo)
    return g


def main():
    """Clusters (8-connected, 3+ cells) made only of flash flood reports, against clusters made only of the regular-report layer, both more than
    2 cells from every other UFVS observation. Same size range, so the smoothing in the WPC map treats them alike."""
    L = grid.land_mask()
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    r = r[(r.eroday >= 20240701) & (r.typetext == "FLASH FLOOD")]
    FL = {int(v): x for v, x in r.groupby("eroday")}
    c = {"flash reports only": [], "regular-report layer only": []}
    big = np.ones((3, 3))
    for v in sorted(FL):
        d = dt.datetime.strptime(str(v), "%Y%m%d").date()
        rain, reg = ufvs._rasterize_day(d, ["ST4gFFG", "ST4gARI", "USGS"]), ufvs._rasterize_day(d, ["LSRREG"])
        if rain is None or reg is None:
            continue
        x = FL[v]
        f = grid.points_within(x.lat.values.astype(float), x.lon.values.astype(float))
        for n, m, o in (("flash reports only", f, rain | reg), ("regular-report layer only", reg, rain | f)):
            lab, k = ndi.label(m & L, big)
            near = ndi.binary_dilation(o, big, 2)
            for q in range(1, k + 1):
                a = lab == q
                if a.sum() >= 3 and not (a & near).any():
                    c[n].append((int(a.sum()), v, a))
    print({n: len(x) for n, x in c.items()})
    pick = {n: sorted(x, key=lambda t: -t[0])[:45] for n, x in c.items()}
    vs = sorted({t[1] for x in pick.values() for t in x})
    with ThreadPoolExecutor(6) as ex:
        J = {v: None if j is None else field(j) for v, j in ex.map(pp, vs)}
    for n, x in pick.items():
        x = [t for t in x if J[t[1]] is not None]
        mx = [J[v][a].max() for _, v, a in x]
        print(f"{n}: {len(x)} clusters of {min(t[0] for t in x)}-{max(t[0] for t in x)} cells; WPC PP reaches 5% in {sum(q >= 5 for q in mx)}; highest band "
              + " ".join(f"{v}:{q:.0f}({k})" for (k, v, _), q in zip(x, mx)))


if __name__ == "__main__":
    main()
