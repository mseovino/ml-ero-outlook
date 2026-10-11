"""NOAA Atlas 14 100-year precipitation frequency (partial-duration series, point estimates) on the 0.5-degree grid.

Source: https://hdsc.nws.noaa.gov/pub/hdsc/data/<region>/<region>100yr{06,24}ha.zip — ArcInfo ASCII grids, 30-arc-second,
units 1/1000 inch. CONUS regions: sa (semiarid SW), sw (California), inw (interior NW), tx, mw, orb (Ohio basin),
se, ne. Washington/Oregon have no Atlas 14 (older Atlas 2 only) and are left missing here (flag "a14_missing").
Per 0.5-degree cell: mean and 25th percentile of the 30-sec values inside the cell (mm). Model B's severity test
("high confidence in >= 100-yr rain", WPC practice) uses these thresholds.
    python -m ero.atlas14      -> data/processed/atlas14_100yr.npz
"""
import io
import zipfile

import numpy as np
import requests

from . import config as C, grid

REGIONS = ["sa", "sw", "inw", "tx", "mw", "orb", "se", "ne"]
DURS = {"06": "6h", "24": "24h"}
RAW = C.RAW / "atlas14"
OUT = C.PROCESSED / "atlas14_100yr.npz"
RAW.mkdir(parents=True, exist_ok=True)


def fetch(region, dur):
    p = RAW / f"{region}100yr{dur}ha.zip"
    if not p.exists() or p.stat().st_size < 10_000:
        r = requests.get(f"https://hdsc.nws.noaa.gov/pub/hdsc/data/{region}/{region}100yr{dur}ha.zip", timeout=600)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def read_grid(p):
    z = zipfile.ZipFile(p)
    for n in z.namelist():
        raw = z.read(n)
        if raw[:5].lower() == b"ncols":
            break
    else:
        raise ValueError(f"no ASCII grid in {p}")
    head = raw[:400].decode(errors="ignore").split("\n")[:6]
    h = {ln.split()[0].lower(): float(ln.split()[1]) for ln in head}
    body = np.loadtxt(io.BytesIO(raw), skiprows=6, dtype=np.float32)
    body[body <= h["nodata_value"]] = np.nan
    return h, body / 1000.0 * 25.4  # 1/1000 in -> mm


def to_cells(h, v):
    """Mean and 25th percentile of 30-sec values per 0.5-deg cell (cell centres at grid.LATS/LONS)."""
    nr, nc = v.shape
    lat = h["yllcorner"] + (nr - 0.5 - np.arange(nr)) * h["cellsize"]
    lon = h["xllcorner"] + (np.arange(nc) + 0.5) * h["cellsize"]
    iy = np.rint((grid.LATS[0] - lat) / C.RES).astype(int)
    ix = np.rint((lon - grid.LONS[0]) / C.RES).astype(int)
    mean = np.full((grid.NY, grid.NX), np.nan, np.float32)
    q25 = np.full((grid.NY, grid.NX), np.nan, np.float32)
    count = np.zeros((grid.NY, grid.NX), np.int32)
    for y in np.unique(iy[(iy >= 0) & (iy < grid.NY)]):
        rows = v[iy == y]
        for x in np.unique(ix[(ix >= 0) & (ix < grid.NX)]):
            vals = rows[:, ix == x].ravel()
            vals = vals[np.isfinite(vals)]
            if len(vals):
                mean[y, x], q25[y, x], count[y, x] = vals.mean(), np.percentile(vals, 25), len(vals)
    return mean, q25, count


def build():
    out = {}
    for dur, name in DURS.items():
        acc_m = np.zeros((grid.NY, grid.NX)); acc_q = np.zeros((grid.NY, grid.NX)); w = np.zeros((grid.NY, grid.NX))
        for r in REGIONS:
            h, v = read_grid(fetch(r, dur))
            m, q, c = to_cells(h, v)
            ok = c > 0
            acc_m[ok] += m[ok] * c[ok]; acc_q[ok] += q[ok] * c[ok]; w[ok] += c[ok]
            print(f"  {r} {name}: {int(ok.sum())} cells, max {np.nanmax(m):.0f} mm", flush=True)
        out[f"ari100_{name}"] = np.where(w > 0, acc_m / np.maximum(w, 1), np.nan).astype(np.float32)
        out[f"ari100_{name}_q25"] = np.where(w > 0, acc_q / np.maximum(w, 1), np.nan).astype(np.float32)
    L = grid.land_mask()
    out["a14_missing"] = (L & ~np.isfinite(out["ari100_24h"])).astype(np.uint8)
    np.savez_compressed(OUT, **out)
    print(f"saved {OUT}: land cells with Atlas 14 {int((L & np.isfinite(out['ari100_24h'])).sum())}/{int(L.sum())}; "
          f"missing {int(out['a14_missing'].sum())}")


def load():
    return dict(np.load(OUT)) if OUT.exists() else None


if __name__ == "__main__":
    build()
