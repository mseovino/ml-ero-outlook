"""CSU-MLP excessive rainfall probabilities (Colorado State University Machine Learning Probabilities, GEFS v2022), as
posted on WPC's public FTP (https://ftp-wpc.ncep.noaa.gov/schumacher/). Comparison only: never a model input.
Two versions: "ari" (EXQPF_DAYd_PROBS_FV3GEFSR_V2022_GEFSO_*, the FFG / ARI exceedance target) and "ufvs"
(..._V2022_UFVS_GEFSO_*, trained on UFVS). 00Z runs; Days 1-5; probabilities 0-1 for the 12Z-12Z ERO day.
    python -m scripts.csu_mlp download [YYYYMMDD]   -> data/raw/csu_mlp/*.grib2 (00Z, Days 1-5, both versions; from date)
    python -m scripts.csu_mlp build                 -> data/processed/csu_mlp.npz (on the 0.5-deg grid)
"""
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from ero import config as C, grid

URL = "https://ftp-wpc.ncep.noaa.gov/schumacher/"
RAW = C.RAW / "csu_mlp"
OUT = C.PROCESSED / "csu_mlp.npz"
PAT = re.compile(r"EXQPF_DAY([1-5])_PROBS_FV3GEFSR_V2022_(UFVS_)?GEFSO_(\d{8})00\.grib2")


def listing():
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    return sorted(set(m.group(0) for m in PAT.finditer(r.text)))


def _get(name):
    p = RAW / name
    if p.exists() and p.stat().st_size > 1000:
        return 0
    for k in range(3):
        try:
            r = requests.get(URL + name, timeout=120)
            r.raise_for_status()
            tmp = p.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(p)
            return len(r.content)
        except Exception as ex:
            if k == 2:
                print(f"{name}: failed ({ex})", flush=True)
                return -1
            time.sleep(5 * (k + 1))


def download(since="20250101"):
    RAW.mkdir(parents=True, exist_ok=True)
    names = [n for n in listing() if PAT.match(n).group(3) >= since]
    print(f"CSU-MLP: {len(names)} files listed (00Z, Days 1-5, both versions, from {since})", flush=True)
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(_get, names))
    print(f"downloaded {sum(1 for r in res if r > 0)} new ({sum(r for r in res if r > 0) / 1e6:.0f} MB), "
          f"already had {res.count(0)}, failed {res.count(-1)}", flush=True)


def _read(path):
    """Probability on the 0.5-deg grid (bilinear from CSU's 0.47-deg grid; NaN outside it)."""
    import eccodes
    from scipy.interpolate import RegularGridInterpolator
    with open(path, "rb") as f:
        h = eccodes.codes_grib_new_from_file(f)
        try:
            ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
            v = eccodes.codes_get_values(h).reshape(nj, ni)
            la = eccodes.codes_get_array(h, "latitudes").reshape(nj, ni)[:, 0]
            lo = eccodes.codes_get_array(h, "longitudes").reshape(nj, ni)[0, :]
        finally:
            eccodes.codes_release(h)
    lo = np.where(lo > 180, lo - 360, lo)
    v = np.where((v < 0) | (v > 1.0001), np.nan, v)
    f = RegularGridInterpolator((la[::-1], lo), v[::-1], bounds_error=False, fill_value=np.nan)
    return f(np.column_stack([grid.LAT2D.ravel(), grid.LON2D.ravel()])).reshape(grid.NY, grid.NX).astype(np.float32)


def build():
    files = sorted(RAW.glob("*.grib2"))
    keys, P = [], []
    for p in files:
        m = PAT.match(p.name)
        if not m:
            continue
        try:
            P.append(_read(p))
        except Exception as ex:
            print(f"{p.name}: unreadable ({ex})", flush=True)
            continue
        keys.append((int(m.group(3)), int(m.group(1)), "ufvs" if m.group(2) else "ari"))
    k = np.array(keys, dtype=[("init", "i4"), ("day", "i1"), ("version", "U4")])
    np.savez_compressed(OUT, init=k["init"], day=k["day"], version=k["version"], prob=np.array(P, np.float16))
    print(f"wrote {OUT}: {len(keys)} grids, inits {k['init'].min()}..{k['init'].max()}", flush=True)


def grids(version="ari"):
    """{(valid YYYYMMDD, day): probability grid} for one version."""
    import datetime as dt
    z = np.load(OUT)
    out = {}
    for i, d, ver, p in zip(z["init"], z["day"], z["version"], z["prob"]):
        if ver != version:
            continue
        v = int(f"{dt.datetime.strptime(str(i), '%Y%m%d') + dt.timedelta(days=int(d) - 1):%Y%m%d}")
        out[(v, int(d))] = p.astype(np.float32)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "download":
        download(*(sys.argv[2:3]))
    elif cmd == "build":
        build()
    else:
        raise SystemExit(__doc__)
