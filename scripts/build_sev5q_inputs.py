"""Model B v0.3d/e inputs (VALIDATION.md section 30b): reforecast member 6-h QPF quantile-mapped to operational GEFS.

Per lead day (1-5) and season (DJF/MAM/JJA/SON, by init month), over Atlas-14-covered land cells: distributions of
member 6-h QPF from reforecast 2002-2019 and operational 2021-2024 (5 members each; 2025 excluded), accumulated as
fine histograms in one pass. 1000 quantile pairs at levels spaced evenly in log(1-p) from p = 0.5 to 0.99999 (below
the median 6-h QPF is ~0 everywhere; the tail is what matters for 100-yr amounts); mapping is linear between pairs,
from (0, 0) below the first pair, and values above the top pair are scaled by the top-pair ratio. Zeros stay zero.
Features are then rebuilt exactly as build_sev5_inputs.py into data/processed/sev5q_inputs (reforecast inits only).
    python -m scripts.build_sev5q_inputs       -> models/modelb_qmap.npz, data/processed/sev5q_inputs/*.npz
"""
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from ero import atlas14, config as C, gefs, grid
from scripts import build_sev_inputs as B
from scripts.build_sev5_inputs import NAMES
from scripts.refcst_pull import FHRS, path as refc_path

OUT = C.PROCESSED / "sev5q_inputs"
OUT.mkdir(parents=True, exist_ok=True)
QMAP = C.MODELS / "modelb_qmap.npz"
EDGES = np.concatenate([[0.0, 1e-3], np.geomspace(0.01, 600.0, 6000)])  # mm; first bin = exact zeros
LEVELS = 1 - np.geomspace(0.5, 1e-5, 1000)
SEASON = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
REF = (dt.date(2002, 7, 1), dt.date(2019, 12, 31))
OPS = (dt.date(2021, 1, 1), dt.date(2024, 12, 31))
_COVER = {}


def cover():
    if "c" not in _COVER:
        a = atlas14.load()
        _COVER["c"] = np.nonzero(grid.land_mask() & np.isfinite(a["ari100_24h"]))
    return _COVER["c"]


def members(d):
    """(5, nfhr, NY, NX) member 6-h QPF and fhrs for init date d, or None."""
    if d < dt.date(2021, 1, 1):
        p = refc_path(d)
        if not p.exists():
            return None
        z = np.load(p)
        return z["mem_apcp"].astype(np.float32), list(z["fhrs"])
    try:
        c = gefs.load_cycle(dt.datetime(d.year, d.month, d.day), ext=True)
    except FileNotFoundError:
        return None
    return c["mem_apcp"][:5].astype(np.float32), list(c["fhrs"])


def hist_one(d):
    m = members(d)
    if m is None:
        return None
    arr, fhrs = m
    cy, cx = cover()
    h = np.zeros((5, len(EDGES) - 1), np.int64)
    for day in (1, 2, 3, 4, 5):
        win = C.day_fhrs(day)
        if not all(f in fhrs for f in win):
            continue
        vals = np.nan_to_num(arr[:, [fhrs.index(f) for f in win]][..., cy, cx]).ravel()
        h[day - 1] = np.histogram(np.clip(vals, 0, 599.0), EDGES)[0]
    return SEASON[d.month], h


def quantiles(h):
    cdf = np.cumsum(h) / h.sum()
    # value at level p: interpolate within the bin where the CDF crosses p
    out = np.empty(len(LEVELS))
    for k, p in enumerate(LEVELS):
        i = int(np.searchsorted(cdf, p))
        lo = cdf[i - 1] if i else 0.0
        frac = (p - lo) / max(cdf[i] - lo, 1e-12)
        out[k] = EDGES[i] + frac * (EDGES[i + 1] - EDGES[i])
    return out


def build_map():
    days = {k: [a + dt.timedelta(days=i) for i in range((b - a).days + 1)] for k, (a, b) in (("ref", REF), ("ops", OPS))}
    H = {k: np.zeros((4, 5, len(EDGES) - 1), np.int64) for k in days}
    with ProcessPoolExecutor(6) as ex:
        for k, ds in days.items():
            n = 0
            for r in ex.map(hist_one, ds, chunksize=16):
                if r is not None:
                    H[k][r[0]] += r[1]; n += 1
            print(f"histograms {k}: {n} inits", flush=True)
    qr = np.zeros((4, 5, len(LEVELS))); qo = np.zeros_like(qr)
    for s in range(4):
        for d in range(5):
            qr[s, d], qo[s, d] = quantiles(H["ref"][s, d]), quantiles(H["ops"][s, d])
    np.savez_compressed(QMAP, levels=LEVELS, q_ref=qr, q_ops=qo, h_ref=H["ref"], h_ops=H["ops"], edges=EDGES)
    return qr, qo


def apply_map(x, qr, qo):
    """Map reforecast values x (any shape, mm) with one (lead, season) quantile pair set."""
    xr = np.concatenate([[0.0], qr]); yo = np.concatenate([[0.0], qo])
    keep = np.concatenate([[True], np.diff(xr) > 0])  # strictly increasing x for interp
    xr, yo = xr[keep], yo[keep]
    y = np.interp(x, xr, yo)
    top = x > xr[-1]
    y[top] = x[top] * (yo[-1] / xr[-1])
    y[x <= 0] = 0.0
    return y


_M = {}


def _init():
    B._init()
    z = np.load(QMAP)
    _M["r"], _M["o"] = z["q_ref"], z["q_ops"]


def one(d):
    p = OUT / f"{d:%Y%m%d}.npz"
    if p.exists():
        return "exists"
    m = members(d)
    if m is None:
        return "no_refcst"
    arr, fhrs = m
    arr = np.nan_to_num(arr)
    s = SEASON[d.month]
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    out = {}
    for day in (1, 2, 3, 4, 5):
        idx = [fhrs.index(f) for f in C.day_fhrs(day)]
        mapped = arr.copy()
        mapped[:, idx] = apply_map(arr[:, idx], _M["r"][s, day - 1], _M["o"][s, day - 1]).astype(np.float32)
        w = B.window(mapped, fhrs, day)
        F = B.ens_stats(w, "g5") if w is not None else {f"g5_{n}": nan for n in NAMES}
        for k in ("g5_rmax24", "g5_rmax6"):
            F[k + "_n5"] = np.where(np.isnan(F[k]), np.nan,
                                    ndi.maximum_filter(np.nan_to_num(F[k], nan=-1), 5, mode="nearest"))
        for k, v in F.items():
            out[f"{day}_{k}"] = np.asarray(v, np.float32)
    part = p.with_name(p.stem + ".partial.npz")
    np.savez_compressed(part, **out)
    part.replace(p)
    return "ok"


def main():
    qr, qo = build_map() if not QMAP.exists() else (np.load(QMAP)["q_ref"], np.load(QMAP)["q_ops"])
    for s, name in enumerate(("DJF", "MAM", "JJA", "SON")):
        for d in (0, 2, 4):
            k = [int(np.searchsorted(LEVELS, p)) for p in (0.99, 0.999, 0.9999)]
            print(f"{name} Day {d + 1}: ref q99/q99.9/q99.99 {np.round(qr[s, d, k], 1)} mm -> ops {np.round(qo[s, d, k], 1)} mm",
                  flush=True)
    days = [REF[0] + dt.timedelta(days=i) for i in range((REF[1] - REF[0]).days + 1)]
    with ProcessPoolExecutor(4, initializer=_init) as ex:
        res = list(ex.map(one, days, chunksize=16))
    print({r: res.count(r) for r in sorted(set(res))})
    print("== DONE sev5q inputs", flush=True)


if __name__ == "__main__":
    main()
