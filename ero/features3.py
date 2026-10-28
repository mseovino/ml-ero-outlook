"""v3 predictors: identical definitions for the GEFSv12 reforecast (2002-2019) and operational GEFS (2020+).

Inputs come from ero.gefs3 caches: control-member environment (surface CAPE/CIN, specific humidity, winds,
temperature, PWAT, soil moisture, surface pressure) and 5-member QPF. Antecedent rainfall comes from Stage IV.
Optional `e31` (31-member QPF from the operational v2 cache) adds full-ensemble probabilities when present;
they are NaN for reforecast years so the model can learn to use them only when they exist.
"""
import datetime as dt
import os

import numpy as np
from scipy import ndimage as ndi

from . import config as C, grid
from .features import IN, _DX, _DY, _disk, _div, _z_std, finish_climatology, psfc_mean

G = 9.81


def _rh_from_q(q, t_k, p_hpa):
    e = q * p_hpa / (0.622 + 0.378 * q)
    es = 6.112 * np.exp(17.67 * (t_k - 273.15) / (t_k - 29.65))
    return np.clip(100 * e / es, 0, 100)


def pwat_climatology3(cycles):
    """Monthly per-gridpoint mean/std of window-mean control PWAT; cycles = iterable of (init, cycle dict)."""
    s = np.zeros((12, grid.NY, grid.NX))
    s2 = np.zeros_like(s)
    n = np.zeros(12)
    for init, c in cycles:
        pw = c["ctl_pwat"].mean(0)
        s[init.month - 1] += pw
        s2[init.month - 1] += pw ** 2
        n[init.month - 1] += 1
    return finish_climatology(s, s2, n)


# ---------------- antecedent Stage IV rain on the analysis grid ----------------
_CELL = None


def _cell_index():
    """Flat 0.5-deg cell index for every HRAP pixel (-1 outside the domain)."""
    global _CELL
    if _CELL is None:
        from . import stage4
        geo = np.load(stage4.GEO_PATH)
        lat, lon = geo["lat"], np.where(geo["lon"] > 180, geo["lon"] - 360, geo["lon"])
        iy = np.rint((C.LAT_MAX - lat) / C.RES).astype(int)
        ix = np.rint((lon - C.LON_MIN) / C.RES).astype(int)
        ok = (iy >= 0) & (iy < grid.NY) & (ix >= 0) & (ix < grid.NX)
        _CELL = np.where(ok, iy * grid.NX + ix, -1).ravel()
    return _CELL


def _to_grid(v):
    idx = _cell_index()
    v = v.ravel()
    ok = (idx >= 0) & np.isfinite(v)
    n = grid.NY * grid.NX
    s = np.bincount(idx[ok], v[ok], minlength=n)
    c = np.bincount(idx[ok], minlength=n)
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, idx[ok], v[ok])
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    mx = np.where(c > 0, mx, np.nan)
    return mean.reshape(grid.NY, grid.NX).astype(np.float32), mx.reshape(grid.NY, grid.NX).astype(np.float32)


def antecedent_stage4(init_date):
    """Observed rain before the forecast: Stage IV 24-h and 72-h totals ending 12Z the day before init
    (available well before the 00Z GEFS is used). Missing days give NaN features."""
    from . import stage4
    days = [init_date - dt.timedelta(days=k) for k in (2, 3, 4)]  # ERO-day totals ending 12Z on D-1, D-2, D-3
    q = []
    for d in days:
        x = stage4.load_day(d)
        q.append(None if x is None else x[0])
    out = {}
    if q[0] is not None:
        out["st4_q24_mean"], out["st4_q24_max"] = _to_grid(q[0])
    else:
        out["st4_q24_mean"] = out["st4_q24_max"] = np.full((grid.NY, grid.NX), np.nan, np.float32)
    if all(x is not None for x in q):
        out["st4_q72_mean"], out["st4_q72_max"] = _to_grid(np.nansum(np.stack(q), axis=0))
    else:
        out["st4_q72_mean"] = out["st4_q72_max"] = np.full((grid.NY, grid.NX), np.nan, np.float32)
    out["st4_q72_mean_max5"] = ndi.maximum_filter(np.nan_to_num(out["st4_q72_mean"]), size=5, mode="nearest")
    return out


# ---------------- features ----------------
def _qpf_features(m, prefix=""):
    """m: (members, 4 six-hour buckets, NY, NX) in mm."""
    F = {}
    tot, mx6 = m.sum(1), m.max(1)
    mean = tot.mean(0)
    F[f"{prefix}qpf_mean24"] = mean
    F[f"{prefix}qpf_mem_max"] = tot.max(0)
    F[f"{prefix}qpf_mem_std"] = tot.std(0)
    F[f"{prefix}qpf_6max_mean"] = mx6.mean(0)
    for s in (3, 5, 9):
        F[f"{prefix}qpf_mean24_max{s}"] = ndi.maximum_filter(mean, size=s, mode="nearest")
    F[f"{prefix}qpf_mean24_avg9"] = ndi.uniform_filter(mean, 9, mode="nearest")
    for thr in (0.5, 1, 2, 3):
        F[f"{prefix}p24_ge{thr}in"] = (tot >= thr * IN).mean(0)
    for thr in (1, 2):
        F[f"{prefix}p6_ge{thr}in"] = (mx6 >= thr * IN).mean(0)
    for r in (1, 2, 3):
        fp = _disk(r)[None]
        nb24 = ndi.maximum_filter(tot, footprint=fp, mode="nearest")
        nb6 = ndi.maximum_filter(mx6, footprint=fp, mode="nearest")
        for thr in (1, 2, 3):
            F[f"{prefix}pnb{r}_24_ge{thr}in"] = (nb24 >= thr * IN).mean(0)
        for thr in (1, 2):
            F[f"{prefix}pnb{r}_6_ge{thr}in"] = (nb6 >= thr * IN).mean(0)
    return F


FC_ANTE = os.environ.get("ERO_FC_ANTE", "0") == "1"
FC_ANTE_KEYS = ["fcante_mean", "fcante_mean_max5", "fcante_memmax", "fcante_memstd", "fcante_prevday_mean",
                "fcante_frac_gt25"]


def _fc_antecedent(c, day):
    """Rain the GEFS (5 members) forecasts for the outlook's earlier days (12Z init+0.5 d .. start of this day).
    The member spread and agreement are included so the model can learn when to trust it. NaN for Day 1."""
    if day == 1:
        return {k: np.full((grid.NY, grid.NX), np.nan, np.float32) for k in FC_ANTE_KEYS}
    fh = list(c["fhrs"])
    m = np.nan_to_num(c["mem5_apcp"].astype(np.float32))
    prior = [fh.index(f) for d in range(1, day) for f in C.day_fhrs(d)]
    prev = [fh.index(f) for f in C.day_fhrs(day - 1)]
    tot = m[:, prior].sum(1)  # (members, NY, NX) mm
    out = {"fcante_mean": tot.mean(0), "fcante_memmax": tot.max(0), "fcante_memstd": tot.std(0),
           "fcante_prevday_mean": m[:, prev].sum(1).mean(0), "fcante_frac_gt25": (tot > 25.4).mean(0)}
    out["fcante_mean_max5"] = ndi.maximum_filter(out["fcante_mean"], size=5, mode="nearest")
    return {k: out[k].astype(np.float32) for k in FC_ANTE_KEYS}  # fixed column order for the parquet writer


def day_features3(c, day, valid_date, clim, ante=None, e31=None):
    fh = list(c["fhrs"])
    win = C.day_fhrs(day)
    ii = [fh.index(f) for f in win]
    g = lambda k: c[f"ctl_{k}"][ii].astype(np.float32)
    F = {}

    # --- QPF (5 members; plus 31 members when available) ---
    F.update(_qpf_features(np.nan_to_num(c["mem5_apcp"][:, ii].astype(np.float32))))
    if e31 is not None:
        F.update(_qpf_features(np.nan_to_num(e31[:, ii].astype(np.float32)), prefix="e31_"))
    elif e31 is None:
        F.update({f"e31_{k}": np.full((grid.NY, grid.NX), np.nan, np.float32)
                  for k in _qpf_features(np.zeros((2, 4, grid.NY, grid.NX), np.float32))})

    # --- forecast antecedent rain: GEFS QPF on the outlook's earlier days (experiment; ERO_FC_ANTE=1) ---
    if FC_ANTE:
        F.update(_fc_antecedent(c, day))

    # --- moisture ---
    pw = g("pwat")
    F["pwat_max"], F["pwat_mean"] = pw.max(0), pw.mean(0)
    F["pwat_max_max5"] = ndi.maximum_filter(F["pwat_max"], size=5, mode="nearest")
    mo = valid_date.month - 1
    F["pwat_anom"] = (F["pwat_mean"] - clim["mean"][mo]) / clim["std"][mo]
    t850, t700, t500 = g("t850"), g("t700"), g("t500")
    q850, q700, q500 = g("q850"), g("q700"), g("q500")
    rh850, rh700, rh500 = _rh_from_q(q850, t850, 850), _rh_from_q(q700, t700, 700), _rh_from_q(q500, t500, 500)
    F["rh850_mean"], F["rh700_mean"] = rh850.mean(0), rh700.mean(0)
    F["rh_deep_mean"] = ((rh850 + rh700 + rh500) / 3).mean(0)

    # --- instability (surface-based, identical in both eras) ---
    cape = np.nan_to_num(g("cape"))
    F["cape_max"], F["cape_mean"] = cape.max(0), cape.mean(0)
    F["cin_max"] = g("cin").max(0)

    # --- low-level moisture transport & convergence ---
    u850, v850 = g("u850"), g("v850")
    qu, qv = q850 * u850 * 1e3, q850 * v850 * 1e3
    mf = np.hypot(qu, qv)
    F["mflux850_max"], F["mflux850_mean"] = mf.max(0), mf.mean(0)
    F["qu850_mean"], F["qv850_mean"] = qu.mean(0), qv.mean(0)
    F["mflux850_max_max5"] = ndi.maximum_filter(F["mflux850_max"], size=5, mode="nearest")
    mfc = -_div(qu, qv) * 1e5
    F["mfc850_max"], F["mfc850_mean"] = mfc.max(0), mfc.mean(0)
    F["mflux850_ngrad"] = np.gradient(F["mflux850_mean"], axis=0) / _DY * 1e5
    F["w850_min"] = g("w850").min(0)
    F["z500_mean"] = g("z500").mean(0)
    u700, v700, u500, v500 = g("u700"), g("v700"), g("u500"), g("v500")
    ivt_u = (q850 * u850 * 225 + q700 * u700 * 175 + q500 * u500 * 200) * 100 / G
    ivt_v = (q850 * v850 * 225 + q700 * v700 * 175 + q500 * v500 * 200) * 100 / G
    F["ivt_max"] = np.hypot(ivt_u, ivt_v).max(0)
    F["ivt_max_max5"] = ndi.maximum_filter(F["ivt_max"], size=5, mode="nearest")

    # --- training / backbuilding: cloud-layer wind, Corfidi/MBE vectors, flow vs boundary ---
    clu = (u850 + u700 + u500 + g("u300")) / 4
    clv = (v850 + v700 + v500 + g("v300")) / 4
    mbu, mbv = clu - u850, clv - v850
    cl_spd, mbe = np.hypot(clu, clv), np.hypot(mbu, mbv)
    F["cloud_wind_spd"] = cl_spd.mean(0)
    F["mbe_spd_min"], F["mbe_spd_mean"] = mbe.min(0), mbe.mean(0)
    F["cl_mbe_cos"] = ((clu * mbu + clv * mbv) / np.maximum(cl_spd * mbe, 1e-3)).mean(0)
    wdir = np.arctan2(-clu.mean(0), -clv.mean(0))
    F["cl_dir_sin"], F["cl_dir_cos"] = np.sin(wdir), np.cos(wdir)
    F["llj_inflow"] = np.hypot(u850, v850).max(0)
    gx, gy = np.gradient(t850, axis=-1) / _DX, -np.gradient(t850, axis=-2) / _DY
    gmag = np.hypot(gx, gy)
    F["t850_grad_max"] = gmag.max(0) * 1e5
    along = np.abs(clu * gy - clv * gx) / np.maximum(gmag * cl_spd, 1e-9)
    F["flow_parallel_boundary"] = (along * (gmag * 1e5 > 0.5)).max(0)

    # --- upper-level forcing ---
    u250, v250 = g("u250"), g("v250")
    F["jet250_spd_max"] = np.hypot(u250, v250).max(0)
    F["div250_max"] = _div(u250, v250).max(0) * 1e5
    F["vort500_max"] = (np.gradient(v500, axis=-1) / _DX + np.gradient(u500, axis=-2) / _DY).max(0) * 1e5

    # --- terrain, soil, warm-cloud depth ---
    elev = 44330.8 * (1 - (psfc_mean(c, "ctl_psfc") / 101325.0) ** 0.190263)
    F["elev"] = elev
    F["elev_std5"] = np.sqrt(np.maximum(ndi.uniform_filter(elev ** 2, 5) - ndi.uniform_filter(elev, 5) ** 2, 0))
    dzdx, dzdy = np.gradient(elev, axis=1) / _DX, -np.gradient(elev, axis=0) / _DY
    F["slope"] = np.hypot(dzdx, dzdy) * 1e3
    F["upslope_mflux_max"] = np.maximum(q850 * (u850 * dzdx + v850 * dzdy) * 1e6, 0).max(0)
    F["soilw"] = c["ctl_soilw"][ii[0]].astype(np.float32)
    fz = np.full(t850.shape, np.nan, np.float32)
    for (p1, ta), (p2, tb) in zip([(850.0, t850), (700.0, t700)], [(700.0, t700), (500.0, t500)]):
        hit = np.isnan(fz) & (ta >= 273.15) & (tb < 273.15)
        frac = (ta - 273.15) / np.maximum(ta - tb, 1e-3)
        fz = np.where(hit, _z_std(p1) + frac * (_z_std(p2) - _z_std(p1)), fz)
    fz = np.where(np.isnan(fz) & (t500 >= 273.15), _z_std(500.0), fz)
    fz = np.where(np.isnan(fz), elev, fz)
    t2 = g("t2m")
    rh2 = np.clip(_rh_from_q(g("q2m"), t2, c["ctl_psfc"][ii].astype(np.float32) / 100), 1, 100)
    td = 1 / (1 / t2 - 1.844e-4 * np.log(rh2 / 100))
    F["warm_cloud_depth"] = (fz - (elev + 125.0 * (t2 - td))).mean(0)

    # --- 12-h tendencies (surges precede extreme events) ---
    pairs = [(fh.index(t), fh.index(t - 12)) for t in win if t - 12 in fh]
    mf_all = c["ctl_q850"] * np.hypot(c["ctl_u850"], c["ctl_v850"]) * 1e3
    for name, arr in (("pwat", c["ctl_pwat"]), ("cape", np.nan_to_num(c["ctl_cape"])), ("mflux850", mf_all)):
        F[f"{name}_d12_max"] = np.max([arr[a] - arr[b] for a, b in pairs], axis=0)

    # --- antecedent observed rain ---
    if ante is not None:
        F.update(ante)

    # --- static / calendar ---
    F["lat"], F["lon"], F["region_id"] = grid.LAT2D, grid.LON2D, grid.REGION_ID
    doy = valid_date.timetuple().tm_yday
    F["doy_sin"] = np.full((grid.NY, grid.NX), np.sin(2 * np.pi * doy / 365.25))
    F["doy_cos"] = np.full((grid.NY, grid.NX), np.cos(2 * np.pi * doy / 365.25))
    F["lead_day"] = np.full((grid.NY, grid.NX), day)
    return {k: np.asarray(v, dtype=np.float32) for k, v in F.items()}
