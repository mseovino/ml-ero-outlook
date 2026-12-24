"""Predictors for one (GEFS cycle, ERO day), as 2-D grids.

Beyond point QPF/PWAT/CAPE, this deliberately adds things a point-based model misses:
  * member exceedance AND neighborhood exceedance probabilities (does any member put 2"+ within ~50-150 km?)
  * moisture-flux magnitude and convergence (a proxy for training/back-building potential)
  * antecedent soil moisture at the start of the window
  * terrain (elevation, roughness, slope) derived from surface pressure
  * PWAT standardized anomaly against a per-gridpoint monthly climatology
"""
import numpy as np
from scipy import ndimage as ndi

from . import config as C, grid

import os as _os
# Section 57 ablation tables: 84 reproduces the deployed v1.0 training tables (built 2026-10-07, before the Days 4-5
# hours 90-132 were appended to every cycle on 2026-10-08). Unset (default) = all hours, as live since 2026-10-08.
ELEV_MAX_FH = int(_os.environ.get("ERO_ELEV_MAX_FH", "0"))


def psfc_mean(c, key):
    """Time-mean surface pressure for the pseudo-elevation features (see ELEV_MAX_FH)."""
    x = c[key]
    if ELEV_MAX_FH:
        x = x[np.asarray(c["fhrs"]) <= ELEV_MAX_FH]
    return x.mean(0)

IN = 25.4  # mm per inch


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def _spec_humidity(t_k, rh, p_hpa=850.0):
    es = 6.112 * np.exp(17.67 * (t_k - 273.15) / (t_k - 29.65))
    e = rh / 100.0 * es
    return 0.622 * e / (p_hpa - 0.378 * e)


_DX = C.RES * 111.0e3 * np.cos(np.radians(grid.LAT2D))
_DY = C.RES * 111.0e3


def _div(u, v):
    # rows run north -> south, so d/dy = -d/drow
    return np.gradient(u, axis=-1) / _DX - np.gradient(v, axis=-2) / _DY


def pwat_climatology(cycles):
    """Per-gridpoint monthly mean/std of window-mean PWAT, from an iterable of cycle dicts with an 'init'."""
    s = np.zeros((12, grid.NY, grid.NX))
    s2 = np.zeros_like(s)
    n = np.zeros(12)
    for init, c in cycles:
        pw = c["mean_pwat"].mean(0)
        m = init.month - 1
        s[m] += pw
        s2[m] += pw ** 2
        n[m] += 1
    return finish_climatology(s, s2, n)


def finish_climatology(s, s2, n):
    have = np.nonzero(n)[0]
    for m in range(12):  # months with no data borrow the nearest month that has some
        if n[m] == 0:
            near = have[np.argmin(np.minimum(abs(have - m), 12 - abs(have - m)))]
            s[m], s2[m], n[m] = s[near], s2[near], n[near]
    mean = s / n[:, None, None]
    std = np.sqrt(np.maximum(s2 / n[:, None, None] - mean ** 2, 1.0))
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def _z_std(p_hpa):
    return 44330.8 * (1 - (p_hpa / 1013.25) ** 0.190263)


def _ingredient_features(c, day, u850_all, v850_all, q850_all, elev):
    """Forecaster ingredients (WPC ERO process docs): training/backbuilding, forcing, deep moisture, warm cloud."""
    win = C.day_fhrs(day)
    xf = list(c["xfhrs"])
    xi = [xf.index(f) for f in xf if f in win]
    mi = [win.index(f) for f in xf if f in win]  # matching positions in the main-window arrays
    x = lambda k: c[f"x_{k}"][xi].astype(np.float32)
    u850, v850, q850 = u850_all[mi], v850_all[mi], q850_all[mi]
    F = {}

    # cloud-layer mean wind (850-300 mb) and Corfidi / MBE upwind-propagation vector = cloud-layer wind - LLJ
    clu = (u850 + x("u700") + x("u500") + x("u300")) / 4
    clv = (v850 + x("v700") + x("v500") + x("v300")) / 4
    mbu, mbv = clu - u850, clv - v850
    cl_spd = np.hypot(clu, clv)
    mbe = np.hypot(mbu, mbv)
    F["cloud_wind_spd"] = cl_spd.mean(0)
    F["mbe_spd_min"] = mbe.min(0)  # weak MBE vectors -> backbuilding
    F["mbe_spd_mean"] = mbe.mean(0)
    F["cl_mbe_cos"] = ((clu * mbu + clv * mbv) / np.maximum(cl_spd * mbe, 1e-3)).mean(0)
    wdir = np.arctan2(-clu.mean(0), -clv.mean(0))  # direction the deep-layer flow comes FROM
    F["cl_dir_sin"], F["cl_dir_cos"] = np.sin(wdir), np.cos(wdir)
    F["llj_inflow"] = np.hypot(u850, v850).max(0)

    # boundaries: 850-mb temperature gradient and how parallel the cloud-layer flow is to it (training)
    t850 = c["mean_t850"][[list(c["fhrs"]).index(f) for f in xf if f in win]].astype(np.float32)
    gx = np.gradient(t850, axis=-1) / _DX
    gy = -np.gradient(t850, axis=-2) / _DY
    gmag = np.hypot(gx, gy)
    F["t850_grad_max"] = gmag.max(0) * 1e5  # K / 100 km
    along = np.abs(clu * gy - clv * gx) / np.maximum(gmag * cl_spd, 1e-9)  # |sin| of flow vs gradient
    F["flow_parallel_boundary"] = (along * (gmag * 1e5 > 0.5)).max(0)

    # upper-level forcing
    F["jet250_spd_max"] = np.hypot(x("u250"), x("v250")).max(0)
    F["div250_max"] = _div(x("u250"), x("v250")).max(0) * 1e5
    vort = np.gradient(x("v500"), axis=-1) / _DX + np.gradient(x("u500"), axis=-2) / _DY
    F["vort500_max"] = vort.max(0) * 1e5

    # deep moisture / efficiency
    rh700 = c["mean_rh700"][[list(c["fhrs"]).index(f) for f in xf if f in win]].astype(np.float32)
    rh850 = c["mean_rh850"][[list(c["fhrs"]).index(f) for f in xf if f in win]].astype(np.float32)
    F["rh_deep_mean"] = ((rh850 + rh700 + x("rh500")) / 3).mean(0)
    q700 = _spec_humidity(x("t700"), rh700, 700.0)
    q500 = _spec_humidity(x("t500"), x("rh500"), 500.0)
    ivt_u = (q850 * u850 * 225 + q700 * x("u700") * 175 + q500 * x("u500") * 200) * 100 / 9.81
    ivt_v = (q850 * v850 * 225 + q700 * x("v700") * 175 + q500 * x("v500") * 200) * 100 / 9.81
    ivt = np.hypot(ivt_u, ivt_v)
    F["ivt_max"] = ivt.max(0)
    F["ivt_max_max5"] = ndi.maximum_filter(F["ivt_max"], size=5, mode="nearest")

    # warm cloud depth: freezing level (interpolated between 850/700/500 mb) minus LCL height
    levs = [(850.0, t850), (700.0, x("t700")), (500.0, x("t500"))]
    fz = np.full(t850.shape, np.nan, np.float32)
    for (p1, ta), (p2, tb) in zip(levs[:-1], levs[1:]):
        hit = np.isnan(fz) & (ta >= 273.15) & (tb < 273.15)
        z1, z2 = _z_std(p1), _z_std(p2)
        frac = (ta - 273.15) / np.maximum(ta - tb, 1e-3)
        fz = np.where(hit, z1 + frac * (z2 - z1), fz)
    fz = np.where(np.isnan(fz) & (levs[-1][1] >= 273.15), _z_std(500.0), fz)  # warm to 500 mb
    fz = np.where(np.isnan(fz), elev, fz)  # freezing below 850 mb
    t2, rh2 = x("t2m"), np.clip(x("rh2m"), 1, 100)
    td = 1 / (1 / t2 - 1.844e-4 * np.log(rh2 / 100))
    lcl = elev + 125.0 * (t2 - td)
    F["warm_cloud_depth"] = (fz - lcl).mean(0)
    return F


def day_features(c, day, valid_date, clim, ante=None):
    fh = list(c["fhrs"])
    ii = [fh.index(f) for f in C.day_fhrs(day)]
    g = lambda k: c[k][ii].astype(np.float32)
    F = {}

    # --- QPF: ensemble mean / spread ---
    ap = np.nan_to_num(g("mean_apcp"))
    q24 = ap.sum(0)
    F["qpf_mean24"] = q24
    F["qpf_mean6max"] = ap.max(0)
    F["qpf_spr6max"] = g("spr_apcp").max(0)
    for s in (3, 5, 9):
        F[f"qpf_mean24_max{s}"] = ndi.maximum_filter(q24, size=s, mode="nearest")
    F["qpf_mean24_avg9"] = ndi.uniform_filter(q24, 9, mode="nearest")

    # --- QPF: all members ---
    m = np.nan_to_num(c["mem_apcp"][:, ii].astype(np.float32))
    tot, mx6 = m.sum(1), m.max(1)
    F["qpf_mem_p10"], F["qpf_mem_p50"], F["qpf_mem_p90"] = np.percentile(tot, [10, 50, 90], axis=0)
    F["qpf_mem_max"] = tot.max(0)
    F["qpf_mem_std"] = tot.std(0)
    for thr in (0.5, 1, 2, 3, 4):
        F[f"p24_ge{thr}in"] = (tot >= thr * IN).mean(0)
    for thr in (1, 2):
        F[f"p6_ge{thr}in"] = (mx6 >= thr * IN).mean(0)
    for r in (1, 2, 3):
        fp = _disk(r)[None]
        nb24 = ndi.maximum_filter(tot, footprint=fp, mode="nearest")
        for thr in (1, 2, 3):
            F[f"pnb{r}_24_ge{thr}in"] = (nb24 >= thr * IN).mean(0)
        nb6 = ndi.maximum_filter(mx6, footprint=fp, mode="nearest")
        for thr in (1, 2):
            F[f"pnb{r}_6_ge{thr}in"] = (nb6 >= thr * IN).mean(0)

    # --- moisture ---
    pw = g("mean_pwat")
    F["pwat_max"] = pw.max(0)
    F["pwat_mean"] = pw.mean(0)
    F["pwat_spr_max"] = g("spr_pwat").max(0)
    F["pwat_max_max5"] = ndi.maximum_filter(F["pwat_max"], size=5, mode="nearest")
    mo = valid_date.month - 1
    F["pwat_anom"] = (F["pwat_mean"] - clim["mean"][mo]) / clim["std"][mo]
    F["rh850_mean"] = g("mean_rh850").mean(0)
    F["rh700_mean"] = g("mean_rh700").mean(0)

    # --- instability ---
    cape = np.nan_to_num(g("mean_cape"))
    F["cape_max"] = cape.max(0)
    F["cape_mean"] = cape.mean(0)
    F["cin_max"] = g("mean_cin").max(0)

    # --- low-level moisture transport ---
    q = _spec_humidity(g("mean_t850"), g("mean_rh850"))
    u, v = g("mean_u850"), g("mean_v850")
    qu, qv = q * u * 1e3, q * v * 1e3  # g/kg * m/s
    mf = np.hypot(qu, qv)
    F["mflux850_max"] = mf.max(0)
    F["mflux850_mean"] = mf.mean(0)
    F["qu850_mean"] = qu.mean(0)
    F["qv850_mean"] = qv.mean(0)
    F["mflux850_max_max5"] = ndi.maximum_filter(F["mflux850_max"], size=5, mode="nearest")
    mfc = -_div(qu, qv) * 1e5
    F["mfc850_max"] = mfc.max(0)
    F["mfc850_mean"] = mfc.mean(0)
    F["w850_min"] = g("mean_w850").min(0)
    F["wspd850_mean"] = np.hypot(u, v).mean(0)
    F["z500_mean"] = g("mean_z500").mean(0)

    # --- antecedent / static ---
    F["soilw"] = c["mean_soilw"][ii[0]].astype(np.float32)
    elev = 44330.8 * (1 - (psfc_mean(c, "mean_psfc") / 101325.0) ** 0.190263)
    F["elev"] = elev
    F["elev_std5"] = np.sqrt(np.maximum(ndi.uniform_filter(elev ** 2, 5) - ndi.uniform_filter(elev, 5) ** 2, 0))
    F["slope"] = np.hypot(np.gradient(elev, axis=1) / _DX, np.gradient(elev, axis=0) / _DY) * 1e3
    F["lat"] = grid.LAT2D
    F["lon"] = grid.LON2D
    F["mflux850_ngrad"] = np.gradient(F["mflux850_mean"], axis=0) / _DY * 1e5  # >0 where transport drops off poleward

    # 12-h ingredient tendencies (rapid surges precede the most extreme events, esp. SW / N Plains CAPE)
    q_all = _spec_humidity(c["mean_t850"].astype(np.float32), c["mean_rh850"].astype(np.float32))
    mf_all = q_all * np.hypot(c["mean_u850"], c["mean_v850"]) * 1e3
    win = C.day_fhrs(day)
    pairs = [(fh.index(t), fh.index(t - 12)) for t in win if t - 12 in fh]
    for name, arr in (("pwat", c["mean_pwat"]), ("cape", np.nan_to_num(c["mean_cape"])), ("mflux850", mf_all)):
        F[f"{name}_d12_max"] = np.max([arr[a] - arr[b] for a, b in pairs], axis=0).astype(np.float32)

    # upslope moisture flux: low-level flow into rising terrain (Front Range, Black Hills, Hill Country, Appalachians)
    dzdx = np.gradient(F["elev"], axis=1) / _DX
    dzdy = -np.gradient(F["elev"], axis=0) / _DY
    F["upslope_mflux_max"] = np.maximum(q * (u * dzdx + v * dzdy) * 1e6, 0).max(0)
    F["region_id"] = grid.REGION_ID

    if "x_u500" in c:
        F.update(_ingredient_features(c, day, u, v, q, F["elev"]))
    if ante is not None:
        for k, val in ante.items():
            F[f"ante_{k}"] = val
        F["ante_q72_mean_max5"] = ndi.maximum_filter(np.nan_to_num(ante["q72_mean"]), size=5, mode="nearest")
        if not np.isfinite(ante["q72_mean"]).any():   # no radar rain at all: missing, not dry
            F["ante_q72_mean_max5"] = np.full_like(F["ante_q72_mean_max5"], np.nan)

    doy = valid_date.timetuple().tm_yday
    F["doy_sin"] = np.full_like(q24, np.sin(2 * np.pi * doy / 365.25))
    F["doy_cos"] = np.full_like(q24, np.cos(2 * np.pi * doy / 365.25))
    F["lead_day"] = np.full_like(q24, day)
    return {k: np.asarray(v, dtype=np.float32) for k, v in F.items()}
