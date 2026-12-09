"""Section 114 impact truth I for valid days after the 115 truth cache (which ends 2026-10-04), as rebuilt in
115k.1: FFW cells (data/processed/ffw_live, IEM FF.W), UFVS LSRFLASH within 40 km, and LSRREG reports with Stage IV
>= 1 in within 25 km. truth(date) -> (grid or None, "final" | "prelim" | reason)."""
import numpy as np

from ero import config as C, grid, ufvs
from scripts import s114_scorecard as S

L = grid.land_mask()

_T = {}
FL = {}   # {valid: UFVS LSRFLASH grid used by truth()} - lets scripts/pp_live.py split FFW | LSRFLASH (strict) from LSRREG


def truth(v, ffw=None, ufvs_flash=True):
    """(impact grid I or None, source tag) for valid date v (date). ffw: FFW grid to use instead of the live cache
    (section 128 majority timing); the live cache must still exist (warnings final). ufvs_flash=False leaves out the UFVS
    LSRFLASH layer (PP v5.3: WPC serves it as a copy of the USGS gauge layer)."""
    if ffw is not None or not ufvs_flash:
        _T.pop(v, None)
    if v in _T:
        return _T[v]
    ffw_f = C.PROCESSED / "ffw_live" / f"{v:%Y%m%d}.npz"
    if ffw is None and not ffw_f.exists():
        _T[v] = (None, "no FFW")
        return _T[v]
    I = np.load(ffw_f)["obs"].astype(bool) if ffw is None else ffw.copy()
    tag = "final"
    rd = None
    for d_, t_ in ((ufvs.RAW_DIR, "final"), (C.RAW / "ufvs_prelim", "prelim")):
        if (d_ / f"LSRFLASH_{v:%Y%m%d}.geojson").exists():
            rd, tag = d_, t_
            break
    if rd is None:
        _T[v] = (None, "no LSR")
        return _T[v]
    old = ufvs.RAW_DIR
    ufvs.RAW_DIR = rd
    try:
        fl = ufvs._rasterize_day(v, layers=["LSRFLASH"])
        pts = S._lsrreg_points(v)
    finally:
        ufvs.RAW_DIR = old
    if fl is not None and ufvs_flash:
        I |= fl
    FL[v] = fl
    sp = C.PROCESSED / "stage4" / f"st4_{v:%Y%m%d}.npz"
    if pts is not None and len(pts) and sp.exists():
        from scipy.spatial import cKDTree
        from ero import stage4
        geo = np.load(stage4.GEO_PATH)
        glat, glon = geo["lat"].ravel(), geo["lon"].ravel()
        glon = np.where(glon > 180, glon - 360, glon)
        tree = cKDTree(grid.to_xyz(glat, glon))
        q = np.load(sp)["q24"].astype(np.float32).ravel()
        nb = tree.query_ball_point(grid.to_xyz(pts[:, 0], pts[:, 1]), S.RAIN_KM / 6371.0)
        mx = np.array([np.nanmax(q[j]) if len(j) else np.nan for j in nb])
        ok = np.nan_to_num(mx, nan=-1) >= 25.4
        if ok.any():
            I |= grid.points_within(pts[ok, 0], pts[ok, 1])
    elif pts is not None and len(pts):
        tag += " (no Stage IV: LSRREG skipped)"
    _T[v] = (I & L, tag)
    return _T[v]
