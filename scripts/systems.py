"""Weather-system objects for one valid day (same rule as scripts/system_scorecard.py) and readable descriptions.

A system = connected land area (8-neighbour, 60 km buffer so nearby blobs merge) of the union of: first guess >= 5%,
WPC >= MRGL, observed practically perfect >= 5% (whichever are given); patches < 3 cells dropped.
"""
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

THR = np.array([0.05, 0.15, 0.40, 0.70])
CAT = ["none", "MRGL", "SLGT", "MDT", "HIGH"]
PP_SIGMA = 2.5
STATE_GRID = C.PROCESSED / "state_grid.npz"
_ST = {}
L = grid.land_mask()


def cat_of(p):
    return int(np.searchsorted(THR, p, side="right"))


def states():
    """(index grid, postal codes): which state each 0.5-degree land cell centre falls in (-1 = none)."""
    if "g" not in _ST:
        if STATE_GRID.exists():
            z = np.load(STATE_GRID)
            _ST["g"], _ST["codes"] = z["idx"], [str(c) for c in z["codes"]]
        else:
            import cartopy.io.shapereader as sr
            from shapely import contains_xy
            from shapely.geometry import shape
            r = sr.Reader(sr.natural_earth(resolution="50m", category="cultural", name="admin_1_states_provinces_lakes"))
            idx = np.full(L.shape, -1, np.int16)
            codes = []
            for rec in r.records():
                a = rec.attributes
                if a.get("iso_a2") != "US":
                    continue
                inside = contains_xy(rec.geometry, grid.LON2D, grid.LAT2D) & (idx < 0)
                if inside.any():
                    idx[inside] = len(codes)
                    codes.append(a.get("postal") or a.get("name"))
            np.savez_compressed(STATE_GRID, idx=idx, codes=np.array(codes))
            _ST["g"], _ST["codes"] = idx, codes
    return _ST["g"], _ST["codes"]


def practically_perfect(obs):
    norm = ndi.gaussian_filter(L.astype(float), PP_SIGMA)
    return ndi.gaussian_filter(np.where(L, obs.astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)


def find(fg=None, wpc=None, pp=None, buffer_km=60.0):
    union = np.zeros(L.shape, bool)
    if fg is not None:
        union |= (fg >= 0.05) & L
    if wpc is not None:
        union |= (wpc >= 1) & L
    if pp is not None:
        union |= (pp >= 0.05) & L
    if not union.any():
        return []
    buf = grid.points_within(grid.LAT2D[union], grid.LON2D[union], km=buffer_km) & L
    lab, n = ndi.label(buf, structure=np.ones((3, 3)))
    feet = [(lab == k) & union for k in range(1, n + 1)]
    return sorted([f for f in feet if f.sum() >= 3], key=lambda f: -f.sum())


def where(foot):
    g, codes = states()
    ids = g[foot]
    ids = ids[ids >= 0]
    if not len(ids):
        lat, lon = grid.LAT2D[foot].mean(), grid.LON2D[foot].mean()
        return f"{lat:.1f}N {abs(lon):.1f}W"
    cnt = np.bincount(ids)
    order = np.argsort(-cnt)
    top = [codes[i] for i in order if cnt[i] >= max(2, 0.15 * cnt.sum())][:4]
    return ", ".join(top) if top else codes[order[0]]


def verdict(fc_cat, obs_cat):
    if obs_cat is None:
        return ""
    if fc_cat == obs_cat:
        return "right"
    if fc_cat == 0:
        return "missed"
    if obs_cat == 0:
        return "nothing verified"
    d = fc_cat - obs_cat
    return f"{abs(d)} too {'high' if d > 0 else 'low'}"


def describe(fg=None, wpc=None, pp=None, obs=None):
    """List of dicts, one per system, largest first."""
    out = []
    for foot in find(fg, wpc, pp):
        r = {"where": where(foot), "cells": int(foot.sum())}
        oc = cat_of(float(pp[foot].max())) if pp is not None else None
        if fg is not None:
            m = float(fg[foot].max())
            r["fg"] = f"{CAT[cat_of(m)]} ({int(np.floor(m * 100 + 1e-6))}%)" if m >= 0.05 else "none"
            r["fg_v"] = verdict(cat_of(m), oc)
        if wpc is not None:
            c = int(wpc[foot].max())
            r["wpc"] = CAT[c]
            r["wpc_v"] = verdict(c, oc)
        if pp is not None:
            r["obs"] = f"{CAT[oc]} (peak coverage {round(float(pp[foot].max()) * 100)}%)"
            if obs is not None:
                r["obs"] += f", {round(float(obs[foot].mean()) * 100)}% of cells verified"
        out.append(r)
    return out
