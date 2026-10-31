"""Limited calibration support (display only; section 72 strata; forecaster's OK 2026-10-31).
The base models were trained on 2002-2024; the final stack and calibration on Jul 2025 - Oct 2026 forecasts. This
table records, for each section 72 stratum (area x regime x season x probability bin, Days 1-3 pooled), how much of that
recent sample supports the final probability. It never changes probabilities or categories.
    V2A_TAG=2run python -m scripts.support72   -> scripts/calib_support72.json (build, tracked)
    support72.layer(...)                        -> per-cell flag for the interactive map
"""
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np

from ero import grid

TABLE = Path(__file__).with_name("calib_support72.json")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
BINS = ((0.15, 0.25), (0.25, 0.40), (0.40, 1.01))
AREAS = ("California", "interior Southwest", "north-central", "Florida/Gulf")
REGIMES = {"R": "low instability, rain well below FFG (CAPE < 250 J/kg, peak 6-h < 0.5 x FFG)",
           "F": "unstable but rain far below FFG (CAPE >= 500 J/kg, peak 6-h < 0.25 x FFG)",
           "O": "other conditions"}
MIN_CELLS, MIN_DAYS, MIN_SYSTEMS = 30, 5, 3  # section 72's INSUFFICIENT (cells, days) + independent systems


def area_of(lat, lon, grp):
    """Section 72 boxes first (in its priority order), else the CSU-MLP region group."""
    a = np.asarray(grp, object).copy()
    for nm, m in (("Florida/Gulf", (lat >= 24.5) & (lat <= 31) & (lon >= -88) & (lon <= -79.5)),
                  ("north-central", (lat >= 40) & (lat <= 49) & (lon >= -104) & (lon <= -89)),
                  ("interior Southwest", (lat >= 31) & (lat <= 42) & (lon >= -117) & (lon <= -102)),
                  ("California", (np.asarray(grp) == "WEST") & (lon < -117))):
        a[m] = nm  # later boxes win where they overlap, so California / SW keep section 72's precedence
    return a


def regime_of(cape, ratio):
    with np.errstate(invalid="ignore"):
        r = np.full(np.shape(cape), "O", object)
        r[(cape >= 500) & (ratio < 0.25)] = "F"
        r[(cape < 250) & (ratio < 0.5)] = "R"
    return r


def systems(valid):
    """Independent systems: runs of valid dates with gaps of at most one day."""
    d = sorted({dt.datetime.strptime(str(int(v)), "%Y%m%d").toordinal() for v in valid})
    return int(sum(1 for i, x in enumerate(d) if i == 0 or x - d[i - 1] > 1))


def build():
    os.environ.setdefault("V2A_TAG", "2run")
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
    from ero import config as C
    from scripts import hfa
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts.ne_analogs import frame
    from scripts.rel72 import boot
    from scripts.truth_v2w_maps import truth_labels
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    df, _ = load("v10")
    assert (df.init.values == z["init"]).all()
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    p = deployed(fr, z["p_v20"].astype(float), yw)[fr.k.values]
    yo = z["label"].astype(float)[fr.k.values]
    lat, lon = grid.LAT2D[fr.iy, fr.ix], grid.LON2D[fr.iy, fr.ix]
    cape = fr.cape_max.to_numpy(float)
    with np.errstate(invalid="ignore"):
        ratio = np.fmax(fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float))
    ar = area_of(lat, lon, fr.region.to_numpy())
    rg = regime_of(cape, ratio)
    se = np.where(np.isin(fr.month.to_numpy(), COOL), "cool", "warm")
    ok = np.isfinite(p) & np.isfinite(cape) & np.isfinite(ratio)
    strata, pmax = {}, {}
    for a in np.unique(ar[ok]):
        for r in REGIMES:
            for s in ("cool", "warm"):
                m0 = ok & (ar == a) & (rg == r) & (se == s)
                pmax[f"{a}|{r}|{s}"] = float(p[m0].max()) if m0.any() else 0.0
                for lo, hi in BINS:
                    m = m0 & (p >= lo) & (p < hi)
                    key = f"{a}|{r}|{s}|{lo:.2f}"
                    if not m.any():
                        strata[key] = {"cells": 0, "days": 0, "systems": 0}
                        continue
                    b5, b95 = boot(fr.valid.values[m], yo[m])
                    strata[key] = {"cells": int(m.sum()), "days": int(fr.valid[m].nunique()), "systems": systems(fr.valid.values[m]),
                                   "fc": round(float(p[m].mean()), 3), "obs": round(float(yo[m].mean()), 3),
                                   "lo": round(float(b5), 3), "hi": round(float(b95), 3)}
    out = {"built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
           "sample": f"Days 1-3 out-of-sample first guess (model probability before any low-instability rule), valid {fr.valid.min()}..{fr.valid.max()}",
           "truth": "official UFVS (the model's training target)", "regimes": REGIMES,
           "thresholds": {"cells": MIN_CELLS, "days": MIN_DAYS, "systems": MIN_SYSTEMS},
           "strata": strata, "pmax": pmax}
    TABLE.write_text(json.dumps(out, indent=0), encoding="utf-8")
    print(f"{TABLE}: {len(strata)} strata", flush=True)


_T = []


def layer(day, valid_month, p, cape, ratio):
    """(flag mask, per-cell stratum index grid (255 = none), list of stratum records) for one Days 1-3 field."""
    if day > 3 or p is None or cape is None or ratio is None:
        return None
    if not _T:
        _T.append(json.loads(TABLE.read_text(encoding="utf-8")))
    T = _T[0]
    from scripts.fit_v12r import group_of
    ar = area_of(grid.LAT2D, grid.LON2D, group_of(grid.LAT2D, grid.LON2D))
    rg = regime_of(cape, ratio)
    s = "cool" if valid_month in COOL else "warm"
    idx = np.full(p.shape, 255, np.uint8)
    flag = np.zeros(p.shape, bool)
    recs, seen = [], {}
    for iy, ix in zip(*np.where(np.isfinite(p) & (p >= 0.15) & grid.land_mask())):
        lo = next(b for b, h in BINS if b <= p[iy, ix] < h)
        key = f"{ar[iy, ix]}|{rg[iy, ix]}|{s}|{lo:.2f}"
        st = T["strata"].get(key, {"cells": 0, "days": 0, "systems": 0})
        pm = T["pmax"].get(f"{ar[iy, ix]}|{rg[iy, ix]}|{s}", 0.0)
        thin = st["cells"] < MIN_CELLS or st["days"] < MIN_DAYS or st["systems"] < MIN_SYSTEMS
        above = p[iy, ix] > pm
        k2 = (key, bool(above))
        if k2 not in seen:
            seen[k2] = len(recs)
            recs.append({"area": str(ar[iy, ix]), "regime": REGIMES[rg[iy, ix]], "season": s, "bin": lo, **st,
                         "pmax": round(pm, 3), "above": bool(above), "flag": bool(thin or above)})
        idx[iy, ix] = min(seen[k2], 254)
        flag[iy, ix] = thin or above
    return flag, idx, recs


if __name__ == "__main__":
    build()
