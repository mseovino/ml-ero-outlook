"""v1.1: logistic stacking of the v1.0 probability with AI-ensemble heavy-rain probabilities (VALIDATION.md section 12).

Inputs (all available before 08Z for the 00Z cycle): smoothed v1.0 probability; AIFS ENS 24-h exceedance
probabilities > 25/50/100 mm; AIGEFS member probabilities > 25/50 mm and member-mean QPF (in); each also as a 5x5-cell
neighbourhood max; a missing indicator per source. One model per lead day.
"""
import datetime as dt
import hashlib
import json

import numpy as np
from scipy import ndimage as ndi

from . import config as C, grid
from .aiens import path as ai_path

MODEL_PATH = C.MODELS / "stack_v11.json"
BASE_FEATS = ["aifsens_ep_p25", "aifsens_ep_p50", "aifsens_ep_p100", "aigefs_p25", "aigefs_p50", "aigefs_mean"]
FEATS = ["v1"] + BASE_FEATS + [f + "_nmax" for f in BASE_FEATS] + ["aifsens_missing", "aigefs_missing"]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def ai_fields(init, day):
    """dict feature -> (NY, NX) grid for one 00Z init (datetime) and lead day; NaN where a source is missing."""
    day = int(day)  # numpy int8 lead days overflow when converted to forecast hours
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    out = {}
    p = ai_path("aifsens_ep", init)
    if p.exists():
        with np.load(p) as z:
            thr = list(z["thresholds_mm"])
            for t in (25, 50, 100):
                out[f"aifsens_ep_p{t}"] = z["prob"][thr.index(t), day - 1].astype(np.float32) / 100
    else:
        out.update({f"aifsens_ep_p{t}": nan for t in (25, 50, 100)})
    p = ai_path("aigefs", init)
    if p.exists():
        with np.load(p) as z:
            fh = list(z["fhrs"])
            ii = [fh.index(f) for f in C.day_fhrs(day)]
            q = np.nan_to_num(z["mem_apcp"][:, ii].astype(np.float32)).sum(1)
        out["aigefs_p25"], out["aigefs_p50"], out["aigefs_mean"] = (q > 25).mean(0), (q > 50).mean(0), q.mean(0) / 25.4
    else:
        out.update({k: nan for k in ("aigefs_p25", "aigefs_p50", "aigefs_mean")})
    for k in BASE_FEATS:
        out[k + "_nmax"] = np.where(np.isnan(out[k]), np.nan,
                                    ndi.maximum_filter(np.nan_to_num(out[k], nan=-1), size=5, mode="nearest"))
    out["aifsens_missing"] = np.full((grid.NY, grid.NX), float(np.isnan(out["aifsens_ep_p25"]).all()), np.float32)
    out["aigefs_missing"] = np.full((grid.NY, grid.NX), float(np.isnan(out["aigefs_p25"]).all()), np.float32)
    return out


def design(v1_prob, fields):
    """Feature matrix (n, len(FEATS)) from v1.0 probabilities and AI fields sampled at the same points."""
    cols = []
    for f in FEATS:
        x = v1_prob if f == "v1" else fields[f]
        x = np.nan_to_num(np.asarray(x, np.float64), nan=0.0)
        cols.append(x if (f.endswith("mean") or f.endswith("mean_nmax") or f.endswith("missing")) else logit(x))
    return np.column_stack(cols)


def load():
    m = json.loads(MODEL_PATH.read_text())
    assert m["feats"] == FEATS, "stack model was fitted with a different feature list"
    return m


def predict(m, day, X):
    w = m["days"][str(day)]
    z = w["intercept"] + X @ np.array(w["coef"])
    p = 1 / (1 + np.exp(-z))
    if "calib_x" in w:  # isotonic calibration learned on out-of-fold predictions
        p = np.interp(p, w["calib_x"], w["calib_y"])
    return p


def predict_grid(m, init, day, v1_grid):
    """v1.1 probability grid for one init/day from the smoothed v1.0 grid."""
    f = ai_fields(init, day)
    X = design(v1_grid.ravel(), {k: v.ravel() for k, v in f.items()})
    return predict(m, day, X).reshape(grid.NY, grid.NX).astype(np.float32), \
        {"aifsens_missing": bool(f["aifsens_missing"][0, 0]), "aigefs_missing": bool(f["aigefs_missing"][0, 0])}


def sha():
    return hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()


# ---------------- v1.2 inputs (VALIDATION.md section 17) ----------------
V12_BASE = ["aifsens_ep_p25", "aifsens_ep_p50", "aifsens_ep_p100", "aigefs_p25", "aigefs_p50", "aigefs_mean",
            "aigefs_std", "gefs_agree"]
V12_FEATS = ["base"] + V12_BASE + [f + "_nmax" for f in V12_BASE] + ["aifsens_missing", "aigefs_missing", "gefs_missing"]
V12_LINEAR = {"aigefs_mean", "aigefs_std", "aigefs_mean_nmax", "aigefs_std_nmax",
              "aifsens_missing", "aigefs_missing", "gefs_missing"}  # in inches / indicators; others enter as logits


def v12_fields(init, day):
    """dict feature -> (NY, NX) for one 00Z init and lead day 1-5 (AI ensembles + GEFS 31-member agreement)."""
    from . import gefs
    day = int(day)
    f = ai_fields(init, day)
    out = {k: f[k] for k in ("aifsens_ep_p25", "aifsens_ep_p50", "aifsens_ep_p100", "aigefs_p25", "aigefs_p50",
                             "aigefs_mean", "aifsens_missing", "aigefs_missing")}
    nan = np.full((grid.NY, grid.NX), np.nan, np.float32)
    p = ai_path("aigefs", init)
    out["aigefs_std"] = nan
    if p.exists():
        with np.load(p) as z:
            fh = list(z["fhrs"])
            win = C.day_fhrs(day)
            if all(h in fh for h in win):
                q = np.nan_to_num(z["mem_apcp"][:, [fh.index(h) for h in win]].astype(np.float32)).sum(1)
                out["aigefs_std"] = q.std(0) / 25.4
    out["gefs_agree"] = nan
    try:
        c = gefs.load_cycle(init, ext=day >= 4)
        fh = list(c["fhrs"])
        win = C.day_fhrs(day)
        if all(h in fh for h in win):
            q = np.nan_to_num(c["mem_apcp"][:, [fh.index(h) for h in win]].astype(np.float32)).sum(1)
            out["gefs_agree"] = (q > 25.4).mean(0)
    except FileNotFoundError:
        pass
    out["gefs_missing"] = np.full((grid.NY, grid.NX), float(np.isnan(out["gefs_agree"]).all()), np.float32)
    for k in V12_BASE:
        if k + "_nmax" not in out:
            out[k + "_nmax"] = np.where(np.isnan(out[k]), np.nan,
                                        ndi.maximum_filter(np.nan_to_num(out[k], nan=-1), size=5, mode="nearest"))
    return out


def v12_design(base_prob, fields):
    cols = []
    for f in V12_FEATS:
        x = base_prob if f == "base" else fields[f]
        x = np.nan_to_num(np.asarray(x, np.float64), nan=0.0)
        cols.append(x if f in V12_LINEAR else logit(x))
    return np.column_stack(cols)
