"""FFG-calibrated probability (VALIDATION.md sections 80-81; forecaster's decision 2026-10-31: display only + shadow).
P(Stage IV > FFG within 25 mi) = one isotonic map per lead applied to the Layer 1 score before any low-instability
rule. Never changes the live first guess.
    V2A_TAG=2run python -m scripts.ffg80 fit          -> scripts/ffg_cal80.json (frozen maps, tracked)
    python -m scripts.ffg80 live [YYYYMMDD]           -> output/live/<init>/day{1,2,3}_ffg81.npz (FFG probability, the
                                                          shadow before and after the section 33b small-area rule);
                                                          default: runs from 2026-10-31 lacking the file
(day{d}_ffg80.npz = the first shadow definition, without the small-area rule; superseded 2026-10-31, never mixed in.)
"""
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from ero import config as C, grid

MAP = Path(__file__).with_name("ffg_cal80.json")
LIVE = C.OUTPUT / "live"
SLIGHT_TOP = 0.39  # D2b ceiling, kept as "top of Slight" on the FFG scale (section 81)


def fit():
    os.environ.setdefault("V2A_TAG", "2run")
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
    from sklearn.isotonic import IsotonicRegression
    from scripts.calib80 import SAMPLE
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts import hfa
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    c = np.load(C.PROCESSED / "ufvs_layers79.npz")
    dates = c["dates"].tolist(); Z = c["Z"].astype(bool)
    di = {d: i for i, d in enumerate(dates)}
    z0 = np.load(CACHE)
    zz = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", zz)
    load("v10")
    fr = frame()
    fr["p_v20"] = zz["p_v20"][fr.k.values]
    k = fr.k.values
    pre = deployed(fr, zz["p_v20"].astype(float), yw)
    vd = fr.valid.values
    rows = np.flatnonzero((vd >= SAMPLE[0]) & (vd <= SAMPLE[1]) & np.isfinite(pre[k]) & np.isin(vd, dates))
    s, v, day = pre[k][rows], vd[rows], fr.day.values[rows]
    y = Z[np.array([di[x] for x in v]), 0, fr.iy.values[rows], fr.ix.values[rows]].astype(float)
    out = {"rule": "VALIDATION.md sections 80-81", "target": "Stage IV > FFG within 25 mi (ufvs_ffg_masked)",
           "score": "Layer 1 out-of-sample first guess before any low-instability rule", "sample": list(SAMPLE), "days": {}}
    for d in (1, 2, 3):
        m = day == d
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(s[m], y[m])
        out["days"][str(d)] = {"x": [float(a) for a in iso.X_thresholds_], "y": [float(b) for b in iso.y_thresholds_], "n": int(m.sum())}
    MAP.write_text(json.dumps(out, indent=0), encoding="utf-8")
    print(f"{MAP} sha256 {hashlib.sha256(MAP.read_bytes()).hexdigest()[:12]}", flush=True)


_M = []


def ffg_prob(day, p):
    """Calibrated FFG probability for a Days 1-3 score grid (NaN stays NaN)."""
    if not _M:
        _M.append(json.loads(MAP.read_text(encoding="utf-8")))
    w = _M[0]["days"][str(day)]
    return np.where(np.isfinite(p), np.interp(np.nan_to_num(p), w["x"], w["y"]), np.nan)


def shadow(day, prob, precap, capped):
    """Shadow FFG first guess: FFG probability of the pre-rule score; D2b-governed cells held at the top of Slight;
    cells that passed the live HIGH gate (prob >= 0.70) keep their value."""
    f = ffg_prob(day, precap)
    f = np.where(capped, np.minimum(f, SLIGHT_TOP), f)
    return np.where(prob >= 0.70, prob, f).astype(np.float32), f


def shadow81(day, prob, precap, capped):
    """Section 81 shadow, definition 2 (2026-10-31): shadow() then the live small-area rule (section 33b), same
    parameters and order as the live first guess (cap -> HIGH -> small-area rule). Returns (post, pre, ffg after the D2b
    ceiling); the calibrated FFG probability itself (likelihood axis) is ffg_prob(day, precap), uncapped."""
    from scripts.live_modelb import small_rule
    pre, f = shadow(day, prob, precap, capped)
    return small_rule(pre), pre, f


def map_sha():
    """sha256 of the frozen maps with LF line endings (canonical: the same on the laptop's CRLF checkout and the cloud)."""
    return hashlib.sha256(MAP.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


DEF = "section 81 shadow definition 2: FFG map of the pre-rule score; D2b-governed cells <= 0.39; live HIGH (>= 0.70) kept; section 33b small-area rule"
FIRST = "20261031"


def live(init=None):
    runs = [init] if init else sorted(p.name for p in LIVE.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit() and p.name >= FIRST)
    sha = map_sha()
    for s in runs:
        d0 = LIVE / s
        for day in (1, 2, 3):
            src, dst = d0 / f"day{day}_modelb20.npz", d0 / f"day{day}_ffg81.npz"
            if dst.exists() and not init or not src.exists():
                continue
            with np.load(src) as z:
                if "precap" not in z.files or "capped" not in z.files:
                    continue
                prob, precap, capped = z["prob"].astype(float), z["precap"].astype(float), z["capped"].astype(bool)
            sh, sh0, f = shadow81(day, prob, precap, capped)
            L = grid.land_mask()
            np.savez_compressed(dst, ffg=np.where(L, ffg_prob(day, precap), 0).astype(np.float32), shadow=np.where(L, sh, 0),
                                shadow_pre33b=np.where(L, sh0, 0), map_sha=np.array(sha), definition=np.array(DEF))
            print(f"ffg80 {s} day{day}: FFG max {np.nanmax(np.where(L, f, 0)):.2f}; shadow cells >= 40% {int((L & (sh >= 0.40)).sum())} "
                  f"(live first guess {int((L & (prob >= 0.40)).sum())})", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        fit()
    else:
        live(sys.argv[2] if len(sys.argv) > 2 else None)
