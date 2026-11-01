"""Section 84: prospective replication of the section 83 CAPE-conditional relationship (VALIDATION.md section 84; no live use).
    V2A_TAG=2run python -m scripts.rep84 freeze   -> scripts/rep84_frozen.json (M0 / M1 refit once on the full section 83
                                                     non-West sample, per truth) and the support projection (no outcomes
                                                     after 2026-10-04 are read)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts.capecal83 import KNOTS, design, todate
from scripts.edge82 import SAMPLE, systems

FROZEN = Path(__file__).with_name("rep84_frozen.json")
AFFECT = 150.0  # GEFS CAPE (J/kg) below which a cell is "affected": section 83 impact effect >= 0.04 log-odds there (fixed before replication)


def eligible_rows():
    """Section 83 population rows (non-West) with score, lead, CAPE, outcomes (FFG, impact) and valid dates."""
    import pandas as pd
    from scripts.doctrine_gate import HIGH_TAU
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts import hfa
    from scripts.impact_gate import impact_labels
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
    pre = deployed(fr, zz["p_v20"].astype(float), yw)[k]
    sev = z0["sev"][k]
    day = fr.day.to_numpy(); vd = fr.valid.to_numpy(); region = fr.region.to_numpy()
    cape = fr.cape_max.to_numpy(float); ffg6 = fr.ffg6.to_numpy(float); pk1 = fr.hrrr_pk1.to_numpy(float)
    pk6 = np.fmax(fr.r_aifs_pk6.to_numpy(float) * ffg6, fr.r_ag_pk6.to_numpy(float) * ffg6)
    with np.errstate(invalid="ignore"):
        rate_low = np.where(day == 1, pk1 < 12.7, pk6 < 25.4)
        rate_known = np.where(day == 1, np.isfinite(pk1), np.isfinite(pk6))
        exempt = np.zeros(len(fr), bool)
        for d, t in HIGH_TAU.items():
            exempt |= (day == d) & (sev >= t) & (pre >= 0.40)
        elig = (day <= 3) & (pre >= 0.15) & np.isfinite(cape) & rate_known & rate_low & ~exempt & (region != "WEST")
    rows = np.flatnonzero((vd >= SAMPLE[0]) & (vd <= SAMPLE[1]) & np.isin(vd, dates) & elig)
    v = vd[rows]; iy, ix = fr.iy.values[rows], fr.ix.values[rows]
    ti = np.array([di[x] for x in v])
    imp, _, _ = impact_labels(pd.DataFrame({"valid": v, "iy": iy, "ix": ix}))
    return dict(p=pre[rows], day=day[rows], cape=cape[rows], v=v, region=region[rows],
                y={"FFG": Z[ti, 0, iy, ix].astype(float), "impact": imp.astype(float)})


def fit_one(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    f = LogisticRegression(C=1e6, max_iter=5000).fit((X - mu) / sd, y)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "coef": f.coef_[0].tolist(), "intercept": float(f.intercept_[0])}


def predict(m, X):
    z = ((X - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["coef"]) + m["intercept"]
    return 1 / (1 + np.exp(-z))


def apply(p, day, cape, truth, frozen=None):
    """Frozen M0 and M1 probabilities and the affected mask for given rows."""
    fz = frozen or json.loads(FROZEN.read_text(encoding="utf-8"))
    t = fz["truths"][truth]
    q0 = predict(t["M0"], design(p, day, cape, False))
    q1 = predict(t["M1"], design(p, day, cape, True))
    return q0, q1, cape < AFFECT


def freeze():
    r = eligible_rows()
    out = {"rule": "VALIDATION.md section 84 (frozen before any post-2026-10-04 outcome is read)",
           "sample": list(SAMPLE), "population": "section 83 non-West eligible rows", "knots_log1p_cape": KNOTS.tolist(),
           "affected_cape_below": AFFECT, "truths": {}}
    for tn, y in r["y"].items():
        out["truths"][tn] = {"M0": fit_one(design(r["p"], r["day"], r["cape"], False), y),
                             "M1": fit_one(design(r["p"], r["day"], r["cape"], True), y), "rows": int(len(y)), "events": int(y.sum())}
    FROZEN.write_text(json.dumps(out, indent=0), encoding="utf-8")
    print(f"{FROZEN} sha256 {hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:12]}")
    # support projection from the section 83 sample (historical counts only)
    q0, q1, aff = apply(r["p"], r["day"], r["cape"], "impact", out)
    caps = r["cape"][aff]
    print(f"Affected (CAPE < {AFFECT:.0f}): {int(aff.sum())} of {len(aff)} rows; CAPE range "
          f"{caps.min():.0f}-{caps.max():.0f} (95th pct {np.percentile(caps, 95):.0f})")
    v = r["v"][aff]; mon = v // 100
    months = sorted(set(r["v"] // 100))
    print(f"Section 83 sample: {len(months)} months; affected valid days {len(np.unique(v))}, systems {systems(v)}, "
          f"impact events {int(r['y']['impact'][aff].sum())}")
    for m in months:
        mm = mon == m
        print(f"  {m}: cells {int(mm.sum()):5d}  days {len(np.unique(v[mm])):3d}  systems {systems(v[mm]) if mm.any() else 0:3d}  "
              f"impact events {int(r['y']['impact'][aff][mm].sum()):4d}")


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
