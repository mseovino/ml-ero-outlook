"""Section 90 nightly counterfactual log (VALIDATION.md section 90, frozen e5ef788). Archive only: never changes or
publishes a forecast. For the 00Z issued first guess, Days 1-3 (not the afternoon T1+Q product), rebuilds from the
archived day{N}_modelb20.npz (pre-rule probability, D2b governed mask, severity, tau) the current post-doctrine field
(governed cells at min(p, .39)) and the candidate (governed PLAINS / MDWST cells valid Oct 1 - Apr 30 at min(p, .14)),
runs both through the unchanged live HIGH gate and small-area rule, checks that the current rebuild reproduces the
archived first guess exactly, and writes one immutable record per init:
    output/live/<init>/s90_log.npz  (+ s90_log_meta.json)   - every governed D2b cell in PLAINS / MDWST, Days 1-3,
    in-window or not, changed or not: init, valid, lead, iy, ix, lat, lon, region, regime flag, pre-rule probability,
    current / candidate probability and category; meta: code commit, model / config / source hashes, reproduction check.
    python -m scripts.s90_log [YYYYMMDD ...]    (default: the latest archived init)
"""
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

from ero import config as C, grid

REGIONS = ("PLAINS", "MDWST")
COOL = (10, 11, 12, 1, 2, 3, 4)
LIVE = C.OUTPUT / "live"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def commit():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def log_init(s):
    from scripts.fit_v12r import group_of
    from scripts.live_modelb import gate, small_rule, THR
    d = LIVE / s
    out, mout = d / "s90_log.npz", d / "s90_log_meta.json"
    if out.exists():
        print(f"s90_log {s}: exists - immutable, not rewritten", flush=True)
        return True
    mb = json.loads((d / "meta_modelb20.json").read_text())
    init = dt.datetime.strptime(s, "%Y%m%d")
    L = grid.land_mask()
    reg = group_of(grid.LAT2D.ravel(), grid.LON2D.ravel()).reshape(grid.NY, grid.NX)
    inreg = np.isin(reg, REGIONS) & L
    rows, checks, srcs = [], {}, {}
    for day in (1, 2, 3):
        f = d / f"day{day}_modelb20.npz"
        if not f.exists():
            checks[day] = "missing"
            continue
        srcs[day] = sha(f)
        z = np.load(f)
        pre, gov, sev, prob = z["precap"].astype(np.float32), z["capped"].astype(bool), z["severity"], z["prob"]
        tau = None if np.isnan(z["tau"]) else float(z["tau"])
        elig = bool(mb["days"][str(day)]["high_eligible"])
        valid = (init + dt.timedelta(days=day - 1)).date()
        inwin = valid.month in COOL
        pa_cur = np.where(gov, np.minimum(pre, 0.39), pre).astype(np.float32)
        pa_can = np.where(gov & inreg & inwin, np.minimum(pre, 0.14), pa_cur).astype(np.float32)
        res = {}
        for nm, pa in (("cur", pa_cur), ("can", pa_can)):
            p, cat, _, _, _ = gate(pa, sev, tau, elig)
            p = small_rule(p)
            cat = np.where(cat == 4, 4, np.searchsorted(THR, p, side="right")).astype(np.int8)
            res[nm] = (p, cat)
        same = bool(np.array_equal(res["cur"][0], prob)) and bool(np.array_equal(res["cur"][1], z["cat"]))
        checks[day] = "reproduces the archived first guess" if same else "MISMATCH with the archived first guess"
        iy, ix = np.nonzero(gov & inreg)
        for a, b in zip(iy, ix):
            rows.append((int(s), int(f"{valid:%Y%m%d}"), day, a, b, float(grid.LAT2D[a, b]), float(grid.LON2D[a, b]),
                         REGIONS.index(reg[a, b]), int(inwin), float(pre[a, b]), float(res["cur"][0][a, b]), int(res["cur"][1][a, b]),
                         float(res["can"][0][a, b]), int(res["can"][1][a, b])))
    cols = ["init", "valid", "lead", "iy", "ix", "lat", "lon", "region", "in_window", "pre_rule_p", "cur_p", "cur_cat", "can_p", "can_cat"]
    arr = np.array(rows, dtype=float).reshape(-1, len(cols))
    np.savez_compressed(out, data=arr, columns=np.array(cols), regions=np.array(REGIONS))
    meta = {"init": s, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "code_commit": commit(),
            "protocol": "VALIDATION.md section 90, frozen e5ef788", "product": "00Z issued first guess, Days 1-3",
            "reproduction": checks, "rows": len(rows), "changed_category_rows": int((arr[:, 11] != arr[:, 13]).sum()) if len(arr) else 0,
            "source_npz_sha256": srcs, "model_sha256": mb.get("model_sha256"),
            "doctrine_gate_sha256": sha(C.MODELS / "doctrine_gate.json"), "manifest_sha256": sha(C.MODELS / "MANIFEST.json"),
            "log_sha256": sha(out)}
    mout.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    ok = all(v == "reproduces the archived first guess" for v in checks.values())
    print(f"s90_log {s}: {len(rows)} governed PLAINS / MDWST cells, category changed {meta['changed_category_rows']}; "
          f"reproduction {checks}", flush=True)
    return ok


if __name__ == "__main__":
    inits = sys.argv[1:] or [sorted(p.name for p in LIVE.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 8)[-1]]
    ok = all(log_init(s) for s in inits)
    sys.exit(0 if ok else 1)
