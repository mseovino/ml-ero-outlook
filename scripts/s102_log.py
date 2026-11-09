"""Section 102 prospective log (VALIDATION.md section 102, frozen ae5862e). Archive only: never changes, displays or
publishes a forecast. For each 00Z init >= 20261110, Days 1-3, records the section 100 classes (0 J, 1 R, 2 S, 3 N,
-1 ineligible) with the factor values, the issued first-guess probability and the HIGH-exempt flag:
    output/live/<init>/s102_log.npz + s102_log_meta.json (status "complete"); immutable once written and verified.
Failed attempts go to output/live/<init>/s102_log_failed/ for audit.
    python -m scripts.s102_log [YYYYMMDD ...]    (default: the latest archived init)
"""
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

from ero import config as C

LIVE = C.OUTPUT / "live"
START = "20261110"
CODE = {"J": 0, "R": 1, "S": 2, "N": 3}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def commit():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def classify(cor, cape, r, cpc):
    """Section 100.2, frozen: RU = corfidi >= 15 or (cape_max < 250 and r < .25); SU = CPC <= 30."""
    ok = np.isfinite(cor) & np.isfinite(cape) & np.isfinite(r) & np.isfinite(cpc)
    with np.errstate(invalid="ignore"):
        RU = (cor >= 15) | ((cape < 250) & (r < 0.25))
        SU = cpc <= 30
    c = np.where(RU & SU, 0, np.where(RU, 1, np.where(SU, 2, 3))).astype(np.int8)
    return np.where(ok, c, -1).astype(np.int8)


def build(s, live=LIVE):
    from scripts.cpc_soil import live_grid
    from scripts.doctrine_gate import HIGH_TAU
    from scripts.live_modelb import V20_INPUTS
    from scripts.ne_fix import OUT_DIR as INGR
    d = live / s
    fi, fv = INGR / f"{s}.npz", V20_INPUTS / f"{s}.npz"
    meta = dict(init=s, section="102", frozen="ae5862e", code_commit=commit(), written_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                inputs={"ingredients": sha(fi), "v20_inputs": sha(fv)}, leads={})
    if not fi.exists() or not fv.exists():
        raise RuntimeError(f"missing inputs: ingredients {fi.exists()}, v20 inputs {fv.exists()}")
    ing, v = np.load(fi), np.load(fv)
    pct, st = live_grid(int(s))
    meta["cpc"] = st
    arr = {}
    for day in (1, 2, 3):
        fp = d / f"day{day}_modelb20.npz"
        meta["inputs"][f"day{day}_modelb20"] = sha(fp)
        if not fp.exists():
            meta["leads"][str(day)] = "missing first guess"
            continue
        z = np.load(fp)
        g = lambda k: v[f"{day}_{k}"].astype(float) if f"{day}_{k}" in v.files else None
        cor = ing[f"{day}_corfidi"].astype(float) if f"{day}_corfidi" in ing.files else None
        cape = ing[f"{day}_cape_max"].astype(float) if f"{day}_cape_max" in ing.files else None
        ra, rg = g("r_aifs_pk6"), g("r_ag_pk6")
        prob = z["prob"].astype(np.float32)
        if cor is None or cape is None or ra is None or rg is None or pct is None:
            cls = np.full(prob.shape, -1, np.int8)
            meta["leads"][str(day)] = "ineligible: missing factor input"
            r = np.full(prob.shape, np.nan)
            cor = cor if cor is not None else np.full(prob.shape, np.nan)
            cape = cape if cape is not None else np.full(prob.shape, np.nan)
        else:
            r = np.fmax(ra, rg)
            cls = classify(cor, cape, r, pct)
            meta["leads"][str(day)] = "ok"
        sev = z["severity"].astype(float)
        pre = z["precap"].astype(float) if "precap" in z.files else prob.astype(float)
        exempt = (np.nan_to_num(sev) >= HIGH_TAU.get(day, 9)) & (pre >= 0.40)
        arr[f"d{day}_cls"] = cls
        arr[f"d{day}_prob"] = prob
        arr[f"d{day}_exempt"] = exempt
        arr[f"d{day}_corfidi"] = cor.astype(np.float32)
        arr[f"d{day}_cape_max"] = cape.astype(np.float32)
        arr[f"d{day}_r"] = np.asarray(r, np.float32)
        arr[f"d{day}_cpc"] = (pct if pct is not None else np.full(prob.shape, np.nan)).astype(np.float32)
        sl = (prob >= 0.15) & (prob < 0.40) & ~exempt
        meta["leads"][f"{day}_slight_counts"] = {q: int(((cls == c_) & sl).sum()) for q, c_ in CODE.items()}
    if not arr:
        raise RuntimeError("no lead had a first guess")
    return arr, meta


def verify(s, live=LIVE):
    d = live / s
    f, m = d / "s102_log.npz", d / "s102_log_meta.json"
    if not (f.exists() and m.exists()):
        return False, "absent"
    meta = json.loads(m.read_text())
    if meta.get("status") != "complete" or meta.get("sha256") != sha(f):
        return False, "metadata / checksum mismatch"
    with np.load(f) as z:
        if not any(k.endswith("_cls") for k in z.files):
            return False, "no class grids"
    return True, "ok"


def quarantine(s, why, live=LIVE, meta=None):
    fdir = live / s / "s102_log_failed"
    fdir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (fdir / f"{stamp}_attempt.json").write_text(json.dumps({**(meta or {}), "status": "failed", "reason": why}, indent=1), encoding="utf-8")


def log_init(s, live=LIVE):
    if s < START:
        return f"{s}: before the section 102 start ({START}); not logged"
    if not (live / s).is_dir():
        return f"{s}: no archived run"
    ok, why = verify(s, live)
    if ok:
        return f"{s}: record exists and verifies; left unchanged"
    if (live / s / "s102_log.npz").exists() or (live / s / "s102_log_meta.json").exists():
        quarantine(s, f"existing record invalid ({why}); not overwritten", live)
        return f"{s}: existing record invalid ({why}); quarantined note written, record not overwritten"
    try:
        arr, meta = build(s, live)
    except Exception as e:  # noqa: BLE001
        quarantine(s, repr(e), live)
        return f"{s}: FAILED ({e!r}); attempt kept in s102_log_failed/"
    f = live / s / "s102_log.npz"
    np.savez_compressed(f, **arr)
    meta.update(status="complete", sha256=sha(f))
    (live / s / "s102_log_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    ok, why = verify(s, live)
    return f"{s}: written ({'verified' if ok else 'VERIFY FAILED: ' + why}); leads {meta['leads']}"


def main(args):
    if not args:
        runs = sorted(p.name for p in LIVE.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 8)
        args = runs[-1:]
    for s in args:
        print(log_init(s), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
