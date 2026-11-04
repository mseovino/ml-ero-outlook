"""Section 90 nightly counterfactual log (VALIDATION.md section 90, frozen e5ef788). Archive only: never changes or
publishes a forecast. For the 00Z issued first guess, Days 1-3 (not the afternoon T1+Q product), rebuilds from the
archived day{N}_modelb20.npz (pre-rule probability, D2b governed mask, severity, tau) the current post-doctrine field
(governed cells at min(p, .39)) and the candidate (governed PLAINS / MDWST cells valid Oct 1 - Apr 30 at min(p, .14)),
runs both through the unchanged live HIGH gate and small-area rule, checks that the current rebuild reproduces the
archived first guess exactly, and writes one immutable record per init:
    output/live/<init>/s90_log.npz  (+ s90_log_meta.json, status "complete") - written only after a preflight of all
    inputs and only when all three leads reproduce; failed or invalid attempts go to output/live/<init>/s90_log_failed/
    for audit; an existing record counts as done only after verify() checks its metadata and checksum. Rows: every governed D2b cell in PLAINS / MDWST, Days 1-3,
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


OK = "reproduces the archived first guess"
COLS = ["init", "valid", "lead", "iy", "ix", "lat", "lon", "region", "in_window", "pre_rule_p", "cur_p", "cur_cat", "can_p", "can_cat"]


def verify(s):
    """True only if the canonical record exists, its metadata says complete with all three leads reproducing, and the
    record's file still matches the checksum written in its metadata. File existence alone is never enough."""
    d = LIVE / s
    out, mout = d / "s90_log.npz", d / "s90_log_meta.json"
    if not (out.exists() and mout.exists()):
        return False, "canonical record incomplete (npz or metadata missing)"
    try:
        m = json.loads(mout.read_text())
    except Exception as e:  # noqa: BLE001
        return False, f"metadata unreadable: {e}"
    if m.get("status") != "complete":
        return False, f"metadata status {m.get('status')!r}"
    rep = m.get("reproduction", {})
    if sorted(rep) != ["1", "2", "3"] or any(v != OK for v in rep.values()):
        return False, f"reproduction not complete for all three leads: {rep}"
    if m.get("log_sha256") != sha(out):
        return False, "record checksum does not match its metadata"
    return True, "verified complete record"


def quarantine(s, why, arr=None, meta=None):
    """Keep a failed or invalid attempt for audit (never used as the canonical record)."""
    d = LIVE / s
    fdir = d / "s90_log_failed"
    fdir.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    k = 0
    while any(fdir.glob(f"{stamp}_*")):  # never overwrite an earlier audit copy
        k += 1
        stamp = f"{stamp.split('-')[0]}-{k}"
    for name in ("s90_log.npz", "s90_log_meta.json"):  # an invalid canonical pair is moved aside, never deleted
        if (d / name).exists():
            (d / name).replace(fdir / f"{stamp}_{name}")
    if arr is not None:
        np.savez_compressed(fdir / f"{stamp}_attempt.npz", data=arr, columns=np.array(COLS), regions=np.array(REGIONS))
    (fdir / f"{stamp}_attempt.json").write_text(json.dumps({**(meta or {}), "status": "failed", "reason": why}, indent=1), encoding="utf-8")
    print(f"s90_log {s}: FAILED - {why} (audit copy in {fdir.name}/{stamp}_*)", flush=True)


def log_init(s):
    from scripts.fit_v12r import group_of
    from scripts.live_modelb import gate, small_rule, THR
    d = LIVE / s
    out, mout = d / "s90_log.npz", d / "s90_log_meta.json"
    if out.exists() or mout.exists():
        ok, why = verify(s)
        if ok:
            print(f"s90_log {s}: {why} - immutable, not rewritten", flush=True)
            return True
        quarantine(s, f"existing canonical record invalid: {why}")
    # preflight: every input present before anything is computed or written
    need = [d / "meta_modelb20.json"] + [d / f"day{k}_modelb20.npz" for k in (1, 2, 3)]
    missing = [q.name for q in need if not q.exists()]
    if missing:
        quarantine(s, f"preflight: missing inputs {missing}")
        return False
    mb = json.loads((d / "meta_modelb20.json").read_text())
    init = dt.datetime.strptime(s, "%Y%m%d")
    L = grid.land_mask()
    reg = group_of(grid.LAT2D.ravel(), grid.LON2D.ravel()).reshape(grid.NY, grid.NX)
    inreg = np.isin(reg, REGIONS) & L
    rows, checks, srcs = [], {}, {}
    for day in (1, 2, 3):
        f = d / f"day{day}_modelb20.npz"
        srcs[str(day)] = sha(f)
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
        checks[str(day)] = OK if same else "MISMATCH with the archived first guess"
        iy, ix = np.nonzero(gov & inreg)
        for a, b in zip(iy, ix):
            rows.append((int(s), int(f"{valid:%Y%m%d}"), day, a, b, float(grid.LAT2D[a, b]), float(grid.LON2D[a, b]),
                         REGIONS.index(reg[a, b]), int(inwin), float(pre[a, b]), float(res["cur"][0][a, b]), int(res["cur"][1][a, b]),
                         float(res["can"][0][a, b]), int(res["can"][1][a, b])))
    arr = np.array(rows, dtype=float).reshape(-1, len(COLS))
    meta = {"init": s, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "code_commit": commit(),
            "protocol": "VALIDATION.md section 90, frozen e5ef788", "product": "00Z issued first guess, Days 1-3",
            "reproduction": checks, "rows": len(rows), "changed_category_rows": int((arr[:, 11] != arr[:, 13]).sum()) if len(arr) else 0,
            "source_npz_sha256": srcs, "model_sha256": mb.get("model_sha256"),
            "doctrine_gate_sha256": sha(C.MODELS / "doctrine_gate.json"), "manifest_sha256": sha(C.MODELS / "MANIFEST.json")}
    if any(v != OK for v in checks.values()):
        quarantine(s, f"reproduction failed: {checks}", arr, meta)
        return False
    # canonical record only after all three leads reproduce; written via temporary files, metadata last
    tmp = d / "s90_log.partial.npz"
    np.savez_compressed(tmp, data=arr, columns=np.array(COLS), regions=np.array(REGIONS))
    tmp.replace(out)
    meta.update(status="complete", log_sha256=sha(out))
    tm = d / "s90_log_meta.partial.json"
    tm.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    tm.replace(mout)
    ok, why = verify(s)
    print(f"s90_log {s}: {len(rows)} governed PLAINS / MDWST cells, category changed {meta['changed_category_rows']}; "
          f"reproduction {checks}; {why}", flush=True)
    return ok


if __name__ == "__main__":
    inits = sys.argv[1:] or [sorted(p.name for p in LIVE.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 8)[-1]]
    ok = all(log_init(s) for s in inits)
    sys.exit(0 if ok else 1)
