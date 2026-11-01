"""Section 84 eligibility archive (VALIDATION.md section 84; archive only - never changes a forecast).
For each live run and Days 1-3, saves output/live/<init>/day{d}_elig84.npz: the pre-rule score, GEFS CAPE max, the
peak-rate fields, the HIGH exemption, the Pacific exclusion, the component and composite eligibility masks (all at
full precision on the 0.5 deg grid) and provenance. Append-only: an existing file is never rewritten; a run that cannot
be archived gets a line in day{d}_elig84_MISSING.txt with the reason (missing never means "not eligible"); a later
successful archive is written alongside and the MISSING log is kept.
    python -m scripts.elig84 [YYYYMMDD | --recent]   default: every run from 2026-10-05 without an archive file;
                                                     --recent: runs from the last 3 days only (the nightly step)
"""
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import traceback

import numpy as np

from ero import config as C, grid

LIVE = C.OUTPUT / "live"
FIRST = "20261005"
RATE1, RATE6, CAPE_GOV, CAPE_AFFECT, SCORE_MIN = 12.7, 25.4, 50.0, 150.0, 0.15


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def commit():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    except Exception:
        return "unknown"


def source(s, day):
    """(path, how) of the run's Day d file with precap / severity / tau, or (None, reason)."""
    from scripts.map_export import PRECAP
    f = LIVE / s / f"day{day}_modelb20.npz"
    if not f.exists():
        return None, "no day file in the live archive"
    with np.load(f) as z:
        if "precap" in z.files:
            return f, "run"
    g = PRECAP / s / f"day{day}_modelb20.npz"
    if g.exists():
        return g, "recomputed by map_export (verified equal to the archived first guess)"
    return None, "no archived pre-rule score and no verified recomputation"


def one(s, day):
    from scripts.live_modelb import CONFIG, V20_INPUTS
    from scripts.ne_fix import OUT_DIR as INGR
    from scripts.fit_v12r import group_of
    f, how = source(s, day)
    if f is None:
        return None, how
    vp, ip = V20_INPUTS / f"{s}.npz", INGR / f"{s}.npz"
    for p in (vp, ip):
        if not p.exists():
            return None, f"missing input {p.name} in {p.parent.name}"
    with np.load(f) as z:
        pre = z["precap"].astype(np.float32)
        capped = z["capped"].astype(bool) if "capped" in z.files else None
        sev = z["severity"].astype(np.float32)
        tau = float(z["tau"]) if "tau" in z.files else np.nan
    v, ing = np.load(vp), np.load(ip)
    g = lambda k: v[f"{day}_{k}"].astype(np.float32) if f"{day}_{k}" in v.files else np.full(pre.shape, np.nan, np.float32)
    cape = ing[f"{day}_cape_max"].astype(np.float32) if f"{day}_cape_max" in ing.files else np.full(pre.shape, np.nan, np.float32)
    if day == 1:
        rate, rthr, rname = g("hrrr_pk1"), RATE1, "HRRR peak 1-h (mm)"
        r_aifs = r_ag = ffg6 = np.full(pre.shape, np.nan, np.float32)
    else:
        r_aifs, r_ag, ffg6 = g("r_aifs_pk6"), g("r_ag_pk6"), g("ffg6")
        rate, rthr, rname = np.fmax(r_aifs * ffg6, r_ag * ffg6), RATE6, "max(AIFS, AIGEFS) peak 6-h (mm)"
    cfg = json.loads(CONFIG.read_text())
    m = json.loads((C.MODELS / cfg["model"]).read_text())
    high_elig = day in cfg["high_days"] and str(day) in m["days"]
    region = group_of(grid.LAT2D, grid.LON2D)
    with np.errstate(invalid="ignore"):
        exempt = bool(high_elig and np.isfinite(tau)) & (np.nan_to_num(sev) >= (tau if np.isfinite(tau) else 9)) & (pre >= 0.40)
        pac = (region == "WEST") & (grid.LON2D < -117)
        score_ok = pre >= SCORE_MIN
        cape_ok = np.isfinite(cape)
        rate_known = np.isfinite(rate)
        rate_low = rate_known & (rate < rthr)
        elig = score_ok & cape_ok & rate_low & ~pac & ~exempt
        governed_cape = elig & (cape < CAPE_GOV)
        nonwest = region != "WEST"
        affected = elig & nonwest & (cape < CAPE_AFFECT)
    check = None if capped is None else bool(np.array_equal(governed_cape, capped))
    init = dt.datetime.strptime(s, "%Y%m%d")
    vs = init + dt.timedelta(hours=12 + 24 * (day - 1))
    meta = {"section": "VALIDATION.md section 84", "init": f"{init:%Y-%m-%d} 00Z", "day": day,
            "valid": f"{vs:%Y-%m-%d %HZ} - {vs + dt.timedelta(days=1):%Y-%m-%d %HZ}", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "code_commit": commit(), "score_source": how, "score_file": os.path.relpath(f, C.ROOT), "score_file_sha256": sha(f),
            "inputs_sha256": {vp.name + " (v20 inputs)": sha(vp), ip.name + " (ingredients)": sha(ip)},
            "model": cfg["model"], "high_days": cfg["high_days"], "tau": tau,
            "thresholds": {"score_min": SCORE_MIN, "rate_day1_mm_1h": RATE1, "rate_days23_mm_6h": RATE6, "cape_governed": CAPE_GOV,
                           "cape_affected": CAPE_AFFECT, "high_exempt_score": 0.40, "pacific_lon": -117.0},
            "rate_field": rname, "cape_field": "GEFS day-max CAPE (J/kg), ne_fix ingredients",
            "grid": {"ny": int(grid.NY), "nx": int(grid.NX), "lat0": float(grid.LAT2D[0, 0]), "lon0": float(grid.LON2D[0, 0]),
                     "lat_sha256": hashlib.sha256(np.ascontiguousarray(grid.LAT2D, np.float64).tobytes()).hexdigest()[:16]},
            "governed_mask_equals_run_capped": check,
            "counts": {"eligible": int(elig.sum()), "governed": int(governed_cape.sum()), "affected_nonwest_cape_lt_150": int(affected.sum())}}
    arrays = dict(score_precap=pre, cape_max=cape, rate=rate.astype(np.float32), r_aifs_pk6=r_aifs, r_ag_pk6=r_ag, ffg6=ffg6,
                  severity=sev, high_exempt=exempt, pacific=pac, score_ok=score_ok, cape_known=cape_ok, rate_known=rate_known,
                  rate_low=rate_low, eligible=elig, governed_cape_lt_50=governed_cape, nonwest=nonwest, affected=affected,
                  region=region.astype("U8"))
    for k, a in arrays.items():
        assert a.shape == (grid.NY, grid.NX), k
    return arrays, meta


def archive(init=None, recent=False):
    runs = [init] if init else sorted(p.name for p in LIVE.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit() and p.name >= FIRST)
    if recent:
        cut = (dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=3)).strftime("%Y%m%d")
        runs = [s for s in runs if s >= cut]
    for s in runs:
        for day in (1, 2, 3):
            out, miss = LIVE / s / f"day{day}_elig84.npz", LIVE / s / f"day{day}_elig84_MISSING.txt"
            if out.exists():
                continue
            try:
                arrays, meta = one(s, day)
            except Exception:
                arrays, meta = None, "error: " + traceback.format_exc().strip().splitlines()[-1]
            if arrays is None:
                with open(miss, "a", encoding="utf-8") as fh:
                    fh.write(f"{dt.datetime.now(dt.timezone.utc).isoformat()} not archived: {meta}\n")
                print(f"elig84 {s} day{day}: MISSING ({meta})", flush=True)
                continue
            tmp = out.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
            tmp.replace(out)
            print(f"elig84 {s} day{day}: eligible {meta['counts']['eligible']}, governed {meta['counts']['governed']}, "
                  f"affected {meta['counts']['affected_nonwest_cape_lt_150']}; governed == run capped: "
                  f"{meta['governed_mask_equals_run_capped']}; score from {meta['score_source'].split(' (')[0]}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else None
    archive(None, recent=True) if a == "--recent" else archive(a)
