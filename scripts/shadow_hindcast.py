"""Impact-scale shadow hindcast for archived live runs from before the live shadow (display only).

For every archived 00Z run in output/live that has the issued first guess (day*_modelb20.npz) but no
meta_impactov.json, apply the current shadow (models/impact_overlay.json, v3.2) to the first guess exactly as it was
issued, with the same inputs the live shadow uses: the init's 30-day wetness (d30) and AIFS Single 24-h totals for the
QPF floor. Writes day{d}_impactov.npz + meta_impactov.json with "hindcast": true. Nothing else in the run changes, and
runs that already have a shadow are skipped, except the CORRECT list (live shadows of 11/26-11/29, whose
wetness input was broken by a gap in the cloud's Stage IV archive), which are re-run once with the as-issued
files kept as *_asissued.

The cloud keeps only a few days of inputs, so the laptop packs them once:
    python -m scripts.shadow_hindcast build 20261014 20261129  -> data/processed/shadow_hindcast_inputs.npz
    python -m scripts.shadow_hindcast                          -> writes the missing hindcasts (cloud step)
The shadow's calibration and rules were fitted and chosen on valid days 2025-07-02..2026-10-04 (the section 114 truth
cache), so every hindcast run here (10/14 on) is out of sample. (Metas written on 2026-11-29 say in_sample for inits
<= 10/31; that flag was wrong and the map ignores it.)
"""
import datetime as dt
import json
import shutil
import sys

import numpy as np

from ero import config as C

LIVE = C.OUTPUT / "live"
# Live shadows computed while the cloud's Stage IV daily archive lacked 10/23-11/18 (found 2026-11-29): the 30-day
# wetness input had too few days and fell back to 0 (normal) everywhere. Re-run with the full archive; the files as
# they were are kept next to them as *_asissued (display only; nothing is deleted).
CORRECT = {s: "corrected 2026-11-29: the 30-day wetness input was missing (cloud Stage IV archive gap 10/23-11/18); "
              "re-run with the full archive" for s in ("20261126", "20261127", "20261128", "20261129")}
# Runs that get only the last step (scripts/east_cool.py) applied to the grids as issued, at the forecaster's request.
RESTEP = {"20261221": "corrected 2026-12-21: the East cool-season MDT rules (VALIDATION 187, 189) were applied after the run; "
                      "the values as issued are kept in the archive"}
INPUTS = C.PROCESSED / "shadow_hindcast_inputs.npz"
FIT_END = "20261004"  # last valid day in the calibration sample (the section 114 truth cache ends 10/04)


def build(a, b):
    from scripts.build_dryness import Dryness, build_daily
    from scripts.build_v20_inputs import WIN, aifs_to_grid
    build_daily(dt.datetime.strptime(b, "%Y%m%d").date())  # incl. the backfill of missing recent days
    dry = Dryness()  # fresh from the daily archive (not the per-init cache files, which may predate a backfill)
    out, d = {}, dt.datetime.strptime(a, "%Y%m%d")
    while d <= dt.datetime.strptime(b, "%Y%m%d"):
        s = f"{d:%Y%m%d}"
        out[f"{s}_d30"] = dry.grids(d)["d30"].astype(np.float32)
        f = C.PROCESSED / "aifs_single" / f"aifs_{s}.npz"
        if f.exists():
            with np.load(f) as az:
                lead, tp = list(az["lead_h"]), az["tp6"].astype(np.float32)
                for day, hs in WIN.items():
                    if all(h in lead for h in hs):
                        out[f"{s}_{day}_aifs_in"] = (np.sum([aifs_to_grid(tp[lead.index(h)], az["lat"], az["lon"])
                                                             for h in hs], 0) / 25.4).astype(np.float32)
        print(s, "aifs days", sorted(k[9] for k in out if k.startswith(s) and k.endswith("aifs_in")), flush=True)
        d += dt.timedelta(days=1)
    np.savez_compressed(INPUTS, **out)
    print(f"wrote {INPUTS} ({INPUTS.stat().st_size / 1e6:.1f} MB, {len(out)} grids)")


def restep(s, reason):
    """Apply the last step to an archived run once; the files as issued are kept as *_asissued. Nothing is written unless every
    input could be read (retried at the next cloud run)."""
    from scripts.live_impact_overlay import east_step
    p = LIVE / s
    mf = p / "meta_impactov.json"
    if not mf.exists():
        return "not archived here"
    meta = json.loads(mf.read_text())
    if meta.get("east_cool"):
        return "already applied"
    d0, z = dt.datetime.strptime(s, "%Y%m%d"), {}
    for d in (3, 4, 5):
        with np.load(p / f"day{d}_impactov.npz") as f:
            z[d] = {k: f[k] for k in f.files}
    valid = {d: int((d0 + dt.timedelta(days=d - 1)).strftime("%Y%m%d")) for d in z}
    sh, pre_ec, hatch, ec = east_step(s, {d: x["prob"] for d, x in z.items()}, {d: x["pre"] for d, x in z.items()}, valid)
    if "error" in ec or "gate_error" in ec or any(isinstance(v.get("gate"), str) for v in ec.values()):
        return f"inputs not ready, nothing written: {ec}"
    from ero.categories import cat_of
    for f in [p / f"day{d}_impactov.npz" for d in z] + [mf]:
        keep = f.with_name(f.stem + "_asissued" + f.suffix)
        if not keep.exists():
            shutil.copy2(f, keep)
    for d in hatch:
        g = sh[d]
        cat = cat_of(np.nan_to_num(g, nan=0.0)).astype(np.uint8)
        np.savez_compressed(p / f"day{d}_impactov.npz", **{**z[d], "prob": g.astype(np.float32), "cat": cat,
                                                            "pre_ec": pre_ec[d].astype(np.float32), "hatch": hatch[d]})
        meta["days"][str(d)] = {"max": float(np.nanmax(g)), "cells": [int((cat == k).sum()) for k in (1, 2, 3, 4)]}
    meta.update(east_cool=ec, corrected=reason, corrected_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"))
    mf.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return f"applied: {ec}"


def run():
    for s, reason in RESTEP.items():
        try:
            print(f"restep {s}: {restep(s, reason)}", flush=True)
        except Exception as e:
            print(f"restep {s}: FAILED {str(e)[:150]}", flush=True)
    from scripts.live_impact_overlay import step_errors, write
    if not INPUTS.exists():
        print(f"shadow hindcast: {INPUTS} missing; nothing to do")
        return
    import hashlib
    from scripts.impact_overlay import MODEL
    global SHA
    SHA = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    z = np.load(INPUTS)
    keys = set(z.files)
    n = 0
    for p in sorted(LIVE.iterdir()):
        s = p.name
        if not (p.is_dir() and len(s) == 8 and s.isdigit() and (p / "day1_modelb20.npz").exists()):
            continue
        if f"{s}_d30" not in keys:
            continue
        mf = p / "meta_impactov.json"
        meta = json.loads(mf.read_text()) if mf.exists() else None
        aifs = {d: z[f"{s}_{d}_aifs_in"] for d in (1, 2, 3) if f"{s}_{d}_aifs_in" in keys}
        src = "shadow_hindcast_inputs.npz (AIFS Single archive, dynamical.org; full Stage IV archive)"
        if meta is None:
            insample = s <= FIT_END
            write(s, p, z[f"{s}_d30"], aifs, src,
                  extra={"hindcast": True, "in_sample": insample,
                         "hindcast_note": "hindcast " + dt.date.today().isoformat() + ": current shadow applied to "
                                          "the first guess as issued; " + ("valid days inside the calibration sample "
                                          "(in-sample)" if insample else "after the calibration sample")})
            n += 1
        elif s in CORRECT and (not meta.get("wetness_corrected") or step_errors(meta)):
            # once per run: cloud_state unpack-fixes keeps the corrected files (until 2026-12-24 the fixes release put the older
            # 11/29 files back at every start, so that run was redone by every job)
            for f in list(p.glob("day*_impactov.npz")) + [mf]:
                keep = f.with_name(f.stem + "_asissued" + f.suffix)
                if not keep.exists():
                    shutil.copy2(f, keep)
            write(s, p, z[f"{s}_d30"], aifs, src, extra={"wetness_corrected": True, "corrected": CORRECT[s]})
            n += 1
        elif (meta.get("hindcast") or meta.get("wetness_corrected")) and meta.get("model_sha256") != SHA:
            # the shadow model changed (e.g. v3.3, 115l): redo hindcasts / corrected reruns with the same labels
            extra = ({"hindcast": True, "hindcast_note": f"hindcast {dt.date.today().isoformat()}: current shadow applied to "
                      "the first guess as issued; out of sample (fit on valid days to 10/04)"} if meta.get("hindcast")
                     else {"wetness_corrected": True, "corrected": meta.get("corrected", CORRECT.get(s, "corrected"))})
            write(s, p, z[f"{s}_d30"], aifs, src, extra=extra)
            n += 1
    print(f"shadow hindcast: {n} runs written")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    else:
        run()
