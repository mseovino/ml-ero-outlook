"""Live, display only (VALIDATION.md 115c / Phase 2): impact-scale first guess shadow for an init.
Reads output/live/<init>/day{d}_modelb20.npz (the issued first guess, unchanged) and the init's 30-day dryness,
writes output/live/<init>/day{d}_impactov.npz (prob, cat) and meta_impactov.json. Never changes any other file.
    python -m scripts.live_impact_overlay [YYYYMMDD]     (default: newest init in output/live)
"""
import datetime as dt
import hashlib
import json
import sys

import numpy as np

from ero import config as C
from scripts.impact_overlay import MODEL, apply_init_detail

LIVE = C.OUTPUT / "live"


def main():
    init = sys.argv[1] if len(sys.argv) > 1 else sorted(p.name for p in LIVE.iterdir() if p.is_dir() and p.name.isdigit())[-1]
    out = LIVE / init
    d0 = dt.datetime.strptime(init, "%Y%m%d")
    from scripts.build_dryness import dryness_for
    d30 = dryness_for(d0)["d30"]
    aifs, src = {}, None
    for sub in ("v20_inputs_live_2run", "v20_inputs_live"):
        f = C.PROCESSED / sub / f"{init}.npz"
        if f.exists():
            with np.load(f) as z:
                aifs = {d: z[f"{d}_aifs_tot"] / 25.4 for d in (1, 2, 3) if f"{d}_aifs_tot" in z.files}
            src = f"{sub}/{init}.npz"
            break
    write(init, out, d30, aifs, src)


def write(init, out, d30, aifs, src, extra=None):
    """Shadow for one archived run directory from its issued first guess; shared by the live step and the hindcast."""
    d0 = dt.datetime.strptime(init, "%Y%m%d")
    probs, valid, sevs = {}, {}, {}
    for d in range(1, 6):
        f = out / f"day{d}_modelb20.npz"
        if f.exists():
            with np.load(f) as zb:
                probs[d] = zb["prob"].astype(np.float32)
                if "severity" in zb.files and "tau" in zb.files and zb["tau"].size and zb["tau"].dtype != object:
                    t = float(zb["tau"]) if np.ndim(zb["tau"]) == 0 else None
                    if t is not None and np.isfinite(t):
                        sevs[d] = (zb["severity"].astype(np.float32), t)
            valid[d] = int((d0 + dt.timedelta(days=d - 1)).strftime("%Y%m%d"))
    if not probs:
        print(f"impact overlay {init}: no day*_modelb20.npz; nothing written")
        return
    nud, nst = {}, {}
    try:   # section 155: impact nudger on enabled (Jun-Sep) valid days only; any failure -> Candidate C
        from scripts.impact_nudger import live_cal
        nud, nst = live_cal(init, probs, valid, d30, out)
    except Exception as e:
        nst = {"error": str(e)[:100]}
    det = apply_init_detail(int(init), probs, valid, d30, aifs, sevs, cal_override=nud)
    sh = {d: g for d, (g, _) in det.items()}
    meta = {"init": init, "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(), "days": {},
            "written": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            "note": "display-only shadow (VALIDATION 115c/115e/115g, Phase 2); the issued first guess is unchanged",
            "aifs_source": src, "aifs_days": sorted(aifs), "sev_override_days": sorted(sevs), "nudger": nst, **(extra or {})}
    for d, g in sh.items():
        cat = np.searchsorted([0.05, 0.15, 0.40, 0.70], np.nan_to_num(g, nan=0.0), side="right").astype(np.uint8)
        np.savez_compressed(out / f"day{d}_impactov.npz", prob=g.astype(np.float32), cat=cat,
                            pre=det[d][1].astype(np.float32))  # pre = before area rules (display only)
        meta["days"][str(d)] = {"max": float(np.nanmax(g)) if np.isfinite(g).any() else None,
                                "cells": [int((cat == k).sum()) for k in (1, 2, 3, 4)]}
    (out / "meta_impactov.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"impact overlay {init}: " + "; ".join(f"day{d} max {v['max']:.2f} MRGL/SLGT/MDT/HIGH {v['cells']}" for d, v in meta["days"].items()))


if __name__ == "__main__":
    main()
