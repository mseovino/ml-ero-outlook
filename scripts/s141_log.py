"""Section 141b: prospective hidden log of the 141 Days 2-3 HIGH rule and the 140b flag (VALIDATION.md 141b).
    python -m scripts.s141_log RUNS_DIR [PP_DIR]   -> output/s141b_log.csv
RUNS_DIR holds <run>/day{2,3}.npz, day{2,3}_impactov.npz and s137_inputs.npz (output/live of a cloud state snapshot;
11/29-11/30/26 also in data/processed/research/s141_live). PP_DIR: the pp_live npz files (data/processed/pp_live of
the same snapshot). Rebuilt in full each time; nothing is tuned on it."""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s137_highsep import L
from scripts.s140_highposs import PARAMS, outline_gated
from scripts.s141_d23_high import high_area

OUT = C.OUTPUT / "s141b_log.csv"
K3 = np.ones((3, 3), bool)


def main(runs, ppd=None):
    P = json.loads(PARAMS.read_text())
    rows = []
    for rd in sorted(Path(runs).glob("2026*")):
        fi = rd / "s137_inputs.npz"
        if not fi.exists():
            continue
        z = np.load(fi)
        for d in (2, 3):
            fs = [rd / f"day{d}.npz", rd / f"day{d}_impactov.npz"]
            if f"{d}_g5_mean24_in" not in z.files or not all(f.exists() for f in fs):
                continue
            v = int(f"{dt.datetime.strptime(rd.name, '%Y%m%d') + dt.timedelta(days=d - 1):%Y%m%d}")
            fg = np.load(fs[0])["prob"]
            imp = np.load(fs[1])
            pre = np.fmax(np.nan_to_num(fg), np.nan_to_num(imp["pre"]))
            m, mx = z[f"{d}_g5_mean24_in"], z[f"{d}_g5_rmax24"]
            h, regs = high_area(pre, m, mx, d, v, P)
            f40, s40 = outline_gated(imp["prob"], m, mx, d, v, P)
            pp = None
            if ppd and (Path(ppd) / f"{v}.npz").exists():
                with np.load(Path(ppd) / f"{v}.npz") as q:
                    pp = (q["cat"], str(q["status"]))
            near = lambda g: ndi.binary_dilation(g, K3, iterations=2) & L
            ctr = lambda g: f"{grid.LAT2D[g].mean():.1f},{grid.LON2D[g].mean():.1f}" if g.any() else ""
            rows.append({"run": rd.name, "day": d, "valid": v, "precap_max": f"{float(np.nanmax(pre[L])):.2f}",
                         "high_cells": int(h.sum()), "high_centre": ctr(h),
                         "region_scores": ";".join(f"{s:.2f}{'*' if f else ''}" for s, f in regs),
                         "flag140b": int(f40.any()), "score140b": "" if s40 is None else f"{s40:.2f}",
                         "pp_near_high": "" if pp is None or not h.any() else int(pp[0][near(h)].max()),
                         "pp_max": "" if pp is None else int(pp[0][L].max()), "pp_status": "" if pp is None else pp[1]})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["run"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}: {len(rows)} rows; HIGH issued on {sum(r['high_cells'] > 0 for r in rows)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
