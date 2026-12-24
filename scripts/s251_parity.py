"""Section 251: the live step (scripts/west_area.py) against the scored maps of the fall of 2026, from files on disk, nothing written.
    V2A_TAG=2run python -m scripts.s251_parity"""
import datetime as dt
import json

import numpy as np

from ero import config as C
from scripts import impact_overlay as IO, s251_west_coast as W, west_area as WA

z, F = np.load(W.D / "package.npz"), W._falls()[0]
model, worst, n, miss, chg = json.loads(IO.MODEL.read_text()), 0., 0, 0, 0
runs = sorted({f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(d - 1):%Y%m%d}" for v, d in F if d <= 3})
for s in runs:
    val = {d: int(f"{dt.datetime.strptime(s, '%Y%m%d') + dt.timedelta(d - 1):%Y%m%d}") for d in (1, 2, 3)}
    days = [d for d in val if (val[d], d) in F and f"M_{val[d]}_{d}" in z.files and val[d] <= 20261219]      # later days have no PP yet, so no research rows
    f5 = next((p for p in (C.PROCESSED / "sev5_inputs" / f"{s}.npz", W.D / "sev5" / f"{s}.npz") if p.exists()), None)
    fi = C.PROCESSED / "gefs_refcst_ingr" / f"opi_{s}.npz"
    if not days or f5 is None or not fi.exists():
        miss += 1
        continue
    inp = (dict(np.load(f5)), dict(np.load(fi)), WA.recent_rain(s, C.PROCESSED / "st4_cell_daily.npz"))
    g = [{d: F[val[d], d][j] for d in days} for j in (2, 1, 0)]
    for tag, parts in (("M", (True, False, False, False)), ("C", (True, False, True, False)), ("MH", (True, False, False, True))):
        sh, before, rec = WA.step(s, g[0], g[1], g[2], val, model, None, inp, parts)
        for d in days:
            assert "error" not in rec[str(d)], (s, d, rec[str(d)])
            ref = z[f"{'MSC' if tag == 'C' else tag}_{val[d]}_{d}"].astype(float)
            ca = np.ones(ref.shape, bool) if tag != "C" else (WA.np.load(WA.FIT)["area"] >= 1) & (WA.np.load(WA.FIT)["area"] <= 5)
            e = np.abs(np.nan_to_num(sh[d]) - ref)[ca].max()
            worst, n, chg = max(worst, e), n + 1, chg + (tag == "M" and (np.abs(sh[d] - g[0][d]) > 0).any())
            if e > 1e-6:
                print("differs", tag, s, d, e, int((np.abs(np.nan_to_num(sh[d]) - ref)[ca] > 1e-6).sum()), "cells")
print(f"{len(runs) - miss} runs ({miss} without inputs), {n} maps compared, {chg} changed by the Moderate step, largest difference {worst:.1e}:", "PASS" if worst < 1e-6 else "FAIL")
