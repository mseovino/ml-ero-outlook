"""Section 251g: the live Oregon / Washington Slight step (scripts/west_area.py, ow_slights) against the scored maps, from files on disk, nothing written.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s251g_parity winter | fall"""
import datetime as dt
import json
import sys

import numpy as np

from ero import config as C
from scripts import impact_overlay as IO, s251_west_coast as W, west_area as WA

which = sys.argv[1]
z, q = np.load(W.D / "package.npz"), np.load(C.PROCESSED / "s251g" / "maps_N.npz")
G = W._bases() if which == "winter" else W._falls()[0]
lo, hi = (20251001, 20260531) if which == "winter" else (20261014, 20261219)
model, F = json.loads(IO.MODEL.read_text()), dict(np.load(WA.FIT))
D0 = lambda v, d: f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(d - 1):%Y%m%d}"
R = {}
for v, d in G:
    if d <= 3 and lo <= v <= hi and f"N_{v}_{d}" in q.files:
        R.setdefault(D0(v, d), []).append((int(v), d))
n = miss = cut = 0
worst = 0.
for s in sorted(R):
    f5 = next((p for p in (C.PROCESSED / "sev5_inputs" / f"{s}.npz", W.D / "sev5" / f"{s}.npz") if p.exists()), None)
    fi = C.PROCESSED / "gefs_refcst_ingr" / f"opi_{s}.npz"
    if f5 is None or not fi.exists():
        miss += len(R[s])
        continue
    inp = (dict(np.load(f5)), dict(np.load(fi)), WA.recent_rain(s, C.PROCESSED / "st4_cell_daily.npz"))
    if which == "fall":                 # the whole live step, from the map before it
        val = {d: v for v, d in R[s]}
        sh, _, rec = WA.step(s, {d: G[v, d][2] for d, v in val.items()}, {d: G[v, d][1] for d, v in val.items()}, {d: G[v, d][0] for d, v in val.items()}, val, model, None, inp,
                             (True, False, False, True, True))
        assert not any("error" in rec[str(d)] for d in val), rec
        new = {(v, d): sh[d] for d, v in val.items()}
        cut += sum(rec[str(d)]["ow_slights_cut"] for d in val)
    else:                               # the Moderate bars of last winter were set leaving the month out, so only the new part is compared
        new = {}
        for v, d in R[s]:
            X, ok = WA.features(d, v, *inp, F)
            new[v, d], k = WA.ow_slights(z[f"MH_{v}_{d}"].astype(float), G[v, d][1], d, X, ok, F)
            cut += k
    for (v, d), g in new.items():
        e = np.abs(np.nan_to_num(g) - np.nan_to_num(q[f"N_{v}_{d}"])).max()
        worst, n = max(worst, e), n + 1
        if e > 1e-6:
            print("differs", s, v, d, float(e), int((np.abs(np.nan_to_num(g) - np.nan_to_num(q[f'N_{v}_{d}'])) > 1e-6).sum()), "cells")
print(f"{which}: {n} maps compared ({miss} without inputs), {cut} Slight cells cut, largest difference {worst:.1e}:", "PASS" if worst < 1e-6 and n else "FAIL")
