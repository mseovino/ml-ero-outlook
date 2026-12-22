"""Section 199: the unseen 12/01-12/02 Southwest event, live models vs B3 (inits 11/27-12/02; cloud diag output on branches status-diag-<init>).
    python -m scripts.s199b_december   -> data/processed/s198/dec.npz, output/s199b.txt"""
import base64
import datetime as dt
import io
import json
import subprocess

import numpy as np

from ero import config as C, grid

L = grid.land_mask()
REG = np.array(json.loads((C.MODELS / "impact_overlay.json").read_text())["cell_region"], object).reshape(L.shape).astype(str)
W = L & (REG == "WEST other")
OUT = C.PROCESSED / "s198" / "dec.npz"
if not OUT.exists():
    o = {}
    for s in ("20261127", "20261128", "20261129", "20261130", "20261201", "20261202"):
        t = subprocess.run(["git", "show", f"origin/status-diag-{s}:diag.txt"], capture_output=True, text=True).stdout
        with np.load(io.BytesIO(base64.b64decode(t.split("NPZ_BEGIN")[1].split("NPZ_END")[0].strip()))) as z:
            o.update({k: z[k] for k in z.files})
    np.savez_compressed(OUT, **o)
z = np.load(OUT)
lines = []
tot = {}
for n, B in (("interior West", W), ("rest of the country", L & ~W)):
    for s in ("20261127", "20261128", "20261129", "20261130", "20261201", "20261202"):
        for d in range(1, 6):
            v = f"{dt.datetime.strptime(s, '%Y%m%d') + dt.timedelta(days=d - 1):%Y%m%d}"
            if f"LIVE_{s}_{d}" not in z.files or f"PP_{v}" not in z.files:
                continue
            row = []
            for lv, th in ((1, .05), (2, .15), (3, .40)):
                o = (z[f"PP_{v}"] >= lv) & B
                q = np.array([[((z[f"{a}_{s}_{d}"] >= th) & o).sum(), ((z[f"{a}_{s}_{d}"] >= th) & B).sum(), o.sum()] for a in ("LIVE", "B3")], float)
                tot.setdefault((n, lv), []).append((v, d, q))
                row.append(f"{'MSX'[lv - 1]} {q[0, 0]:.0f}/{q[0, 1]:.0f} -> {q[1, 0]:.0f}/{q[1, 1]:.0f} of {q[0, 2]:.0f}")
            if n == "interior West" and v in ("20261201", "20261202"):
                a = np.abs(z[f"ARCH_{s}_{d}"] - z[f"LIVE_{s}_{d}"]).max() if f"ARCH_{s}_{d}" in z.files else np.nan
                lines.append(f"{s} D{d} valid {v}: right/drawn " + " | ".join(row) + f" | rerun vs as issued max {a:.2f}")
c = lambda q: q[:, 0] / np.maximum(q[:, 1] + q[:, 2] - q[:, 0], 1)
for (n, lv), r in tot.items():
    for m, f in (("event days 12/01-12/02", lambda v, d: v in ("20261201", "20261202")), ("event days, Days 2-4", lambda v, d: v in ("20261201", "20261202") and d in (2, 3, 4)), ("all valid days", lambda v, d: True)):
        q = sum(x for v, d, x in r if f(v, d))
        k = c(q)
        lines.append(f"{n}, {['MRGL+', 'SLGT+', 'MDT+'][lv - 1]}, {m}: CSI {k[0]:.3f} -> {k[1]:.3f}; right/drawn {q[0, 0]:.0f}/{q[0, 1]:.0f} -> {q[1, 0]:.0f}/{q[1, 1]:.0f}, observed {q[0, 2]:.0f}")
print("\n".join(lines))
(C.OUTPUT / "s199b.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
