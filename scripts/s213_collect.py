"""Sections 213 / 216: put the cloud and laptop replays together -> data/processed/<set>/fall.npz (null / cand impact-scale probabilities, runs 10/14-12/19).
    python -m scripts.s213_collect s213 status-diag-m         python -m scripts.s213_collect s216x status-diag-x-m"""
import base64
import io
import subprocess
import sys

import numpy as np

from ero import config as C

name, br = sys.argv[1:3]
D, z, o = C.PROCESSED / name, np.load(C.PROCESSED / name / "cand.npz"), {}
for g in range(13):
    t = subprocess.run(["git", "show", f"origin/{br}{g:02d}:diag.txt"], capture_output=True, text=True, encoding="utf-8").stdout
    q = np.load(io.BytesIO(base64.b64decode(t.split("NPZ_BEGIN\n")[1].split("\nNPZ_END")[0])))
    for k in q.files:
        if k.startswith("raw"):
            o[k] = q[k]
        elif name == "s213":
            o[k] = q[k]
        elif k.startswith(name + "_") or k.startswith("s216x_null"):
            o[k.split("_", 1)[1]] = q[k]
for p in sorted((D / "replay").glob("2026*/*/day[12]_impactov.npz")):
    o[f"{p.parent.name}_{p.parent.parent.name}_{p.name[3]}"] = np.nan_to_num(np.load(p)["prob"]).astype(np.float32)
np.savez_compressed(D / "fall.npz", **o)
import datetime as dt
e = [float(np.abs(o[k] - z[f"LIVE_{v}_{k[-1]}"]).max()) for k in o if k.startswith("raw") and f"LIVE_{(v := f'{dt.datetime.strptime(k[4:12], chr(37) + chr(89) + chr(37) + chr(109) + chr(37) + chr(100)) + dt.timedelta(days=int(k[-1]) - 1):%Y%m%d}')}_{k[-1]}" in z.files]
print(name, {n: sum(k.startswith(n) for k in o) for n in ("null", "cand", "raw")}, f"| replayed raw vs stored live raw: {len(e)} maps, largest difference {max(e):.4f}, {sum(x > .02 for x in e)} above .02")
