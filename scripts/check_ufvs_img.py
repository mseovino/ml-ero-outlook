"""Validate the image-digitized UFVS against the GeoJSON-based truth on days that have both."""
import datetime as dt
import random
import sys

import numpy as np

from ero import config as C, grid, ufvs_img, wpc

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
z = np.load(C.PROCESSED / "ufvs_v2.npz")
U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
zf = np.load(C.PROCESSED / "ufvs_ffg.npz")
F = dict(zip(zf["dates"].tolist(), zf["obs"].astype(bool)))
cats, _ = wpc.load()
land = grid.land_mask()
random.seed(3)
days = random.sample(sorted(U), n)
tot = {"both": 0, "img_only": 0, "json_only": 0}
ffg = {"both": 0, "img_only": 0, "json_only": 0}
rings = []
for v in days:
    d = dt.datetime.strptime(str(v), "%Y%m%d").date()
    g = ufvs_img.rasterize(d)
    gf = ufvs_img.rasterize(d, layers=("ffg",))
    if g is None:
        continue
    j, jf = U[v] & land, F[v] & land
    g, gf = g & land, gf & land
    for acc, a, b in ((tot, g, j), (ffg, gf, jf)):
        acc["both"] += (a & b).sum(); acc["img_only"] += (a & ~b).sum(); acc["json_only"] += (~a & b).sum()
    if (v, 1) in cats:
        for k in (1, 2):
            ring = (cats[(v, 1)] == k) & land
            if ring.sum() >= 3:
                rings.append((k, j[ring].mean(), g[ring].mean()))
for name, acc in (("all layers", tot), ("FFG only", ffg)):
    b, i, o = acc["both"], acc["img_only"], acc["json_only"]
    print(f"{name:10s}: cells both {b}, image-only {i}, json-only {o} -> agreement (IoU) {b / (b + i + o):.3f}, "
          f"coverage ratio image/json {(b + i) / (b + o):.3f}")
r = np.array(rings)
for k, nm in ((1, "MRGL"), (2, "SLGT")):
    s = r[r[:, 0] == k]
    print(f"{nm} ring FC: json {s[:, 1].mean():.3f} image {s[:, 2].mean():.3f}  MAE {np.abs(s[:, 1] - s[:, 2]).mean():.3f}  n={len(s)}")
