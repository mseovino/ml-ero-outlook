"""Brute-force connectivity check of section 88 A2 on each duration's busiest ERO days (chunked all-pairs)."""
import sys
import numpy as np
from ero import config as C

R = 6371.0
km = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
g = np.load(C.PROCESSED / "s88" / "hrap_ffg_nn.npz")
for d in (1, 3, 6):
    z = np.load(C.PROCESSED / "s88" / f"objects_{km:g}km_d{d}.npz")
    day, pix, t0, t1, obj = z["run_day"], z["run_pix"], z["run_t0"], z["run_t1"], z["run_obj"]
    lat, lon = np.radians(g["lat"][pix // 2000, pix % 2000].astype(float)), np.radians(g["lon"][pix // 2000, pix % 2000].astype(float))
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    for di in np.argsort(np.bincount(day.astype(int)))[-3:]:
        i = np.flatnonzero(day == di)
        bad = linked = 0
        for s in range(0, len(i), 1500):
            a = i[s:s + 1500]
            dd = 2 * R * np.arcsin(np.clip(np.linalg.norm(xyz[a][:, None] - xyz[i][None], axis=2) / 2, 0, 1))
            gp = np.maximum(t0[a][:, None], t0[i][None]) - np.minimum(t1[a][:, None], t1[i][None])
            close = (dd <= km) & (gp <= 3) & (a[:, None] != i[None])
            linked += int(close.sum())
            bad += int((close & (obj[a][:, None] != obj[i][None])).sum())
        print(f"{km:g} km d={d}: day index {di} ({len(i)} runs): close pairs {linked}, in different objects {bad}", flush=True)
