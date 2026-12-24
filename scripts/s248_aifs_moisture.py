"""Section 248: AIFS moisture and low-level flow as a last step under .40 (VALIDATION.md 248, pre-registered).
    V2A_TAG=2run python -m scripts.s248_aifs_moisture pull [N]          -> data/processed/s248/f/<init>.npz (first N missing runs)
    V2A_TAG=2run python -m scripts.s248_aifs_moisture steps A|X u|i | score Au|Ai|Xu|Xi     (s245's step and score with these signals)"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ero import config as C, grid
from scripts import s245_added_last as B

D, L = C.PROCESSED / "s248", grid.land_mask()
(D / "f").mkdir(parents=True, exist_ok=True)
STEPS = list(range(12, 85, 6))
WANT = {("tcw", ""): "pw", ("q", "850"): "q", ("u", "850"): "u", ("v", "850"): "v"}


def runs():
    ks = [k.split("_") for k in np.load(C.PROCESSED / "s238" / "maps_T_s0.npz").files]
    a = {B.plus(int(v), 1 - int(d)) for v, d in ks if int(d) <= 3}
    return sorted(a | {B.plus(i, -14) for i in a})


def pull(n=None):
    from ero.aiens import ECMWF_BASE, _decode_global, _get
    todo = [i for i in runs() if not (D / "f" / f"{i}.npz").exists()][: int(n) if n else None]
    t0, bad = time.time(), []

    def step(i, s):
        base, out = f"{ECMWF_BASE}/{i}/00z/aifs-single/0p25/oper/{i}000000-{s}h-oper-fc", {}
        for ln in _get(base + ".index").decode().splitlines():
            q = json.loads(ln)
            k = WANT.get((q["param"], str(q.get("levelist", ""))))
            if k:
                out[k] = _decode_global(_get(base + ".grib2", headers={"Range": f"bytes={q['_offset']}-{q['_offset'] + q['_length'] - 1}"}))
        return [out[k] for k in ("pw", "q", "u", "v")]

    with ThreadPoolExecutor(16) as ex:
        jobs = [(i, [ex.submit(step, i, s) for s in STEPS]) for i in todo]
        for k, (i, f) in enumerate(jobs):
            try:
                x = np.stack([j.result() for j in f], 1).astype(np.float32)
                np.savez_compressed(D / "f" / f"{i}.npz", pw=x[0], q=x[1], u=x[2], v=x[3], step=np.array(STEPS))
            except Exception as e:
                bad.append((i, f"{type(e).__name__}: {e}"[:90]))
            if k % 40 == 39 or k == len(jobs) - 1:
                print(f"{k + 1} of {len(jobs)} runs, {time.time() - t0:.0f} s, failed {len(bad)}", flush=True)
    print("failed:", bad[:12], flush=True)


_S = {}


def signal(v, d, arm):
    f = D / "f" / f"{B.plus(v, 1 - d - (14 if arm == 'X' else 0))}.npz"
    if d > 3 or not f.exists():
        return None
    if not _S:
        from ero.dataset import CLIM_PATH
        c = np.load(CLIM_PATH)
        e = np.load(C.PROCESSED / "s248" / "elev.npy")
        dy = 111.2e3 * .5
        _S.update(mean=c["mean"], std=c["std"], ex=np.gradient(e, axis=1) / (dy * np.cos(np.radians(grid.LAT2D))), ey=np.gradient(e, axis=0) / (np.sign(grid.LAT2D[1, 0] - grid.LAT2D[0, 0]) * dy))
    z, h = np.load(f), 24 * (d - 1) + 12
    w = (z["step"] >= h) & (z["step"] <= h + 24)
    mo = _S["mean"].shape[0] == 12 and v // 100 % 100 - 1
    m = (z["pw"][w].mean(0) - _S["mean"][mo]) / _S["std"][mo]
    q, a, b = z["q"][w] * 1e3, z["u"][w], z["v"][w]
    return np.stack([m, (q * np.hypot(a, b)).max(0) / 50, np.maximum(q * (a * _S["ex"] + b * _S["ey"]), 0).max(0)])[:, L].astype(float)


if __name__ == "__main__":
    if sys.argv[1] == "pull":
        pull(*sys.argv[2:])
    else:
        B.D, B.signal = D, signal
        {"steps": B.steps, "score": B.score}[sys.argv[1]](*sys.argv[2:])
        if sys.argv[1] == "score":
            (C.OUTPUT / f"s245_{sys.argv[2]}.txt").replace(C.OUTPUT / f"s248_{sys.argv[2]}.txt")
