"""Section 200: RRFS as a Day 2 model input, learned from five years of HRRR (VALIDATION.md 200, pre-registered).
    V2A_TAG=2run python -m scripts.s200_rrfs_d2 stepa     Step A on HRRR f25-48; predictions for HRRR days and for RRFS (U, M)
    V2A_TAG=2run python -m scripts.s200_rrfs_d2 stepb     Step B, rule (a), choice of U / M, rule (b); writes the candidate Day 2 grids
    V2A_TAG=2run python -m scripts.s200_rrfs_d2 final     rules (c)-(e) on the final outlooks"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

S = C.PROCESSED / "s200"
S.mkdir(exist_ok=True)
L = grid.land_mask()
IY, IX = np.nonzero(L)
RAIN = ("tot", "pk1", "pk1m", "pk3", "n1")
FEATS = [*RAIN, "tot_n5", "pk1_n5", "pk3_n5", "month_sin", "month_cos", "lat", "lon"]
TRAIN_END, ES_START, B_END, TEST = 20250630, 20250101, 20260812, (20261015, 20261219)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def day(v, k=0):
    return dt.datetime.strptime(str(v), "%Y%m%d") + dt.timedelta(days=k)


def rain(m, x):
    """One run's rain features (NY, NX), as fit_v2a.hrrr_feats with a single run. None when more than 2 of 24 hours are missing."""
    m, x = m.astype(np.float32), x.astype(np.float32)
    if (~np.isfinite(m).any((1, 2))).sum() > 2:
        return None
    m, x = np.nan_to_num(m), np.nan_to_num(x)
    c = np.cumsum(np.concatenate([np.zeros((1,) + m.shape[1:], np.float32), m]), 0)
    return {"tot": m.sum(0), "pk1": x.max(0), "pk1m": m.max(0), "pk3": (c[3:] - c[:-3]).max(0), "n1": (x > 25.4).sum(0).astype(np.float32)}


def load(kind):
    """{valid: rain features} from HRRR f25-48, or RRFS Day 2 keyed by valid day."""
    o = {}
    for p in sorted((C.PROCESSED / ("hrrr_d2" if kind == "hrrr" else "rrfs_hourly")).glob("*_2*.npz")):
        if "partial" in p.name:
            continue
        with np.load(p) as z:
            f = rain(z["d2_mean"], z["d2_max"])
        if f is not None:
            v = int(p.stem[-8:])
            o[v if kind == "hrrr" else int(f"{day(v, 1):%Y%m%d}")] = f
    if kind == "hrrr":   # most days: features made in the cloud from the same code (branches status-diag-h*)
        c = cloud_hrrr()
        both = [v for v in c if v in o]
        log(f"HRRR days: {len(o)} local, {len(c)} cloud, {len(both)} in both, largest difference {max([float(np.abs(c[v][k] - o[v][k].astype(np.float16)).max()) for v in both for k in RAIN], default=0):.3g} mm")
        o = {**c, **o}
    return dict(sorted(o.items()))


def cloud_hrrr():
    import base64
    import io
    import subprocess
    p, o = S / "hrrr_feats.npz", {}
    if not p.exists():
        for i in range(12):
            t = subprocess.run(["git", "show", f"origin/status-diag-h{i:02d}:diag.txt"], capture_output=True, text=True).stdout
            with np.load(io.BytesIO(base64.b64decode(t.split("NPZ_BEGIN")[1].split("NPZ_END")[0].strip()))) as z:
                o.update({k: z[k] for k in z.files})
        np.savez_compressed(p, **o)
    with np.load(p) as z:
        o = {}
        for n in z.files:
            k, v = n.rsplit("_", 1)
            o.setdefault(int(v), {})[k] = z[n].astype(np.float32)
    return o


def matrix(f, v):
    q = [f[k] for k in RAIN] + [ndi.maximum_filter(f[k], 5, mode="nearest") for k in ("tot", "pk1", "pk3")]
    mo = day(v).month
    one = np.ones(len(IY), np.float32)
    return np.column_stack([a[IY, IX] for a in q] + [one * np.sin(2 * np.pi * mo / 12), one * np.cos(2 * np.pi * mo / 12), grid.LAT2D[IY, IX], grid.LON2D[IY, IX]]).astype(np.float32)


def qmap(R, H, days):
    """RRFS rain features mapped onto HRRR's distribution, pooled over land cells of the same valid days."""
    q = np.concatenate([np.linspace(0, .9, 91), 1 - np.logspace(-1, -5, 120)[1:]])
    o = {}
    for k in RAIN:
        a, b = (np.quantile(np.concatenate([D[v][k][L] for v in days]), q) for D in (R, H))
        o[k] = a + np.arange(len(a)) * 1e-6, b
    return o


def apply_q(f, Q):
    o = {}
    for k in RAIN:
        a, b = Q[k]
        o[k] = np.where(f[k] > a[-1], f[k] * b[-1] / max(a[-1], 1e-6), np.interp(f[k], a, b)).astype(np.float32)
    return o


def stepa():
    import lightgbm as lgb
    from scripts.fit_v2a import PARAMS
    H, R = load("hrrr"), load("rrfs")
    z = np.load(C.PROCESSED / "labels_2024cal_masked.npz")
    li = {int(v): i for i, v in enumerate(z["dates"])}
    lab = z["labels"]
    tr = sorted(v for v in H if v <= TRAIN_END and v in li)
    X = np.concatenate([matrix(H[v], v) for v in tr])
    y = np.concatenate([lab[li[v]][IY, IX] for v in tr]).astype(np.int8)
    es = np.repeat(np.array(tr) >= ES_START, len(IY))
    P = dict(PARAMS, num_threads=4)
    m = lgb.train(P, lgb.Dataset(X[~es], y[~es]), 1500, valid_sets=[lgb.Dataset(X[es], y[es])], callbacks=[lgb.early_stopping(60, verbose=False)])
    n = m.best_iteration
    m = lgb.train(P, lgb.Dataset(X, y), n)
    m.save_model(str(S / "stepa.txt"))
    log(f"Step A: {len(tr)} HRRR days, rate {y.mean():.4f}, {n} rounds; gain " + ", ".join(f for _, f in sorted(zip(m.feature_importance('gain'), FEATS), reverse=True)[:6]))
    qd = [v for v in R if v in H and 20260814 <= v <= 20261013]
    Q = qmap(R, H, qd)
    log(f"RRFS vs HRRR on {len(qd)} shared days (land cells): " + "; ".join(f"{k} mean {np.mean([R[v][k][L].mean() for v in qd]):.2f} vs {np.mean([H[v][k][L].mean() for v in qd]):.2f}, "
        f"99th pct {np.quantile(np.concatenate([R[v][k][L] for v in qd]), .99):.1f} vs {np.quantile(np.concatenate([H[v][k][L] for v in qd]), .99):.1f}" for k in RAIN))
    out = {}
    for tag, D, f in (("H", {v: x for v, x in H.items() if v > TRAIN_END}, None), ("U", R, None), ("M", R, Q)):
        for v, x in D.items():
            x = apply_q(x, f) if f else x
            g = np.zeros(L.shape, np.float32)
            g[IY, IX] = m.predict(matrix(x, v), num_threads=4)
            out[f"{tag}_p_{v}"], out[f"{tag}_pk1_{v}"], out[f"{tag}_pk3_{v}"] = g, x["pk1"].astype(np.float32), x["pk3"].astype(np.float32)
    np.savez(S / "stepa_pred.npz", **out)
    log(f"predictions: HRRR {sum(k.startswith('H_p') for k in out)} days, RRFS {len(R)} days ({min(R)}..{max(R)})")
    (C.OUTPUT / "s200a.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"stepa": stepa}[sys.argv[1]]() if sys.argv[1] == "stepa" else __import__("scripts.s200_score", fromlist=["x"]).__dict__[sys.argv[1]]()
