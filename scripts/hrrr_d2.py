"""12Z HRRR f25-48 in the ~17Z Day 2 update, Jun-Sep (VALIDATION.md 207 / 207b). NOT LIVE: nothing imports this until the forecaster
approves it (planned: June 2027). The change to scripts/live_update20.py is on the local branch hrrr-midday-day2.
    V2A_TAG=2run python -m scripts.hrrr_d2 fit      frozen weights and mapping on all 207 days -> data/processed/s207/
    V2A_TAG=2run python -m scripts.hrrr_d2 check    parity with 207, a real download against the stored features, failure cases
Live use: grid, note = apply(init, probability grid, {"ffg1", "ffg3"}). Any problem returns the grid unchanged and says why."""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ero import config as C, grid

DIR = C.PROCESSED / "s207"          # moves to models/ when approved
MONTHS = (6, 7, 8, 9)
QS = np.concatenate([np.linspace(0, .95, 1901), 1 - np.logspace(np.log10(.05), -6, 1500)[1:], [1.]])


def rain12(init):
    """Rain features of the 12Z HRRR run on the init day, hours 25-48 (= Day 2), or None when more than 2 hours are missing."""
    import eccodes
    import requests
    from scripts.href_capture import _cells, _reduce
    from scripts.s200_pull import HR, fetch
    from scripts.s200_rrfs_d2 import rain
    t, s = dt.datetime(init.year, init.month, init.day, 12), requests.Session()
    mean, mx = (np.full((24, grid.NY, grid.NX), np.nan, np.float32) for _ in range(2))
    with ThreadPoolExecutor(6) as ex:
        for k, b in enumerate(ex.map(lambda f: fetch(s, HR.format(t=t, f=f), f), range(25, 49))):
            if b is not None:
                g = eccodes.codes_new_from_message(b)
                try:
                    mean[k], mx[k] = _reduce(eccodes.codes_get_values(g), *_cells(g))
                finally:
                    eccodes.codes_release(g)
    return rain(mean.astype(np.float16), mx.astype(np.float16))


def step(p, ffg, a, pk1, pk3, cfg):
    """Step B and the mapping back to the update's own distribution, on land cells."""
    from scripts.s200_score import IX, IY, cols
    z = cols(p, ffg, a, pk1, pk3).astype(float) @ np.array(cfg["coef"]) + cfg["intercept"]
    q, out = 1 / (1 + np.exp(-z)), p.copy()
    out[IY, IX] = np.interp(np.interp(q, cfg["ref"], cfg["qs"]), cfg["qs"], cfg["tgt"])
    return out


def apply(init, p, ffg, feats=None):
    try:
        valid = init + dt.timedelta(days=1)
        if valid.month not in MONTHS:
            return p, "HRRR step: not used (Jun-Sep only)"
        import lightgbm as lgb
        from scripts.s200_rrfs_d2 import matrix
        from scripts.s200_score import IX, IY
        cfg = json.loads((DIR / "hrrr_d2.json").read_text())
        f = feats if feats is not None else rain12(init)
        if f is None:
            return p, "HRRR step: skipped, 12Z HRRR incomplete"
        if not all(k in ffg for k in ("ffg1", "ffg3")):
            return p, "HRRR step: skipped, no FFG"
        a = np.zeros(p.shape, np.float32)
        a[IY, IX] = lgb.Booster(model_file=str(DIR / "hrrr_d2_stepa.txt")).predict(matrix(f, int(f"{valid:%Y%m%d}")), num_threads=4)
        out = step(p, ffg, a, f["pk1"], f["pk3"], cfg).astype(np.float32)
        if not np.isfinite(out[IY, IX]).all():
            return p, "HRRR step: skipped, result not finite"
        return out, f"HRRR step: applied, max {p[IY, IX].max():.2f} -> {out[IY, IX].max():.2f}"
    except Exception as e:
        return p, f"HRRR step: skipped ({type(e).__name__}: {str(e)[:100]})"


def fit():
    from scripts import s207_update_hrrr as H
    M = H.fitb(H.X.reshape(-1, H.X.shape[-1]), H.y.ravel())
    r = np.sort(np.concatenate([M.predict_proba(x)[:, 1] for x in H.X]))
    DIR.mkdir(exist_ok=True)
    (DIR / "hrrr_d2.json").write_text(json.dumps({"section": "207", "days": len(H.V), "first": H.V[0], "last": H.V[-1], "months": MONTHS, "intercept": float(M.intercept_[0]), "coef": M.coef_[0].tolist(),
                                                  "qs": QS.tolist(), "ref": (np.quantile(r, QS) + np.arange(len(QS)) * 1e-12).tolist(), "tgt": np.quantile(H.p.ravel(), QS).tolist()}))
    shutil.copy(H.S / "stepa.txt", DIR / "hrrr_d2_stepa.txt")
    print("saved", DIR, len(H.V), "days")


def check():
    from ero.categories import cat_of
    from scripts import s207_update_hrrr as H
    cfg = json.loads((DIR / "hrrr_d2.json").read_text())
    M = H.fitb(H.X.reshape(-1, H.X.shape[-1]), H.y.ravel())
    r = [M.predict_proba(x)[:, 1] for x in H.X]
    ref, tgt, D, n = np.sort(np.concatenate(r)), np.sort(H.p.ravel()), [], 0
    for i, v in enumerate(H.V):
        want = np.interp(np.searchsorted(ref, r[i]) / len(ref), np.linspace(0, 1, len(tgt)), tgt)
        got = step(H.B[v], H.F[v], *(H.A[f"H_{k}_{v}"] for k in ("p", "pk1", "pk3")), cfg)[H.IY, H.IX]
        D.append(np.abs(got - want).max())
        n += int((cat_of(got) != cat_of(want)).sum())
    print(f"1 parity with the 207 code, {len(D)} days: largest difference {max(D):.1e}, cells in another category {n} of {len(D) * len(H.IY)}")
    for v in (20250711, 20260620, 20260903):
        if v in H.B:
            s = dt.datetime.strptime(str(v), "%Y%m%d") - dt.timedelta(days=1)
            f = rain12(s)
            a, note = apply(s, H.B[v], H.F[v], f)
            b = step(H.B[v], H.F[v], *(H.A[f"H_{k}_{v}"] for k in ("p", "pk1", "pk3")), cfg)
            print(f"2 real download for {v}: peak 1-h rain differs by {np.abs(f['pk1'] - H.A[f'H_pk1_{v}']).max():.2g} mm, probability by {np.abs(a - b)[H.L].max():.1e} | {note}")
    v = H.V[10]
    s, p = dt.datetime.strptime(str(v), "%Y%m%d") - dt.timedelta(days=1), H.B[v]
    same = lambda t: (np.array_equal(t[0], p), t[1])
    print("3 December:", same(apply(dt.datetime(2026, 12, 20), p, H.F[v])))
    print("  no such HRRR run:", same(apply(dt.datetime(2031, 7, 1), p, H.F[v])))
    print("  no FFG:", same(apply(s, p, {}, {"tot": p, "pk1": p, "pk1m": p, "pk3": p, "n1": p})))
    print("  broken features:", same(apply(s, p, H.F[v], {"tot": None})))


if __name__ == "__main__":
    {"fit": fit, "check": check}[sys.argv[1]]()
