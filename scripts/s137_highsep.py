"""Section 137 steps 2-3: HIGH vs big-MDT separation (VALIDATION.md 137).
    python -m scripts.s137_highsep climate   -> data/processed/s137_mclim.npz (GEFS 5-member model climate quantiles)
    python -m scripts.s137_highsep run       -> output/s137_highsep.txt
Signals (pre-registered): E1 percentile of the 5-member GEFS ensemble-mean 24-h QPF against the model's own climate
(2002-2019 reforecast, quantile-mapped, same cell / lead, +/- 15 days); E2 the same for the member maximum (as a fraction
of the 100-yr amount: per-member QPF is not stored, so E2 is the member-max variant); E3 persistence (the previous run,
one day longer lead, had E1 >= .95 within 1 cell); E4 antecedent wetness (30-day Stage IV / same-window 2002-2020 mean).
"""
import datetime as dt
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

MCLIM = C.PROCESSED / "s137_mclim.npz"
SEV5, SEV5Q = C.PROCESSED / "sev5_inputs", C.PROCESSED / "sev5q_inputs"
QL = np.r_[np.linspace(0, 0.9, 10), 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 1.0]
VARS = ("g5_mean24_in", "g5_rmax24")
LEADS = (2, 3, 4)
K3 = np.ones((3, 3), bool)
L = grid.land_mask()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def _doy(v):
    return dt.datetime.strptime(str(v), "%Y%m%d").timetuple().tm_yday


def climate():
    """Quantiles of each variable per lead, cell and window centre (every 15th day of year), from 2002-2019."""
    files = sorted(SEV5Q.glob("*.npz"))
    days = np.array([int(f.stem) for f in files])
    doy = np.array([_doy(v) for v in days])
    centres = np.arange(1, 366, 15)
    out = {}
    for d in LEADS:
        for var in VARS:
            X = np.full((len(files), grid.NY, grid.NX), np.nan, np.float32)
            for i, f in enumerate(files):
                with np.load(f) as z:
                    k = f"{d}_{var}"
                    if k in z.files:
                        X[i] = z[k]
            Q = np.zeros((len(centres), len(QL), grid.NY, grid.NX), np.float32)
            for j, c in enumerate(centres):
                dist = np.minimum(np.abs(doy - c), 366 - np.abs(doy - c))
                Q[j] = np.nanquantile(X[dist <= 15], QL, axis=0)
            out[f"{d}_{var}"] = Q
            print(f"climate lead {d} {var}: {len(files)} days, windows {len(centres)}", flush=True)
    np.savez_compressed(MCLIM, centres=centres, ql=QL, **out)


_MC = {}


def pct(value, d, var, v):
    """Percentile of a grid against the model climate (cell-wise interpolation between stored quantiles)."""
    if not _MC:
        z = np.load(MCLIM)
        _MC.update({k: z[k] for k in z.files})
    c = _MC["centres"]
    dist = np.minimum(np.abs(c - _doy(v)), 366 - np.abs(c - _doy(v)))
    Q = _MC[f"{d}_{var}"][int(np.argmin(dist))]                      # [nq, NY, NX]
    x = np.nan_to_num(value)
    below = (x[None] >= Q).sum(0)                                     # number of quantiles at or below x
    k = np.clip(below - 1, 0, len(QL) - 2)
    q0 = np.take_along_axis(Q, k[None], 0)[0]
    q1 = np.take_along_axis(Q, (k + 1)[None], 0)[0]
    f = np.where(q1 > q0, (x - q0) / np.maximum(q1 - q0, 1e-9), 0)
    p = QL[k] + np.clip(f, 0, 1) * (QL[k + 1] - QL[k])
    return np.where(x >= Q[-1], 1.0, np.where(x <= Q[0], 0.0, p))


_ST4 = {}


def wetness(init):
    """30-day Stage IV total ending the day before init, divided by the 2002-2020 mean for the same window."""
    if not _ST4:
        z = np.load(C.PROCESSED / "st4_cell_daily.npz")
        _ST4["d"], _ST4["q"] = z["dates"], z["q"].astype(np.float32)
        doy = np.array([_doy(v) for v in _ST4["d"]])
        _ST4["doy"] = doy
    d, q = _ST4["d"], _ST4["q"]
    i = int(np.searchsorted(d, init))
    if i < 30:
        return np.full((grid.NY, grid.NX), np.nan)
    tot = np.nansum(q[i - 30:i], 0)
    c = _doy(init)
    hist = (d < 20210101)
    dist = np.minimum(np.abs(_ST4["doy"] - c), 366 - np.abs(_ST4["doy"] - c))
    norm = np.nanmean(q[hist & (dist <= 15)], 0) * 30
    return (tot / np.maximum(norm, 0.1)).reshape(grid.NY, grid.NX)


def feats(v, d, area):
    init = int(f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}")
    f = SEV5 / f"{init}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        if f"{d}_{VARS[0]}" not in z.files:
            return None
        e1g = pct(z[f"{d}_{VARS[0]}"], d, VARS[0], v)
        e2g = pct(z[f"{d}_{VARS[1]}"], d, VARS[1], v)
    e3 = 0.0
    pinit = int(f"{dt.datetime.strptime(str(init), '%Y%m%d') - dt.timedelta(days=1):%Y%m%d}")
    pf = SEV5 / f"{pinit}.npz"
    if pf.exists() and d + 1 in LEADS:
        with np.load(pf) as z:
            k = f"{d + 1}_{VARS[0]}"
            if k in z.files:
                pg = pct(z[k], d + 1, VARS[0], v)
                e3 = float(((pg >= 0.95) & ndi.binary_dilation(area, K3)).any())
    w = wetness(init)
    return [float(np.nanmax(np.where(area, e1g, np.nan))), float(np.nanmax(np.where(area, e2g, np.nan))), e3,
            float(np.nanmean(np.where(area, w, np.nan)))]


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return np.nan
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def run():
    from sklearn.linear_model import LogisticRegression
    from scripts.s124_pp import pp_backtest
    ze = np.load(C.PROCESSED / "pp_v5ext.npz")
    EXT = {int(v): c for v, c in zip(ze["dates"], ze["cat"])}
    TEST = pp_backtest([v for v in EXT if 20250702 <= v <= 20260930])
    log("Section 137: HIGH vs big-MDT separation. Population: days with PP MDT+; positive = PP HIGH in the area. "
        "Development 2021-09..2025-06 (v5-ext), test 2025-07..2026-09 (locked v5).")
    names = ["E1 mean-QPF pct", "E2 member-max pct", "E3 persistence", "E4 wetness"]
    res = {}
    for d in (2, 3):
        rows = {"dev": [], "test": []}
        for part, src in (("dev", {v: c for v, c in EXT.items() if v < 20250702}), ("test", TEST)):
            for v, c in sorted(src.items()):
                if not (c >= 3).any():
                    continue
                area = ndi.binary_dilation(c >= 3, K3, iterations=2) & L
                x = feats(v, d, area)
                if x is None or not np.all(np.isfinite(x)):
                    continue
                rows[part].append((v, int((c >= 4).any()), *x))
        D = {p: np.array(r, float) for p, r in rows.items()}
        log(f"\n=== Day {d}: development {len(D['dev'])} days ({int(D['dev'][:, 1].sum())} HIGH), test {len(D['test'])} days ({int(D['test'][:, 1].sum())} HIGH) ===")
        for j, n in enumerate(names):
            s, y = D["dev"][:, 2 + j], D["dev"][:, 1].astype(bool)
            rng = np.random.default_rng(137)
            bs = []
            for _ in range(1000):
                i = rng.integers(0, len(y), len(y))
                bs.append(auc(s[i], y[i]))
            ci = np.nanpercentile(bs, [2.5, 97.5])
            log(f"  dev AUC {n:18s} {auc(s, y):.2f}  CI [{ci[0]:.2f}, {ci[1]:.2f}]  | HIGH median {np.median(s[y]):.3f}, MDT-only median {np.median(s[~y]):.3f}")
        X, y = D["dev"][:, 2:], D["dev"][:, 1].astype(int)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        lr = LogisticRegression(C=1.0).fit((X - mu) / sd, y)
        sdev = lr.predict_proba((X - mu) / sd)[:, 1]
        thr = float(np.quantile(sdev[y == 1], 0.40))                  # keeps 60% of development HIGH days
        st = lr.predict_proba((D["test"][:, 2:] - mu) / sd)[:, 1]
        yt = D["test"][:, 1].astype(bool)
        hit = float((st[yt] >= thr).mean()) if yt.any() else np.nan
        clear = float((st[~yt] < thr).mean())
        log(f"  combination coefficients (standardized): " + ", ".join(f"{n} {c:+.2f}" for n, c in zip(names, lr.coef_[0])))
        log(f"  dev AUC {auc(sdev, y):.2f}; threshold {thr:.3f} (keeps 60% of dev HIGH; flags {float((sdev[y == 0] >= thr).mean()):.0%} of dev MDT-only)")
        log(f"  TEST: HIGH days flagged {hit:.0%} ({int((st[yt] >= thr).sum())}/{int(yt.sum())}) [criterion >= 50%]; "
            f"MDT-only not flagged {clear:.0%} [criterion >= 70%]; test AUC {auc(st, yt):.2f}")
        for v, yy, s_ in zip(D["test"][:, 0], yt, st):
            if yy:
                log(f"    test HIGH {int(v)}: score {s_:.3f} {'FLAGGED' if s_ >= thr else 'missed'}")
        res[d] = hit >= 0.5 and clear >= 0.7
    log(f"\n=> Day 2 {'PASS' if res[2] else 'FAIL'}, Day 3 {'PASS' if res[3] else 'FAIL'} (both required)")
    (C.OUTPUT / "s137_highsep.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"climate": climate, "run": run}[sys.argv[1]]()
