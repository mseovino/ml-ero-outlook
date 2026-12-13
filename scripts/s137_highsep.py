"""Section 137 steps 2-3: HIGH vs big-MDT separation (VALIDATION.md 137).
    python -m scripts.s137_highsep climate   -> data/processed/s137_mclim.npz (GEFS 5-member model climate quantiles)
    python -m scripts.s137_highsep climate1  -> adds lead 1 to s137_mclim.npz, existing leads unchanged (section 160)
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


def climate(leads=LEADS, merge=False):
    """Quantiles of each variable per lead, cell and window centre (every 15th day of year), from 2002-2019.
    merge=True adds the given leads to the existing file and keeps every stored key unchanged (section 160: Day 1)."""
    files = sorted(SEV5Q.glob("*.npz"))
    days = np.array([int(f.stem) for f in files])
    doy = np.array([_doy(v) for v in days])
    centres = np.arange(1, 366, 15)
    out = {}
    for d in leads:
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
    if merge:
        with np.load(MCLIM) as z:
            old = {k: z[k] for k in z.files}
        assert (old["centres"] == centres).all() and np.allclose(old["ql"], QL)
        out = {**{k: v for k, v in old.items() if k not in ("centres", "ql")}, **{k: v for k, v in out.items() if k not in old}}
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


def qgrid(d, var, v, level):
    if not _MC:
        z = np.load(MCLIM)
        _MC.update({k: z[k] for k in z.files})
    c = _MC["centres"]
    dist = np.minimum(np.abs(c - _doy(v)), 366 - np.abs(c - _doy(v)))
    return _MC[f"{d}_{var}"][int(np.argmin(dist)), int(np.argmin(np.abs(QL - level)))]


def feats_b(v, d, event):
    """137b: X1 excess (mean QPF / model-climate 99.8th pct), X2 extent (cells above the 99th), X3 member-max excess,
    over the forecast-defined area: ensemble-mean percentile >= .90 within 4 cells of the event."""
    init = int(f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}")
    f = (SEV5Q if init < 20200101 else SEV5) / f"{init}.npz"   # 138: reforecast years use the quantile-mapped copy
    if not f.exists():
        return None
    with np.load(f) as z:
        if f"{d}_{VARS[0]}" not in z.files:
            return None
        m, mx = np.nan_to_num(z[f"{d}_{VARS[0]}"]), np.nan_to_num(z[f"{d}_{VARS[1]}"])
    near = ndi.binary_dilation(event, K3, iterations=4) & L
    area = near & (pct(m, d, VARS[0], v) >= 0.90)
    if not area.any():
        return [1e-3, 0.0, 1e-3]
    q998, q99 = qgrid(d, VARS[0], v, 0.998), qgrid(d, VARS[0], v, 0.99)
    r998 = qgrid(d, VARS[1], v, 0.998)
    ok = area & np.isfinite(q998) & np.isfinite(q99) & np.isfinite(r998)     # cells with a model climate
    if not ok.any():
        return [1e-3, 0.0, 1e-3]
    x1 = float(np.max((m / np.maximum(q998, 0.01))[ok]))
    x2 = float(((m > np.maximum(q99, 0.01)) & ok).sum())
    x3 = float(np.max((mx / np.maximum(r998, 1e-3))[ok]))
    return [max(x1, 1e-3), x2, max(x3, 1e-3)]


def run_b():
    import json
    from sklearn.linear_model import LogisticRegression
    from scripts.s124_pp import pp_backtest
    ze = np.load(C.PROCESSED / "pp_v5ext.npz")
    EXT = {int(v): c for v, c in zip(ze["dates"], ze["cat"])}
    TEST = pp_backtest([v for v in EXT if 20250702 <= v <= 20260930])
    log("Section 137b: excess / extent over the model climate, forecast-defined area. Development 2021-09..2025-06 "
        "(v5-ext); SECOND LOOK at 2025-07..2026-09 (locked v5; this test year was seen once in 137).")
    names = ["X1 excess (log)", "X2 extent (log1p)", "X3 member excess (log)"]
    tr = lambda x: np.column_stack([np.log(x[:, 0]), np.log1p(x[:, 1]), np.log(x[:, 2])])
    res, lock = {}, {}
    for d in (2, 3):
        rows = {"dev": [], "test": []}
        for part, src in (("dev", {v: c for v, c in EXT.items() if v < 20250702}), ("test", TEST)):
            for v, c in sorted(src.items()):
                if not (c >= 3).any():
                    continue
                x = feats_b(v, d, (c >= 3) & L)
                if x is None:
                    continue
                rows[part].append((v, int((c >= 4).any()), *x))
        D = {p: np.array(r, float) for p, r in rows.items()}
        log(f"\n=== Day {d}: development {len(D['dev'])} days ({int(D['dev'][:, 1].sum())} HIGH), test {len(D['test'])} days ({int(D['test'][:, 1].sum())} HIGH) ===")
        Xd, yd = tr(D["dev"][:, 2:]), D["dev"][:, 1].astype(bool)
        for j, n in enumerate(names):
            s = Xd[:, j]
            rng, bs = np.random.default_rng(137), []
            for _ in range(1000):
                i = rng.integers(0, len(yd), len(yd))
                bs.append(auc(s[i], yd[i]))
            ci = np.nanpercentile(bs, [2.5, 97.5])
            log(f"  dev AUC {n:24s} {auc(s, yd):.2f}  CI [{ci[0]:.2f}, {ci[1]:.2f}] | raw medians HIGH {np.median(D['dev'][yd, 2 + j]):.2f}, MDT-only {np.median(D['dev'][~yd, 2 + j]):.2f}")
        mu, sd = Xd.mean(0), Xd.std(0) + 1e-9
        lr = LogisticRegression(C=1.0).fit((Xd - mu) / sd, yd.astype(int))
        sdev = lr.predict_proba((Xd - mu) / sd)[:, 1]
        thr = float(np.quantile(sdev[yd], 0.40))
        st = lr.predict_proba((tr(D["test"][:, 2:]) - mu) / sd)[:, 1]
        yt = D["test"][:, 1].astype(bool)
        hit, clear = float((st[yt] >= thr).mean()), float((st[~yt] < thr).mean())
        log(f"  coefficients (standardized): " + ", ".join(f"{n} {c:+.2f}" for n, c in zip(names, lr.coef_[0])))
        log(f"  dev AUC {auc(sdev, yd):.2f}; threshold {thr:.3f} (keeps 60% of dev HIGH; flags {float((sdev[~yd] >= thr).mean()):.0%} of dev MDT-only)")
        log(f"  SECOND LOOK: HIGH flagged {hit:.0%} ({int((st[yt] >= thr).sum())}/{int(yt.sum())}) [>= 50%]; MDT-only not flagged {clear:.0%} [>= 70%]; AUC {auc(st, yt):.2f}")
        for v, yy, s_, x in zip(D["test"][:, 0], yt, st, D["test"][:, 2:]):
            if yy:
                log(f"    HIGH {int(v)}: score {s_:.3f} {'FLAGGED' if s_ >= thr else 'missed'} (X1 {x[0]:.2f}, X2 {int(x[1])}, X3 {x[2]:.2f})")
        res[d] = hit >= 0.5 and clear >= 0.7
        lock[str(d)] = {"mu": mu.tolist(), "sd": sd.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "threshold": thr}
    log(f"\n=> second look: Day 2 {'PASS' if res[2] else 'FAIL'}, Day 3 {'PASS' if res[3] else 'FAIL'}")
    out = C.PROCESSED / "research"   # not models/: that folder is the approved static bundle
    out.mkdir(parents=True, exist_ok=True)
    (out / "s137b.json").write_text(json.dumps({"section": "137b", "frozen": "2026-12-02", "features": names,
                                                "area": "ensemble-mean pct >= .90 within 4 cells of the event", "days": lock,
                                                "prospective_test": "valid 2027-06-01..2027-09-30, same criteria"}, indent=1), encoding="utf-8")
    (C.OUTPUT / "s137b_highsep.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_hist():
    """Section 138: refit the 137b features on v5-hist 2008-2019, test on 2021-09..2026-09 (v5-ext / v5)."""
    from sklearn.linear_model import LogisticRegression
    from scripts.s124_pp import pp_backtest
    zh = np.load(C.PROCESSED / "pp_v5hist.npz")
    HIST = {int(v): c for v, c in zip(zh["dates"], zh["cat"]) if 20080101 <= int(v) <= 20191231}
    ze = np.load(C.PROCESSED / "pp_v5ext.npz")
    TEST = {int(v): c for v, c in zip(ze["dates"], ze["cat"]) if int(v) < 20250702}
    TEST.update(pp_backtest([int(v) for v in ze["dates"] if 20250702 <= int(v) <= 20260930]))
    log("Section 138: 137b features refit on v5-hist 2008-2019; test 2021-09..2026-09 (v5-ext to 2025-06, v5 after). "
        "Features were designed in 137b (development overlapped this test period); this tests the refit.")
    names = ["X1 excess (log)", "X2 extent (log1p)", "X3 member excess (log)"]
    tr = lambda x: np.column_stack([np.log(x[:, 0]), np.log1p(x[:, 1]), np.log(x[:, 2])])
    res = {}
    for d in (2, 3):
        rows = {"dev": [], "test": []}
        for part, src in (("dev", HIST), ("test", TEST)):
            for v, c in sorted(src.items()):
                if not (c >= 3).any():
                    continue
                x = feats_b(v, d, (c >= 3) & L)
                if x is None:
                    continue
                rows[part].append((v, int((c >= 4).any()), *x))
        D = {p: np.array(r, float) for p, r in rows.items()}
        log(f"\n=== Day {d}: development {len(D['dev'])} days ({int(D['dev'][:, 1].sum())} HIGH), test {len(D['test'])} days ({int(D['test'][:, 1].sum())} HIGH) ===")
        Xd, yd = tr(D["dev"][:, 2:]), D["dev"][:, 1].astype(bool)
        for j, n in enumerate(names):
            log(f"  dev AUC {n:24s} {auc(Xd[:, j], yd):.2f}")
        mu, sd = Xd.mean(0), Xd.std(0) + 1e-9
        lr = LogisticRegression(C=1.0).fit((Xd - mu) / sd, yd.astype(int))
        sdev = lr.predict_proba((Xd - mu) / sd)[:, 1]
        thr = float(np.quantile(sdev[yd], 0.40))
        st = lr.predict_proba((tr(D["test"][:, 2:]) - mu) / sd)[:, 1]
        yt = D["test"][:, 1].astype(bool)
        hit, clear = float((st[yt] >= thr).mean()), float((st[~yt] < thr).mean())
        log(f"  coefficients: " + ", ".join(f"{n} {c:+.2f}" for n, c in zip(names, lr.coef_[0])) + f"; dev AUC {auc(sdev, yd):.2f}")
        log(f"  TEST: HIGH flagged {hit:.0%} ({int((st[yt] >= thr).sum())}/{int(yt.sum())}) [>= 50%]; MDT-only not flagged {clear:.0%} [>= 70%]; test AUC {auc(st, yt):.2f}")
        for v, yy, s_, x in zip(D["test"][:, 0], yt, st, D["test"][:, 2:]):
            if yy:
                log(f"    HIGH {int(v)}: {'FLAGGED' if s_ >= thr else 'missed'} (score {s_:.3f}; X1 {x[0]:.2f}, X2 {int(x[1])}, X3 {x[2]:.2f})")
        res[d] = hit >= 0.5 and clear >= 0.7
    log(f"\n=> Day 2 {'PASS' if res[2] else 'FAIL'}, Day 3 {'PASS' if res[3] else 'FAIL'}")
    (C.OUTPUT / "s138_highsep_hist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"climate": climate, "climate1": lambda: climate((1,), merge=True), "run": run, "run_b": run_b,
     "run_hist": run_hist}[sys.argv[1]]()
