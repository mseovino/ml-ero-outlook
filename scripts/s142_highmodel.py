"""Section 142: a GEFS HIGH model trained on v5-hist HIGH truth (VALIDATION.md 142).
    python -m scripts.s142_highmodel build   -> data/processed/research/s142_table.npz (candidate-cell rows, Days 2-3)
    python -m scripts.s142_highmodel run     -> output/s142_highmodel.txt (fit 2008-2017, threshold 2018-19, test 2021-09..2026-09)
"""
import datetime as dt
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s137_highsep import SEV5, SEV5Q, K3, L, pct, qgrid, _doy

TABLE = C.PROCESSED / "research" / "s142_table.npz"
F9 = ("g5_mean24_in", "g5_p50_24", "g5_p100_24", "g5_p50_6", "g5_p100_6", "g5_rmax24", "g5_rmax24_n5", "g5_rmax6", "g5_rmax6_n5")
NAMES = list(F9) + ["pct_mean", "pct_rmax", "nb_mean", "nb_rmax", "extent", "doy_sin", "doy_cos", "lon"]
MONO = [1] * 13 + [0] * 4     # rainfall fields / percentiles / neighbourhood / extent increasing; season, longitude free
LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1)          # as Model B (scripts/fit_modelb3.py)
LGB_ROUNDS = 300
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def truths():
    from scripts.s124_pp import pp_backtest
    zh = np.load(C.PROCESSED / "pp_v5hist.npz")
    T = {int(v): c for v, c in zip(zh["dates"], zh["cat"]) if 20080101 <= int(v) <= 20191231}
    ze = np.load(C.PROCESSED / "pp_v5ext.npz")
    T.update({int(v): c for v, c in zip(ze["dates"], ze["cat"]) if 20210901 <= int(v) < 20250702})
    T.update(pp_backtest([int(v) for v in ze["dates"] if 20250702 <= int(v) <= 20260930]))
    return T


def feats(v, d):
    """(cell index, feature matrix) for the candidate cells of valid day v at lead d, or None."""
    init = int(f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}")
    f = (SEV5Q if init < 20200101 else SEV5) / f"{init}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        if f"{d}_{F9[0]}" not in z.files:
            return None
        G = {k: np.nan_to_num(z[f"{d}_{k}"].astype(float)) for k in F9}
    m, mx = G["g5_mean24_in"], G["g5_rmax24"]
    q99 = qgrid(d, "g5_mean24_in", v, 0.99)
    clim = np.isfinite(q99) & np.isfinite(qgrid(d, "g5_rmax24", v, 0.998))
    pm, pr = pct(m, d, "g5_mean24_in", v), pct(mx, d, "g5_rmax24", v)
    cand = (pm >= 0.90) & L & clim
    if not cand.any():
        return None
    over = ((m > np.maximum(np.nan_to_num(q99, nan=1e9), 0.01)) & L).astype(float)
    ext = ndi.uniform_filter(over, size=9, mode="constant") * 81
    a = 2 * np.pi * _doy(v) / 365.25
    idx = np.flatnonzero(cand)
    X = np.column_stack([G[k].ravel()[idx] for k in F9] + [
        pm.ravel()[idx], pr.ravel()[idx], ndi.maximum_filter(m, 3).ravel()[idx], ndi.maximum_filter(mx, 3).ravel()[idx],
        np.round(ext.ravel()[idx]), np.full(len(idx), np.sin(a)), np.full(len(idx), np.cos(a)), grid.LON2D.ravel()[idx]])
    return idx, X.astype(np.float32)


def build():
    T = truths()
    out = {}
    for d in (2, 3):
        V, I, X, Y = [], [], [], []
        for k, (v, c) in enumerate(sorted(T.items())):
            r = feats(v, d)
            if r is None:
                continue
            idx, x = r
            y = ndi.binary_dilation(c >= 4, K3).ravel()[idx]
            V.append(np.full(len(idx), v, np.int32)); I.append(idx.astype(np.int32)); X.append(x); Y.append(y)
            if k % 500 == 0:
                print(f"Day {d}: {k}/{len(T)} days", flush=True)
        out.update({f"{d}_v": np.concatenate(V), f"{d}_i": np.concatenate(I), f"{d}_X": np.concatenate(X), f"{d}_y": np.concatenate(Y)})
        print(f"Day {d}: {len(out[f'{d}_v'])} rows, {int(out[f'{d}_y'].sum())} positive", flush=True)
    np.savez_compressed(TABLE, **out)


def issue(vs, idx, p, thr):
    """{valid: HIGH grid} from cell probabilities: cells >= thr, groups >= 3 cells (as PP HIGH)."""
    out = {}
    for v in np.unique(vs):
        s = vs == v
        g = np.zeros(grid.NY * grid.NX, bool)
        g[idx[s][p[s] >= thr]] = True
        g = g.reshape(grid.NY, grid.NX)
        lab, n = ndi.label(g, np.ones((3, 3)))
        for j in range(1, n + 1):
            if (lab == j).sum() < 3:
                g[lab == j] = False
        if g.any():
            out[int(v)] = g
    return out


def score(H, T, days):
    """(issuances, with PP HIGH near, with PP MDT+ near, PP HIGH days caught, PP HIGH days)."""
    iss = ih = im = 0
    for v, g in H.items():
        near = ndi.binary_dilation(g, K3, iterations=2) & L
        iss += 1
        ih += bool((near & (T[v] >= 4)).any())
        im += bool((near & (T[v] >= 3)).any())
    hd = [v for v in days if (T[v] >= 4).any()]
    caught = sum(1 for v in hd if v in H and (ndi.binary_dilation(H[v], K3, iterations=2) & (T[v] >= 4)).any())
    return iss, ih, im, caught, len(hd)


def run():
    import lightgbm as lgb
    T = truths()
    Z = np.load(TABLE)
    log("Section 142: GEFS HIGH model (LightGBM as Model B), fit 2008-2017, threshold 2018-2019, test 2021-09..2026-09 vs PP.")
    crit3 = {2: 0.30, 3: 0.20}
    for d in (2, 3):
        v, idx, X, y = Z[f"{d}_v"], Z[f"{d}_i"], Z[f"{d}_X"], Z[f"{d}_y"]
        dev, sel, tst = v <= 20171231, (v >= 20180101) & (v <= 20191231), v >= 20210901
        days = {k: sorted(int(x) for x in t if x in T) for k, t in
                (("sel", [u for u in T if 20180101 <= u <= 20191231]), ("tst", [u for u in T if 20210901 <= u <= 20260930]))}
        log(f"\n=== Day {d}: rows dev {int(dev.sum())} ({int(y[dev].sum())} pos), select {int(sel.sum())}, test {int(tst.sum())} "
            f"({int(y[tst].sum())} pos) ===")
        res = []
        for seed in (101, 202):
            b = lgb.train({**LGB_PARAMS, "seed": seed, "monotone_constraints": MONO}, lgb.Dataset(X[dev], y[dev].astype(np.float32)), LGB_ROUNDS)
            ps, pt = b.predict(X[sel]), b.predict(X[tst])
            thr = None
            for t_ in np.arange(0.02, 0.96, 0.01):
                H = issue(v[sel], idx[sel], ps, t_)
                iss, ih, *_ = score(H, T, days["sel"])
                if iss and ih / iss >= 0.5:
                    thr = float(t_)
                    break
            if thr is None:
                log(f"  seed {seed}: no threshold reaches 50% issuance precision on 2018-2019 -> FAIL")
                res.append(False)
                continue
            si = score(issue(v[sel], idx[sel], ps, thr), T, days["sel"])
            H = issue(v[tst], idx[tst], pt, thr)
            iss, ih, im, caught, nh = score(H, T, days["tst"])
            r1, r2, r3 = ih / max(iss, 1), im / max(iss, 1), caught / max(nh, 1)
            ok = iss > 0 and r1 >= 0.5 and r2 >= 0.9 and r3 >= crit3[d]
            res.append(ok)
            log(f"  seed {seed}: threshold {thr:.2f} (2018-19: {si[0]} issuances, {si[1]} PP HIGH, caught {si[3]}/{si[4]})")
            log(f"    TEST: issued {iss} days; (1) PP HIGH near {ih}/{iss} = {r1:.0%} [>= 50%]; (2) MDT+ near {im}/{iss} = {r2:.0%} "
                f"[>= 90%]; (3) caught {caught}/{nh} = {r3:.0%} [>= {crit3[d]:.0%}] -> {'pass' if ok else 'fail'}")
            if seed == 101:
                hd = [u for u in days["tst"] if (T[u] >= 4).any()]
                cau = [u for u in hd if u in H and (ndi.binary_dilation(H[u], K3, iterations=2) & (T[u] >= 4)).any()]
                log("    caught: " + " ".join(map(str, cau)))
                log("    issued, no PP HIGH near: " + " ".join(f"{u}({int(T[u][ndi.binary_dilation(g, K3, iterations=2) & L].max())})"
                                                         for u, g in sorted(H.items()) if not (ndi.binary_dilation(g, K3, iterations=2) & (T[u] >= 4)).any()))
                warm = [u for u in H if 501 <= u % 10000 <= 930]
                log(f"    issuances warm (May-Sep) {len(warm)}, cool {len(H) - len(warm)}")
                imp = b.feature_importance("gain")
                log("    top features (gain): " + ", ".join(f"{NAMES[j]}" for j in np.argsort(-imp)[:6]))
        log(f"  => Day {d} {'PASS' if all(res) else 'FAIL'} (both seeds must pass)")
    (C.OUTPUT / "s142_highmodel.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1]]()
