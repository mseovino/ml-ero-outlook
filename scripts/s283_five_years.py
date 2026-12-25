"""Section 283: old tests again on more years, and the long record for every area, season, lead and category (VALIDATION.md 283, plan committed first).
    V2A_TAG=2run python -m scripts.s283_five_years table | fit 1..5 | copy 1..5 | check | score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from scripts.s268_ceiling import L, PR, C, IX, IY, csi, day, place, sm, warm

D, E = PR / "s283", 1e-6
CELL = np.flatnonzero(L.ravel())
put = lambda x: (lambda g: (g.__setitem__((IY, IX), x), g)[1])(np.zeros(L.shape))
lgt = lambda p: np.log(np.clip(p, .001, .95) / (1 - np.clip(p, .001, .95)))
AREAS = ["PNW box", "Pacific rest", "WEST other", "PLAINS", "MDWST", "SE", "NE"]
LAST = 20261217


def areas():
    """Area number (0-6) of each land box."""
    from ero import grid
    from scripts import impact_overlay as IO
    reg = np.array(json.loads(IO.MODEL.read_text())["cell_region"], object).reshape(L.shape).astype(str)
    a = np.full(L.shape, -1)
    for k, n in enumerate(["", "Pacific", "WEST other", "PLAINS", "MDWST", "SE", "NE"]):
        a[(reg == n) & L] = k
    a[L & (grid.LAT2D >= 45) & (grid.LON2D <= -120)] = 0
    return a[L]


class Held(dict):
    """An npz read once and used for all five leads."""
    files = property(lambda s: list(s))
    __enter__ = lambda s: s
    __exit__ = lambda s, *a: None


def _hold():
    real, kept = np.load, {}

    def load(p, *a, **k):
        q = str(p)
        if not any(x in q for x in ("refi_", "opi_", "sev5")):
            return real(p, *a, **k)
        if q not in kept:
            if len(kept) > 3:
                kept.clear()
            with real(p, *a, **k) as z:
                kept[q] = Held({n: z[n] for n in z.files})
        return kept[q]
    np.load = load


def _part(a):
    """Rows (valid, land cell, 20 inputs of 251) for the runs of one half year, Days 1-5, boxes with .25 in or more forecast in or next to them."""
    y, h = a
    from scripts.s137_highsep import pct
    from scripts.s142_highmodel import SEV5, SEV5Q
    from scripts.s160_ingredients import ingredients
    from scripts.s168_ivt import ivt_feats
    from scripts.s251_west_coast import _wet
    _hold()
    d0, cum, okc = _wet()
    out, ini, end = {d: [] for d in range(1, 6)}, dt.date(y, 1 if h == 0 else 7, 1), dt.date(y, 6, 30) if h == 0 else dt.date(y, 12, 31)
    while ini <= end:
        s, i0 = int(f"{ini:%Y%m%d}"), ini
        ini += dt.timedelta(1)
        f = next((p for p in ((SEV5Q if s < 20200101 else SEV5) / f"{s}.npz", PR / "s251" / "sev5" / f"{s}.npz") if p.exists()), None)
        if f is None:
            continue
        n = (i0 - d0).days - 2
        w3 = w30 = np.full(L.size, np.nan)
        if 31 < n < len(cum) and okc[n] - okc[n - 30] >= 25:
            w3, w30 = cum[n] - cum[n - 3], cum[n] - cum[n - 30]
        for d in range(1, 6):
            v = int(f"{i0 + dt.timedelta(d - 1):%Y%m%d}")
            z = np.load(f)
            if f"{d}_g5_mean24_in" not in z.files:
                continue
            m, p6, p100, r6, r24 = (np.nan_to_num(z[f"{d}_g5_{q}"].astype(float)) for q in ("mean24_in", "p50_6", "p100_24", "rmax6", "rmax24"))
            G, V = ingredients(s, d), ivt_feats(s, d)
            if G is None or V is None:
                continue
            pm = pct(m, min(d, 4), "g5_mean24_in", v)
            ext = ndi.uniform_filter(((pm >= .97) & L).astype(float), 9, mode="constant") * 81
            F = [m, ndi.maximum_filter(m, 3), ndi.maximum_filter(m, 5), p6, p100, r6, r24, pm, ext, G["cape_max"], G["pwat_max"], G["llj_max"], G["mflux_max"], G["mw_speed"], V["ivt_max"], V["ivt_nb3"], V["ivt_dur"], V["upslope_max"], w30, w3]
            X = np.column_stack([np.asarray(x, float).ravel()[CELL] for x in F]).astype(np.float32)
            k = X[:, 1] >= .25
            out[d].append((np.full(k.sum(), v, np.int32), np.flatnonzero(k).astype(np.int16), X[k]))
    r = []
    for d, o in out.items():
        if o:
            np.savez(D / f"t{d}_{y}_{h}.npz", v=np.concatenate([x[0] for x in o]), i=np.concatenate([x[1] for x in o]), X=np.concatenate([x[2] for x in o]))
            r.append((d, len(o), sum(len(x[0]) for x in o)))
    return a, r


def table():
    from concurrent.futures import ProcessPoolExecutor
    J = [(y, h) for y in [*range(2007, 2020), *range(2021, 2027)] for h in (0, 1) if (y, h) != (2007, -1)]
    T = {}
    with ProcessPoolExecutor(4) as ex:
        for a, r in ex.map(_part, J):
            for d, n, k in r:
                T.setdefault(d, []).append((a[0], n, k))
    for d, x in sorted(T.items()):
        print("Day", d, "days", sum(q[1] for q in x), "rows", sum(q[2] for q in x), {y: sum(q[1] for q in x if q[0] == y) for y in sorted({q[0] for q in x})})


class Ridge:
    """Ridge logistic on standardised columns by Newton steps, the penalty of 251 (C = .05); missing values take the training mean."""

    def fit(self, Z, y):
        self.m, self.s = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
        A = np.column_stack([self._z(Z), np.ones(len(Z), np.float32)])
        n, pen = A.shape[1], np.full(A.shape[1], 20.)
        pen[-1] = 0
        w = np.zeros(n)
        w[-1] = np.log(max(y.mean(), 1e-6) / (1 - y.mean()))
        loss = lambda q: float(np.logaddexp(0, A @ q).sum() - (A[y] @ q).sum() + (pen * q * q).sum() / 2)
        f0 = loss(w)
        for _ in range(60):
            p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            g, h = A.T @ (p - y) + pen * w, (A * (p * (1 - p)).astype(np.float32)[:, None]).T @ A + np.diag(pen)
            step, t = np.linalg.solve(h.astype(float), g), 1.
            while (f1 := loss(w - t * step)) > f0 and t > 1e-4:                    # rare events: a full step can overshoot
                t /= 2
            if t <= 1e-4 or f0 - f1 < 1e-3:
                break
            w, f0 = w - t * step, f1
        else:
            raise RuntimeError("no convergence")
        self.w = w
        return self

    def _z(self, Z):
        return np.clip(np.nan_to_num((Z - self.m) / self.s), -8, 8).astype(np.float32)

    def lin(self, Z):
        return self._z(Z) @ self.w[:-1] + self.w[-1]


def columns(v, i, X, a):
    from ero import grid
    from scripts.s251_west_coast import INGR, RAIN, TR
    la, lo, s = grid.LAT2D[L][i], grid.LON2D[L][i], 2 * np.pi * (v // 100 % 100) / 12
    Z = [TR.get(n, lambda x: x)(X[:, k].astype(float)) for k, n in enumerate(RAIN + INGR)]
    Z += [la, lo, la ** 2 / 100, lo ** 2 / 100, la * lo / 100, np.sin(s), np.cos(s)] + [(a == k).astype(float) for k in np.unique(a)[1:]]
    return np.column_stack(Z).astype(np.float32)


def fit(d):
    """Long record: chance of PP Marginal+ / Slight+ / Moderate+ in the box, trained on valid 2007-06..2019-10; log-odds of every day from 2021-09 on."""
    import glob
    from scripts.s251_west_coast import auc
    from scripts.s253_ne_moderates import full_truth
    P, A = full_truth(), areas()
    T = [np.load(f) for f in sorted(glob.glob(str(D / f"t{d}_*.npz")))]
    v, i, X = (np.concatenate([t[n] for t in T]) for n in ("v", "i", "X"))
    k = np.isin(v, [x for x in P if x <= LAST])
    v, i, X = v[k], i[k], X[k]
    u, inv = np.unique(v, return_inverse=True)
    pp = np.stack([P[int(x)][L] for x in u]).astype(np.int8)[inv, i]
    a, wa, old, V = A[i], np.isin(v // 100 % 100, (6, 7, 8, 9)), v < 20200101, u[u > 20200101]
    G, out = np.full((3, len(V), L.sum()), -9., np.float16), []
    for west in (True, False):
        for w in (False, True):
            h = ((a <= 2) == west) & (wa == w)
            Z = columns(v[h], i[h], X[h], a[h])
            o = old[h]
            for n in range(3):
                y = pp[h] > n
                m = Ridge().fit(Z[o], y[o])
                s = m.lin(Z[~o])
                G[n, np.searchsorted(V, v[h][~o]), i[h][~o]] = np.maximum(s, -9)
                q = X[h][~o][:, 0] >= .5
                out.append(f"Day {d} {'West' if west else 'East'} {'Jun-Sep' if w else 'Oct-May'} {('Marginal+', 'Slight+', 'Moderate+')[n]}: training rows {o.sum()} ({y[o].mean():.2%}); 2021-26, boxes with .5 in+: AUC {auc(s[q], y[~o][q]):.3f}, rain alone {auc(X[h][~o][q, 0], y[~o][q]):.3f}")
    np.savez_compressed(D / f"long_{d}.npz", v=V, s=G)
    k = v > 20200101
    np.savez_compressed(D / f"x_{d}.npz", v=v[k], i=i[k], X=X[k].astype(np.float16))
    print("\n".join(out))
    (C.OUTPUT / f"s283_fit_{d}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def own(d):
    """{valid: our finished map of lead d before the East, West and REFS steps}: live-chain backtest (2025-07-02 on) and this fall to 12/17.
    The rebuilt runs of 11/10 on carry the old East rule on Days 3-5 (.39); those boxes are put back at .4375, the middle of the band the rule removes."""
    from scripts.s200_score import REP
    from scripts.s201_score import day as vday
    from scripts.s206_unseen_fall import F
    S, o = np.load(PR / "s251d" / "stages.npz"), {}
    for k in S.files:
        if k.startswith("fin_") and k.endswith(f"_{d}"):
            o[int(k.split("_")[1])] = np.nan_to_num(S[k])[L]
    for q in sorted(REP.iterdir()):
        f = q / f"day{d}_impactov.npz"
        if f.exists():
            with np.load(f) as x:
                o[int(vday(q.name, d - 1))] = np.nan_to_num(x[next(n for n in ("pre_ec", "pre_wc", "prob") if n in x.files)])[L]
    y, ea = np.load(F), areas() >= 3
    for m in y.files:
        if m.startswith("LIVE_impactov_") and m.endswith(f"_{d}"):
            g = np.nan_to_num(y[m].astype(np.float32))[L]
            if d >= 3:
                g = np.where(ea & (np.abs(g - .39) < 1e-5), .4375, g)
            o.setdefault(int(vday(m.split("_")[2], d - 1)), g)
    return {v: g.astype(np.float32) for v, g in sorted(o.items()) if v <= LAST and v != 20261015}


def base(d):
    """{valid: out-of-sample base prediction of lead d}."""
    import pyarrow.parquet as pq
    pos = np.full(L.shape, -1)
    pos[L] = np.arange(L.sum())
    B = {}
    for f in ("oof.parquet" if d <= 3 else "oof45_s64.parquet", "base_2026_v10.parquet"):
        t = pq.read_table(PR / f, columns=["valid", "iy", "ix", "prob"], filters=[("day", "==", d), ("valid", ">=", 20210901)])
        v, c, p = t["valid"].to_numpy(), pos[t["iy"].to_numpy(), t["ix"].to_numpy()], t["prob"].to_numpy()
        u, i = np.unique(v, return_inverse=True)
        g = np.full((len(u), L.sum()), np.nan, np.float32)
        g[i[c >= 0], c[c >= 0]] = p[c >= 0]
        B.update({int(x): y for x, y in zip(u, g) if np.isfinite(y).all()})
    return B


def copy(d):
    """Stand-in maps, valid 2021-09..2025-06: days before 2024-04-02 (Days 1-3) or all (Days 4-5) from a copy taught our finished map (and the 273 copy) by base prediction, GEFS rain
    and ingredients, place and month; days with our own map are drawn month by month by a copy trained on the other months, for the marks."""
    import lightgbm as lgb
    d = int(d)
    O, B, z, A, p = own(d), base(d), np.load(D / f"x_{d}.npz"), areas(), place()
    seen = {}
    if d <= 3:
        c = np.load(PR / "s273" / f"copy_{d}.npz")
        seen = {int(v): g for v, g, o in zip(c["v"], c["copy"], c["old"]) if o}
    order = np.argsort(z["v"], kind="stable")
    zv, zi, zx = z["v"][order], z["i"][order], z["X"][order]
    e = np.flatnonzero(np.diff(zv, prepend=-1, append=-1))
    at = {int(zv[a]): (a, b) for a, b in zip(e[:-1], e[1:])}
    V = np.array(sorted(v for v in B if v in at and (v <= 20250630 or v in O)))
    b = np.stack([B[int(v)] for v in V])
    s = lambda k: np.stack([sm(put(x), k)[L] for x in b]).astype(np.float32)
    b1, b2 = s(1), s(2.5)
    use = b > .004
    r, c = np.where(use)
    G = np.full((use.sum(), zx.shape[1]), np.nan, np.float32)
    pos = np.full(L.sum(), -1)
    n = 0
    for j, v in enumerate(V):
        m = int(use[j].sum())
        a0, a1 = at[int(v)]
        pos[:] = -1
        pos[zi[a0:a1]] = np.arange(a0, a1)
        w = pos[np.flatnonzero(use[j])]
        G[n:n + m][w >= 0] = zx[w[w >= 0]]
        n += m
    Z = np.column_stack([lgt(b)[use], lgt(b1)[use], lgt(b2)[use], G, p["lat"][c], p["lon"][c], p["urb"][c], p["relief"][c], A[c], (V // 100 % 100)[r]]).astype(np.float32)
    goal = {**seen, **O}
    has = np.array([int(v) in goal for v in V])
    real = np.array([int(v) in O for v in V])
    y = np.stack([goal.get(int(v), np.zeros(L.sum(), np.float32)) for v in V])
    t, wa, mo = lgt(y)[use], np.array([warm(int(v)) for v in V]), V // 100
    P = dict(objective="l2", learning_rate=.1, num_leaves=63, min_data_in_leaf=200, lambda_l2=10, feature_fraction=.7, bagging_fraction=.6, bagging_freq=1, max_bin=127, num_threads=3, verbose=-1, seed=0)
    o = np.full(len(r), -9., np.float32)
    for m in [None, *np.unique(mo[real])]:
        tr, te = (has if m is None else has & (mo != m))[r], (~real if m is None else real & (mo == m))[r]
        o[te] = lgb.train(P, lgb.Dataset(Z[tr], t[tr]), 120).predict(Z[te], num_threads=3)
    S, w = np.full(b.shape, -9., np.float32), np.zeros_like(b)
    S[use] = o
    for q in (True, False):
        ref, k = real & (wa == q), wa == q
        a, f = np.sort(S[ref].ravel()), np.sort(y[ref].ravel())
        w[k] = f[np.minimum((np.searchsorted(a, S[k], "left") + np.searchsorted(a, S[k], "right")) // 2, len(f) - 1)]
    for j, v in enumerate(V):
        if int(v) in seen:
            w[j] = seen[int(v)]
    np.savez_compressed(D / f"maps_{d}.npz", v=V, copy=w, real=real, own=np.where(real[:, None], y, np.nan).astype(np.float32))
    print(f"Day {d}: {(~real).sum()} stand-in days {V[0]}.., {real.sum()} days with our own map; Slight / Moderate boxes a day: stand-in {(w[~real] >= .15 - E).sum() / (~real).sum():.1f} / {(w[~real] >= .4 - E).sum() / (~real).sum():.1f}, ours {(y[real] >= .15 - E).sum() / real.sum():.1f} / {(y[real] >= .4 - E).sum() / real.sum():.1f}")


def check():
    from scipy.stats import spearmanr
    from scripts.s253_ne_moderates import full_truth
    P, A, out = full_truth(), areas(), []
    for lab, ld in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5)), *((f"Day {d}", (d,)) for d in range(1, 6))):
        Z = [np.load(D / f"maps_{d}.npz") for d in ld]
        K = [z["real"] & np.array([int(v) in P for v in z["v"]]) for z in Z]
        S, O = (np.concatenate([z[n][k] for z, k in zip(Z, K)]) for n in ("copy", "own"))
        Y = np.concatenate([np.stack([P[int(v)][L] for v in z["v"][k]]) for z, k in zip(Z, K)])
        s = lambda g, t, c, m=slice(None): csi(g[:, m] >= t - E, Y[:, m] >= c)
        a, b, g, h = s(S, .15, 2), s(O, .15, 2), csi(S >= .15 - E, O >= .15 - E), csi(S >= .4 - E, O >= .4 - E)
        R = [(s(S, .15, 2, A == k), s(O, .15, 2, A == k)) for k in range(7)]
        rho = spearmanr(*zip(*R))[0]
        n = lambda g, t, m: (g[:, m] >= t - E).sum()
        out.append(f"{lab}, {len(S)} maps: PP Slight+ copy {a:.3f}, ours {b:.3f} = {a / b:.0%} | Slight areas agree {g:.3f}, Marginal {csi(S >= .05 - E, O >= .05 - E):.3f}, Moderate {h:.3f} | areas {rho:.2f} | Moderate+ {s(S, .4, 3):.3f}, {s(O, .4, 3):.3f} | marks {[bool(.8 <= a / b <= 1.2), bool(g >= .45), bool(rho >= .7 - 1e-9), bool(h >= .35)]}")
        out.append("     Slight boxes, copy / ours, by area: " + ", ".join(f"{AREAS[k]} {n(S, .15, A == k)} / {n(O, .15, A == k)}" for k in range(7)))
    print("\n".join(out))
    (C.OUTPUT / "s283_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


KS = (.5, .6, .7, .85, 1., 1.2, 1.4, 1.7, 2., 2.5)
LEADS = {"Days 1-2": (1, 2), "Day 3": (3,), "Days 4-5": (4, 5)}
LINES = {"Marginal+": (.05, .15, .02, 1), "Slight+": (.15, .40, .05, 2), "Moderate+": (.40, .70, .15, 3)}          # line, next line, lowest value a new box may have, PP category
th = lambda h: h[..., 0] / np.maximum(h[..., 1] + h[..., 2] - h[..., 0], 1)
val = lambda h: h[..., 0] - .5 * (h[..., 1] - h[..., 0])
season = lambda v: v // 10000 - (v // 100 % 100 < 9)


def truths():
    import pyarrow.parquet as pq
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    P, (_, UR, W) = full_truth(), truth()
    pos = np.full(L.shape, -1)
    pos[L] = np.arange(L.sum())
    t = pq.read_table(PR / "oof.parquet", columns=["valid", "iy", "ix", "label"], filters=[("day", "==", 1), ("valid", ">=", 20210901), ("valid", "<=", 20250630)])
    v, c = t["valid"].to_numpy(), pos[t["iy"].to_numpy(), t["ix"].to_numpy()]
    u, i = np.unique(v, return_inverse=True)
    g = np.zeros((len(u), L.sum()), bool)
    g[i[c >= 0], c[c >= 0]] = t["label"].to_numpy()[c >= 0] > 0
    U = {int(x): y for x, y in zip(u, g)}
    return {k: x[L] for k, x in P.items()}, {**{k: x[L].astype(bool) for k, x in UR.items() if k > 20250630}, **U}, {k: x[L].astype(bool) for k, x in W.items()}


def load(T, ld):
    """One table per lead group: maps, long record, smoothed map, truths, days, set (0 stand-in, 1 our own)."""
    P, U, W = T
    o = {k: [] for k in ("m", "lr", "sm", "p", "u", "w", "v", "set", "d")}
    for d in ld:
        z, q = np.load(D / f"maps_{d}.npz"), np.load(D / f"long_{d}.npz")
        at = {int(v): j for j, v in enumerate(q["v"])}
        lr = q["s"]
        for v, g, r in [*((v, c, 0) for v, c, w in zip(z["v"].tolist(), z["copy"], z["real"]) if not w), *((v, g, 1) for v, g in own(d).items())]:
            if v in P and v in U and v in W and v in at:
                for k, x in zip(o, (g, lr[:, at[v]].astype(np.float32), sm(put(g), 1)[L].astype(np.float32), P[v], U[v], W[v], v, int(r), d)):
                    o[k].append(x)
    return {k: np.array(x) for k, x in o.items()}


def boot(H, wk, n=4000):
    """Resampled whole weeks of (day, version, 3) counts."""
    w = np.unique(wk, return_inverse=True)[1]
    c = np.stack([np.bincount(w, H[:, a, b], minlength=w.max() + 1) for a in range(H.shape[1]) for b in range(3)], 1).reshape(-1, H.shape[1], 3)
    return c[np.random.default_rng(0).integers(0, len(c), (n, len(c)))].sum(1)


def judge(sel, y, u, w, st, se, wk, mod, name):
    """Marks 1-4 for new against old. sel = (old, new) box choices (day, box)."""
    H = lambda t: np.stack([np.stack([(x & t).sum(1), x.sum(1), t.sum(1)], 1) for x in sel], 1).astype(float)
    Y, UU, WW, r = H(y), H(u), H(w), {}
    for s in (0, 1):
        k = st == s
        q, b = Y[k].sum(0), th(boot(Y[k], wk[k]))
        r[s] = dict(pp=th(q), p=float((b[:, 1] > b[:, 0]).mean()), n=q[:, 1], hit=q[:, 0], obs=q[0, 2], u=th(UU[k].sum(0)), w=th(WW[k].sum(0)), val=val(q))
    ss = [int(x) for x in np.unique(se[st == 0]) if Y[(st == 0) & (se == x), 0, 2].sum() >= 20]
    up = [bool(np.diff(th(Y[(st == 0) & (se == x)].sum(0)))[0] > 0) for x in ss]
    m = [r[0]["p"] >= .99, len(up) > 0 and np.mean(up) >= .75, r[1]["p"] >= .8 and r[1]["pp"][1] > r[1]["pp"][0],
         all(r[s]["val"][1] > r[s]["val"][0] for s in (0, 1)) if mod else all(r[s][t][1] >= r[s][t][0] - .002 for s in (0, 1) for t in "uw")]
    f = lambda s: f"PP {r[s]['pp'][0]:.3f}->{r[s]['pp'][1]:.3f} (P {r[s]['p']:.0%}) boxes {r[s]['n'][0]:.0f} ({r[s]['hit'][0]:.0f})->{r[s]['n'][1]:.0f} ({r[s]['hit'][1]:.0f}) of {r[s]['obs']:.0f}, flood {r[s]['u'][0]:.3f}->{r[s]['u'][1]:.3f}, warned {r[s]['w'][0]:.3f}->{r[s]['w'][1]:.3f}"
    return m, f"{name} | stand-ins {f(0)}; seasons better {sum(up)}/{len(up)} | ours {f(1)}", r


def _score(ln):
    T, A, out, best = truths(), areas(), [], []
    for ld in (LEADS[ln],):
        Q = load(T, ld)
        cool = ~np.array([warm(int(v)) for v in Q["v"]])
        out.append(f"== {ln}: stand-in days {(Q['set'] == 0).sum()} ({Q['v'].min()}..), our own {(Q['set'] == 1).sum()}")
        for sea, days in (("Oct-May", cool), ("Jun-Sep", ~cool)):
            for a, an in enumerate(AREAS):
                g, l3, s1, p, u, w = (Q[k][days][..., A == a] for k in ("m", "lr", "sm", "p", "u", "w"))
                v, st = Q["v"][days], Q["set"][days]
                se, wk = season(v), np.array([day(int(x)).toordinal() // 7 for x in v])
                for li, (t, nx, lo, c) in LINES.items():
                    y, live, name = p >= c, g >= t - E, f"{ln} {sea} {an} {li}"
                    if y[st == 0].sum() < 40 or live[st == 0].sum() < 40 or live[st == 1].sum() < 10:
                        out.append(f"{name}: too few boxes (PP {y[st == 0].sum()}, drawn {live[st == 0].sum()} / {live[st == 1].sum()})")
                        continue
                    pick = lambda k: (g >= t / k - E) | (g >= nx - E)                                     # test K
                    C_ = np.stack([np.stack([(pick(k) & y).sum(1), pick(k).sum(1), y.sum(1)], 1) for k in KS], 1).astype(float)
                    def choose(m):
                        q = th(C_[m].sum(0))
                        return min((j for j in range(len(KS)) if q[j] >= q.max() - .003), key=lambda j: abs(np.log(KS[j])))
                    far, n0 = ln == "Days 4-5", 1 if ln == "Days 4-5" else 0
                    new, j = live.copy(), choose(st == 0)
                    for x in np.unique(se[st == 0]):
                        k = (st == 0) & (se == x)
                        new[k] = pick(KS[choose((st == 0) & (se != x))])[k]
                    new[st == 1] = pick(KS[j])[st == 1]
                    m, txt, r = judge((live, new), y, u, w, st, se, wk, c == 3, f"K {name} k {KS[j]}")
                    own_k = KS[choose(st == 1)]
                    info = far or c == 3                                                                  # stand-ins not good enough: for information only
                    out.append(f"{'info' if info else 'PASS' if all(m) and KS[j] != 1 else 'no'} {''.join('Yn'[not q] for q in m)} {txt} | best k on ours {own_k}")
                    if all(m) and KS[j] != 1 and not info:
                        best.append(dict(test="K", lead=ln, sea=sea, area=a, line=li, k=KS[j]))
                    can, hi = (g >= lo - E) & (g < nx - E), g >= nx - E                                   # test L
                    o, x0 = {}, lgt(g)
                    k = can & (st == n0)[:, None]
                    par = {}
                    for n, h in (("L", np.maximum(l3[:, c - 1], -9)), ("S", lgt(s1))):
                        par[n] = [float(x0[k].mean()), float(x0[k].std()), float(h[k].mean()), float(h[k].std())]
                        x = (x0 - par[n][0]) / par[n][1] / 2 + (h - par[n][2]) / par[n][3] / 2
                        o[n] = hi.copy()
                        for q in (0, 1):
                            z = can & (st == q)[:, None]
                            i = int((live & ~hi)[st == q].sum())
                            if i:
                                bar = np.sort(x[z])[-i]
                                o[n] |= z & (x >= bar)
                                par[n].append(float(bar))
                    m, txt, r = judge((live, o["L"]), y, u, w, st, se, wk, c == 3, f"L {name}")
                    ctl = judge((live, o["S"]), y, u, w, st, se, wk, c == 3, "")[2]
                    m.append(all(r[q]["pp"][1] > ctl[q]["pp"][1] for q in (0, 1)))
                    if far:                                                                               # judged on our own maps alone
                        part = np.where(np.isin(v // 10000, (2025,)) if sea == "Jun-Sep" else v < 20261001, 0, 1)
                        two = [th(np.array([[(x[z] & y[z]).sum(), x[z].sum(), y[z].sum()] for x in (live, o["L"])], float)) for z in ((st == 1) & (part == 0), (st == 1) & (part == 1))]
                        m = [r[1]["p"] >= .99, all(t_[1] > t_[0] for t_ in two), all(r[1][t_][1] >= r[1][t_][0] - .002 for t_ in "uw"), r[1]["pp"][1] > ctl[1]["pp"][1]]
                        txt += " | two periods " + ", ".join(f"{t_[0]:.3f}->{t_[1]:.3f}" for t_ in two)
                    info = c == 3
                    out.append(f"{'info' if info else 'PASS' if all(m) else 'no'} {''.join('Yn'[not q] for q in m)} {txt} | smoothing alone {ctl[0]['pp'][1]:.3f} / {ctl[1]['pp'][1]:.3f}")
                    if all(m) and not info:
                        best.append(dict(test="L", lead=ln, sea=sea, area=a, line=li, par=par["L"]))
    return out, best


def score():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex:
        R = list(ex.map(_score, LEADS))
    out, best = [x for o, _ in R for x in o], [x for _, b in R for x in b]
    (D / "passed.json").write_text(json.dumps(best))
    (C.OUTPUT / "s283.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(x for x in out if x.startswith(("PASS", "=="))))
    print(len([x for x in out if x[:2] in ("PA", "no") and "too few" not in x]), "tests,", len(best), "pass")


def wider(g, d, v, A, f):
    """Slights in some areas made wider: values from .05 to below .40 times f[area name, lead], kept within .05 and .39 (Marginal area and Moderates as they are)."""
    if warm(int(v)):
        return g
    x = g.copy()
    for (an, ld), k in f.items():
        if ld == d:
            m = (A == AREAS.index(an)) & (g >= .05 - E) & (g < .40 - E)
            x[m] = np.clip(g[m] * k, .05, .39)
    return x


def card(name="registered"):
    """The passing groups together on our own maps: fixed scorecard, and the Northeast storm by storm."""
    from scripts import s225_scorecard as Z
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    P, A, out = full_truth(), areas(), []
    _, UR, W = truth()
    F = {"registered": {("NE", d): 2.5 for d in (1, 2, 3)}}[name]
    O = {(v, d): g for d in (1, 2, 3) for v, g in own(d).items() if not warm(v) and v in P}
    N = {k: wider(g, k[1], k[0], A, F) for k, g in O.items()}
    for lab, f in (("both periods", lambda v: True), ("to 5/2026", lambda v: v < 20261001), ("this fall", lambda v: v > 20261001)):
        Z.card(f"{name}, {lab}", {k: put(g) for k, g in O.items() if f(k[0])}, {k: put(g) for k, g in N.items()}, P, UR, W, out)
    ne = A == 6
    out.append("Northeast, days with 15 or more Slight boxes in PP or on either map: valid, PP | Day 1, 2, 3 ours -> new (right)")
    for v in sorted({k[0] for k in O}):
        y = P[v][L][ne] >= 2
        c = {d: (O[v, d][ne] >= .15 - E, N[v, d][ne] >= .15 - E) for d in (1, 2, 3) if (v, d) in O}
        if y.sum() >= 15 or any(b.sum() >= 15 for _, b in c.values()):
            out.append(f"   {v} {y.sum():3d} | " + "  ".join(f"D{d} {a.sum()} ({(a & y).sum()}) -> {b.sum()} ({(b & y).sum()})" for d, (a, b) in c.items()))
    print("\n".join(out))
    (C.OUTPUT / f"s283_card_{name}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def blend():
    """Test B (195): our map mixed with the map of the day before for the same valid day, weight .35, same number of boxes."""
    T, out = truths(), []
    P, U, W = T
    M = {d: ({int(v): c for v, c, r in zip(z["v"], z["copy"], z["real"]) if not r}, own(d)) for d in range(1, 5) for z in [np.load(D / f"maps_{d}.npz")]}
    for d in (1, 2, 3):
        K = [(v, st, M[d][st][v], M[d + 1][st][v]) for st in (0, 1) for v in sorted(M[d][st]) if v in M[d + 1][st] and v in P and v in U and v in W]
        for sea, wa in (("Oct-May", False), ("Jun-Sep", True)):
            Q = [k for k in K if warm(k[0]) == wa]
            v, st = np.array([k[0] for k in Q]), np.array([k[1] for k in Q])
            g, h = np.stack([k[2] for k in Q]), np.stack([k[3] for k in Q])
            p, u, w = (np.stack([t[int(x)] for x in v]) for t in (P, U, W))
            x = .65 * lgt(g) + .35 * lgt(h)
            se, wk = season(v), np.array([day(int(q)).toordinal() // 7 for q in v])
            for li, (t, nx, lo, c) in LINES.items():
                if c == 3:
                    continue
                live, hi, can = g >= t - E, g >= nx - E, g < nx - E
                new = hi.copy()
                for q in (0, 1):
                    z = can & (st == q)[:, None]
                    new |= z & (x >= np.sort(x[z])[-int((live & ~hi)[st == q].sum())])
                m, txt, _ = judge((live, new), p >= c, u, w, st, se, wk, False, f"B Day {d} {sea} {li}")
                out.append(f"{'info' if d == 3 else 'PASS' if all(m) else 'no'} {''.join('Yn'[not q] for q in m)} {txt}")
    print("\n".join(out))
    (C.OUTPUT / "s283_blend.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def southeast():
    """Section 284: the wider Southeast Slights of 223, unchanged, on the stand-ins of four earlier winters (and our own maps for reference)."""
    from scripts import s225_scorecard as Z
    (P, U, W), A, out = truths(), areas(), []
    F, se = {("SE", 1): 1.25, ("SE", 2): 1.25, ("SE", 3): 1.5}, areas() == 5
    full = lambda T: {k: put(x) for k, x in T.items()}
    PG, UG, WG = full(P), full(U), full(W)
    M = {}
    for d in (1, 2, 3):
        z = np.load(D / f"maps_{d}.npz")
        M.update({(int(v), d): c for v, c, r in zip(z["v"], z["copy"], z["real"]) if not r and not warm(int(v))})
    for lab, O in (("stand-ins, four winters", M), ("our own maps", {(v, d): g for d in (1, 2, 3) for v, g in own(d).items() if not warm(v)})):
        O = {k: g for k, g in O.items() if k[0] in P and k[0] in U and k[0] in W}
        N = {k: wider(g, k[1], k[0], A, F) for k, g in O.items()}
        Z.card(lab, {k: put(g) for k, g in O.items()}, {k: put(g) for k, g in N.items()}, PG, UG, WG, out)
        t = {}
        for (v, d), g in O.items():
            a, b, y, u, w = g[se] >= .15 - E, N[v, d][se] >= .15 - E, P[v][se] >= 2, U[v][se], W[v][se]
            r = t.setdefault((season(v), "Days 1-2" if d < 3 else "Day 3"), np.zeros(13))
            r += [(a & y).sum(), a.sum(), y.sum(), (b & y).sum(), b.sum(), (a & u).sum(), (b & ~a).sum(), (b & ~a & u).sum(), (b & ~a & y).sum(), (a & w).sum(), (b & w).sum(), w.sum(), u.sum()]
        for (s, l), r in sorted(t.items()):
            out.append(f"   {s}-{s + 1 - 2000} {l}: PP Slight+ {r[0] / max(r[1] + r[2] - r[0], 1):.3f} -> {r[3] / max(r[4] + r[2] - r[3], 1):.3f}, boxes {r[1]:.0f} -> {r[4]:.0f} of {r[2]:.0f}; added {r[6]:.0f}: flood {r[7] / max(r[6], 1):.0%} (drawn before {r[5] / max(r[1], 1):.0%}), PP Slight {r[8] / max(r[6], 1):.0%}; warned boxes inside {r[9]:.0f} -> {r[10]:.0f} of {r[11]:.0f}")
        vs = sorted({k[0] for k in O})
        for n, T in (("PP", {v: P[v][se] >= 2 for v in vs}), ("UFVS", {v: U[v][se] for v in vs})):
            act = [v for v in vs if T[v].sum() or any((N[v, d][se] >= .15 - E).any() for d in (1, 2, 3) if (v, d) in N)]
            o = np.array([day(v).toordinal() for v in act])
            up = dn = 0
            for e in np.split(np.array(act), np.flatnonzero(np.diff(o) > 1) + 1):
                q = [sum(((X[v, d][se] >= .15 - E) & T[v]).sum() for v in e for d in (1, 2, 3) if (v, d) in X) / max(sum(((X[v, d][se] >= .15 - E) | T[v]).sum() for v in e for d in (1, 2, 3) if (v, d) in X), 1) for X in (O, N)]
                up, dn = up + (q[1] > q[0] + 1e-9), dn + (q[1] < q[0] - 1e-9)
            out.append(f"   storms in the Southeast against {n}: better {up}, worse {dn}")
    print("\n".join(out))
    (C.OUTPUT / "s284.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    D.mkdir(exist_ok=True)
    globals()[sys.argv[1]](*sys.argv[2:])
