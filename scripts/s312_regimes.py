"""Section 312: regimes instead of areas for the East cool season (VALIDATION.md 312, plan committed first).
    V2A_TAG=2run python -m scripts.s312_regimes why      -> output/s312a.txt   place or kind of storm, with the rain known
    V2A_TAG=2run python -m scripts.s312_regimes lines    -> output/s312b.txt   Moderates with models / lines by regime"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s307_coverage as S
from scripts.s306_storms import F, L, N8, REG, yr
from scripts.s309_between import big
from scripts.s309_levels import cut, ix, lgt

UNSTABLE = 250.0
AREA = np.full(L.shape, 2)                                        # 0 Northeast (as 311, with Virginia north of 36.5N), 1 Southeast, 2 rest
AREA[(grid.LAT2D >= 36.5) & (grid.LON2D >= -80.5)] = 0
AREA[(AREA == 2) & (grid.LAT2D < 36.5) & (grid.LON2D >= -91.5)] = 1
PRM = dict(objective="binary", learning_rate=.07, num_leaves=15, lambda_l2=50, feature_fraction=.6, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=2, verbose=-1, seed=1)
grp = lambda s: np.searchsorted(np.unique(s), s) % 6              # six groups of winters


def fit(a):
    """Predictions for one group of winters from the others: trees, plus a logistic model where asked."""
    X, y, g, t, logit, leaf, n = a
    import lightgbm as lgb
    tr, te = g != t, g == t
    r = lgb.train(PRM | dict(min_data_in_leaf=leaf), lgb.Dataset(X[tr], y[tr].astype(float)), n).predict(X[te], raw_score=True)
    if logit:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        Z = np.where(np.isfinite(X), X, np.nanmedian(X, 0))
        q = StandardScaler().fit(Z[tr])
        r = (r + LogisticRegression(C=.01, max_iter=200, tol=1e-3).fit(q.transform(Z[tr]), y[tr]).decision_function(q.transform(Z[te]))) / 2
    return np.flatnonzero(te), r


def cross(jobs, workers):
    """{name: predictions} for {name: (X, y, groups, logit, leaf, rounds)}."""
    o = {n: np.zeros(len(j[1])) for n, j in jobs.items()}
    with ProcessPoolExecutor(workers) as ex:
        f = [(n, ex.submit(fit, (X, y, g, t, l, k, r))) for n, (X, y, g, l, k, r) in jobs.items() for t in range(6)]
        for n, q in f:
            i, p = q.result()
            o[n][i] = p
    return o


def saying(name):
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / name).write_text("\n".join(out) + "\n", encoding="utf-8")
    return say


def why():
    from scripts.s253_ne_moderates import full_truth
    say = saying("s312a.txt")
    P = full_truth()
    r, t1 = np.load(S.D / "rows_1.npz"), np.load(S.PR / "s282" / "table_1.npz")
    I = np.load(S.D / "impacts.npz")
    im = dict(zip(I["v"].tolist(), I["I"]))
    T, ti, TX = cut(t1["v"]), t1["i"], t1["X"].astype(np.float32)
    with np.load(S.PR / "st4_cell_daily.npz") as z:
        at, Q = {int(x): j for j, x in enumerate(z["dates"])}, z["q"]
    days = [t for t in cut(r["v"]) if t in at and t in im and t in P and t in T]
    j = {n: F.index(n) for n in ("cape", "pwat", "ivt", "llj", "mflux", "speed", "extent", "wet30")}
    R = []
    for t in days:
        o = np.where(L, np.nan_to_num(Q[at[t]].reshape(L.shape).astype(float) / 25.4), 0)
        k = np.flatnonzero((o >= 1).ravel() & REG.ravel())
        if not len(k):
            continue
        g = np.full((L.size, TX.shape[1]), np.nan, np.float32)
        a, b = T[t]
        g[ti[a:b]] = TX[a:b]
        sm = [o, ndi.maximum_filter(o, 3), ndi.uniform_filter(o, 5, mode="constant"), S.gauss(o)]
        wide = ndi.uniform_filter((o >= 1).astype(float), 13, mode="constant") * 169
        R.append(np.column_stack([np.full(len(k), t), np.full(len(k), yr(t)), k, *(x.ravel()[k] for x in sm), wide.ravel()[k], g[k][:, list(j.values())], im[t].ravel()[k], (P[t] >= 3).ravel()[k], np.full(len(k), t // 100 % 100)]))
    R = np.concatenate(R)
    s, k, rain, wide, reg = R[:, 1].astype(int), R[:, 2].astype(int), R[:, 3:7], R[:, 7:8], R[:, 8:16]
    y, m, mon = R[:, 16] > 0, R[:, 17] > 0, R[:, 18]
    la, lo, ar = grid.LAT2D.ravel()[k], grid.LON2D.ravel()[k], AREA.ravel()[k]
    base = np.column_stack([rain, reg[:, 7], np.sin(2 * np.pi * mon / 12), np.cos(2 * np.pi * mon / 12)])
    area, regime = np.column_stack([ar == 0, ar == 1, la, lo]), np.column_stack([reg[:, :7], wide])
    G = {"rain": base, "rain + area": np.column_stack([base, area]), "rain + regime": np.column_stack([base, regime]), "rain + both": np.column_stack([base, area, regime])}
    say(f"{len(y)} East boxes with 1 in or more, {len(np.unique(R[:, 0]))} days, {len(np.unique(s))} winters; impact in {y.mean():.1%}, PP Moderate in {m.mean():.1%}")
    # winters differ in how they were recorded (older PP file, reports), so each year group is fitted on its own era as well
    p = cross({(n, w): (X.astype(np.float32), v, grp(s), False, 400, 150) for n, X in G.items() for w, v in (("impact", y), ("PP Moderate", m))}, 5)
    for w, v in (("impact", y), ("PP Moderate", m)):
        ll = {n: np.where(v, np.logaddexp(0, -p[n, w]), np.logaddexp(0, p[n, w])) for n in G}
        ws = np.unique(s)
        B = np.random.default_rng(0).integers(0, len(ws), (4000, len(ws)))
        sums = {n: np.array([ll[n][s == q].sum() for q in ws]) for n in G}
        say(f"\n{w}: " + "; ".join(f"{n} AUC {S.auc(v, p[n, w]):.3f}, log-loss {-(1 - ll[n].mean() / ll['rain'].mean()) + 0:+.1%}" for n in G))
        say(f"    regime better than area in {np.mean(sums['rain + regime'][B].sum(1) < sums['rain + area'][B].sum(1)):.0%} of resampled winters; area still adds on top of the regime in {np.mean(sums['rain + both'][B].sum(1) < sums['rain + regime'][B].sum(1)):.0%}")
        for n, e in (("to 2019", s <= 2019), ("since 2021", s > 2019)):
            say(f"    {n}: AUC " + ", ".join(f"{q} {S.auc(v[e], p[q, w][e]):.3f}" for q in G))
    c = reg[:, 0]
    for e, n in ((s <= 2019, "to 2019"), (s > 2019, "since 2021")):
        say(f"\nshare of boxes with an impact / in a PP Moderate, {n} (boxes)")
        for lo_, hi in ((1, 2), (2, 3), (3, 5), (5, 99)):
            say(f"    {lo_}-{hi if hi < 99 else ''} in: " + "; ".join(f"{a} {q}: " + (f"{y[u].mean():.0%} / {m[u].mean():.0%} ({u.sum()})" if u.sum() >= 30 else f"too few ({u.sum()})")
                for a, x in (("Northeast", ar == 0), ("Southeast", ar == 1), ("rest", ar == 2)) for q, z in (("stable", c < UNSTABLE), ("unstable", c >= UNSTABLE)) for u in [e & x & z & (rain[:, 0] >= lo_) & (rain[:, 0] < hi)]))


def fits():
    """Box chances of the one model and of the two regime models, from data/processed/s307/s312.npz when it is there."""
    if (S.D / "s312.npz").exists():
        z = np.load(S.D / "s312.npz")
        return [tuple(map(int, k)) for k in z["K"]], z["one"].astype(float), z["two"].astype(float), z["un"]
    pos = np.full(L.size, -1)
    pos[ix] = np.arange(len(ix))
    K, one, two, cape = [], [], [], []
    for d in (1, 2):
        r, t = np.load(S.D / f"rows_{d}.npz"), np.load(S.PR / "s282" / f"table_{d}.npz")
        v, i, Z, m, s = (r[n] for n in ("v", "i", "Z", "m", "s"))
        Z = np.column_stack([Z, S.habit(i, r["wet"], r["y"], s, 2099 if 2099 in S.SEAS else S.SEAS[-1])]).astype(np.float32)
        q = {a: b for a, b in cut(t["v"]).items()}
        c = np.full(len(v), np.nan, np.float32)
        ti, tc = t["i"], t["X"][:, F.index("cape")]
        for n, (a, b) in cut(v).items():
            g = np.full(L.size, np.nan, np.float32)
            x, y_ = q[n]
            g[ti[x:y_]] = tc[x:y_]
            c[a:b] = g[i[a:b]]
        u, g = np.nan_to_num(c) >= UNSTABLE, grp(s)
        p = cross({"one": (Z, m, g, True, 1500, 120), "u": (Z[u], m[u], g[u], True, 800, 120), "s": (Z[~u], m[~u], g[~u], True, 800, 120)}, 4)
        w = np.zeros(len(v))
        w[u], w[~u] = p["u"], p["s"]
        for n, (a, b) in cut(v).items():
            o = [np.full(len(ix), -99.) for _ in range(3)]
            for x, y_ in zip(o, (p["one"], w, np.nan_to_num(c))):
                x[pos[i[a:b]]] = y_[a:b]
            K.append((n, d)); one.append(o[0]); two.append(o[1]); cape.append(o[2])
        print("Day", d, "fitted", len(v), "rows, unstable", f"{u.mean():.0%}", flush=True)
    one, two, un = np.stack(one), np.stack(two), np.stack(cape) >= UNSTABLE
    np.savez_compressed(S.D / "s312.npz", K=np.array(K), one=one.astype(np.float32), two=two.astype(np.float32), un=un)
    return K, one, two, un


def lines():
    from scripts.s253_ne_moderates import full_truth
    say = saying("s312b.txt")
    P = {t: (g >= 3) & REG for t, g in full_truth().items()}
    K, one, two, un = fits()
    se, ar = np.array([yr(t) for t, _ in K]), AREA.ravel()[ix]
    def put(m):
        g = np.zeros(L.size, bool)
        g[ix] = m
        return g.reshape(L.shape)
    PA = [big(P[t]) for t, _ in K]
    PD = [ndi.binary_dilation(P[t], N8) for t, _ in K]
    # class of a PP area: more than half of its boxes unstable; its region by its boxes
    cu = [[bool(put(un[j])[q].mean() > .5) for q in a] for j, a in enumerate(PA)]
    ca = [[int(np.bincount(AREA[q]).argmax()) for q in a] for a in PA]
    old, new = np.flatnonzero(se <= 2019), np.flatnonzero(se > 2019)
    def grade(M, js):
        R = []
        for j in js:
            g = M[j]
            a = big(g) if g.any() else []
            u = np.any(a, 0) if a else np.zeros_like(g)
            d = ndi.binary_dilation(u, N8) if a else u
            c = np.array([(q & d).any() for q in PA[j]], bool)
            w = np.array(cu[j], bool)
            R.append([len(a), sum((q & PD[j]).any() for q in a), u.sum(), (u & P[K[j][0]]).sum(), len(c), c.sum(), w.sum(), (c & w).sum() if len(c) else 0])
        return np.array(R, float)
    def line(x, ok, js, goal):
        lo, hi = np.quantile(x[js][x[js] > -90], [.70, .9999])
        for _ in range(11):
            l = (lo + hi) / 2
            n = sum(len(big(g)) for j in js for g in [put((x[j] >= l) & ok(j))] if g.sum() >= 10)
            lo, hi = (l, hi) if n > goal else (lo, l)
        return l
    n_ = lambda js, c, k: sum(sum(q == k for q in c[j]) for j in js)
    every, reg = [lambda j: True], [lambda j: un[j], lambda j: ~un[j]]
    zone = [lambda j, k=k: ar == k for k in range(3)]
    A = {"1 one model, one line": (one, every, None), "2 regime models, one line": (two, every, None), "3 regime models and lines": (two, reg, (cu, (True, False))),
         "4 one model, line per area": (one, zone, (ca, (0, 1, 2))), "5 one model, line per regime": (one, reg, (cu, (True, False)))}
    G, sc = {}, {}
    for e, js in (("to 2019", old), ("since 2021", new)):
        tot = sum(len(PA[j]) for j in js)
        say(f"\n{e}: {len(js)} maps, {tot} PP areas ({n_(js, cu, True)} unstable); by area Northeast {n_(js, ca, 0)}, Southeast {n_(js, ca, 1)}, rest {n_(js, ca, 2)}; goal {.75 * tot:.0f} drawn")
        for n, (x, oks, sh) in A.items():
            share = [1.] if sh is None else [n_(old, sh[0], k) / sum(len(PA[j]) for j in old) for k in sh[1]]      # shares always from the winters to 2019
            # areas of two regimes that touch count once, so the shares are raised together until the finished maps have the goal number
            f0, f1 = 1., 1. if sh is None else 2.2
            for _ in range(1 if sh is None else 6):
                f = (f0 + f1) / 2
                ls = [line(x, ok, js, .75 * tot * q * f) for ok, q in zip(oks, share)]
                M = {j: put(np.any([(x[j] >= l) & ok(j) for l, ok in zip(ls, oks)], 0)) for j in js}
                g = G[n, e] = grade(M, js)
                if abs(g[:, 0].sum() - .75 * tot) <= .01 * tot:
                    break
                f0, f1 = (f, f1) if g[:, 0].sum() < .75 * tot else (f0, f)
            r = g.sum(0)
            sc[n, e] = r[1] / max(r[0], 1) + r[5] / r[4]
            say(f"    {n:29s} {r[0]:.0f} areas, {r[1] / max(r[0], 1):.0%} right; boxes {r[2]:.0f}, {r[3] / max(r[2], 1):.0%} right; caught {r[5]:.0f} ({r[5] / r[4]:.1%}): unstable {r[7]:.0f} of {r[6]:.0f}, stable {r[5] - r[7]:.0f} of {r[4] - r[6]:.0f}")
    best = max(list(A)[1:], key=lambda n: sc[n, "to 2019"])
    ws, rng, v = np.unique(se[new]), np.random.default_rng(0), []
    a, b = G[best, "since 2021"][:, 5], G["1 one model, one line", "since 2021"][:, 5]
    for _ in range(4000):
        t = np.concatenate([np.flatnonzero(se[new] == q) for q in rng.choice(ws, len(ws))])
        v.append(a[t].sum() - b[t].sum())
    say(f"\nchosen on the winters to 2019 among 2-5: {best}; since 2021 it catches {a.sum():.0f} against {b.sum():.0f}, more in {np.mean(np.array(v) > 0):.0%} of resampled winters")


if __name__ == "__main__":
    {"why": why, "lines": lines}[sys.argv[1]]()
