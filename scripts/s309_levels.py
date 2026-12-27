"""Section 309c: what a perfect daily rain forecast could catch, and a second (hatched) level (VALIDATION.md 309c, plan committed first).
    V2A_TAG=2run python -m scripts.s309_levels          -> output/s309c.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s307_coverage as S
from scripts.s306_storms import L, N8, REG, yr
from scripts.s309_catch import run

ix = np.flatnonzero(REG.ravel())
lgt = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
cut = lambda v: {int(v[a]): (a, c) for a, c in zip(*(lambda e: (e[:-1], e[1:]))(np.flatnonzero(np.diff(v, prepend=-1, append=-1))))}


def known_rain(days, P, lag):
    """{day: log-odds of PP Moderate per East box from the observed rain}, each winter from the others."""
    import lightgbm as lgb
    with np.load(S.PR / "st4_cell_daily.npz") as z:
        at, Q = {int(x): j for j, x in enumerate(z["dates"])}, z["q"]
    t1 = np.load(S.PR / "s282" / "table_1.npz")
    T, ti, TX = cut(t1["v"]), t1["i"], t1["X"].astype(np.float32)
    st, la, lo = S.static().reshape(4, -1)[:, ix].T, grid.LAT2D.ravel()[ix], grid.LON2D.ravel()[ix]
    F, Y, G, B = [], [], [], []
    for t in days:
        j = at.get(t)
        if j is None or not 0 <= j + lag < len(Q):
            continue
        r = np.where(L, np.nan_to_num(Q[j + lag].reshape(L.shape).astype(float) / 25.4), 0)
        w = np.maximum(ndi.uniform_filter(L.astype(float), 9, mode="constant"), 1e-6)
        n3 = ndi.maximum_filter(r, 3)
        k = np.flatnonzero(n3.ravel()[ix] >= .5)
        f = [r, n3, ndi.uniform_filter(r, 5, mode="constant"), S.gauss(r)] + [ndi.uniform_filter((r >= q).astype(float), 9, mode="constant") / w for q in (1, 2, 3)]
        x = np.full((L.size, TX.shape[1]), np.nan, np.float32)
        if t in T:
            a, b = T[t]
            x[ti[a:b]] = TX[a:b]
        mo = 2 * np.pi * (t // 100 % 100) / 12
        F.append(np.column_stack([np.stack([g.ravel()[ix][k] for g in f], 1), x[ix][k], st[k], la[k], lo[k], np.full(len(k), np.sin(mo)), np.full(len(k), np.cos(mo))]).astype(np.float32))
        Y.append((P[t] >= 3).ravel()[ix][k])
        G.append(np.full(len(k), t))
        B.append(k)
    X, y, g, b = np.concatenate(F), np.concatenate(Y), np.concatenate(G), np.concatenate(B)
    s, p = np.array([yr(int(t)) for t in np.unique(g)])[np.unique(g, return_inverse=True)[1]], np.zeros(len(y))
    fold = s % 6                                             # six groups of winters
    for q in np.unique(fold):
        o = dict(objective="binary", learning_rate=.08, num_leaves=31, min_data_in_leaf=400, lambda_l2=20, feature_fraction=.6, bagging_fraction=.6, bagging_freq=1, max_bin=63, num_threads=6, verbose=-1, seed=1)
        p[fold == q] = lgb.train(o, lgb.Dataset(X[fold != q], y[fold != q].astype(float)), 200).predict(X[fold == q])
    out = {}
    for t, (a, c) in cut(g).items():
        h = np.full(len(ix), -99.)
        h[b[a:c]] = lgt(p[a:c])
        out[t] = h
    return out


def main():
    from scripts.s253_ne_moderates import full_truth
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s309c.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P, pos = full_truth(), np.full(L.size, -1)
    pos[ix] = np.arange(len(ix))
    K, box = [], []
    for d in (1, 2):
        r, b = np.load(S.PR / "s282" / f"table_{d}.npz"), np.load(S.D / f"boxes_{d}.npz")
        A, B, bi, bp = cut(r["v"]), cut(b["v"]), b["i"], b["p"][1].astype(float)
        for t in sorted(set(A) & set(B)):
            h = np.full(len(ix), -99.)
            h[pos[bi[slice(*B[t])]]] = lgt(bp[slice(*B[t])])
            K.append((t, d)); box.append(h)
    box, at = np.stack(box), {k: j for j, k in enumerate(K)}
    tr, se = np.stack([(P[t] >= 3).ravel()[ix] for t, _ in K]), np.array([yr(t) for t, _ in K])
    # which Stage IV day belongs to a PP day: the shift at which rain and PP Moderates agree best
    with np.load(S.PR / "st4_cell_daily.npz") as z:
        sa, Q = {int(x): j for j, x in enumerate(z["dates"])}, z["q"]
    md = [t for (t, d), m in zip(K, tr) if d == 1 and m.sum() >= 10 and t in sa]
    mean = {l: np.nanmean([np.nanmean(Q[min(sa[t] + l, len(Q) - 1)][ix][(P[t] >= 3).ravel()[ix]]) for t in md]) / 25.4 for l in (-1, 0, 1)}
    lag = max(mean, key=mean.get)
    say("observed rain in the PP Moderate boxes by shift of the day: " + ", ".join(f"{l:+d}: {v:.2f} in" for l, v in mean.items()) + f" -> {lag:+d}")
    kn = known_rain(sorted({t for t, _ in K}), P, lag)
    known = np.stack([kn.get(t, np.full(len(ix), -99.)) for t, _ in K])
    has = np.array([t in kn for t, _ in K])
    _, B, W = run("rain 1.25 in (307)")
    s307 = np.full_like(box, -99.)
    for k, st in W.items():
        if k in at:
            for r, x in st:
                q = pos[x]
                q = q[q >= 0]
                s307[at[k], q] = np.maximum(s307[at[k], q], lgt(B[r, 4]) + np.where(box[at[k], q] > -90, box[at[k], q], -99))
    ar = []
    for m in tr:
        g = np.zeros(L.size, bool)
        g[ix] = m
        g = g.reshape(L.shape)
        lab, n = ndi.label(ndi.binary_dilation(g, N8), N8)
        ar.append([ndi.binary_dilation((lab == h) & g, N8).ravel()[ix] for h in range(1, n + 1) if ((lab == h) & g).sum() >= 10])
    def draw(x, j, sz, skip=None):
        v = x[j].copy()
        if skip is not None:
            v[skip] = -999
        m = np.zeros(v.size, bool)
        m[np.argsort(-v.ravel(), kind="stable")[:sz]] = True
        return m.reshape(v.shape)
    def read(m, j):
        c, na, ok = [], 0, 0
        for k, r in enumerate(j):
            c += [(q & m[k]).any() for q in ar[r]]
            if m[k].any():
                g, w = np.zeros(L.size, bool), np.zeros(L.size, bool)
                g[ix], w[ix] = m[k], tr[r]
                l2, u = ndi.label(g.reshape(L.shape), N8)
                for h in range(1, u + 1):
                    z = l2 == h
                    if z.sum() >= 3:
                        na, ok = na + 1, ok + (ndi.binary_dilation(z, N8).ravel() & w).any()
        return np.mean(c), (m & tr[j]).sum() / max(m.sum(), 1), na, ok / max(na, 1)
    for nm, e in (("to 2019", se <= 2019), ("since 2021", se > 2019)):
        j = np.flatnonzero(e & has)
        say(f"\n{nm}: {len(j)} maps with Stage IV ({(e & ~has).sum()} without), {sum(len(ar[r]) for r in j)} PP Moderate areas")
        for f, lb in ((9100 / tr[se > 2019].sum(), "size of 307"), (1, "size of PP")):
            for n, x in (("307 forecast", s307), ("box forecast", box), ("known rain", known)):
                c, b, na, ok = read(draw(x, j, int(f * tr[j].sum())), j)
                say(f"    {lb}: {n:13s} caught {c:.0%}, boxes right {b:.0%}, areas drawn {na}, right {ok:.0%}")
        j = np.flatnonzero(e)
        sz = int(9100 / tr[se > 2019].sum() * tr[j].sum())
        sol = draw(s307, j, sz)
        w = len(np.unique(se[j])) * 2
        for mult in (.5, 1):
            ha = draw(box, j, int(sz * mult), sol)
            c0, b0, n0, r0 = read(sol, j)
            c1, *_ = read(sol | ha, j)
            _, b2, n2, r2 = read(ha, j)
            nw = ha & ~np.stack([ndi.binary_dilation(np.isin(np.arange(L.size), ix[m]).reshape(L.shape), N8, 2).ravel()[ix] if m.any() else m for m in sol])
            _, b3, n3, r3 = read(nw, j)
            say(f"    two levels, hatched x{mult}: solid caught {c0:.0%} ({n0} areas, {r0:.0%} right); solid or hatched {c1:.0%}; hatched {n2} areas, {r2:.0%} right; away from the solid ones {n3} areas ({n3 / w:.0f} a winter and day), {r3:.0%} right")


if __name__ == "__main__":
    main()
