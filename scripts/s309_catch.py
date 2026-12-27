"""Section 309 part B: catch more East cool-season PP Moderates at the same share right (VALIDATION.md 309, plan committed first).
    V2A_TAG=2run python -m scripts.s309_catch          -> output/s309.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s307_coverage as S
from scripts.s306_storms import L, N8, RAINY, REG, yr

ARMS = {"rain 1.25 in (307)": lambda m, g: m >= RAINY, "coverage .07": lambda m, g: g >= .07, "coverage .10": lambda m, g: g >= .10, "coverage .14": lambda m, g: g >= .14,
        "rain or coverage .10": lambda m, g: (m >= RAINY) | (g >= .10)}


def run(n):
    """Storms of one definition: (rows with valid, lead, winter, right, chance by one model, chance by two models; {(valid, lead): boxes of each storm})."""
    from sklearn.linear_model import LogisticRegression
    A, N, W = S.storm_table(ARMS[n])
    c = lambda x: A[:, N.index(x)]
    s, y = c("season"), c("pp3") >= 10
    fe = [x for x in N if x not in ("valid", "lead", "season", "pp3", "pp2", "dens", "n40")]
    X, al = A[:, [N.index(x) for x in fe]], np.ones(len(A), bool)
    one, wet = S.fit_predict(X, c("dens"), s, "value", "trees", al), c("cape") >= S.TR.get("cape", lambda v: v)(np.array([250.]))[0]
    two = np.where(wet, S.fit_predict(X, c("dens"), s, "value", "trees", wet), S.fit_predict(X, c("dens"), s, "value", "trees", ~wet))
    def chance(r):
        p = np.full(len(r), np.nan)
        for t in np.unique(s):
            p[s == t] = LogisticRegression(C=1e3).fit(r[s != t, None], y[s != t]).predict_proba(r[s == t, None])[:, 1]
        return p
    return n, np.column_stack([c("valid"), c("lead"), s, y, chance(one), chance(two), np.exp(c("size"))]), W


def main():
    from concurrent.futures import ProcessPoolExecutor
    from scripts.s253_ne_moderates import full_truth
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s309.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P, a = full_truth(), np.load(S.D / "areas.npy")
    keys = sorted({(int(t), int(d)) for t, d, k in zip(a[:, 0], a[:, 1], a[:, 13]) if k})
    AR = []
    for t, d in keys:
        w = (P[t] >= 3) & REG
        lab, n = ndi.label(ndi.binary_dilation(w, N8), N8)
        AR += [(t, d, np.flatnonzero(ndi.binary_dilation((lab == j) & w, N8))) for j in range(1, n + 1) if ((lab == j) & w).sum() >= 10]
    se = np.array([yr(t) for t, _, _ in AR])
    R = {}
    with ProcessPoolExecutor(5) as ex:
        for n, B, W in ex.map(run, ARMS):
            for m, j in (("one model", 4), ("two models", 5)):
                hit = np.zeros(len(AR))          # highest chance of a storm at or next to each PP area
                for q, (t, d, z) in enumerate(AR):
                    for r, x in W.get((t, d), []):
                        if B[r, j] > hit[q] and np.isin(z, x, assume_unique=True).any():
                            hit[q] = B[r, j]
                R[f"{n}, {m}"] = (B[:, 2], B[:, 3] > 0, B[:, j], hit, B[:, 6])
    base = "rain 1.25 in (307), one model"
    old = {True: "to 2019", False: "since 2021"}
    def at_share(n, o, goal):
        """Lowest line at which the share right is at least `goal` (20 storms or more)."""
        s, y, p, *_ = R[n]
        k = (s <= 2019) == o
        q = np.argsort(-p[k])
        r = np.cumsum(y[k][q]) / np.arange(1, k.sum() + 1)
        f = np.flatnonzero((r >= goal) & (np.arange(1, k.sum() + 1) >= 20))
        return p[k][q][f[-1]] if len(f) else 1.1
    T = {}
    for goal_line in (.40, .30):
        say(f"\nat the share right of 307 at {goal_line:.0%}")
        for o in (True, False):
            s, y, p, h, z = R[base]
            k = ((s <= 2019) == o) & (p >= goal_line)
            goal = y[k].mean()
            say(f"  {old[o]}: share right {goal:.0%}")
            for n in R:
                l = goal_line if n == base else at_share(n, o, goal)
                s, y, p, h, z = R[n]
                k, e = ((s <= 2019) == o) & (p >= l), (se <= 2019) == o
                T[n, goal_line, o] = (l, (h[e] >= l).mean())
                say(f"    {n:34s} line {l:.2f}: {k.sum():4d} storms, right {y[k].mean() if k.any() else 0:.0%}, boxes {z[k].sum():6.0f}, PP Moderates caught {(h[e] >= l).mean():.1%}")
    best = max(R, key=lambda n: T[n, .40, True][1])
    w, e, rng, b = np.unique(se[se > 2019]), se > 2019, np.random.default_rng(0), []
    x, x0 = R[best][3] >= T[best, .40, False][0], R[base][3] >= .40
    for _ in range(4000):
        t = np.concatenate([np.flatnonzero(e & (se == q)) for q in rng.choice(w, len(w))])
        b.append(x[t].mean() - x0[t].mean())
    say(f"\nchosen on the winters to 2019: {best}; since 2021 {x[e].mean():.1%} against {x0[e].mean():.1%}, more in {np.mean(np.array(b) > 0):.0%} of resampled winters")
    l = T[best, .40, True][0]
    s, y, p, h, z = R[best]
    k = (s > 2019) & (p >= l)
    say(f"the same with the line set on the winters to 2019 ({l:.2f}): right {y[k].mean():.0%} of {k.sum()} storms, caught {(h[e] >= l).mean():.1%}")
    say("\nchosen one, by line (since 2021): " + "; ".join(f"{q:.0%}+: {((s > 2019) & (p >= q)).sum()} storms, {y[(s > 2019) & (p >= q)].mean():.0%} right, caught {(h[e] >= q).mean():.0%}" for q in (.15, .2, .25, .3, .4, .5)))
    np.savez_compressed(S.D / "s309.npz", **{f"{n}|{j}": np.asarray(v) for n, r in R.items() for j, v in enumerate(r)})


def fair():
    """309b: every arm with the same number of boxes."""
    from concurrent.futures import ProcessPoolExecutor
    from scripts.s253_ne_moderates import full_truth
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s309b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    lgt = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    P, ix = full_truth(), np.flatnonzero(REG.ravel())
    pos = np.full(L.size, -1)
    pos[ix] = np.arange(len(ix))
    K, rain, box = [], [], []
    for d in (1, 2):
        r, b = np.load(S.PR / "s282" / f"table_{d}.npz"), np.load(S.D / f"boxes_{d}.npz")
        rv, ri, rx, bv, bi, bp = r["v"], r["i"], r["X"][:, 0].astype(float), b["v"], b["i"], b["p"][1].astype(float)
        cut = lambda v: {int(v[a]): (a, c) for a, c in zip(*(lambda e: (e[:-1], e[1:]))(np.flatnonzero(np.diff(v, prepend=-1, append=-1))))}
        A, B = cut(rv), cut(bv)
        for t in sorted(set(A) & set(B)):
            g, h = np.full(len(ix), -99.), np.full(len(ix), -99.)
            (a, c), (e, f) = A[t], B[t]
            q = pos[ri[a:c]] >= 0
            g[pos[ri[a:c]][q]] = np.nan_to_num(rx[a:c][q])
            h[pos[bi[e:f]]] = lgt(bp[e:f])
            K.append((t, d)); rain.append(g); box.append(h)
    rain, box, at = np.stack(rain), np.stack(box), {k: j for j, k in enumerate(K)}
    tr = np.stack([(P[t] >= 3).ravel()[ix] for t, _ in K])
    se = np.array([yr(t) for t, _ in K])
    X = {"rain": rain, "box": box}
    with ProcessPoolExecutor(3) as ex:
        for (n, B, W), (nm, j) in zip(ex.map(run, ["rain 1.25 in (307)", "coverage .07", "coverage .14"]), (("307", 4), ("new", 5), (".14", 5))):
            g = np.full_like(box, -99.)
            for k, st in W.items():
                if k in at:
                    for r, x in st:
                        q = pos[x]
                        q = q[q >= 0]
                        g[at[k], q] = np.maximum(g[at[k], q], lgt(B[r, j]) + np.where(box[at[k], q] > -90, box[at[k], q], -99))
            X[nm] = g
    ar = []
    for (t, d), m in zip(K, tr):
        g = np.zeros(L.size, bool)
        g[ix] = m
        lab, n = ndi.label(ndi.binary_dilation(g.reshape(L.shape), N8), N8)
        ar.append([q for h in range(1, n + 1) if (lab == h).any() and ((lab == h).ravel() & g).sum() >= 10 for q in [ndi.binary_dilation((lab == h) & g.reshape(L.shape), N8).ravel()[ix]]])
    B = {}
    for o, nm in ((se <= 2019, "to 2019"), (se > 2019, "since 2021")):
        j = np.flatnonzero(o)
        for sz, lab_ in ((int(9100 * (tr[j].sum() / tr[se > 2019].sum())), "size of 307"), (int(tr[j].sum()), "size of PP")):
            say(f"\n{nm}, {lab_}: {sz} boxes; {sum(len(ar[r]) for r in j)} PP Moderate areas")
            for n, x in X.items():
                m = np.zeros(x[j].size, bool)
                m[np.argsort(-x[j].ravel(), kind="stable")[:sz]] = True
                m = m.reshape(len(j), -1)
                c = [np.array([(q & m[k]).any() for q in ar[r]]) for k, r in enumerate(j)]
                na = ok = 0
                for k, r in enumerate(j):
                    if m[k].any():
                        g, w = np.zeros(L.size, bool), np.zeros(L.size, bool)
                        g[ix], w[ix] = m[k], tr[r]
                        l2, u = ndi.label(g.reshape(L.shape), N8)
                        for h in range(1, u + 1):
                            z = l2 == h
                            if z.sum() >= 3:
                                na, ok = na + 1, ok + (ndi.binary_dilation(z, N8).ravel() & w).any()
                B[n, nm, lab_] = (j, c)
                say(f"    {n:5s} caught {np.concatenate([q for q in c if len(q)]).mean():.1%}, boxes right {(m & tr[j]).sum() / sz:.1%}, areas drawn {na}, right {ok / max(na, 1):.0%}, maps with a Moderate {m.any(1).sum()} ({m.any(1).sum() / len(np.unique(se[j])) / 2:.0f} a winter and day)")
    for lab_ in ("size of 307", "size of PP"):
        (j, a), (_, b), rng, v = B["new", "since 2021", lab_], B["307", "since 2021", lab_], np.random.default_rng(0), []
        A_, B_ = np.array([q.sum() for q in a]), np.array([q.sum() for q in b])
        w = np.unique(se[j])
        for _ in range(4000):
            t = np.concatenate([np.flatnonzero(se[j] == q) for q in rng.choice(w, len(w))])
            v.append(A_[t].sum() - B_[t].sum())
        say(f"\nsince 2021, {lab_}: new catches more than 307 in {np.mean(np.array(v) > 0):.0%} of resampled winters")


if __name__ == "__main__":
    import sys
    fair() if "fair" in sys.argv else main()
