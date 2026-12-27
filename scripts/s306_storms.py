"""Section 306: what separates East cool-season storms that verified as a PP Moderate from those that did not (VALIDATION.md 306, plan committed first).
    V2A_TAG=2run python -m scripts.s306_storms          -> output/s306.txt, data/processed/s306/storms.npz"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s251_west_coast import INGR, RAIN, TR

L, N8 = grid.land_mask(), np.ones((3, 3))
REG = L & (grid.LON2D > -95)
D = C.PROCESSED / "s306"
F = RAIN + INGR
NAMES = F + ["size", "lat", "lon", "month_sin", "month_cos"]
RAINY, SIZE = 1.25, 15
yr = lambda v: v // 10000 - (v // 100 % 100 < 9)


def storms(d, P, last=99999999):
    """Rows (valid, boxes, PP Moderate boxes in or next to it, observed rain, inputs) of the storms of lead d."""
    z = np.load(C.PROCESSED / "s282" / f"table_{d}.npz")
    v, i, X = z["v"], z["i"], z["X"].astype(float)
    with np.load(C.PROCESSED / "st4_cell_daily.npz") as s:
        k = {a: s[a] for a in s.files}
    obs = obs_lookup(k)
    e, out = np.flatnonzero(np.diff(v, prepend=-1, append=-1)), []
    for a, b in zip(e[:-1], e[1:]):
        t = int(v[a])
        g = np.full((L.size, X.shape[1]), np.nan)
        g[i[a:b]] = X[a:b]
        m = REG & (np.nan_to_num(g[:, 0]).reshape(L.shape) >= RAINY)
        lab, n = ndi.label(m, N8)
        for j in range(1, n + 1):
            q = lab == j
            if q.sum() < SIZE:
                continue
            f = q.ravel()
            top = f & (g[:, 0] >= np.nanmedian(g[f, 0]))
            x = np.nanmedian(g[top], 0) if top.any() else np.full(X.shape[1], np.nan)
            near = ndi.binary_dilation(q, N8) & L
            pp = int((P[t][near] >= 3).sum()) if t in P else -1
            o = obs(t)
            out.append((t, d, int(q.sum()), pp, np.nan if o is None else float(np.nanmedian(o.ravel()[top])), *x, np.log(q.sum()), grid.LAT2D[q].mean(), grid.LON2D[q].mean(),
                        np.sin(2 * np.pi * (t // 100 % 100) / 12), np.cos(2 * np.pi * (t // 100 % 100) / 12)))
    return out


def obs_lookup(k):
    day = next(a for a in k if k[a].ndim == 1 and k[a].size > 1000 and k[a].dtype.kind in "iu")
    val = next(a for a in k if k[a].ndim >= 2 and k[a].shape[0] == k[day].size)
    at, V = {int(x): j for j, x in enumerate(k[day])}, k[val]
    def f(t):
        if t not in at:
            return None
        g = V[at[t]].astype(float)
        if g.ndim == 1 and g.size == L.sum():
            o = np.full(L.shape, np.nan)
            o[L] = g
            g = o
        return g.reshape(L.shape)
    return f


def auc(y, s):
    k = np.isfinite(s)
    y, s = y[k], s[k]
    if y.sum() < 3 or (~y).sum() < 3:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(s)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def design(A):
    Z = [TR.get(n, lambda x: x)(A[:, 5 + j]) for j, n in enumerate(F)] + [A[:, 5 + len(F) + j] for j in range(5)]
    Z = np.column_stack(Z)
    med = np.nanmedian(Z, 0)
    return np.where(np.isfinite(Z), Z, med)


def loso(Z, y, s, C_=.1):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    p = np.full(len(y), np.nan)
    for t in np.unique(s):
        a, b = s != t, s == t
        q = StandardScaler().fit(Z[a])
        p[b] = LogisticRegression(C=C_, max_iter=2000).fit(q.transform(Z[a]), y[a]).decision_function(q.transform(Z[b]))
    return p


def main():
    from scripts.s253_ne_moderates import full_truth
    D.mkdir(exist_ok=True)
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s306.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P = full_truth()
    A = np.array(storms(1, P) + storms(2, P), float)
    np.savez_compressed(D / "storms.npz", A=A, names=np.array(["valid", "lead", "boxes", "pp", "obs"] + NAMES))
    A = A[A[:, 3] >= 0]
    s = np.array([yr(int(v)) for v in A[:, 0]])
    Z, old = design(A), s <= 2019
    for d in (1, 2):
        k = A[:, 1] == d
        say(f"Day {d}: {k.sum()} storms on {len(np.unique(A[k, 0]))} days, winters {s.min()}-{s.max()}; PP Moderate boxes 5+ {np.mean(A[k, 3] >= 5):.0%}, 10+ {np.mean(A[k, 3] >= 10):.0%}, 20+ {np.mean(A[k, 3] >= 20):.0%}")
        for nm, lo, hi in (("1.25-1.75", 0, 1.75), ("1.75-2.25", 1.75, 2.25), ("2.25-3", 2.25, 3), ("3+", 3, 99)):
            q = k & (A[:, 5] >= lo) & (A[:, 5] < hi)
            say(f"    rain in the wetter half {nm} in: {q.sum()} storms, verified {np.mean(A[q, 3] >= 10):.0%}")
    y = A[:, 3] >= 10
    say("\nAUC by input, storms of Days 1 and 2 (winters 2007-2019 | 2020-2026)")
    R = []
    for j, n in enumerate(NAMES):
        x = Z[:, j]
        R.append((n, auc(y[old], x[old]), auc(y[~old], x[~old])))
    for n, a, b in sorted(R, key=lambda r: -abs(r[1] - .5)):
        say(f"    {n:10s} {a:.2f} | {b:.2f}{'   useful' if (a >= .6 and b >= .6) or (a <= .4 and b <= .4) else ''}")
    say(f"    rain known {auc(y[old], A[old, 4]):.2f} | {auc(y[~old], A[~old, 4]):.2f}")
    m, r = loso(Z, y, s), Z[:, 0]
    a, b = auc(y, m), auc(y, r)
    w, rng, bt = np.unique(s), np.random.default_rng(0), []
    for _ in range(1000):
        t = np.concatenate([np.flatnonzero(s == q) for q in rng.choice(w, len(w))])
        bt.append(auc(y[t], m[t]) - auc(y[t], r[t]))
    say(f"\nall inputs, each winter predicted by the others: AUC {a:.3f}, rain alone {b:.3f}, difference {a - b:+.3f}, better in {np.mean(np.array(bt) > 0):.0%} of resampled winters; rain known {auc(y, A[:, 4]):.3f}")
    say(f"    winters 2020-2026 alone: {auc(y[~old], m[~old]):.3f} against {auc(y[~old], r[~old]):.3f}")
    p = 1 / (1 + np.exp(-m))
    for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .7), (.7, 1.01)):
        q = (p >= lo) & (p < hi)
        say(f"    chance {lo:.0%}-{min(hi, 1):.0%}: {q.sum()} storms, verified {np.mean(y[q]) if q.any() else 0:.0%}")


if __name__ == "__main__":
    main()
