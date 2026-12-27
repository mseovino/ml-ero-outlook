"""Section 302, fourth round: PP as a category check on whole areas (plan in VALIDATION.md first). Reads saved files only.
    V2A_TAG=2run python -m scripts.s302d_category_check          -> output/s302d.txt"""
import pickle

from scripts.s302_moderate_model import *                      # noqa: F401,F403
from scripts.s302c_more_storms import ORD
from scripts.s301_trust import groups
from scripts.s283_five_years import areas as region_of

REG = np.full(L.shape, -1)
REG[L] = region_of()
RN = ["PNW", "Pacific", "West", "Plains", "Midwest", "Southeast", "Northeast"]


def grids(R, S, d, names):
    """{valid: {name: land grid}} of box scores."""
    v, i = R[d]["v"], R[d]["i"]
    e = np.flatnonzero(np.diff(v, prepend=-1, append=-1))
    out = {}
    for a, b in zip(e[:-1], e[1:]):
        out[int(v[a])] = {}
        for n in names:
            x = S[d][n] if n in S[d] else R[d]["X"][:, R[d]["names"].index(n)]
            g = np.full(L.sum(), np.nan)
            g[i[a:b]] = x[a:b]
            out[int(v[a])][n] = put(g)
    return out


def table(M, B, P, tree):
    """One row per Moderate area of the maps M: key, mask, inputs, right."""
    K, Q, X, Y = [], [], [], []
    for (v, d), g in M.items():
        b, n3 = B[d].get(v), near((P[v] >= 3) & L, 2)
        for q in groups(g):
            f = lambda n, h: h(b[n][q]) if b is not None and np.isfinite(b[n][q]).any() else np.nan
            r = np.bincount(REG[q][REG[q] >= 0], minlength=7).argmax()
            w = 0. if cool(v) else 1.
            K.append((v, d, r)), Q.append(q), Y.append(bool((q & n3).any()))
            X.append([np.log(q.sum()), lgt(np.nan_to_num(g)[q].max()), lgt(np.nan_to_num(g)[q].mean()), f(tree, np.nanmean), f(tree, np.nanmax), f("Rb", np.nanmean), f("Rb", np.nanmax),
                      f("lr1", np.nanmean), f("urban", np.nanmean), d == 3, d >= 4, w, w * np.log(q.sum())] + [r == k for k in range(7)] + [w * (r == k) for k in range(7)])
    return np.array(K), Q, np.array(X, float), np.array(Y)


def logit_(X, y, Xt):
    from sklearn.linear_model import LogisticRegression
    m, s = np.nanmean(X, 0), np.nanstd(X, 0)
    s = np.where(s < 1e-6, 1, s)
    f = lambda q: np.clip(np.nan_to_num((q - m) / s), -5, 5)
    return LogisticRegression(C=.03, max_iter=500).fit(f(X), y).predict_proba(f(Xt))[:, 1]


def chance(K, X, Y, Kt, Xt, how):
    """Chance that each area of (Kt, Xt) is right, from areas of other weeks (how = month) or of the other year."""
    o, ot, p = np.array([ORD(v) for v in K[:, 0]]), np.array([ORD(v) for v in Kt[:, 0]]), np.full(len(Kt), np.nan)
    g = Kt[:, 0] // (100 if how == "month" else 10000)
    for m in np.unique(g):
        te = g == m
        tr = (o < ot[te].min() - 14) | (o > ot[te].max() + 14) if how == "month" else K[:, 0] // 10000 != m
        p[te] = logit_(X[tr], Y[tr], Xt[te])
    return p


def lower(M, K, Q, p, bar=.5):
    N = {k: g.copy() for k, g in M.items()}
    for (v, d, _), q, c in zip(K, Q, p):
        g = N[int(v), int(d)]
        if c < bar and np.nan_to_num(g)[q].max() < .70 - E6:
            g[q] = np.minimum(g[q], .399)
    return N


def raised(M, B, tree):
    N = {}
    for (v, d), g in M.items():
        b = B[d].get(v)
        if b is None:
            N[v, d] = g
            continue
        m = (np.nan_to_num(b[tree], nan=-9) >= 0) & (np.nan_to_num(g) >= .15 - E6) & L
        new, h = np.where(m, np.maximum(g, .40), g), g.copy()
        for q in groups(new):
            if (q & (np.nan_to_num(g) >= .40 - E6)).any() or q.sum() >= (4 if cool(v) else 15):
                h[q] = np.maximum(h[q], .40)
        N[v, d] = h
    return N


def main():
    R, S = pickle.load(open(D / "rows.pkl", "rb")), pickle.load(open(D / "scores3.pkl", "rb"))
    O, P = today()
    M = {(v, d): O[v, d] for d in R for v in R[d]["days"] if (v, d) in O and v in P}
    B = {d: grids(R, S, d, ["T2", "T25", "Rb", "lr1", "urban"]) for d in R}
    out = []
    say = lambda s: (out.append(s), print(s, flush=True))
    show = lambda c: f"areas {c['n']:4d}, right {c['share']:4.0%}, nothing near {c['none']:4.0%}, PP areas touched {c['touched']:3d} of {c['pp']}, area threat {c['threat']:.3f}, boxes {c['boxes']} ({c['right']})"
    size = lambda A: {k: small(g, 4 if cool(k[0]) else 15) for k, g in A.items()}
    K, Q, X, Y = table(M, B, P, "T2")
    p = chance(K, X, Y, K, X, "month")
    from sklearn.metrics import roc_auc_score as auc
    say(f"{len(K)} areas, {Y.mean():.0%} right; ranking of the check {auc(Y, p):.3f}, size alone {auc(Y, X[:, 0]):.3f}; " + ", ".join(f"chance {a:.0%}-{b:.0%}: {Y[(p >= a) & (p < b)].mean():.0%} right of {((p >= a) & (p < b)).sum()}" for a, b in ((0, .3), (.3, .5), (.5, .7), (.7, 1.01))))
    A = {"now": M, "size 4 / 15": size(M), "K": lower(M, K, Q, p), "K 40%": lower(M, K, Q, p, .4), "K 60%": lower(M, K, Q, p, .6)}
    A["K+U"] = raised(A["K"], B, "T2")
    for g in ("D1-2", "D3", "D4-5"):
        for w in (0, 1):
            say(f"\n{g} {'Jun-Sep' if w else 'Oct-May'}")
            for n, m in A.items():
                say(f"  {n:12s} {show(nums({k: x for k, x in m.items() if GROUP[k[1]] == g and cool(k[0]) != bool(w)}, P))}")
    say("\nSummer, trained on the other year only")
    W = {k: g for k, g in M.items() if not cool(k[0])}
    K2, Q2, X2, Y2 = table(W, B, P, "T25")
    A2 = {"now": W, "size 15": size(W), "K": lower(W, K2, Q2, chance(K2, X2, Y2, K2, X2, "year"))}
    A2["K+U"] = raised(A2["K"], B, "T25")
    for y in (2025, 2026):
        for g in ("D1-2", "D3", "D4-5"):
            for n, m in A2.items():
                say(f"  {y} {g:5s} {n:8s} {show(nums({k: x for k, x in m.items() if GROUP[k[1]] == g and k[0] // 10000 == y}, P))}")
    say("\nBy region, Days 1-3, areas right / drawn: now -> K")
    for w in (0, 1):
        for r in range(7):
            k = (K[:, 2] == r) & (K[:, 1] <= 3) & (np.array([cool(int(v)) for v in K[:, 0]]) != bool(w))
            say(f"  {'Jun-Sep' if w else 'Oct-May'} {RN[r]:10s} {Y[k].sum():3d} / {k.sum():3d} -> {Y[k & (p >= .5)].sum():3d} / {(k & (p >= .5)).sum():3d}")
    say("\nREFS days, valid 8/14 to 12/17/2026")
    z = np.load(PR / "s264" / "maps_w.npz")
    Z = {a: {} for a in "AB"}
    for n in z.files:
        a, v, d = n.split("_")
        if a in Z and int(v) <= 20261217 and int(v) in P:
            Z[a][int(v), int(d)] = np.nan_to_num(z[n]).astype(float)
    R4 = {k: small(g, 4) for k, g in Z["B"].items()}
    C = {"now": Z["A"], "301b": R4}
    for n, m in (("now + K", Z["A"]), ("301b + K", R4)):
        k, q, x, _ = table(m, B, P, "T2")
        C[n] = lower(m, k, q, chance(K, X, Y, k, x, "month"))
    C["301b + K+U"] = raised(C["301b + K"], B, "T2")
    C["301b, 15 in summer"] = size(Z["B"])
    for w in (0, 1):
        for n, m in C.items():
            say(f"  {'Aug-Sep' if w else 'Oct-Dec'} {n:18s} {show(nums({k: g for k, g in m.items() if cool(k[0]) != bool(w)}, P))}")
    pickle.dump((A, C), open(D / "check.pkl", "wb"))
    (C_OUT := __import__("ero.config", fromlist=["x"]).OUTPUT / "s302d.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
