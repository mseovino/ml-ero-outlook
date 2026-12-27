"""Section 302, third round: the Moderate model with four more years of storms (stand-in maps, real PP), summers year against year, and with REFS.
    V2A_TAG=2run python -m scripts.s302c_more_storms gather | fit | score"""
import datetime as dt
import pickle
import sys

from scripts.s302_moderate_model import *                      # noqa: F401,F403
from scripts.s302_moderate_model import _ridge, _tree
from scripts import s302_moderate_model as M2

BIG = SHORT + [f"g{k}" for k in range(20)] + ["lat", "lon", "ms", "mc"]
ORD = lambda v: dt.datetime.strptime(str(int(v)), "%Y%m%d").toordinal()


def _lead(d):
    from scripts.s253_ne_moderates import full_truth
    P, U = full_truth(), np.load(PR / "urban_frac.npz")["u_frac_n3"][L]
    def maps_(e):
        z = np.load(PR / "s283" / f"maps_{e}.npz")
        return {int(v): c for v, c, r in zip(z["v"], z["copy"], z["real"]) if not r}
    C0, C1 = maps_(d), maps_(d + 1) if d < 5 else {}
    z, x = np.load(PR / "s283" / f"long_{d}.npz"), np.load(PR / "s283" / f"x_{d}.npz")
    lv, s = {int(v): i for i, v in enumerate(z["v"])}, z["s"]
    o = np.argsort(x["v"], kind="stable")
    xv, xi, xx = x["v"][o], x["i"][o], x["X"][o]
    X, V, Y = [], [], []
    nan = np.full(L.sum(), np.nan)
    for v in sorted(v for v in C0 if v in P and v < 20250702 and v in lv):
        g, p, l3, l2 = C0[v].astype(float), C1.get(v), s[2, lv[v]].astype(float), s[1, lv[v]].astype(float)
        G = np.full((L.sum(), 20), np.nan, np.float32)
        a, b = np.searchsorted(xv, [v, v + 1])
        G[xi[a:b]] = xx[a:b]
        m = v // 100 % 100
        F = [lgt(g), lgt(sm(g, 1)), lgt(sm(g, 2.5)), l3, sm(l3, 1), sm(l3, 2.5), l2, nan if p is None else lgt(p), nan if p is None else lgt(sm(p, 1)), G[:, 18], U, np.full(L.sum(), float(d)),
             *[G[:, k] for k in range(20)], grid.LAT2D[L], grid.LON2D[L], np.full(L.sum(), np.sin(2 * np.pi * m / 12)), np.full(L.sum(), np.cos(2 * np.pi * m / 12))]
        k = np.flatnonzero(g >= .10)
        X.append(np.column_stack(F)[k].astype(np.float32)), V.append(np.full(len(k), v)), Y.append((P[v][L] >= 3)[k])
    return d, np.concatenate(X), np.concatenate(V), np.concatenate(Y)


def gather():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex:
        o = {d: q for d, *q in ex.map(_lead, range(1, 6))}
    pickle.dump(o, open(D / "old_rows.pkl", "wb"))
    print({d: (len(q[1]), len(np.unique(q[1])), f"{q[2].mean():.1%}") for d, q in o.items()})


def _job3(a):
    g, w = a
    R, Q = pickle.load(open(D / "rows.pkl", "rb")), pickle.load(open(D / "old_rows.pkl", "rb"))
    ds = [d for d in R if GROUP[d] == g]
    X = np.concatenate([R[d]["X"][:, [R[d]["names"].index(n) for n in BIG]] for d in ds])
    v, y, dd = (np.concatenate(q) for q in ([R[d]["v"] for d in ds], [R[d]["y"] for d in ds], [np.full(len(R[d]["v"]), d) for d in ds]))
    Xo, vo, yo = (np.concatenate([Q[d][k] for d in ds]) for k in range(3))
    XA, vA, yA = np.concatenate([X, Xo]), np.concatenate([v, vo]), np.concatenate([y, yo])
    u, inv = np.unique(vA, return_inverse=True)
    oA = np.array([ORD(q) for q in u])[inv]
    wA = np.array([not cool(int(q)) for q in u])[inv] == bool(w)
    n, dev = len(v), v <= LAST_DEV
    se, mo, o = wA[:n], v // 100, oA[:n]
    out = {k: np.full(n, np.nan) for k in ("Rb", "Tb", "T25", "T26")}
    ns = len(SHORT)
    for m in np.unique(mo[se & dev]).tolist() + ["check"]:
        te = se & ((mo == m) if m != "check" else ~dev)
        if te.any():
            tr = (vA <= LAST_DEV) & ((oA < o[te].min() - 14) | (oA > o[te].max() + 14)) & wA
            out["Rb"][te] = _ridge(XA[tr][:, :ns], yA[tr], X[te][:, :ns])
            out["Tb"][te] = _tree(XA[tr], yA[tr], X[te])
    if w:                                                       # year against year: all inputs, our own maps only
        names = [k for k in R[ds[0]]["names"] if all(k in R[d]["names"] for d in ds)]
        F = np.concatenate([R[d]["X"][:, [R[d]["names"].index(k) for k in names]] for d in ds])
        for yr in (2025, 2026):
            te = se & dev & (v // 10000 == yr)
            tr = dev & ((v < 20260401) if yr == 2026 else (v > 20251015))
            out["T25"][te] = _tree(F[tr], y[tr], F[te])
    z = lambda c: (c - np.nanmean(c[se & dev])) / np.nanstd(c[se & dev])
    out["Mb"] = (z(out["Rb"]) + z(out["Tb"])) / 2
    del out["T26"]
    r = {d: (dd == d, {k: x[dd == d] for k, x in out.items()}, se[dd == d]) for d in ds}
    return {d: (q[1], q[2]) for d, q in r.items()}


def fit():
    from concurrent.futures import ProcessPoolExecutor
    S = pickle.load(open(D / "scores2.pkl", "rb"))
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(_job3, [(g, w) for g in ("D1-2", "D3", "D4-5") for w in (0, 1)]):
            for d, (x, se) in r.items():
                for n, q in x.items():
                    S[d].setdefault(n, np.full(len(se), np.nan))[se] = q[se]
    pickle.dump(S, open(D / "scores3.pkl", "wb"))


def _grid3(a):
    g, w = a
    R, S = pickle.load(open(D / "rows.pkl", "rb")), pickle.load(open(D / "scores3.pkl", "rb"))
    O, P = today()
    ds = [d for d in R if GROUP[d] == g]
    T = {(v, d): O[v, d] for d in ds for v in R[d]["days"] if (v, d) in O and (not cool(v)) == bool(w)}
    n0 = sum(int(((q >= .40 - E6) & L).sum()) for (v, _), q in T.items() if v <= LAST_DEV)
    out = {}

    def count(M):
        r, t = areas(M, P)
        c = {}
        for q in r:
            c.setdefault((int(q[0]), int(q[1])), np.zeros(7))[[0, 1, 2, 5, 6]] += [1, q[4], 1 - q[5], q[2], q[3]]
        for q in t:
            c.setdefault((int(q[0]), int(q[1])), np.zeros(7))[[3, 4]] += [q[2] > 0, 1]
        return c
    out["today", 1, 1] = count(T)
    for m in ("Rb", "Tb", "Mb") + (("T25",) if w else ()):
        x = np.concatenate([S[d][m][np.isfinite(S[d][m]) & (R[d]["v"] <= LAST_DEV) & np.array([(int(q), d) in T for q in R[d]["v"]])] for d in ds])
        for k in (.8, 1, 1.25, 1.5) + ((2, 3) if g == "D4-5" else ()):
            cut, M = np.sort(x)[::-1][min(int(k * n0), len(x) - 1)], {}
            for d in ds:
                M.update(maps(np.nan_to_num(S[d][m], nan=-99), cut, T, R, d, 1))
            for n in (4, 8, 15):
                out[m, k, n] = count({q: small(z, n) for q, z in M.items()})
    return a, out


def score():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        G = dict(ex.map(_grid3, [(g, w) for g in ("D1-2", "D3", "D4-5") for w in (0, 1)]))
    pickle.dump(G, open(D / "grid3.pkl", "wb"))
    H2 = pickle.load(open(D / "grid2.pkl", "rb"))
    s7 = lambda c, f: sum((x for (v, _), x in c.items() if f(v)), np.zeros(7))
    met = lambda c: (c[1] / max(c[0], 1), c[3], c[3] / max(c[4] + c[0] - c[1], 1))
    show = lambda c: f"areas {c[0]:4.0f}, right {c[1] / max(c[0], 1):4.0%}, nothing near {c[2] / max(c[0], 1):4.0%}, PP areas touched {c[3]:3.0f} of {c[4]:.0f}, area threat {met(c)[2]:.3f}, boxes {c[5]:.0f} ({c[6]:.0f})"
    qtr, dev, chk = lambda v: (v // 10000, (v // 100 % 100 - 1) // 3), lambda v: v <= LAST_DEV, lambda v: v > LAST_DEV
    out = []
    for (g, w), H in G.items():
        def pick(f):
            b, best = met(s7(H["today", 1, 1], f)), None
            for s, c in H.items():
                if s[0] in ("Rb", "Tb", "Mb"):
                    m = met(s7(c, f))
                    if m[0] >= b[0] + .10 and m[1] >= .95 * b[1] and (best is None or m[2] > best[0]):
                        best = m[2], s
            return best and best[1]
        out.append(f"\n{g} {'Jun-Sep' if w else 'Oct-May'}\n  today            {show(s7(H['today', 1, 1], dev))}")
        tot, used = np.zeros(7), []
        for q in sorted({qtr(v) for v, _ in H["today", 1, 1] if dev(v)}):
            s = pick(lambda v: dev(v) and qtr(v) != q) or ("today", 1, 1)
            used.append(s)
            tot += s7(H[s], lambda v: dev(v) and qtr(v) == q)
        out.append(f"  nested, more storms {show(tot)}  chosen {used}")
        s = pick(dev)
        out.append(f"     on all of it  {s} {show(s7(H[s], dev)) if s else ''}")
        if not w:
            out.append(f"     CHECK today   {show(s7(H['today', 1, 1], chk))}")
            if s:
                out.append(f"     CHECK fall    {show(s7(H[s], chk))}")
        for m in ("Rb", "Tb", "Mb"):
            for k, n in ((1, 4), (1, 8), (1, 15), (1.5, 15)):
                out.append(f"  {m} k {k} n {n:2d}     {show(s7(H[m, k, n], dev))}" + ("" if w else f"\n        fall 2026     {show(s7(H[m, k, n], chk))}"))
        if w:
            for yr in (2025, 2026):
                f = lambda v: dev(v) and v // 10000 == yr
                out += [f"  scored on {yr}: today {show(s7(H['today', 1, 1], f))}", f"       size rule 15   {show(s7(H2[g, w]['size', 1, 15], f))}", f"       other year k 1.5 n 15 {show(s7(H['T25', 1.5, 15], f))}", f"       other year k 1   n 15 {show(s7(H['T25', 1, 15], f))}"]
    print("\n".join(out))
    (C.OUTPUT / "s302c.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
