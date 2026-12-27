"""Section 307: PP Moderate against PP Slight in East cool-season storms (VALIDATION.md 307, plan committed first).
    V2A_TAG=2run python -m scripts.s307_coverage boxes   -> data/processed/s307/boxes_{1,2}.npz (box models, each winter from the others)
    V2A_TAG=2run python -m scripts.s307_coverage score   -> output/s307.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s251_west_coast import INGR, RAIN, TR
from scripts.s306_storms import F, L, N8, RAINY, REG, SIZE, auc, yr

D, PR = C.PROCESSED / "s307", C.PROCESSED
SEAS = [*range(2007, 2019), 2019, *range(2021, 2027)]


def impacts():
    """{valid: impact boxes}: older PP file to 2019; warnings, rain-driven flash flood and flood reports since 2021."""
    from scripts import s124_pp as Q
    from scripts.s200_score import truth
    z = np.load(PR / "s251d" / "pp_hist54.npz")
    o = {int(v): a.astype(bool) & L for v, a in zip(z["dates"], z["imp"])}
    W, FL, RP, LO, z0 = truth()[2], Q.iem_flash(), Q.reports(), Q.timing_lost(), np.zeros_like(L)
    for v, g in W.items():
        if v >= 20210901:
            o[int(v)] = ((g & ~LO.get(v, z0)) | FL.get(v, z0) | RP.get(v, (z0, z0))[0]) & L
    return o


def gauss(m):
    from scripts.s124_pp import gauss as g
    return g(m, 2.5)


def static():
    u, t = np.load(PR / "urban_frac.npz"), np.load(PR / "s132_terrain.npz")
    return np.stack([np.nan_to_num(a.astype(float)) for a in (np.sqrt(u["u_frac"]), np.sqrt(u["u_frac_n3"]), t["relief_log"], t["slope_p90"])])


def table(d, P, I):
    """Rows of the East with truth: valid, box, the 20 inputs, place, month, exposure, habit; impact and PP Moderate."""
    z = np.load(PR / "s282" / f"table_{d}.npz")
    v, i, X = z["v"], z["i"], z["X"].astype(float)
    k = np.isin(v, [t for t in P if t in I]) & REG.ravel()[i]
    v, i, X = v[k], i[k], X[k]
    u, inv = np.unique(v, return_inverse=True)
    y = np.stack([I[int(t)].ravel() for t in u])[inv, i]
    m = np.stack([P[int(t)].ravel() >= 3 for t in u])[inv, i]
    s = np.array([yr(int(t)) for t in u])[inv]
    Z = np.column_stack([TR.get(n, lambda x: x)(X[:, j]) for j, n in enumerate(F)])
    la, lo, mo = grid.LAT2D.ravel()[i], grid.LON2D.ravel()[i], 2 * np.pi * (v // 100 % 100) / 12
    S = static().reshape(4, -1)[:, i].T
    return v, i, X, np.column_stack([Z, la, lo, la ** 2 / 100, lo ** 2 / 100, la * lo / 100, np.sin(mo), np.cos(mo), S]), y, m, s


def habit(i, wet, y, s, out):
    """Share of rainy days with an impact per box (smoothed), without the box's own winter and without winter `out`."""
    n, a = np.zeros((len(SEAS), L.size)), np.zeros((len(SEAS), L.size))
    j = np.searchsorted(SEAS, s)
    np.add.at(n, (j[wet], i[wet]), 1)
    np.add.at(a, (j[wet], i[wet]), y[wet])
    o = np.searchsorted(SEAS, out)
    n[o] = a[o] = 0
    sm = lambda g: ndi.gaussian_filter(g.reshape(L.shape), 1.5).ravel()
    R = np.stack([(sm(a.sum(0) - a[q]) + .03) / (sm(n.sum(0) - n[q]) + 1) for q in range(len(SEAS))])
    return np.log(R[j, i])


def _fold(a):
    d, t = a
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    z = np.load(D / f"rows_{d}.npz")
    i, wet, Z, y, m, s = (z[k] for k in ("i", "wet", "Z", "y", "m", "s"))
    Z = np.column_stack([Z, habit(i, wet, y, s, t)]).astype(np.float32)
    Z = np.where(np.isfinite(Z), Z, np.nanmedian(Z, 0))
    tr, te = s != t, s == t
    q, out = StandardScaler().fit(Z[tr]), []
    A, B = q.transform(Z[tr]), q.transform(Z[te])
    for w in (y, m):
        l = LogisticRegression(C=.01, max_iter=300, tol=1e-3).fit(A, w[tr]).decision_function(B)
        g = lgb.train(dict(objective="binary", learning_rate=.06, num_leaves=15, min_data_in_leaf=1500, lambda_l2=50, feature_fraction=.5, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=2, verbose=-1, seed=1),
                      lgb.Dataset(A, w[tr].astype(float)), 150).predict(B, raw_score=True)
        out.append(1 / (1 + np.exp(-(l + g) / 2)))
    return t, np.flatnonzero(te), np.stack(out).astype(np.float32)


def boxes():
    from concurrent.futures import ProcessPoolExecutor
    from scripts.s253_ne_moderates import full_truth
    D.mkdir(exist_ok=True)
    P, I = full_truth(), impacts()
    np.savez_compressed(D / "impacts.npz", v=np.array(sorted(I)), I=np.stack([I[v] for v in sorted(I)]))
    for d in (1, 2):
        v, i, X, Z, y, m, s = table(d, P, I)
        np.savez(D / f"rows_{d}.npz", v=v, i=i, wet=X[:, 0] >= 1, Z=Z.astype(np.float32), y=y, m=m, s=s)
        p = np.full((2, len(v)), np.nan, np.float32)
        with ProcessPoolExecutor(5) as ex:
            for t, k, q in ex.map(_fold, [(d, t) for t in np.unique(s).tolist()]):
                p[:, k] = q
        np.savez(D / f"boxes_{d}.npz", v=v, i=i, p=p)
        print(f"Day {d}: {len(v)} rows, impact {y.mean():.1%}, Moderate {m.mean():.1%}; AUC impact {auc(y, p[0].astype(float)):.3f}, Moderate {auc(m, p[1].astype(float)):.3f}; rain alone {auc(y, X[:, 0]):.3f}, {auc(m, X[:, 0]):.3f}", flush=True)


GROUPS = {}


def storm_table(region=None):
    """(rows, names): one row per storm with truth, all groups of inputs. region(GEFS mean rain, forecast coverage) gives the boxes a storm is made of; default 306."""
    from scripts.s253_ne_moderates import full_truth
    P, z = full_truth(), np.load(D / "impacts.npz")
    at, IM = {int(v): j for j, v in enumerate(z["v"])}, z["I"]
    st, rows, soil, where = static(), [], {}, {}
    for f in ("fields_old_1", "fields_old_2"):
        q = np.load(PR / "s279" / f"{f}.npz")
        for v, a in zip(q["v"], q["soil"]):
            g = np.full(L.shape, np.nan)
            g[L] = a
            soil[int(v)] = g
    cache = {}
    def sl(t):
        if t in soil:
            return soil[t]
        for p, k in ((PR / "s189_refcst" / f"{t // 100}.npz", f"{t}_soil"), (PR / "s191_soil" / f"{t // 100}.npz", f"{t}_1")):
            if p.exists():
                if p not in cache:
                    with np.load(p) as q:
                        cache[p] = {a: q[a] for a in q.files if a.endswith(("_soil", "_1"))}
                if k in cache[p]:
                    return cache[p][k].astype(float)
        return np.full(L.shape, np.nan)
    for d in (1, 2):
        z = np.load(PR / "s282" / f"table_{d}.npz")
        v, i, X = z["v"], z["i"], z["X"].astype(float)
        b = np.load(D / f"boxes_{d}.npz")
        r = np.load(D / f"rows_{d}.npz")
        bv, bi, bp, hb = b["v"], b["i"], b["p"], None
        be = {int(bv[a]): (a, c) for a, c in zip(*(lambda e: (e[:-1], e[1:]))(np.flatnonzero(np.diff(bv, prepend=-1, append=-1))))}
        n = np.bincount(r["i"][r["wet"]], minlength=L.size).reshape(L.shape).astype(float)
        a_ = {t: np.bincount(r["i"][r["wet"] & (r["s"] != t)], r["y"][r["wet"] & (r["s"] != t)], minlength=L.size) for t in np.unique(r["s"])}
        n_ = {t: np.bincount(r["i"][r["wet"] & (r["s"] != t)], minlength=L.size) for t in a_}
        sm = lambda g: ndi.gaussian_filter(g.reshape(L.shape).astype(float), 1.5)
        hb = {t: (sm(a_[t]) + .03) / (sm(n_[t]) + 1) for t in a_}
        e = np.flatnonzero(np.diff(v, prepend=-1, append=-1))
        for a, c in zip(e[:-1], e[1:]):
            t = int(v[a])
            if t not in be or t not in at:
                continue
            g = np.full((L.size, X.shape[1]), np.nan)
            g[i[a:c]] = X[a:c]
            m0 = np.nan_to_num(g[:, 0]).reshape(L.shape)
            q0, q1 = be[t]
            E, M = np.zeros(L.size), np.zeros(L.size)
            E[bi[q0:q1]], M[bi[q0:q1]] = bp[0, q0:q1], bp[1, q0:q1]
            GE = gauss(E.reshape(L.shape))
            lab, k = ndi.label(REG & (m0 >= RAINY if region is None else region(m0, GE)), N8)
            if not k:
                continue
            GI, SO = gauss(IM[at[t]]), sl(t)
            M = M.reshape(L.shape)
            for j in range(1, k + 1):
                q = lab == j
                if q.sum() < SIZE:
                    continue
                f = q.ravel()
                top = f & (g[:, 0] >= np.nanmedian(g[f, 0]))
                x = np.nanmedian(g[top], 0)
                near, w = ndi.binary_dilation(q, N8) & L, m0[q] / m0[q].sum()
                mo = 2 * np.pi * (t // 100 % 100) / 12
                rm = g[f, F.index("rmax24")]
                if region is not None:
                    where.setdefault((t, d), []).append((len(rows), np.flatnonzero(near)))
                    rm = np.nan_to_num(rm)
                srt = np.sort(GE[near])[::-1]
                row = dict(valid=t, lead=d, season=yr(t), pp3=int((P[t][near] >= 3).sum()), pp2=int((P[t][near] >= 2).sum()), dens=GI[near].max(), n40=int((GI[near] >= .4).sum()))
                row |= {n: TR.get(n, lambda x: x)(np.array([x[h]]))[0] for h, n in enumerate(F)}
                row |= dict(size=np.log(q.sum()), lat=grid.LAT2D[q].mean(), lon=grid.LON2D[q].mean(), month_sin=np.sin(mo), month_cos=np.cos(mo))
                row |= {f"E_{n}": (s_[q] * w).sum() for n, s_ in zip(("urban", "urban3", "relief", "slope"), st)} | dict(E_city=np.sort(st[0][q])[::-1][:10].mean())
                row |= dict(H_mean=np.log((hb[yr(t)][q] * w).sum()), H_top=np.log(np.sort(hb[yr(t)][q])[::-1][:20].mean()))
                row |= dict(V_2=np.log1p((m0[q] >= 2).sum()), V_25=np.log1p((m0[q] >= 2.5).sum()), V_sum=np.log(m0[q].sum()), V_max=np.log(m0[q].max()), V_ffg=np.nanmean(rm >= .6), V_ffgn=np.log1p((rm >= .6).sum()), V_rmax=np.nanpercentile(rm, 90))
                row |= dict(A_pwat=x[F.index("pwat")], A_ivt=x[F.index("ivt")])
                row |= dict(S_mean=np.nanmean(SO[q]) if np.isfinite(SO[q]).any() else np.nan, S_top=np.nanmean(SO.ravel()[top]) if np.isfinite(SO.ravel()[top]).any() else np.nan)
                row |= dict(W_max=GE[near].max(), W_20=srt[:20].mean(), W_60=srt[:60].mean(), W_15=np.log1p((GE[near] >= .15).sum()), W_25=np.log1p((GE[near] >= .25).sum()), W_40=np.log1p((GE[near] >= .40).sum()), W_sum=np.log(E.reshape(L.shape)[near].sum() + .1))
                gm = gauss(M)
                row |= dict(Y_max=gm[near].max(), Y_20=np.sort(gm[near])[::-1][:20].mean(), Y_sum=np.log(M[near].sum() + .1))
                rows.append(row)
    N = list(rows[0])
    A = np.array([[r[n] for n in N] for r in rows], float)
    from sklearn.linear_model import LinearRegression
    la, lo, a, b = (A[:, N.index(n)] for n in ("lat", "lon", "month_sin", "month_cos"))
    G = np.column_stack([la, lo, a, b, la * b, la * a, lo * b])
    for n in ("A_pwat", "A_ivt"):
        y = np.log(np.maximum(A[:, N.index(n)], 1e-3))
        A[:, N.index(n)] = y - LinearRegression().fit(G, y).predict(G)
    return (A, N) if region is None else (A, N, where)


def fit_predict(X, y, s, kind, form, on):
    """Out-of-winter prediction for all rows from a fit on the rows `on` of the other winters."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    p = np.full(len(y), np.nan)
    for t in np.unique(s):
        a, b = (s != t) & on, s == t
        med = np.nanmedian(X[a], 0)
        Xa, Xb = np.where(np.isfinite(X[a]), X[a], med), np.where(np.isfinite(X[b]), X[b], med)
        q = StandardScaler().fit(Xa)
        A, B = q.transform(Xa), q.transform(Xb)
        if form == "ridge":
            p[b] = LogisticRegression(C=.05, max_iter=2000).fit(A, y[a]).decision_function(B) if kind == "yes" else Ridge(alpha=50).fit(A, y[a]).predict(B)
        else:
            o = dict(objective="binary" if kind == "yes" else "l2", learning_rate=.04, num_leaves=6, min_data_in_leaf=40, lambda_l2=20, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1, num_threads=2, verbose=-1, seed=1)
            p[b] = np.mean([lgb.train(o | {"seed": e}, lgb.Dataset(A, y[a].astype(float)), 120).predict(B, raw_score=True) for e in (1, 2)], 0)
    return p


def score():
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s307.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    A, N = storm_table()
    np.savez_compressed(D / "storms.npz", A=A, names=np.array(N))
    c = lambda n: A[:, N.index(n)]
    s, y, fl, old = c("season").astype(int), c("pp3") >= 10, c("pp2") >= 10, c("season") <= 2019
    base = [n for n in N if n in F or n in ("size", "lat", "lon", "month_sin", "month_cos")]
    G = {g: [n for n in N if n.startswith(g + "_")] for g in "EHVASWY"}
    say(f"{len(A)} storms with truth, {fl.sum()} flooding (10+ Slight boxes), {(y & fl).sum()} of them Moderate; winters to 2019: {(fl & old).sum()} ({(y & fl & old).sum()}), since 2021: {(fl & ~old).sum()} ({(y & fl & ~old).sum()})")
    say(f"density known: AUC {auc(y[fl & old], c('dens')[fl & old]):.2f} | {auc(y[fl & ~old], c('dens')[fl & ~old]):.2f}")
    allr, R = np.ones(len(A), bool), {}
    X = lambda ns: A[:, [N.index(n) for n in ns]]
    z = lambda p: (p - p.mean()) / p.std()
    from concurrent.futures import ProcessPoolExecutor
    ex, J = ProcessPoolExecutor(5), {}
    def add(n, ns, y_, kind, on):
        J[n] = [ex.submit(fit_predict, X(ns), y_, s, kind, f, on) for f in ("ridge", "trees")]
    R["rain"], R["size"], R["W_max alone"], R["Y_max alone"] = c("mean24"), c("size"), c("W_max"), c("Y_max")
    R["M0 (306)"] = fit_predict(X(base), y, s, "yes", "ridge", allr)
    add("M1 flooding only", base, y, "yes", fl)
    add("M0 inputs", base, y, "yes", allr)
    add("D density", base, c("dens"), "value", allr)
    for g, ns in G.items():
        add(f"D +{g}", base + ns, c("dens"), "value", allr)
        add(f"yes/no +{g}", base + ns, y, "yes", allr)
    every = base + sum(G.values(), [])
    add("D +all", every, c("dens"), "value", allr)
    add("yes/no +all", every, y, "yes", allr)
    add("flooding only +all", every, y, "yes", fl)
    for n, (a, b) in J.items():
        a, b = a.result(), b.result()
        R[n + " ridge"], R[n + " trees"], R[n + " both"] = a, b, z(a) + z(b)
    ex.shutdown()
    rep = {n: (auc(y[fl & old], p[fl & old]), auc(y[fl & ~old], p[fl & ~old]), auc(y[old], p[old]), auc(y[~old], p[~old])) for n, p in R.items()}
    say(f"\n{'AUC':28s} Moderate against Slight     | against all storms\n{'':28s} to 2019   since 2021      | to 2019   since 2021")
    for n, r in sorted(rep.items(), key=lambda t: -t[1][0]):
        say(f"{n:28s} {r[0]:.3f}     {r[1]:.3f}           | {r[2]:.3f}     {r[3]:.3f}")
    best = max((n for n in rep), key=lambda n: rep[n][0])
    w, rng, bt = np.unique(s[~old]), np.random.default_rng(0), []
    for _ in range(2000):
        t = np.concatenate([np.flatnonzero(fl & (s == q)) for q in rng.choice(w, len(w))])
        bt.append(auc(y[t], R[best][t]) - auc(y[t], R["M0 (306)"][t]))
    say(f"\nchosen on the winters to 2019: {best}; since 2021 {rep[best][1]:.3f} against M0 {rep['M0 (306)'][1]:.3f}, better in {np.nanmean(np.array(bt) > 0):.0%} of resampled winters")
    np.savez_compressed(D / "scores.npz", **{n: p for n, p in R.items()})


def chances(name="D +all trees"):
    """{(valid, lead): [(storm and its neighbours, chance of 10+ PP Moderate boxes)]}; the score turned into a chance on the other winters."""
    from sklearn.linear_model import LogisticRegression
    q, z = np.load(D / "storms.npz"), np.load(D / "scores.npz")
    A, N, r = q["A"], [str(n) for n in q["names"]], z[name]
    s, y, k = A[:, N.index("season")], A[:, N.index("pp3")] >= 10, A[:, [N.index("valid"), N.index("lead")]].astype(int)
    p = np.full(len(r), np.nan)
    for t in np.unique(s):
        a = s != t
        p[~a] = LogisticRegression(C=1e3).fit(r[a, None], y[a]).predict_proba(r[~a, None])[:, 1]
    at, out = {}, {}
    for j, (v, d) in enumerate(k.tolist()):
        at.setdefault((v, d), []).append(p[j])
    for d in (1, 2):
        z = np.load(PR / "s282" / f"table_{d}.npz")
        v, i, x = z["v"], z["i"], z["X"][:, 0].astype(float)
        e = np.flatnonzero(np.diff(v, prepend=-1, append=-1))
        for a, b in zip(e[:-1], e[1:]):
            g = np.zeros(L.size)
            g[i[a:b]] = np.nan_to_num(x[a:b])
            lab, n = ndi.label(REG & (g.reshape(L.shape) >= RAINY), N8)
            m = [lab == h for h in range(1, n + 1) if (lab == h).sum() >= SIZE]
            c = at.get((int(v[a]), d), [])
            if m and len(c) != len(m):
                continue                      # no truth for that day: not scored
            out[int(v[a]), d] = [(ndi.binary_dilation(q, N8), t) for q, t in zip(m, c)]
    return out


def on_map():
    from scripts import s306b_map as B
    B.main(chances(), "s307_map")


if __name__ == "__main__":
    {"boxes": boxes, "score": score, "map": on_map}[sys.argv[1]]()
