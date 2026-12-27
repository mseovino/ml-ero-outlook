"""Section 302: a model for Moderates only, Days 1-5, all year (plan in VALIDATION.md first). Reads saved files only.
    V2A_TAG=2run python -m scripts.s302_moderate_model gather | fit | score"""
import datetime as dt
import os
import pickle
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np

from scripts.s301_trust import BOX, E6, KM, L, areas, cool, grid, ndi, near

from ero import config as C

PR, D, LAST_DEV = C.PROCESSED, C.PROCESSED / "s302", 20260930
GROUP = {1: "D1-2", 2: "D1-2", 3: "D3", 4: "D4-5", 5: "D4-5"}
IY, IX = np.nonzero(L)
put = lambda x: (lambda g: (g.__setitem__(L, x), g)[1])(np.zeros(L.shape))
lgt = lambda p: np.log(np.clip(p, .001, .95) / (1 - np.clip(p, .001, .95)))
_w = {s: ndi.gaussian_filter(L.astype(float), s, mode="constant")[L] for s in (1, 2.5)}
sm = lambda x, s: ndi.gaussian_filter(put(np.nan_to_num(x)), s, mode="constant")[L] / _w[s]
day = lambda v, n: int(f"{dt.datetime.strptime(str(v), '%Y%m%d') + dt.timedelta(n):%Y%m%d}")
SHORT = ["own", "own1", "own2.5", "lr", "lr1", "lr2.5", "lrs", "prev", "prev1", "w30", "urban", "lead"]


def gather():
    from scripts.s253_ne_moderates import full_truth
    P, U = full_truth(), np.load(PR / "urban_frac.npz")["u_frac_n3"][L]
    D.mkdir(exist_ok=True)
    own = {}
    for d in range(1, 6):
        z = np.load(PR / "s283" / f"maps_{d}.npz")
        own.update({(int(v), d): g for v, g, r in zip(z["v"], z["own"], z["real"]) if r})
    from scripts.s283_five_years import own as rebuilt
    for d in range(1, 6):
        own.update({(v, d): g for v, g in rebuilt(d).items()})
    out = {}
    for d in range(1, 6):
        z, x = np.load(PR / "s283" / f"long_{d}.npz"), np.load(PR / "s283" / f"x_{d}.npz")
        lv, s = {int(v): i for i, v in enumerate(z["v"])}, z["s"]
        o = np.argsort(x["v"], kind="stable")
        xv, xi, xx = x["v"][o], x["i"][o], x["X"][o]
        names, rows = None, []
        for v in sorted(v for v, e in own if e == d and v in P and v <= 20261217):
            g, i0 = own[v, d], day(v, 1 - d)
            l3, l2 = (s[k, lv[v]].astype(float) if v in lv else np.full(L.sum(), np.nan) for k in (2, 1))
            p = own.get((v, d + 1))
            G = np.full((L.sum(), 20), np.nan, np.float32)
            a, b = np.searchsorted(xv, [v, v + 1])
            G[xi[a:b]] = xx[a:b]
            f = {"own": lgt(g), "own1": lgt(sm(g, 1)), "own2.5": lgt(sm(g, 2.5)), "lr": l3, "lr1": sm(l3, 1), "lr2.5": sm(l3, 2.5), "lrs": l2,
                 "prev": np.full(L.sum(), np.nan) if p is None else lgt(p), "prev1": np.full(L.sum(), np.nan) if p is None else lgt(sm(p, 1)),
                 "urban": U, "lead": np.full(L.sum(), float(d))}
            f.update({f"g{k}": G[:, k] for k in range(20)})
            f["w30"] = G[:, 18]
            for folder in (("v20_inputs_2run", "v20_inputs_live_2run") if d <= 3 else ("d45_inputs",)):
                q = PR / folder / f"{i0}.npz"
                if q.exists():
                    with np.load(q, allow_pickle=True) as y:
                        for k in y.files:
                            if k.startswith(f"{d}_") and y[k].shape == L.shape:
                                f["m_" + k[2:]] = y[k][L].astype(np.float32)
                                if "r_" in k or "tot" in k:
                                    f["m1_" + k[2:]] = sm(y[k], 1) if y[k].ndim == 1 else sm(np.nan_to_num(y[k])[L], 1)
            m = v // 100 % 100
            f.update(lat=grid.LAT2D[L], lon=grid.LON2D[L], ms=np.full(L.sum(), np.sin(2 * np.pi * m / 12)), mc=np.full(L.sum(), np.cos(2 * np.pi * m / 12)))
            names = names or []
            names += [k for k in f if k not in names]
            keep = np.flatnonzero(g >= .10)
            rows.append((v, keep, {k: np.asarray(q)[keep].astype(np.float32) for k, q in f.items()}, (P[v][L] >= 3)[keep]))
        n = [len(r[1]) for r in rows]
        X = np.full((sum(n), len(names)), np.nan, np.float32)
        e = np.cumsum([0, *n])
        for (v, keep, f, y), a, b in zip(rows, e[:-1], e[1:]):
            for j, k in enumerate(names):
                if k in f:
                    X[a:b, j] = f[k]
        out[d] = dict(names=names, X=X, v=np.repeat([r[0] for r in rows], n), i=np.concatenate([r[1] for r in rows]), y=np.concatenate([r[3] for r in rows]), days=[r[0] for r in rows])
        print("Day", d, "days", len(rows), "rows", len(X), "inputs", len(names), f"PP Moderate {out[d]['y'].mean():.1%}", "boxes in all of PP", sum(int((P[r[0]][L] >= 3).sum()) for r in rows), "in rows", int(out[d]["y"].sum()), flush=True)
    pickle.dump(out, open(D / "rows.pkl", "wb"))


def _ridge(Z, y, Zt):
    from sklearn.linear_model import LogisticRegression
    m, s = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
    f = lambda q: np.clip(np.nan_to_num((q - m) / s), -6, 6)
    return LogisticRegression(C=.02, max_iter=300).fit(f(Z), y).decision_function(f(Zt))


def _tree(Z, y, Zt):
    import lightgbm as lgb
    p = np.zeros(len(Zt))
    for s in range(3):
        q = dict(objective="binary", learning_rate=.04, num_leaves=12, min_data_in_leaf=400, lambda_l2=50, feature_fraction=.4, bagging_fraction=.6, bagging_freq=1, max_bin=63, num_threads=4, verbose=-1, seed=s)
        p += lgb.train(q, lgb.Dataset(Z, y.astype(float)), 150).predict(Zt, raw_score=True, num_threads=4)
    return p / 3


def fit():
    R = pickle.load(open(D / "rows.pkl", "rb"))
    from concurrent.futures import ProcessPoolExecutor
    J = [(g, w) for g in ("D1-2", "D3", "D4-5") for w in (0, 1)]
    with ProcessPoolExecutor(3) as ex:
        S = {}
        for r in ex.map(_job, J):
            for d, x in r.items():
                S.setdefault(d, {n: np.full(len(R[d]["v"]), np.nan) for n in "LRT"})
                for n in "LRT":
                    S[d][n][x["k"]] = x[n]
    pickle.dump(S, open(D / "scores.pkl", "wb"))


def _job(a):
    g, w = a
    R = pickle.load(open(D / "rows.pkl", "rb"))
    ds = [d for d in R if GROUP[d] == g]
    names = [n for n in R[ds[0]]["names"] if all(n in R[d]["names"] for d in ds)]
    X = np.concatenate([R[d]["X"][:, [R[d]["names"].index(n) for n in names]] for d in ds])
    v, y, dd = (np.concatenate(q) for q in ([R[d]["v"] for d in ds], [R[d]["y"] for d in ds], [np.full(len(R[d]["v"]), d) for d in ds]))
    ix = np.concatenate([np.arange(len(R[d]["v"])) for d in ds])
    o = np.array([dt.datetime.strptime(str(int(q)), "%Y%m%d").toordinal() for q in np.unique(v)])[np.unique(v, return_inverse=True)[1]]
    se, mo, dev = np.array([not cool(int(q)) for q in v]) == bool(w), v // 100, v <= LAST_DEV
    sh = [names.index(n) for n in SHORT]
    z = lambda c: (c - np.nanmean(c[se & dev])) / np.nanstd(c[se & dev])
    out = {n: np.full(len(v), np.nan) for n in "LRT"}
    out["L"] = np.nan_to_num(.5 * z(X[:, names.index("own")]) + .5 * z(X[:, names.index("lr")]), nan=-9)
    for m in np.unique(mo[se & dev]).tolist() + ["check"]:
        te = se & ((mo == m) if m != "check" else ~dev)
        if not te.any():
            continue
        tr = dev & ((o < o[te].min() - 14) | (o > o[te].max() + 14))
        k = tr & se
        out["R"][te] = _ridge(X[k][:, sh], y[k], X[te][:, sh])
        out["T"][te] = _tree(X[tr], y[tr], X[te])                      # both seasons, month is an input
    r = {}
    for d in ds:
        q = se & (dd == d)
        r[d] = {"k": ix[q], **{n: out[n][q] for n in "LRT"}}
    print(g, "warm" if w else "cool", int(se.sum()), "rows", flush=True)
    return r


def maps(score, cut, today, R, d, least):
    """{(valid, lead): map}: today's map with the Moderates redrawn: boxes with score at or above cut, Highs kept, small areas out."""
    v, i, out = R[d]["v"], R[d]["i"], {}
    for q in R[d]["days"]:
        if (q, d) not in today:
            continue
        t = np.nan_to_num(today[q, d])
        k = (v == q) & (score >= cut)
        m = np.zeros(L.sum(), bool)
        m[i[k]] = True
        m = put(m) > 0
        g = np.where(t >= .70 - E6, t, np.where(m, np.clip(t, .40, .69), np.minimum(t, .399)))
        out[q, d] = small(g, least)
    return out


def small(g, n):
    m = (g >= .40 - E6) & L
    if not m.any() or n < 2:
        return g
    lab, k = ndi.label(grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=KM) & L, structure=BOX)
    g = g.copy()
    for a in range(1, k + 1):
        q = (lab == a) & m
        if q.sum() < n and g[q].max() < .70 - E6:
            g[q] = .399
    return g


def fit2():
    """Second round: R and T for the box target and for PP Moderate within two boxes; standardised by season group."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex:
        S = {}
        for r in ex.map(_job2, [(g, w) for g in ("D1-2", "D3", "D4-5") for w in (0, 1)]):
            for d, (k, n, x) in r.items():
                S.setdefault(d, {})
                for a, q in zip(n, x):
                    S[d].setdefault(a, np.full(len(k), np.nan))[k] = q[k]
    pickle.dump(S, open(D / "scores2.pkl", "wb"))


def _job2(a):
    from scripts.s253_ne_moderates import full_truth
    g, w = a
    P, R = full_truth(), pickle.load(open(D / "rows.pkl", "rb"))
    ds = [d for d in R if GROUP[d] == g]
    names = [n for n in R[ds[0]]["names"] if all(n in R[d]["names"] for d in ds)]
    X = np.concatenate([R[d]["X"][:, [R[d]["names"].index(n) for n in names]] for d in ds])
    v, i, y, dd = (np.concatenate(q) for q in ([R[d]["v"] for d in ds], [R[d]["i"] for d in ds], [R[d]["y"] for d in ds], [np.full(len(R[d]["v"]), d) for d in ds]))
    N = {int(q): near((P[int(q)] >= 3) & L, 2)[L] for q in np.unique(v)}
    y2 = np.array([N[int(q)][j] for q, j in zip(v, i)])
    o = np.array([dt.datetime.strptime(str(int(q)), "%Y%m%d").toordinal() for q in np.unique(v)])[np.unique(v, return_inverse=True)[1]]
    se, mo, dev = np.array([not cool(int(q)) for q in v]) == bool(w), v // 100, v <= LAST_DEV
    sh = [names.index(n) for n in SHORT]
    out = {n: np.full(len(v), np.nan) for n in ("R", "T", "R2", "T2")}
    for m in np.unique(mo[se & dev]).tolist() + ["check"]:
        te = se & ((mo == m) if m != "check" else ~dev)
        if not te.any():
            continue
        tr = dev & ((o < o[te].min() - 14) | (o > o[te].max() + 14))
        for t, e in ((y, ""), (y2, "2")):
            out["R" + e][te] = _ridge(X[tr & se][:, sh], t[tr & se], X[te][:, sh])
            out["T" + e][te] = _tree(X[tr], t[tr], X[te])
    z = lambda c: (c - np.nanmean(c[se & dev])) / np.nanstd(c[se & dev])
    out["M"] = sum(z(out[n]) for n in ("R", "T", "R2", "T2")) / 4
    out["Z"] = X[:, names.index("own")].astype(float)
    r = {}
    for d in ds:
        q = dd == d
        r[d] = (se[q], list(out), [np.where(se[q], out[n][q], np.nan) for n in out])
    return r


def _grid2(a):
    """Per valid day the counts of every setting: areas, right, nothing near, touched, PP areas, boxes, right boxes."""
    g, w = a
    R, S = pickle.load(open(D / "rows.pkl", "rb")), pickle.load(open(D / "scores2.pkl", "rb"))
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
    for n in (4, 8, 15):
        out["size", 1, n] = count({k: small(q, n) for k, q in T.items()})
    for m in ("Z", "R", "T", "R2", "T2", "M"):
        x = np.concatenate([S[d][m][np.isfinite(S[d][m]) & (R[d]["v"] <= LAST_DEV) & np.array([(int(q), d) in T for q in R[d]["v"]])] for d in ds])
        for k in (.8, 1, 1.25, 1.5) + ((2, 3) if g == "D4-5" else ()):
            cut = np.sort(x)[::-1][min(int(k * n0), len(x) - 1)]
            M = {}
            for d in ds:
                M.update(maps(np.nan_to_num(S[d][m], nan=-99), cut, T, R, d, 1))
            for n in (4, 8, 15):
                out[m, k, n] = count({q: small(z, n) for q, z in M.items()})
    return a, out


def score2():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        G = dict(ex.map(_grid2, [(g, w) for g in ("D1-2", "D3", "D4-5") for w in (0, 1)]))
    pickle.dump(G, open(D / "grid2.pkl", "wb"))
    report2(G)


def report2(G):
    out = []
    qtr = lambda v: (v // 10000, (v // 100 % 100 - 1) // 3)
    for (g, w), H in G.items():
        sm_ = lambda c, f: sum((x for (v, _), x in c.items() if f(v)), np.zeros(7))
        met = lambda c: (c[1] / max(c[0], 1), c[3], c[3] / max(c[4] + c[0] - c[1], 1))
        show = lambda c: f"areas {c[0]:4.0f}, right {c[1] / max(c[0], 1):4.0%}, nothing near {c[2] / max(c[0], 1):4.0%}, PP areas touched {c[3]:3.0f} of {c[4]:.0f}, area threat {met(c)[2]:.3f}, boxes {c[5]:.0f} ({c[6]:.0f})"

        def pick(f, fam):
            b, best = met(sm_(H["today", 1, 1], f)), None
            for s, c in H.items():
                if s[0] in fam:
                    m = met(sm_(c, f))
                    if m[0] >= b[0] + .10 and m[1] >= .95 * b[1] and (best is None or m[2] > best[0]):
                        best = m[2], s
            return best and best[1]
        dev, chk = (lambda v: v <= LAST_DEV), (lambda v: v > LAST_DEV)
        out.append(f"\n{g} {'Jun-Sep' if w else 'Oct-May'}\n  today              {show(sm_(H['today', 1, 1], dev))}")
        for n in (4, 8, 15):
            out.append(f"  size rule {n:2d}       {show(sm_(H['size', 1, n], dev))}")
        for fam, nm in ((("Z", "size"), "nested, own map"), (("R", "T", "R2", "T2", "M"), "nested, models")):
            tot, used = np.zeros(7), []
            for q in sorted({qtr(v) for v, _ in H["today", 1, 1] if dev(v)}):
                s = pick(lambda v: dev(v) and qtr(v) != q, fam) or ("today", 1, 1)
                used.append(s)
                tot += sm_(H[s], lambda v: dev(v) and qtr(v) == q)
            out.append(f"  {nm:18s} {show(tot)}   chosen {used}")
            s = pick(dev, fam)
            out.append(f"     on all of it    {s} {show(sm_(H[s], dev)) if s else ''}")
            if not w and s:
                out.append(f"     CHECK fall 2026 {show(sm_(H[s], chk))}")
        if not w:
            out.append(f"     CHECK today     {show(sm_(H['today', 1, 1], chk))}")
        top = sorted(((met(sm_(c, dev))[2], s) for s, c in H.items()), reverse=True)[:6]
        out.append("  highest area threat: " + "; ".join(f"{s} {x:.3f} right {met(sm_(H[s], dev))[0]:.0%} touched {met(sm_(H[s], dev))[1]:.0f}" for x, s in top))
    print("\n".join(out))
    (C.OUTPUT / "s302b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def nums(M, P):
    R, T = areas(M, P)
    n, r, t, p = len(R), R[:, 4].sum() if len(R) else 0, (T[:, 2] > 0).sum() if len(T) else 0, len(T)
    return dict(n=n, share=r / max(n, 1), none=1 - R[:, 5].mean() if n else 0, touched=int(t), pp=p, threat=t / max(p + n - r, 1), boxes=int(R[:, 2].sum()) if n else 0, right=int(R[:, 3].sum()) if n else 0)


def today():
    """Today's map with every step in it (300), all leads, and PP v5.6."""
    from scripts.case_table import everything
    from scripts.s253_ne_moderates import full_truth
    O, *_ = everything("data/processed/s300/site")
    return {k: np.nan_to_num(g) for k, g in O.items()}, full_truth()


def score():
    R, S = pickle.load(open(D / "rows.pkl", "rb")), pickle.load(open(D / "scores.pkl", "rb"))
    O, P = today()
    out, f = [], lambda x: f"areas {x['n']:4d}, right {x['share']:4.0%}, nothing near {x['none']:4.0%}, PP areas touched {x['touched']:3d} of {x['pp']}, area threat {x['threat']:.3f}, boxes {x['boxes']} ({x['right']})"
    chosen = {}
    for g in ("D1-2", "D3", "D4-5"):
        ds = [d for d in R if GROUP[d] == g]
        for w in (0, 1):
            sel = lambda v, dev: (not cool(v)) == bool(w) and (v <= LAST_DEV) == dev
            T = {dv: {(v, d): O[v, d] for d in ds for v in R[d]["days"] if (v, d) in O and sel(v, dv)} for dv in (True, False)}
            b = {dv: nums(T[dv], P) if T[dv] else None for dv in T}
            out.append(f"\n{g} {'Jun-Sep' if w else 'Oct-May'}\n  to 9/2026   today      {f(b[True])}")
            n0 = sum(int(((q >= .40 - E6) & L).sum()) for q in T[True].values())
            best = None
            for a in "LRT":
                x = np.concatenate([S[d][a][np.array([sel(int(q), True) and (int(q), d) in O for q in R[d]["v"]])] for d in ds])
                for k in (.6, .8, 1) + ((2, 3) if g == "D4-5" else ()):
                    cut = np.sort(x)[::-1][min(int(k * n0), len(x) - 1)]
                    M = {}
                    for d in ds:
                        M.update(maps(S[d][a], cut, O, R, d, 15 if w else 4))
                    r = {dv: nums({q: m for q, m in M.items() if sel(q[0], dv)}, P) for dv in (True, False) if T[dv]}
                    ok = r[True]["share"] >= b[True]["share"] + .10 and r[True]["touched"] >= .95 * b[True]["touched"]
                    out.append(f"  to 9/2026   {a} k {k:<3}    {f(r[True])}{'  *' if ok else ''}")
                    if ok and (best is None or r[True]["threat"] > best[0]):
                        best = r[True]["threat"], a, k, r.get(False), cut
            if best and b[False]:
                out += [f"  CHECK today            {f(b[False])}", f"  CHECK {best[1]} k {best[2]}          {f(best[3])}"]
            elif b[False]:
                out.append(f"  CHECK today            {f(b[False])}")
            out.append(f"  chosen: {best[1:3] if best else 'none'}")
            chosen[g, w] = best and (best[1], best[2], best[4])
    pickle.dump(chosen, open(D / "chosen.pkl", "wb"))
    print("\n".join(out))
    (C.OUTPUT / "s302.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
