"""Section 303: scores of the arms W, E and T against the map now (VALIDATION.md 303, plan committed first). Reads saved files only.
    V2A_TAG=2run python -m scripts.s303_score base | known | other | rain | trees 0/1 | arms | beside | slights 13/45 | double          -> output/s303_<name>.txt"""
import os
import pickle
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np

from ero import config as C
from scripts import refs_last as RL
from scripts.s301_trust import E6, L, areas
from scripts.s302_moderate_model import small
from scripts.s303_tomorrows import COLS, D, LAST, day, truth, warm

GROUP, HALF = {1: "D1-3", 2: "D1-3", 3: "D1-3", 4: "D4-5", 5: "D4-5"}, 20260331
lgt = lambda p: np.log(np.clip(p, .0005, .995) / (1 - np.clip(p, .0005, .995)))
mon = lambda v: v // 10000 * 12 + v // 100 % 100
least = lambda v: 15 if warm(v) else 4
put = lambda x: (lambda g: (g.__setitem__(L, x), g)[1])(np.zeros(L.shape))


def base():
    """Today's maps (300) and 301b with the fall days, in one small file."""
    A, C2 = pickle.load(open(C.PROCESSED / "s302" / "check.pkl", "rb"))
    pickle.dump(({k: g[L].astype(np.float32) for k, g in A["now"].items() if k[0] <= LAST}, {k: g[L].astype(np.float32) for k, g in C2["301b"].items()}), open(D / "base.pkl", "wb"))
    print(len(A["now"]), "maps,", len(C2["301b"]), "with 301b")


def load():
    M, B = pickle.load(open(D / "base.pkl", "rb"))
    X = {}
    for p in sorted(D.glob("mem_[0-9]*.pkl")):
        X.update(pickle.load(open(p, "rb")))
    return M, B, X, truth()


def draw(own, mod, v):
    """The map now with its Moderates replaced by the boxes `mod`; Highs stay; small areas out."""
    hi = own >= .70 - E6
    g = np.where(hi, own, np.where(mod & (own >= .15), np.clip(own, .40, .69), np.minimum(own, .399)))
    return small(put(g), least(v))


def others(K, v, d):
    return [q for q in K if q[1] == d and warm(q[0]) == warm(v) and abs(mon(q[0]) - mon(v)) > 1]


def half(M, S, K, k=1.0, wt=.5):
    """Half our value, half another chance (both standardised), as many Moderates as our map (times k); tables without the scored month and its neighbours."""
    o, T = {}, {}
    for v, d in K:
        t = (mon(v), d)
        if t not in T:
            q = others(K, v, d)
            a, b = (np.concatenate([lgt(Y[x][M[x] >= .10]) for x in q]) for Y in (M, S))
            ms = (a.mean(), a.std(), b.mean(), b.std() + 1e-9)
            e, m = (1 - wt) * (a - ms[0]) / ms[1] + wt * (b - ms[2]) / ms[3], np.concatenate([M[x][M[x] >= .10] for x in q])
            ok = (m >= .15) & (m < .70 - E6)
            n = int(round(k * ((m >= .40 - E6) & (m < .70 - E6)).sum()))
            T[t] = ms, (np.sort(e[ok])[::-1][min(n, ok.sum()) - 1] if n else np.inf)
        ms, cut = T[t]
        e = (1 - wt) * (lgt(M[v, d]) - ms[0]) / ms[1] + wt * (lgt(S[v, d]) - ms[2]) / ms[3]
        o[v, d] = draw(M[v, d], e >= cut, v)
    return o


def step(M, F, K):
    """The frozen REFS step of 264 with another signal: (Moderates redrawn, whole map of the step)."""
    o, w, T = {}, {}, {}
    for v, d in K:
        t = (mon(v), d)
        if t not in T:
            q = others(K, v, d)
            T[t] = {f"x_{n}": x for n, x in RL.tables(np.stack([M[x] for x in q]).astype(float), np.stack([F[x] for x in q]).astype(float), [x[0] for x in q]).items()}
        b = np.nan_to_num(RL.apply("x", put(M[v, d]), put(F[v, d]), v, moderates=True, model=T[t]))[L]
        o[v, d] = draw(M[v, d], b >= .40 - E6, v)
        w[v, d] = np.nan_to_num(RL.apply("x", put(M[v, d]), put(F[v, d]), v, moderates=False, model=T[t]))
    return o, w


def count(A, P):
    """Per map: areas, right, nothing near, touched, PP areas, boxes, right boxes."""
    r, t = areas(A, P)
    c = {k: np.zeros(7) for k in A}
    for q in r:
        c[int(q[0]), int(q[1])][[0, 1, 2, 5, 6]] += [1, q[4], 1 - q[5], q[2], q[3]]
    for q in t:
        c[int(q[0]), int(q[1])][[3, 4]] += [q[2] > 0, 1]
    return c


thr = lambda n: n[..., 3] / np.maximum(n[..., 4] + n[..., 0] - n[..., 1], 1)
txt = lambda n: f"areas {n[0]:4.0f}, right {n[1] / max(n[0], 1):4.0%}, nothing near {n[2] / max(n[0], 1):4.0%}, PP areas touched {n[3]:3.0f} of {n[4]:3.0f}, area threat {thr(n):.3f}, boxes {n[5]:4.0f} ({n[6]:.0f} right)"


def weeks(Ca, Cb, K, n=2000):
    """Share of whole-week resamples in which a has the higher area threat than b."""
    w = np.array([day(v).toordinal() // 7 for v, _ in K])
    u, i = np.unique(w, return_inverse=True)
    a, b = (np.stack([np.bincount(i, [c[k][j] for k in K], len(u)) for j in range(7)], 1) for c in (Ca, Cb))
    r = np.random.default_rng(0).multinomial(len(u), np.full(len(u), 1 / len(u)), n).astype(float)
    return float((thr(r @ a) > thr(r @ b)).mean())


def report(N, K, say, ref=("now", "size 4 / 15"), split=True):
    tot = lambda c, k: sum((c[q] for q in k), np.zeros(7))
    for g in ("D1-3", "D4-5"):
        Kg = [k for k in K if GROUP[k[1]] == g]
        if not Kg:
            continue
        S = [("all", Kg)] + ([("to 3/2026", [k for k in Kg if k[0] <= HALF]), ("after", [k for k in Kg if k[0] > HALF]), ("Oct-May", [k for k in Kg if not warm(k[0])]), ("Jun-Sep", [k for k in Kg if warm(k[0])])] if split else [])
        if g == "D1-3" and split:
            S += [(f"Day {d} {n}", [k for k in Kg if k[1] == d and warm(k[0]) == w]) for w, n in ((False, "Oct-May"), (True, "Jun-Sep")) for d in (1, 2, 3)]
        for s, k in S:
            if not k:
                continue
            say(f"\n{g} {s} ({len(k)} maps)")
            for n, c in N.items():
                b = "" if n in ref or s not in ("all", "to 3/2026", "after", "Oct-May", "Jun-Sep") else "  | better than " + ", ".join(f"{r} {weeks(c, N[r], k):.0%}" for r in ref if r in N)
                say(f"  {n:22s} {txt(tot(c, k))}{b}")


def _say(name):
    out = []
    def say(s):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / f"s303_{name}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    return say


def known():
    """Part A: the converter fed with the rain that fell."""
    M, B, _, P = load()
    S, Z = {}, [np.load(D / f"known_3_{s}.npz") for s in "wc"]
    ob = np.load(D / "obs.npz")["days"]
    for z in Z:
        for v in np.unique(z["v"]):
            g, k = np.zeros(L.sum(), np.float32), z["v"] == v
            g[z["i"][k]] = z["p"][k]
            S[int(v)] = g
    K = sorted(k for k in M if k[0] in S and k[0] in P and k[0] in set(ob.tolist()))
    K = [k for k in K if k[1] <= 3]
    say = _say("known")
    A = {k: M[k] for k in K}
    X = {k: S[k[0]] for k in K}
    n = {w: sum(int(((M[k] >= .40 - E6)).sum()) for k in K if warm(k[0]) == w) for w in (True, False)}
    p = {w: sum(int((P[k[0]][L] >= 3).sum()) for k in K if warm(k[0]) == w) for w in (True, False)}
    say(f"Moderate boxes, Days 1-3: our map warm {n[True]}, cool {n[False]}; PP warm {p[True]}, cool {p[False]}")
    N = {"now": count({k: put(M[k]) for k in K}, P), "size 4 / 15": count({k: small(put(M[k]), least(k[0])) for k in K}, P), "ours + known rain": count(half(A, X, K), P)}
    for f, t in ((1.0, "our size"), (0, "PP size")):
        o = {}
        for w in (True, False):
            k_ = [k for k in K if warm(k[0]) == w]
            x = np.sort(np.concatenate([X[k] for k in k_]))[::-1]
            cut = x[(n if f else p)[w]]
            o.update({k: small(put(np.where(X[k] >= cut, .5, 0)), least(k[0])) for k in k_})
        N[f"known rain, {t}"] = count(o, P)
    report(N, K, say)


def _other(n):
    """Rain of the GEFS, AIGEFS (members, 0.5 degree) and AIFS-ENS (odds) of the 00Z run n, Days 1-5, from files we have: {(source, lead): (mean or None, share at 1 / 2 / 3 in)}."""
    import datetime as dt
    from ero import gefs
    from ero.aiens import path
    from scripts.s303_tomorrows import vd
    i, o, T = dt.datetime.strptime(str(n), "%Y%m%d"), {}, (25.4, 50.8, 76.2)
    def mem(s, q, fh):
        for d in range(1, 6):
            w = C.day_fhrs(d)
            if all(f in fh for f in w):
                x = np.nan_to_num(q[:, [fh.index(f) for f in w]].astype(np.float32)).sum(1)
                o[s, d] = np.stack([x.mean(0)[L], *((x >= t).mean(0)[L] for t in T)]).astype(np.float32)
    try:
        c = gefs.load_cycle(i, ext=True)
        mem("GEFS", c["mem_apcp"], [int(f) for f in c["fhrs"]])
    except FileNotFoundError:
        pass
    if path("aigefs", i).exists():
        with np.load(path("aigefs", i)) as z:
            mem("AIGEFS", z["mem_apcp"], [int(f) for f in z["fhrs"]])
    if path("aifsens_ep", i).exists():
        with np.load(path("aifsens_ep", i)) as z:
            t, p = list(z["thresholds_mm"]), z["prob"].astype(np.float32)
            for d in range(1, 6):
                a = {k: np.nan_to_num(p[t.index(k), d - 1][L]) / 100 for k in (10, 25, 50, 100)}
                g = np.exp(.5 * (np.log(a[50] + .005) + np.log(a[100] + .005)))              # 75 mm is not posted: between 50 and 100
                o["AIFS-ENS", d] = np.stack([a[10] + a[25] + a[50] + a[100], a[25] + 1e-3 * a[10], a[50] + 1e-3 * a[25], g + 1e-3 * a[50]]).astype(np.float32)
    return {(vd(n, d - 1), d, s): x for (s, d), x in o.items()}


def other():
    """Saves the rain of the other ensembles for all nights (part A of the rain question)."""
    from concurrent.futures import ProcessPoolExecutor
    from scripts.s303_tomorrows import vd
    N = [v for v in (vd(20250702, k) for k in range(600)) if v <= LAST]
    o = {}
    with ProcessPoolExecutor(5) as ex:
        for r in ex.map(_other, N, chunksize=8):
            o.update(r)
    pickle.dump(o, open(D / "other_rain.pkl", "wb"))
    print({s: sum(k[2] == s for k in o) for s in ("GEFS", "AIGEFS", "AIFS-ENS")})


def rain():
    """Threat score of the largest 24-h rain of the box at 1, 2, 3 in; every source draws as many boxes as were seen (by season and lead)."""
    _, _, X, _ = load()
    O, z = pickle.load(open(D / "other_rain.pkl", "rb")), np.load(D / "obs.npz")
    days, ob = set(z["days"].tolist()), {}
    k = z["v"] >= 20250702
    v_, i_, m_ = z["v"][k], z["i"][k], np.expm1(z["X"][k, 0])
    for v in np.unique(v_):
        g, q = np.zeros(L.sum(), np.float32), v_ == v
        g[i_[q]] = m_[q]
        ob[int(v)] = g
    say, SRC = _say("rain"), ("GEFS", "AIGEFS", "AIFS-ENS")
    for d in range(1, 6):
        for w in (False, True):
            K = [v for v, e in X if e == d and warm(v) == w and v in days and all((v, d, s) in O for s in SRC)]
            wk = np.array([day(v).toordinal() // 7 for v in K])
            u, j = np.unique(wk, return_inverse=True)
            R = np.random.default_rng(0).multinomial(len(u), np.full(len(u), 1 / len(u)), 1000).astype(float)
            Y = np.stack([ob.get(v, np.zeros(L.sum(), np.float32)) for v in K])
            say(f"\nDay {d} {'Jun-Sep' if w else 'Oct-May'} ({len(K)} days)")
            for t in (1, 2, 3):
                y, F = Y >= 25.4 * t, {}
                F["WN2 mean"] = np.stack([X[v, d][COLS.index("mean")] for v in K])
                F["WN2 share"] = np.stack([X[v, d][COLS.index(f"in{t}")] for v in K]) + 1e-4 * F["WN2 mean"]
                for s in SRC:
                    A = np.stack([O[v, d, s] for v in K])
                    F[f"{s} mean" if s != "AIFS-ENS" else "AIFS-ENS odds sum"], F[f"{s} share"] = A[:, 0], A[:, t] + (1e-4 * A[:, 0] if s != "AIFS-ENS" else 0)
                E, line = {}, []
                for n, f in F.items():
                    m = f >= np.sort(f.ravel())[::-1][y.sum() - 1]
                    c = np.stack([np.bincount(j, x, len(u)) for x in ((m & y).sum(1), (m | y).sum(1))], 1)
                    E[n] = c
                    line.append(f"{n} {c[:, 0].sum() / c[:, 1].sum():.3f}")
                b = lambda a, c: ((R @ E[a])[:, 0] / (R @ E[a])[:, 1] > (R @ E[c])[:, 0] / (R @ E[c])[:, 1]).mean()
                say(f"  {t} in ({int(y.sum())} boxes): " + ", ".join(line) + "  | WN2 share above " + ", ".join(f"{s} {b('WN2 share', s + ' share'):.0%}" for s in SRC))


def pick(M, Z, K, k=1.0):
    """Moderates where the score Z is highest, as many as our map has (times k); cut from the other months of the season."""
    o, T = {}, {}
    for v, d in K:
        t = (mon(v), d)
        if t not in T:
            q = others(K, v, d)
            z, m = np.concatenate([Z[x] for x in q]), np.concatenate([M[x] for x in q])
            ok = (m >= .15) & (m < .70 - E6) & np.isfinite(z)
            n = int(round(k * ((m >= .40 - E6) & (m < .70 - E6)).sum()))
            T[t] = np.sort(z[ok])[::-1][min(n, ok.sum()) - 1] if n and ok.any() else np.inf
        o[v, d] = draw(M[v, d], np.nan_to_num(Z[v, d], nan=-99) >= T[t], v)
    return o


def _tree(a):
    """Arm T: trees and ridge of 302 for one lead group and season, left-out months (two weeks apart), with (new=1) or without (0) the WeatherNext columns."""
    from scripts import s302_moderate_model as S
    g, w, new = a
    _, _, X_, P = load()
    R = pickle.load(open(S.D / "rows.pkl", "rb"))
    ds = [d for d in R if S.GROUP[d] == g]
    names = [n for n in R[ds[0]]["names"] if all(n in R[d]["names"] for d in ds)]
    ok = {d: np.array([(int(v), d) in X_ for v in R[d]["v"]]) for d in ds}
    X = np.concatenate([R[d]["X"][ok[d]][:, [R[d]["names"].index(n) for n in names]] for d in ds])
    v, i, y = (np.concatenate([R[d][n][ok[d]] for d in ds]) for n in ("v", "i", "y"))
    dd = np.concatenate([np.full(ok[d].sum(), d) for d in ds])
    sh = [names.index(n) for n in S.SHORT]
    if new:
        c = [COLS.index(n) for n in ("E3", "E3n", "mean", "ffg")]
        q = np.stack([X_[int(a_), int(b_)][c, int(j)] for a_, b_, j in zip(v, dd, i)])
        q = np.stack([lgt(q[:, 0]), lgt(q[:, 1]), np.log1p(q[:, 2]), q[:, 3]], 1).astype(np.float32)
        sh += list(range(X.shape[1], X.shape[1] + 4))
        X = np.concatenate([X, q], 1)
    N = {int(q): S.near((P[int(q)] >= 3) & L, 2)[L] for q in np.unique(v)}
    y2 = np.array([N[int(q)][j] for q, j in zip(v, i)])
    o, se, mo = np.array([day(int(q)).toordinal() for q in v]), np.array([warm(int(q)) for q in v]) == bool(w), v // 100
    out = {n: np.full(len(v), np.nan) for n in ("R", "T", "R2", "T2")}
    for m in np.unique(mo[se]):
        te = se & (mo == m)
        tr = (o < o[te].min() - 14) | (o > o[te].max() + 14)
        for s, e in ((y, ""), (y2, "2")):
            out["R" + e][te] = S._ridge(X[tr & se][:, sh], s[tr & se], X[te][:, sh])
            out["T" + e][te] = S._tree(X[tr], s[tr], X[te])
    z = sum((c - np.nanmean(c[se])) / np.nanstd(c[se]) for c in out.values()) / 4
    r = {}
    for a_ in np.unique(v[se]):
        for d in ds:
            k = se & (v == a_) & (dd == d)
            if k.any():
                x = np.full(L.sum(), np.nan, np.float32)
                x[i[k]] = z[k]
                r[int(a_), d] = x
    print(a, int(se.sum()), "rows", flush=True)
    return r


def trees(new):
    """Fits arm T with (1) or without (0) the new columns."""
    from concurrent.futures import ProcessPoolExecutor
    o = {}
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(_tree, [(g, w, int(new)) for g in ("D1-2", "D4-5", "D3") for w in (1, 0)]):
            o.update(r)
    pickle.dump(o, open(D / f"trees_{new}.pkl", "wb"))


def arms():
    """The candidates against the map now and the size rule; marks of the plan."""
    M, B, X, P = load()
    K = sorted(k for k in X if k in M and k[0] in P and np.isfinite(X[k][COLS.index("ffg")]).any())
    say = _say("arms")
    say(f"{len(K)} maps of {len(M)}; without guidance or rain {sum(k not in K for k in M)}")
    c = lambda n: {k: X[k][COLS.index(n)] for k in K}
    M = {k: M[k] for k in K}
    W, _ = step(M, {k: np.nan_to_num(x) for k, x in c("ffg").items()}, K)
    N = {"now": {k: put(M[k]) for k in K}, "size 4 / 15": {k: small(put(M[k]), least(k[0])) for k in K}, "W": W, "E": half(M, c("E3"), K), "E 2x": half(M, c("E3"), K, 2.)}
    for n, s in (("0", "T without"), ("1", "T with")):
        f = D / f"trees_{n}.pkl"
        if f.exists():
            Z = pickle.load(open(f, "rb"))
            k = [q for q in K if q in Z]
            r = pick(M, Z, k)
            N[s] = {q: r.get(q, N["size 4 / 15"][q]) for q in K}
    pickle.dump(N, open(D / "arms.pkl", "wb"))
    N = {n: count(g, P) for n, g in N.items()}
    tot = lambda n, k: sum((N[n][q] for q in k), np.zeros(7))
    for g in ("D1-3", "D4-5"):
        Kg = [k for k in K if GROUP[k[1]] == g]
        for a in ("W", "E") + (("E 2x",) if g == "D4-5" else ()):
            t = {}
            for s, k in (("all", Kg), ("first half", [q for q in Kg if q[0] <= HALF]), ("second half", [q for q in Kg if q[0] > HALF])):
                n, b, z = tot(a, k), tot("now", k), tot("size 4 / 15", k)
                p = [weeks(N[a], N[r], k) for r in ("now", "size 4 / 15")]
                t[s] = thr(n) > thr(b) and thr(n) > thr(z) and (s != "all" or min(p) >= .90) and n[1] / max(n[0], 1) >= b[1] / max(b[0], 1) and (s != "all" or n[3] >= .95 * b[3])
                say(f"{g} {a:5s} {s:12s} area threat {thr(n):.3f} (now {thr(b):.3f}, size rule {thr(z):.3f}; better in {p[0]:.0%} / {p[1]:.0%}), right {n[1] / max(n[0], 1):.0%} ({b[1] / max(b[0], 1):.0%}), touched {n[3]:.0f} ({b[3]:.0f}) {'ok' if t[s] else 'no'}")
            say(f"  => {a} {g}: {'PASS' if all(t.values()) else 'FAIL'}")
    report(N, K, say)


def beside():
    """Reading only: the arms beside 301b on valid 10/1-12/17/2026, Days 1-3, and the mean of the REFS and WeatherNext signals in the same step."""
    from scripts.refs_moderates import _base
    M, B, X, P = load()
    N = pickle.load(open(D / "arms.pkl", "rb"))
    mix = {}
    for d in (1, 2, 3):
        V, p, F, Rr = _base(d)
        k = [i for i, v in enumerate(V) if (v, d) in X and np.isfinite(X[v, d][COLS.index("ffg")]).any()]
        V, p, F = [V[i] for i in k], p[k], F[k]
        if d == 3 and Rr is not None:
            F = RL._rank(Rr[k].ravel(), np.quantile(Rr[k], RL.Q), np.quantile(F, RL.Q)).reshape(F.shape)
        S = np.nan_to_num(np.stack([X[v, d][COLS.index("ffg")] for v in V])).astype(float)
        S = .5 * F + .5 * RL._rank(S.ravel(), np.quantile(S, RL.Q), np.quantile(F, RL.Q)).reshape(S.shape)
        mo = np.array([v // 100 for v in V])
        for m in np.unique(mo):
            j = np.flatnonzero((mo != m) & (np.array([RL.season(v) for v in V]) == RL.season(int(m) * 100 + 1)))
            if len(j) < 15:
                continue
            T = {f"x_{n}": x for n, x in RL.tables(p[j], S[j], [V[i] for i in j]).items()}
            for i in np.flatnonzero(mo == m):
                v = V[i]
                if (v, d) in M:
                    b = np.nan_to_num(RL.apply("x", put(p[i]), put(S[i]), v, moderates=True, model=T))[L]
                    mix[v, d] = draw(M[v, d], b >= .40 - E6, v)
    K = sorted(k for k in B if k in mix and k in N["now"] and 20261001 <= k[0] <= LAST and k[0] in P)
    say = _say("beside")
    N = {n: N[n] for n in ("now", "size 4 / 15", "W", "E", "T without", "T with") if n in N}
    N["301b"], N["REFS + WN2"] = {k: put(B[k]) for k in K}, mix
    C_ = {n: count({k: g[k] for k in K}, P) for n, g in N.items()}
    for s, k in [("Days 1-3", K)] + [(f"Day {d}", [q for q in K if q[1] == d]) for d in (1, 2, 3)]:
        say(f"\n{s} ({len(k)} maps, valid 10/1-12/17/2026)")
        for n, c in C_.items():
            say(f"  {n:12s} {txt(sum((c[q] for q in k), np.zeros(7)))}" + ("" if s != "Days 1-3" or n == "301b" else f"  | 301b better in {weeks(C_['301b'], c, k):.0%}"))


def slights(lead):
    """Second question of the plan: Marginals and Slights redrawn by the same step W (Moderates as now), scorecard 225, one lead group ("13" or "45")."""
    from scripts.s200_score import truth as T
    from scripts.s225_scorecard import card
    M, _, X, P = load()
    K = sorted(k for k in X if k in M and k[0] in P and str(k[1]) in ("123" if lead == "13" else "45") and np.isfinite(X[k][COLS.index("ffg")]).any())
    M = {k: M[k] for k in K}
    _, w = step(M, {k: np.nan_to_num(X[k][COLS.index("ffg")]) for k in K}, K)
    _, UR, W = T()
    out, A = [], {k: put(M[k]) for k in K}
    for n, f in (("all year", lambda v: True), ("Oct-May", lambda v: not warm(v)), ("Jun-Sep", warm)):
        card(f"step W, Days {lead[0]}-{lead[1]}, {n}", {k: g for k, g in A.items() if f(k[0])}, w, P, UR, W, out)
    (C.OUTPUT / f"s303_slights_{lead}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def double():
    """Added after the arms were seen, reading only: our own map with twice the Moderate boxes, next to arm E with twice the boxes (does the new rain help, or just more red?)."""
    M, _, X, P = load()
    K = sorted(k for k in X if k in M and k[0] in P and np.isfinite(X[k][COLS.index("ffg")]).any())
    M = {k: M[k] for k in K}
    N = {"now": {k: put(M[k]) for k in K}, "own map 2x": pick(M, M, K, 2.), "E 2x": pickle.load(open(D / "arms.pkl", "rb"))["E 2x"]}
    report({n: count(g, P) for n, g in N.items()}, K, _say("double"), ref=("now", "own map 2x"))


if __name__ == "__main__":
    if sys.argv[1] in ("trees",):
        trees(sys.argv[2])
        sys.exit()
    {"arms": arms, "beside": beside, "slights": slights, "double": double, "base": base, "known": known, "other": other, "rain": rain}[sys.argv[1]](*sys.argv[2:])
