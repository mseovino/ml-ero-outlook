"""Section 268: what would raise the ceiling (VALIDATION.md 268, plan committed first).
    V2A_TAG=2run python -m scripts.s268_ceiling build | info warm|cool pp2|pp3 | infosum | witnesses | near"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

PR, D = C.PROCESSED, C.PROCESSED / "s268"
L = grid.land_mask()
IY, IX = np.where(L)
BASE = ["e1", "e2", "f1", "f2"]
RAIN = ["a1", "a2", "q24", "q24_1", "q24_2", "q6", "q6_1", "q6_2"]
GROUND = ["g3", "d30", "d60", "n30", "n60", "frz"]
PLACE = ["lat", "lon", "pop", "urb", "relief", "q2"]
ARMS = {"R1": BASE, "R2": BASE + RAIN, "G": BASE + RAIN + GROUND, "P": BASE + RAIN + PLACE, "S": BASE + RAIN + ["month"], "ALL": BASE + RAIN + GROUND + PLACE + ["month"], "X": BASE + RAIN + GROUND + PLACE + ["month"]}
day = lambda v: dt.datetime.strptime(str(v), "%Y%m%d").date()
warm = lambda v: 6 <= v // 100 % 100 <= 9


def sm(g, s):
    w = np.maximum(ndi.gaussian_filter(L.astype(float), s, mode="constant"), .02)
    return ndi.gaussian_filter(np.where(L, np.nan_to_num(g), 0).astype(float), s, mode="constant") / w


def boxes():
    from ero import mrms as M
    i, j = np.round((50 - M.BOX_LATS) * 2).astype(int), np.round((M.BOX_LONS + 125) * 2).astype(int)
    I, J = np.meshgrid(i, j, indexing="ij")
    ok = (I >= 0) & (I < L.shape[0]) & (J >= 0) & (J < L.shape[1])
    k = (I * L.shape[1] + J)[ok]
    return ok, k, np.maximum(np.bincount(k, minlength=L.size), 1)


def one(v):
    from ero import features3, stage4
    with np.load(PR / "mrms" / f"mrms_{v}.npz") as z:
        if int(z["n_ffg"]) < 6 or int(z["n_ari"]) < 6:
            return v, None
        e, a = z["ffg"].astype(float), z["ari"].astype(float)
    x = stage4.load_day(day(v))
    if x is None:
        return v, None
    ok, k, n = boxes()
    share = lambda g: (np.bincount(k, g[ok], L.size) / n / 100).reshape(L.shape)
    E, A, (q24, _), (_, q6) = share(e), share(a), features3._to_grid(x[0]), features3._to_grid(x[1])
    frz, p = np.zeros(L.shape), PR / "ptype" / f"ptype_{v}.npz"
    if p.exists():
        with np.load(p) as z:
            f, t = (np.bincount(k, np.nan_to_num(z[c]).astype(float)[ok], L.size).reshape(L.shape) for c in ("frozen_mm", "typed_mm"))
        frz = np.where(t > 0, f / np.maximum(t, 1e-6), 0)
    q24, q6 = np.log1p(np.nan_to_num(q24)), np.log1p(np.nan_to_num(q6))
    o = {"f0": E, "e1": np.sqrt(sm(E, 1)), "e2": np.sqrt(sm(E, 2)), "f1": sm(E > 0, 1), "f2": sm(E > 0, 2), "a1": np.sqrt(sm(A, 1)), "a2": np.sqrt(sm(A, 2)), "q24": q24, "q24_1": sm(q24, 1), "q24_2": sm(q24, 2),
         "q6": q6, "q6_1": sm(q6, 1), "q6_2": sm(q6, 2), "frz": frz}
    return v, {c: g[IY, IX].astype(np.float32) for c, g in o.items()}


def ground(V):
    """Rain before the day: last 3 days up to the day before (g3) or two days before (h3); 30 / 60 days up to two days before, and against normal (2002-2021)."""
    z = np.load(PR / "st4_cell_daily.npz")
    d0 = day(int(z["dates"][0])).toordinal()
    t = np.array([day(int(v)).toordinal() - d0 for v in z["dates"]])
    Q = np.zeros((t.max() + 1, len(IY)), np.float32)
    Q[t] = np.nan_to_num(z["q"].reshape(-1, *L.shape)[:, IY, IX])
    c = np.concatenate([np.zeros((1, Q.shape[1])), np.cumsum(Q, 0, dtype=float)])
    past = lambda i, n, lag: c[np.minimum(i - lag + 1, len(Q))] - c[np.maximum(np.minimum(i - lag + 1, len(Q)) - n, 0)]      # n days ending `lag` days before
    i = np.array([day(v).toordinal() - d0 for v in V])
    o = {"g3": past(i, 3, 1), "h3": past(i, 3, 2)}
    for n in (30, 60):
        x = past(i, n, 2)
        j = np.arange(90, day(20210831).toordinal() - d0)
        doy = np.array([dt.date.fromordinal(int(k) + d0).timetuple().tm_yday for k in j])
        R, u = past(j, n, 2), np.array([day(v).timetuple().tm_yday for v in V])
        m = np.stack([R[np.minimum(np.abs(doy - k), 366 - np.abs(doy - k)) <= 10].mean(0) for k in range(1, 367)])
        o[f"d{n}"], o[f"n{n}"] = np.log1p(x), np.log((x + 5) / (m[u - 1] + 5))
    o["g3"], o["h3"] = np.log1p(o["g3"]), np.log1p(o["h3"])
    return {k: x.astype(np.float32) for k, x in o.items()}


def place():
    from scripts.s220_misses import population
    pop, z = np.log10(population() + 1), np.load(PR / "st4_q2_filled.npz")["q2"]
    o = {"lat": grid.LAT2D, "lon": grid.LON2D, "pop": pop, "urb": np.load(PR / "urban_frac.npz")["u_frac"], "relief": np.load(PR / "s132_terrain.npz")["relief_log"], "q2": z}
    return {k: np.nan_to_num(np.asarray(x)[IY, IX]).astype(np.float32) for k, x in o.items()}


def build():
    from concurrent.futures import ProcessPoolExecutor
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    P, W = full_truth(), truth()[2]
    V = [v for v in sorted(P) if 20210901 <= v <= 20260930 and v in W and (PR / "mrms" / f"mrms_{v}.npz").exists()]
    with ProcessPoolExecutor(6) as ex:
        R = dict(ex.map(one, V, chunksize=20))
    n, V = len(V), [v for v in V if R[v] is not None]
    T = {k: np.stack([R[v][k] for v in V]) for k in R[V[0]]}
    T.update(ground(V))
    T.update({f"place_{k}": x for k, x in place().items()})
    np.savez_compressed(D / "table.npz", v=np.array(V), pp=np.stack([P[v][L] for v in V]).astype(np.uint8), w=np.stack([W[v][L] for v in V]).astype(np.uint8), **T)
    print(len(V), "days of", n, V[0], V[-1], "PP Slight boxes", int((np.stack([P[v][L] for v in V]) >= 2).sum()))


def table():
    z = np.load(D / "table.npz")
    return {k: z[k] for k in z.files}


def csi(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def fit(X, y, thr=3, rounds=150):
    import lightgbm as lgb
    return lgb.train(dict(objective="binary", learning_rate=.07, num_leaves=31, min_data_in_leaf=400, lambda_l2=20, feature_fraction=.7, bagging_fraction=.6, bagging_freq=1, max_bin=63, num_threads=thr, verbose=-1, seed=0),
                     lgb.Dataset(X, y), rounds)


def info(season, target):
    """Part A: out-of-year flood areas from observed information; saves the score field of every arm."""
    T = table()
    V = T["v"]
    k = np.array([warm(v) == (season == "warm") for v in V])
    V, n = V[k], T["pp"].shape[1]
    y = {"pp2": T["pp"][k] >= 2, "pp3": T["pp"][k] >= 3}[target]
    yr = np.array([v // 10000 - (v // 100 % 100 < 9) for v in V])                       # September-August
    reg = np.array(json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())["cell_region"], object).reshape(L.shape).astype(str)[L]
    sh, rng = np.arange(n), np.random.default_rng(0)
    for r in np.unique(reg):
        i = np.flatnonzero(reg == r)
        sh[i] = rng.permutation(i)
    wet = T["q24_2"][k] > np.log1p(.5)                                                   # half a millimetre nearby
    day_i, cell_i = np.where(wet)

    def col(c, arm):
        if c in PLACE:
            return T[f"place_{c}"][sh if arm == "X" else np.arange(n)][cell_i]
        return (V[day_i] // 100 % 100).astype(np.float32) if c == "month" else T[c][k][wet]
    out = {"R0": T["e2"][k].astype(np.float32)}
    yy = y[wet]
    for arm, cs in ARMS.items():
        X, s = np.stack([col(c, arm) for c in cs], 1), np.full(y.shape, -20., np.float32)
        o = np.zeros(len(yy), np.float32)
        for f in np.unique(yr):
            te = (yr == f)[day_i]
            o[te] = fit(X[~te], yy[~te]).predict(X[te], raw_score=True)
        s[wet] = o
        out[arm] = s
    np.savez_compressed(D / f"info_{season}_{target}.npz", v=V, y=y, w=T["w"][k] > 0, **out)
    print(season, target, len(V), "days, share of truth boxes left out as dry", round(1 - yy.sum() / y.sum(), 4))


def infosum():
    out, B = [], 2000
    for season in ("warm", "cool"):
        for target in ("pp2", "pp3"):
            z = np.load(D / f"info_{season}_{target}.npz")
            y, w, V = z["y"], z["w"], z["v"]
            yr = np.array([v // 10000 - (v // 100 % 100 < 9) for v in V])
            wk = np.unique([day(int(v)).toordinal() // 7 for v in V], return_inverse=True)[1]
            R = np.random.default_rng(0).integers(0, wk.max() + 1, (B, wk.max() + 1))
            H = {}
            out.append(f"{season}, {'Slight or higher' if target == 'pp2' else 'Moderate or higher'}: {len(V)} days, {y.sum()} PP boxes")
            for a in ("R0", *ARMS):
                x = z[a].astype(float)
                m = x >= np.partition(x.ravel(), -y.sum())[-y.sum()]
                q = np.stack([np.bincount(wk, c.sum(1), wk.max() + 1) for c in (m & y, m | y)], 1)
                H[a] = q
                g = ""
                if a not in ("R0", "R1"):
                    b, c = (H[j][R].sum(1) for j in ("R2" if a != "R2" else "R1", a))
                    d = c[:, 0] / c[:, 1] - b[:, 0] / b[:, 1]
                    g = f" ({'over R2' if a != 'R2' else 'over R1'} {q.sum(0)[0] / q.sum(0)[1] - H['R2' if a != 'R2' else 'R1'].sum(0)[0] / H['R2' if a != 'R2' else 'R1'].sum(0)[1]:+.3f}, P {np.mean(d > 0):.0%})"
                yrs = [csi(m[k], y[k]) for f in np.unique(yr) for k in [yr == f]]
                xw = x >= np.partition(x.ravel(), -w.sum())[-w.sum()]
                out.append(f"  {a:4s} {csi(m, y):.3f}{g} | by year " + " ".join(f"{t:.2f}" for t in yrs) + (f" | warnings {csi(xw, w):.3f}" if target == "pp2" else ""))
    print("\n".join(out))
    (C.OUTPUT / "s268_info.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


CONV = ["e1", "e2", "f1", "f2", "q24", "q24_1", "q24_2", "q6", "q6_1", "q6_2", "h3", "d30", "d60", "n30", "n60", *PLACE, "month"]
vd = lambda v, k: int(f"{day(v) + dt.timedelta(days=k):%Y%m%d}")


def reports():
    from scripts.s124_pp import iem_flash
    return iem_flash()


def convert(season):
    """Part B converter: chance of a warning or flood report from observed rain, ground, place and month; days up to 2025-06-30."""
    T, F = table(), reports()
    k = np.array([warm(v) == (season == "warm") and v <= 20250630 for v in T["v"]])
    V, wet = T["v"][k], T["q24_2"][k] > np.log1p(.5)
    y = (T["w"][k] > 0) | np.stack([F[v][L] if v in F else np.zeros(L.sum(), bool) for v in V.tolist()]).astype(bool)
    i, j = np.where(wet)
    X = np.stack([T[f"place_{c}"][j] if c in PLACE else (V[i] // 100 % 100).astype(np.float32) if c == "month" else T[c][k][wet] for c in CONV], 1)
    fit(X, y[wet], 5).save_model(str(D / f"conv_{season}.txt"))
    q = np.linspace(0, 1, 20001)
    np.savez_compressed(D / f"conv_{season}_q.npz", **{c: np.quantile(T[c][k], q).astype(np.float32) for c in CONV[:10]})      # observed distribution of every rain feature
    print(season, len(V), "days", V[0], V[-1], "share of impact boxes", round(float(y.mean()), 5))


def chance(V, R):
    """Converter output (days x land cells) for rain features R {name: days x cells}."""
    import lightgbm as lgb
    G, pl, out = ground(V), place(), np.zeros((len(V), len(IY)))
    for s in ("warm", "cool"):
        k = np.array([warm(v) == (s == "warm") for v in V])
        if k.any():
            X = np.stack([np.broadcast_to(pl[c], (k.sum(), len(IY))).ravel() if c in PLACE else np.repeat([v // 100 % 100 for v in np.array(V)[k]], len(IY)) if c == "month" else (R[c] if c in R else G[c])[k].ravel()
                          for c in CONV], 1).astype(np.float32)
            p = lgb.Booster(model_file=str(D / f"conv_{s}.txt")).predict(X, num_threads=4).reshape(k.sum(), -1)
            out[k] = np.where(R["q24_2"][k] > np.log1p(.5), p, 0)
    return out


def ranked(V, X):
    """Forecast features onto the observed distribution of their season."""
    o = {}
    for c, x in X.items():
        o[c] = np.zeros_like(x)
        for s in ("warm", "cool"):
            k = np.array([warm(v) == (s == "warm") for v in V])
            if k.any():
                q = np.load(D / f"conv_{s}_q.npz")[c]
                r = np.sort(x[k].ravel())
                a, b = (np.searchsorted(r, x[k], e) for e in ("left", "right"))
                o[c][k] = np.interp((a + b) / 2 / len(r), np.linspace(0, 1, len(q)), q)
    return o


def hrrr(d, V):
    """HRRR 24-h mean rain and largest 3-h rain per day, as section 226 (Day 1: mean of the 18Z and 00Z runs; Day 2: 12Z run)."""
    from scripts.s200_rrfs_d2 import load as d2, rain
    if d == 2:
        H = d2("hrrr")
        return {v: (H[v]["tot"].astype(float), H[v]["pk3"].astype(float)) for v in V if v in H}
    o = {}
    for f in ("hrrr", "hrrr_live", "hrrr_s212"):
        for v in V:
            p = PR / f / f"hrrr_d1_{v}.npz"
            if v not in o and p.exists():
                with np.load(p) as z:
                    R = [r for r in (rain(z[f"{i}_mean"], z[f"{i}_max"]) for i in (f"{vd(v, -1)}18", f"{v}00") if f"{i}_mean" in z.files) if r is not None]
                if R:
                    o[v] = tuple(np.mean([r[c] for r in R], 0) for c in ("tot", "pk3"))
    return o


def partb(d):
    from ero import features3, stage4
    from scripts import s226_hrrr_last as H6
    from scripts.s225_scorecard import card
    from scripts.s227_smooth import B23, smooth
    d = int(d)
    B, P, UR, W, RF, signal = H6.load(d)
    sg, ref = np.load(H6.D / "sig.npz"), {s: np.sort(np.concatenate([x for v, x in RF.items() if H6.sea(v) == s])) for s in "wc"}
    put = lambda x: (lambda g: (g.__setitem__((IY, IX), x), g)[1])(np.zeros(L.shape))

    def as_refs(V, x):                                                                   # onto the REFS signal's distribution, as every 226 signal
        o = np.zeros_like(x)
        for s in "wc":
            k = np.array([H6.sea(v) == s for v in V])
            r = np.sort(x[k].ravel())
            o[k] = np.interp(np.searchsorted(r, x[k]) / max(len(r), 1), np.linspace(0, 1, len(ref[s])), ref[s])
        return o

    def feats(V, sig_, tot, six):
        o = {"q24": tot, "q6": six}
        for c, x in (("q24", tot), ("q6", six)):
            for s in (1, 2):
                o[f"{c}_{s}"] = np.stack([sm(put(y), s)[IY, IX] for y in x])
        for s in (1, 2):
            o[f"e{s}"] = o[f"f{s}"] = np.stack([sm(put(y), s)[IY, IX] for y in sig_])
        return o
    out, days, res = [], sorted(v for v in B if 20250702 <= v <= H6.END), {}
    for nm in ("HRRR", "OBSERVED"):
        K = f"H{d}" if nm == "HRRR" else "O"
        if nm == "HRRR":
            h = hrrr(d, days)
            V = [v for v in days if v in h and f"{K}_{v}" in sg.files]
            R = ranked(V, feats(V, np.stack([sg[f"{K}_{v}"] for v in V]).astype(float), *(np.stack([np.log1p(np.nan_to_num(h[v][i]))[IY, IX] for v in V]) for i in (0, 1))))
        else:
            V, S4, E = [v for v in days if f"{K}_{v}" in sg.files], {}, {}
            for v in V:
                x = stage4.load_day(day(v))
                if x is not None:
                    S4[v] = features3._to_grid(x[0])[0], features3._to_grid(x[1])[1]
                    with np.load(PR / "s220" / f"ffg_{v}.npz") as z:
                        E[v] = np.nan_to_num(z["f100"]).astype(float)
            V = [v for v in V if v in S4]
            R = feats(V, np.zeros((len(V), len(IY))), *(np.stack([np.log1p(np.nan_to_num(S4[v][i]))[IY, IX] for v in V]) for i in (0, 1)))
            for s in (1, 2):
                R[f"e{s}"], R[f"f{s}"] = np.stack([np.sqrt(sm(E[v], s))[IY, IX] for v in V]), np.stack([sm(E[v] > 0, s)[IY, IX] for v in V])
        X, p = signal(K), np.stack([B[v] for v in V])
        arms = {"rain / FFG": np.stack([X[v] for v in V]).astype(float), "learned": as_refs(V, chance(V, R))}
        q = {a: H6.step(p, smooth(F, V, 2), V, B23)[0] for a, F in arms.items()}
        res[nm] = V, p, q
        A = {v: put(x) for v, x in zip(V, p)}
        for a, x in q.items():
            b = {v: put(y) for v, y in zip(V, x)}
            for h, k in (("all", "wc"), ("warm", "w"), ("cool", "c")):
                card(f"Day {d} {nm}, {a}, {h}", {v: A[v] for v in V if H6.sea(v) in k}, b, P, UR, W, out)
    out.append("--- learned against rain / FFG in the same step")
    for nm, (V, p, q) in res.items():
        wk, S = np.unique([day(v).toordinal() // 7 for v in V], return_inverse=True)[1], np.array([H6.sea(v) for v in V])
        R = np.random.default_rng(0).integers(0, wk.max() + 1, (2000, wk.max() + 1))
        for t, T in (("PP Slight+", [P[v][L] >= 2 for v in V]), ("warnings", [W[v][L] > 0 for v in V])):
            T = np.stack(T)
            H = {a: np.stack([np.bincount(wk, c.sum(1), wk.max() + 1) for c in ((x >= .15) & T, (x >= .15) | T)], 1) for a, x in (("live", p), *q.items())}
            c = {a: h.sum(0)[0] / h.sum(0)[1] for a, h in H.items()}
            b = {a: h[R].sum(1)[:, 0] / h[R].sum(1)[:, 1] for a, h in H.items()}
            se = " | ".join(f"{n} " + " ".join(f"{csi(x[S == k] >= .15, T[S == k]):.3f}" for x in (p, *q.values())) for n, k in (("warm", "w"), ("cool", "c")))
            out.append(f"Day {d} {nm} {t}, {len(V)} days: live {c['live']:.4f}, rain / FFG {c['rain / FFG']:.4f}, learned {c['learned']:.4f}; learned above rain / FFG P {np.mean(b['learned'] > b['rain / FFG']):.0%}, above live P {np.mean(b['learned'] > b['live']):.0%} | live, FFG, learned: {se}")
    np.savez_compressed(D / f"partb_{d}.npz", **{f"{nm}_{k}": x for nm, (V, p, q) in res.items() for k, x in (("V", np.array(V)), ("live", p), ("ffg", q["rain / FFG"]), ("learned", q["learned"]))})
    (C.OUTPUT / f"s268_partb_{d}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[out.index("--- learned against rain / FFG in the same step"):]))


def witnesses():
    """How far two ways of verifying the same day agree: PP's smoothing and Slight line on warnings alone, reports alone, radar rain over FFG alone."""
    from scripts.s124_pp import gauss
    T, F, out = table(), reports(), []
    put = lambda x: (lambda g: (g.__setitem__((IY, IX), x), g)[1])(np.zeros(L.shape))
    V = [int(v) for v in T["v"]]
    A = {"warnings": np.stack([gauss(put(x) > 0, 2.5)[L] for x in T["w"]]), "reports": np.stack([gauss(F[v] & L, 2.5)[L] if v in F else np.zeros(L.sum()) for v in V]), "rain over FFG": np.stack([gauss(put(x) >= .003, 2.5)[L] for x in T["f0"]])}
    pp = T["pp"] >= 2
    for s in ("warm", "cool"):
        k = np.array([warm(v) == (s == "warm") for v in V])
        cut = lambda x, n: x >= max(np.partition(x.ravel(), -n)[-n], 1e-9)
        n = pp[k].sum()
        M = {a: cut(x[k], n) for a, x in A.items()}
        out.append(f"{s}, {k.sum()} days, every map at the size of the PP Slight area: " + ", ".join(f"{a} against {b} {csi(M[a], M[b]):.3f}" for a, b in (("warnings", "reports"), ("warnings", "rain over FFG"), ("reports", "rain over FFG")))
                   + " | against PP: " + ", ".join(f"{a} {csi(m, pp[k]):.3f}" for a, m in M.items()))
    print("\n".join(out))
    (C.OUTPUT / "s268_witnesses.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def placeparts(season):
    """After part A (exploratory): is it the position or the kind of place? And our Day 1 map on the same days."""
    T = table()
    k = np.array([warm(v) == (season == "warm") for v in T["v"]])
    V, y, w = T["v"][k], T["pp"][k] >= 2, T["w"][k] > 0
    yr, wet, F = np.array([v // 10000 - (v // 100 % 100 < 9) for v in V]), T["q24_2"][k] > np.log1p(.5), reports()
    i, j = np.where(wet)
    rp = np.stack([F[v][L] if v in F else np.zeros(L.sum(), bool) for v in V.tolist()]).astype(bool)
    cut = lambda x, t: x >= np.partition(x.ravel(), -t.sum())[-t.sum()]
    z, out = np.load(D / f"info_{season}_pp2.npz"), []
    X = {a: z[a].astype(float) for a in ("R0", "R2", "ALL")}
    for a, cs in (("position only", ["lat", "lon"]), ("kind of place only", ["pop", "urb", "relief", "q2"])):
        Q = np.stack([T[f"place_{c}"][j] if c in PLACE else T[c][k][wet] for c in BASE + RAIN + cs], 1)
        o, x = np.zeros(len(i), np.float32), np.full(y.shape, -20.)
        for f in np.unique(yr):
            te = (yr == f)[i]
            o[te] = fit(Q[~te], y[wet][~te]).predict(Q[te], raw_score=True)
        x[wet] = o
        X[f"R2 + {a}"] = x
    for a, x in X.items():
        out.append(f"{season} {a}: PP Slight+ {csi(cut(x, y), y):.3f}, warnings {csi(cut(x, w), w):.3f}, flood reports alone {csi(cut(x, rp), rp):.3f}")
    m = np.load(PR / "s198" / "maps.npz")
    d = np.array([f"LIVE_{v}_1" in m.files for v in V])
    q = np.stack([np.nan_to_num(m[f"LIVE_{v}_1"])[L] for v in V[d]])
    out.append(f"{season}, the {d.sum()} days that have our Day 1 map ({V[d][0]}..{V[d][-1]}): our map {csi(q >= .15, y[d]):.3f} ({(q >= .15).sum()} boxes, PP {y[d].sum()}), " + ", ".join(f"{a} {csi(cut(x[d], y[d]), y[d]):.3f}" for a, x in X.items()))
    print("\n".join(out))
    (C.OUTPUT / f"s268_place_{season}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def near():
    """267's maps when a box counts as right if the truth area is within one box."""
    from scripts.s253_ne_moderates import full_truth
    P, z, out = full_truth(), np.load(PR / "s264" / "maps_w.npz"), []
    K = [k[2:] for k in z.files if k.startswith("A_") and 20261014 <= int(k.split("_")[1]) <= 20261217 and "20261015" not in k and int(k[-1]) <= 3]
    gr = lambda m: ndi.binary_dilation(m, np.ones((3, 3))) & L
    for a, n in (("0", "no REFS"), ("A", "REFS on Slights (now)"), ("B", "REFS on Moderates too")):
        for t, lo, c in (("Slight+", .15, 2), ("Moderate+", .40, 3)):
            S = np.zeros(5)
            for k in K:
                f, p = L & (np.nan_to_num(z[f"{a}_{k}"]) >= lo - 1e-6), L & (P[int(k.split("_")[0])] >= c)
                S += [(f & p).sum(), f.sum(), p.sum(), (f & gr(p)).sum(), (p & gr(f)).sum()]
            out.append(f"{n}, {t}: threat score {S[0] / (S[1] + S[2] - S[0]):.3f}; right boxes {S[0] / S[1]:.0%}, within one box {S[3] / S[1]:.0%}; PP boxes covered {S[0] / S[2]:.0%}, within one box {S[4] / S[2]:.0%}")
    print("\n".join(out))
    (C.OUTPUT / "s268_near.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
