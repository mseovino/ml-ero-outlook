"""Section 281: East Day 3 Moderates outside the Northeast placed with a long record of GEFS reforecasts, 2007-2019 (VALIDATION.md 281, plan committed first; needs s279).
    V2A_TAG=2run python -m scripts.s281_east_long table | fit | score | package (the live fit file) | parity (live code against the test)"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import pickle
import sys

import numpy as np
from scipy import ndimage as ndi

from scripts import east_cool as EC
from scripts.s268_ceiling import L, PR, C, day
from scripts.s279_east_options import D as D9, E, lgt, put, samples, setup

D, DAY = PR / "s281", 3
yr = lambda v: v // 10000 - (v // 100 % 100 < 9)
val = lambda h, w=.5: h[..., 0] - w * (h[..., 1] - h[..., 0])


def cells():
    return np.flatnonzero(setup()[2].ravel())


def _season(a):
    """Day 3 rows (valid, cell, 20 inputs of 251) of one cool season, boxes with .5 in or more forecast in or next to them."""
    y, idx = a
    from scripts.s137_highsep import pct
    from scripts.s142_highmodel import SEV5, SEV5Q
    from scripts.s160_ingredients import ingredients
    from scripts.s168_ivt import ivt_feats
    from scripts.s251_west_coast import _wet
    d0, cum, okc = _wet()
    o, t = [], dt.date(y, 10, 1)
    while t <= dt.date(y + 1, 5, 31):
        v, ini = int(f"{t:%Y%m%d}"), t - dt.timedelta(DAY - 1)
        s, t = int(f"{ini:%Y%m%d}"), t + dt.timedelta(1)
        f = next((p for p in ((SEV5Q if s < 20200101 else SEV5) / f"{s}.npz", PR / "s251" / "sev5" / f"{s}.npz") if p.exists()), None)
        if f is None:
            continue
        with np.load(f) as z:
            if f"{DAY}_g5_mean24_in" not in z.files:
                continue
            m, p6, p100, r6, r24 = (np.nan_to_num(z[f"{DAY}_g5_{n}"].astype(float)) for n in ("mean24_in", "p50_6", "p100_24", "rmax6", "rmax24"))
        G, V = ingredients(s, DAY), ivt_feats(s, DAY)
        if G is None or V is None:
            continue
        pm, n = pct(m, DAY, "g5_mean24_in", v), (ini - d0).days - 2
        w3 = w30 = np.full(m.size, np.nan)
        if 31 < n < len(cum) and okc[n] - okc[n - 30] >= 25:
            w3, w30 = cum[n] - cum[n - 3], cum[n] - cum[n - 30]
        ext = ndi.uniform_filter(((pm >= .97) & L).astype(float), 9, mode="constant") * 81
        F = [m, ndi.maximum_filter(m, 3), ndi.maximum_filter(m, 5), p6, p100, r6, r24, pm, ext, G["cape_max"], G["pwat_max"], G["llj_max"], G["mflux_max"], G["mw_speed"], V["ivt_max"], V["ivt_nb3"], V["ivt_dur"], V["upslope_max"], w30, w3]
        X = np.column_stack([np.asarray(x, float).ravel()[idx] for x in F]).astype(np.float32)
        k = X[:, 1] >= .5
        o.append((np.full(k.sum(), v, np.int32), idx[k].astype(np.int32), X[k]))
    return [np.concatenate([r[j] for r in o]) for j in range(3)] if o else None


def table():
    from concurrent.futures import ProcessPoolExecutor
    idx = cells()
    with ProcessPoolExecutor(4) as ex:
        P = [p for p in ex.map(_season, [(y, idx) for y in [*range(2006, 2019), 2019, *range(2020, 2027)]]) if p]
    v, i, X = (np.concatenate([p[j] for p in P]) for j in range(3))
    np.savez(D / "table.npz", v=v, i=i, X=X)
    print(X.shape, "days by season", {int(t): len(np.unique(v[[yr(int(x)) == t for x in v]])) for t in []} or {int(t): int((np.array([yr(int(x)) for x in np.unique(v)]) == t).sum()) for t in range(2006, 2027)}, "nan", np.isnan(X).mean(0).round(2).tolist())


def columns(v, i, X, linear):
    from scripts.s251_west_coast import INGR, RAIN, TR
    from ero import grid
    la, lo, mo = grid.LAT2D.ravel()[i], grid.LON2D.ravel()[i], v // 100 % 100
    if not linear:
        return np.column_stack([X, la, lo, (mo + 2) % 12]).astype(np.float32)
    Z = [TR.get(n, lambda x: x)(X[:, k].astype(float)) for k, n in enumerate(RAIN + INGR)]
    s = 2 * np.pi * mo / 12
    return np.column_stack(Z + [la, lo, la ** 2 / 100, lo ** 2 / 100, la * lo / 100, np.sin(s), np.cos(s)])


def _tree(Z, y):
    import lightgbm as lgb
    return lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=15, min_data_in_leaf=1500, lambda_l2=50, feature_fraction=.5, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=6, verbose=-1, seed=0), lgb.Dataset(Z, y), 150)


def fit():
    from scripts.s251_west_coast import Logit, auc
    P, z = setup()[0], np.load(D / "table.npz")
    v, i, X = z["v"], z["i"], z["X"]
    k = (v < 20200101) & np.isin(v, [d for d in P])
    v, i, X = v[k], i[k], X[k]
    u, inv = np.unique(v, return_inverse=True)
    y = np.stack([P[int(d)].ravel() for d in u])[inv, i] >= 3
    s = np.array([yr(int(d)) for d in u])[inv]
    out, res = [f"training rows {len(y)}, {len(u)} days {u[0]}..{u[-1]}, Moderate+ {y.mean():.2%}"], {}
    for n in ("ridge", "trees"):
        Z, p = columns(v, i, X, n == "ridge"), np.zeros(len(y))
        for t in np.unique(s):
            a, b = s != t, s == t
            p[b] = Logit().fit(Z[a], y[a]).lin(Z[b]) if n == "ridge" else _tree(Z[a], y[a]).predict(Z[b], raw_score=True, num_threads=6)
        q = np.clip(1 / (1 + np.exp(-p)), 1e-6, 1 - 1e-6)
        res[n] = -np.mean(np.where(y, np.log(q), np.log(1 - q)))
        out.append(f"{n}: log loss {res[n]:.5f}, AUC {auc(p, y):.3f}, boxes with 1 in+ {auc(p[X[:, 0] >= 1], y[X[:, 0] >= 1]):.3f} (rain alone {auc(X[X[:, 0] >= 1, 0], y[X[:, 0] >= 1]):.3f})")
    n = min(res, key=res.get)
    Z = columns(v, i, X, n == "ridge")
    pickle.dump((n, Logit().fit(Z, y) if n == "ridge" else _tree(Z, y).model_to_string()), open(D / "model.pkl", "wb"))
    out.append(f"used: {n}")
    print("\n".join(out))
    (C.OUTPUT / "s281_fit.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def rows():
    """The scored days: candidate boxes with our value, the long record, truth and the live masks."""
    import lightgbm as lgb
    P, model, rest, east, edge, q80 = setup()
    n, m = pickle.load(open(D / "model.pkl", "rb"))
    z = np.load(D / "table.npz")
    v, i = z["v"], z["i"]
    Z = columns(v, i, z["X"], n == "ridge")
    k = v > 20200101
    s = m.lin(Z[k]) if n == "ridge" else lgb.Booster(model_str=m).predict(Z[k], raw_score=True, num_threads=6)
    LR, vk, ik = {}, v[k], i[k]
    e = np.flatnonzero(np.diff(vk, prepend=-1, append=-1))
    for a, b in zip(e[:-1], e[1:]):
        g = np.full(L.size, -12.)
        g[ik[a:b]] = s[a:b]
        LR[int(vk[a])] = g.reshape(L.shape)
    A, old = samples(), np.load(D9 / "score.npz")
    R, miss, at = [], [], {(str(q), int(x)): j for j, (q, x) in enumerate(zip(old["s"], old["v"]))}
    for q in ("fresh", "copy", "ours"):
        for d, g in A[q]:
            j = at.get((q, d))
            c = rest & (g >= .40 - E) & (g < .70)
            if j is None or (c.any() and d not in LR):
                miss.append((d, int(c.sum())))
                continue
            y = P[d] >= 3
            f = {a: put(old[a][j].astype(float)) > 0 for a in "LB"} if c.any() else {a: np.zeros(L.shape, bool) for a in "LB"}
            R.append(dict(s=q, v=d, y=y[c], val=lgt(g[c]), lr=LR[d][c] if c.any() else np.zeros(0), pp=int((y & rest).sum()), high=int(((g >= .70) & rest).sum()), hr=int(((g >= .70) & rest & y).sum()), L=f["L"][c], B=f["B"][c]))
    N = np.array([len(r["y"]) for r in R])
    J, cat = np.repeat(np.arange(len(R)), N), lambda x: np.concatenate([r[x] for r in R])
    y, a, b, lv, bb = cat("y"), cat("val"), cat("lr"), cat("L"), cat("B")
    b = np.maximum(b, -9)
    S = {"P1": (a - a.mean()) / a.std() / 2 + (b - b.mean()) / b.std() / 2, "P2": b}
    season, st, wk = (np.array(x) for x in zip(*[(yr(r["v"]), r["s"], day(r["v"]).toordinal() // 7) for r in R]))
    base = np.array([[r["hr"], r["high"], r["pp"]] for r in R], float)
    return n, m, R, J, y, a, b, lv, bb, S, season, st, wk, base, miss


def score():
    from scripts.s251_west_coast import auc
    n, m, R, J, y, a, b, lv, bb, S, season, st, wk, base, miss = rows()
    N = np.bincount(J, minlength=len(R))

    def table_(keep):
        return base + np.stack([np.bincount(J, keep & y, len(R)), np.bincount(J, keep, len(R)), np.zeros(len(R))], 1)
    H = {"live": table_(lv), "B": table_(bb), "all": table_(np.ones(len(y), bool))}
    for p, x in S.items():
        for nm, ref in (("", lv), (" size B", bb)):
            keep = np.zeros(len(y), bool)
            for t in np.unique(season):
                o, h = season[J] != t, season[J] == t
                keep[h] = x[h] >= np.sort(x[o])[-int(ref[o].sum())]
            H[p + nm] = table_(keep)
    out = [f"model {n}; days " + ", ".join(f"{q} {(st == q).sum()}" for q in ("fresh", "copy", "ours")) + f"; left out {miss}"]
    show = lambda h: f"boxes {h[1]:.0f} right {h[0]:.0f} ({h[0] / max(h[1], 1):.0%}) score {val(h):.1f} threat {h[0] / (h[1] + h[2] - h[0]):.3f}"
    sets = {"fresh": st == "fresh", "copy": st == "copy", "ours": st == "ours", "all": st != ""}
    for nm, k in sets.items():
        q = k[J]
        out.append(f"{nm}: inside our Moderate boxes AUC of our value {auc(a[q], y[q]):.3f}, long record {auc(b[q], y[q]):.3f}, both {auc(S['P1'][q], y[q]):.3f}")
        out += [f"   {x:10s} {show(h[k].sum(0))}" for x, h in H.items()]
    out += ["by season, boxes (right):"] + [f"   {t}: " + ", ".join(f"{x} {h[season == t][:, 1].sum():.0f} ({h[season == t][:, 0].sum():.0f})" for x, h in H.items()) for t in np.unique(season)]
    w = np.unique(wk, return_inverse=True)[1]
    K = np.random.default_rng(0).integers(0, w.max() + 1, (4000, w.max() + 1))
    bs = {x: val(np.stack([np.bincount(w, h[:, j]) for j in range(3)], 1)[K].sum(1)) for x, h in H.items()}
    out.append("above live in: " + ", ".join(f"{x} {np.mean(bs[x] > bs['live']):.0%}" for x in H if x != "live"))
    apr, sc = np.array([not 20250402 <= r["v"] <= 20250406 for r in R]), lambda x, k: val(H[x][k].sum(0))
    for p in S:
        one = {int(t): (float(sc(p, season != t)), float(sc("live", season != t))) for t in np.unique(season)}
        g = [sc(p, sets["all"]) > sc("live", sets["all"]) and np.mean(bs[p] > bs["live"]) >= .8, sc(p, sets["fresh"]) > sc("live", sets["fresh"]), sc(p, sets["ours"]) >= sc("live", sets["ours"]), all(x > q for x, q in one.values()), sc(p, apr) > sc("live", apr)]
        out.append(f"{p}: marks {[bool(x) for x in g]} => {'MEETS ALL' if all(g) else 'MISSES'}; without one season (score, live) {one}; without April 2-6, 2025 {sc(p, apr):.1f} against {sc('live', apr):.1f}")
    print("\n".join(out))
    (C.OUTPUT / "s281.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def package():
    """scripts/east_long.npz: the ridge model of 281, the scales and one bar from all seasons, climate quantiles and terrain slopes for the live step."""
    from scripts.s137_highsep import MCLIM, QL
    from scripts.s168_ivt import _terrain
    n, m, R, J, y, a, b, lv, *_, S, season, st, wk, base, miss = rows()
    bar = np.sort(S["P1"])[-int(lv.sum())]
    area = np.zeros(L.size, np.uint8)
    area[cells()] = 1
    near, w = ndi.maximum_filter(area.reshape(L.shape) > 0, 9).ravel(), area > 0
    with np.load(MCLIM) as z:
        c = {f"clim_{DAY}": z[f"{DAY}_g5_mean24_in"].reshape(len(z["centres"]), len(QL), -1)[:, :, near].astype(np.float32), "centres": z["centres"], "ql": np.asarray(QL)}
    e, t = _terrain()[:2]
    f = C.ROOT / "scripts" / "east_long.npz"
    np.savez_compressed(f, area=area.reshape(L.shape), near=near, dzde=e.ravel()[w], dzdn=t.ravel()[w], mean=m.m, sd=m.s, coef=m.f.coef_[0], intercept=m.f.intercept_[0],
                        scale=np.array([a.mean(), a.std(), b.mean(), b.std(), bar]), **c)
    keep = S["P1"] >= bar
    print("bar", round(float(bar), 4), "boxes", int(keep.sum()), "live", int(lv.sum()), "right", int((keep & y).sum()), "file", round(f.stat().st_size / 1e6, 2), "MB")


def parity():
    """The live step on every scored day with a Moderate box, from the run's own input files, against the test."""
    from concurrent.futures import ProcessPoolExecutor
    n, m, R, J, y, a, b, lv, *_, S, season, st, wk, base, miss = rows()
    keep = S["P1"] >= np.sort(S["P1"])[-int(lv.sum())]
    A, P = {(q, d): g for q, days in samples().items() for d, g in days}, []
    for j, r in enumerate(R):
        if len(r["y"]):
            P.append((r["v"], A[r["s"], r["v"]], keep[J == j], r["lr"]))
    with ProcessPoolExecutor(4) as ex:
        o = [x for x in ex.map(_one, P, chunksize=8)]
    bad = [x[0] for x in o if x[1]]
    print("days", len(o), "boxes", sum(x[3] for x in o), "different", sum(x[1] for x in o), "on", bad[:10], "largest difference of the long record", max(x[2] for x in o), "failed", [x[0] for x in o if x[4]])


def _one(a):
    from scripts import east_long as EL, west_area as WA
    v, g, keep, lr = a
    s = (day(v) - dt.timedelta(DAY - 1)).strftime("%Y%m%d")
    try:
        with np.load(EL.FIT) as z:
            F = {k: z[k] for k in z.files}
        f = next(p for p in (PR / "sev5_inputs" / f"{s}.npz", PR / "s251" / "sev5" / f"{s}.npz") if p.exists())
        with np.load(f) as z:
            S5 = {k: z[k] for k in z.files if k.startswith("3_g5")}
        with np.load(PR / "gefs_refcst_ingr" / f"opi_{s}.npz") as z:
            I = {k: z[k] for k in z.files}
        x = EL.chance(DAY, v, S5, I, WA.recent_rain(s, PR / "st4_cell_daily.npz"), F)
        c, k = EL.place(g, x, F)
        return v, int((k[c] != keep).sum()), float(np.abs(x[c] - np.maximum(lr, -9)).max()), int(c.sum()), ""
    except Exception as e:
        return v, 0, 0., 0, str(e)[:200]


if __name__ == "__main__":
    D.mkdir(exist_ok=True)
    globals()[sys.argv[1]](*sys.argv[2:])
