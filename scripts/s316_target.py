"""Section 316: which flood target should the base model learn, West Coast first (VALIDATION.md 316, plan committed before any number).
    V2A_TAG=2run python -m scripts.s316_target prep      inputs of the long test set (section 271) in their own folder, with today's PP; no scores
                                               targets   the four targets, 0 to 1 per box and day
                                               even <year>     what target V is expected to be at the observed rain, without the office, for the test year (target E)
                                               one <arm>       step 1: the small model on one target, years left out (U, K, V, E)
                                               two <arm>       step 2: the PP step with that forecast as an added input (N = without any)
                                               score           output/s316.txt"""
import json
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from scripts import s271_longset as G
from scripts.s268_ceiling import IX, IY, L, PR, table, warm

G.D = D = PR / "s316"
YEARS, LEADS = (2021, 2022, 2023, 2024, 2025), (1, 2, 3)
LGB = dict(learning_rate=.08, num_leaves=31, min_data_in_leaf=600, lambda_l2=30, feature_fraction=.6, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=3, verbose=-1, seed=0)
WX = ["f0", "e1", "e2", "f1", "f2", "a1", "a2", "q24", "q24_1", "q24_2", "q6", "q6_1", "q6_2", "frz", "g3", "d30", "n30", "d60", "n60"]


def _ffg(v):
    """Boxes within 40 km of observed rain above FFG (None without the day's file)."""
    from ero import grid, mrms as Q
    p = PR / "mrms" / f"mrms_{v}.npz"
    if not p.exists():
        return v, None
    with np.load(p) as z:
        if int(z["n_ffg"]) < 6:
            return v, None
        i, j = np.nonzero(z["ffg"])
    return v, grid.points_within(Q.BOX_LATS[i], Q.BOX_LONS[j])[L]


def targets():
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    from ero import grid
    V, z = np.load(D / "truth.npz")["v"], np.load(PR / "labels3_masked.npz")
    at = {int(v): i for i, v in enumerate(z["dates"])}
    lab = np.stack([z["labels"][at[int(v)]][L] if int(v) in at else np.full(L.sum(), 4, np.uint8) for v in V])
    ari, have = (lab & 2) > 0, lab < 4
    with ProcessPoolExecutor(5) as ex:
        F = dict(ex.map(_ffg, V.tolist(), chunksize=20))
    none = np.zeros(L.sum(), bool)
    ffg = np.stack([none if F[v] is None else F[v] for v in V.tolist()])
    r = pd.read_parquet(PR / "iem_lsr_reports.parquet", columns=["eroday", "lat", "lon", "cause", "typetext", "sev"])
    r = r[r.cause.isin(["flash_rain", "flood_rain"])]
    def rep(q):
        by = {int(v): grid.points_within(g.lat.to_numpy(float), g.lon.to_numpy(float))[L] for v, g in r[q].groupby("eroday")}
        return np.stack([by.get(v, none) for v in V.tolist()])
    flash, flood, serious = rep(r.typetext == "FLASH FLOOD"), rep(r.typetext != "FLASH FLOOD"), rep(r.sev >= 2)
    def warn(n):
        w = np.load(PR / f"{n}.npz")
        u = dict(zip(w["dates"].tolist(), w["obs"]))
        return np.stack([u[v][L] > 0 if v in u else none for v in V.tolist()])
    k = json.loads((D / "kind_weights.json").read_text())
    top = lambda *a: np.max([np.float32(w) * m for w, m in a], 0).astype(np.float32)
    both, either = ari & ffg, ari | ffg
    T = {"U": (lab & 3 > 0).astype(np.float32), "K": top((k["flash"], flash), (k["rain_both"], both), (k["rain_one"], either), (k["flood"], flood)),
         "V": top((1, serious), (.6, flash | flood | warn("ffw_truth") | warn("fa_truth")), (.4, both), (.2, either))}
    np.savez_compressed(D / "targets.npz", v=V, have=have, **T)
    print("days without observed rain above FFG on file:", sum(F[v] is None for v in V.tolist()), "| boxes masked", round(float(1 - have.mean()), 4))
    print("mean of each target, nationwide:", {n: round(float(x[have].mean()), 4) for n, x in T.items()})


def even(f):
    """V expected from observed weather and place, never from the box's own office; trained on the years other than f."""
    import lightgbm as lgb
    from scripts.s315_offices import offices
    z, T = np.load(D / "targets.npz"), table()
    V, y, have = z["v"], z["V"], z["have"]
    ix = {int(v): i for i, v in enumerate(T["v"])}
    k = np.array([int(v) in ix for v in V])
    j = np.array([ix[int(v)] for v in V[k]])
    wet = (T["q24_2"][j] > np.log1p(2.5)) & have[k]
    d, c = np.nonzero(wet)
    mon, yr = V[k] // 100 % 100, np.array([G.year(int(v)) for v in V[k]])[d]
    X = np.column_stack([*(T[n][j][wet] for n in WX), np.cos(2 * np.pi * mon[d] / 12), np.sin(2 * np.pi * mon[d] / 12), *(T[f"place_{n}"][c] for n in ("pop", "urb", "relief", "q2"))]).astype(np.float32)
    t, w = y[k][wet], offices()
    names = np.unique(w)
    g = np.array([dict(zip(np.random.default_rng(5).permutation(names).tolist(), (np.arange(len(names)) % 6).tolist()))[x] for x in w])[c]
    o = np.zeros(len(t), np.float32)
    for q in range(6):
        m = lgb.train({**LGB, "objective": "cross_entropy", "num_threads": 4}, lgb.Dataset(X[(g != q) & (yr != f)], t[(g != q) & (yr != f)]), 120)
        o[g == q] = m.predict(X[g == q], num_threads=4)
    x = y.copy()
    s = x[k]
    s[wet] = (s[wet] + o) / 2
    x[k] = s
    np.save(D / f"E_{f}.npy", x)
    print("year left out", f, "| rows", len(t), "| V mean", round(float(t.mean()), 3), "expected", round(float(o.mean()), 3), flush=True)


def matrix(V):
    """Rows of the three leads: (day, box, lead) and the inputs of arm S of section 271."""
    X, R = [], []
    for d in LEADS:
        T, b = G.columns(d, "S", V)
        use = np.isfinite(b) & (b > .004)
        i, j = np.nonzero(use)
        for n in ("tot", "pk1", "pk3"):
            for s in (1, 2):
                T.setdefault(f"h_{n}_{s}", np.full(b.shape, np.nan, np.float32))
        X.append(np.column_stack([*(T[n][use] for n in sorted(T)), np.full(len(i), d)]).astype(np.float32))
        R.append(np.column_stack([i, j, np.full(len(i), d)]))
    return np.concatenate(X), np.concatenate(R)


def save_matrix():
    X, R = matrix(np.load(D / "truth.npz")["v"])
    np.save(D / "X.npy", X)
    np.save(D / "R.npy", R.astype(np.int32))
    print("rows", X.shape, flush=True)


def years():
    return np.array([G.year(int(v)) for v in np.load(D / "truth.npz")["v"]])


def one(arm):
    import lightgbm as lgb
    X, R, z, yr = np.load(D / "X.npy"), np.load(D / "R.npy"), np.load(D / "targets.npz"), years()
    ok, o = z["have"][R[:, 0], R[:, 1]], np.zeros(len(R), np.float32)
    for f in YEARS:
        T = np.load(D / f"E_{f}.npy") if arm == "E" else z[arm]
        y, te = T[R[:, 0], R[:, 1]], yr[R[:, 0]] == f
        tr = ~te & ok
        m = lgb.train({**LGB, "objective": "cross_entropy"}, lgb.Dataset(X[tr], y[tr]), 110)
        o[te] = m.predict(X[te], raw_score=True, num_threads=3)
    np.save(D / f"one_{arm}.npy", o)
    print("step 1", arm, flush=True)


def two(arm):
    import lightgbm as lgb
    X, R, yr = np.load(D / "X.npy"), np.load(D / "R.npy"), years()
    if arm != "N":
        X = np.column_stack([X, np.load(D / f"one_{arm}.npy")])
    p = np.load(D / "truth.npz")["pp"][R[:, 0], R[:, 1]]
    for c in (2, 3):
        o = np.zeros(len(R), np.float32)
        for f in YEARS:
            te = yr[R[:, 0]] == f
            m = lgb.train({**LGB, "objective": "binary"}, lgb.Dataset(X[~te], (p[~te] >= c).astype(np.float32)), 110)
            o[te] = m.predict(X[te], raw_score=True, num_threads=3)
        np.save(D / f"two_{arm}_{c}.npy", o)
    print("step 2", arm, flush=True)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "prep":
        D.mkdir(exist_ok=True)
        G.gather()
        G.hrrr()
    elif a in ("targets", "matrix"):
        {"targets": targets, "matrix": save_matrix}[a]()
    elif a == "even":
        even(int(sys.argv[2]))
    else:
        {"one": one, "two": two}[a](sys.argv[2])
