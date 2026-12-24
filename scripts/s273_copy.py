"""Section 273: a copy that imitates our own finished map, for valid 2024-04..2025-06 (VALIDATION.md 273, plan committed first). It never sees any truth.
    V2A_TAG=2run python -m scripts.s273_copy gather | fit 1 | fit 2 | fit 3 | check"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import json
import sys

import numpy as np

from scripts.s268_ceiling import L, PR, C, IX, IY, csi, place, sm, vd, warm

D = PR / "s273"
FIRST = 20240402
put = lambda x: (lambda g: (g.__setitem__((IY, IX), x), g)[1])(np.zeros(L.shape))
lgt = lambda p: np.log(np.clip(p, .001, .95) / (1 - np.clip(p, .001, .95)))


def fields(a):
    """AIFS rain and the HRRR for one (valid, lead)."""
    from scripts.build_v20_inputs import WIN, aifs_to_grid
    from scripts.s271_longset import hr
    v, d = a
    p = PR / "aifs_single" / f"aifs_{vd(v, 1 - d)}.npz"
    o = np.full((5, L.sum()), np.nan, np.float32)
    if p.exists():
        with np.load(p) as z:
            i = [z["lead_h"].tolist().index(h) for h in WIN[d]]
            x = z["tp6"][i].astype(np.float32)
            o[0], o[1] = aifs_to_grid(x.sum(0), z["lat"], z["lon"])[L], aifs_to_grid(x.max(0), z["lat"], z["lon"])[L]
    if d == 1:
        h = hr(v)[1]
        if h is not None:
            o[2:] = h[:, L]
    return a, o


def gather():
    from concurrent.futures import ProcessPoolExecutor
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    S = np.load(PR / "s251d" / "stages.npz")
    fin = {(int(k.split("_")[1]), int(k.split("_")[2])): k for k in S.files if k.startswith("fin_")}
    pos = np.full(L.shape, -1)
    pos[L] = np.arange(L.sum())
    B = {}
    for f, lo, hi in (("oof.parquet", FIRST, 20251231), ("base_2026_v10.parquet", 20260101, 20260930)):
        t = pq.read_table(PR / f, columns=["day", "valid", "iy", "ix", "prob"])
        t = t.filter(pc.and_(pc.and_(pc.greater_equal(t["valid"], lo), pc.less_equal(t["valid"], hi)), pc.less_equal(t["day"], 3)))
        v, d, c, p = t["valid"].to_numpy(), t["day"].to_numpy(), pos[t["iy"].to_numpy(), t["ix"].to_numpy()], t["prob"].to_numpy()
        key = v.astype(np.int64) * 10 + d
        u, i = np.unique(key, return_inverse=True)
        g = np.full((len(u), L.sum()), np.nan, np.float32)
        g[i[c >= 0], c[c >= 0]] = p[c >= 0]
        B.update({(int(k) // 10, int(k) % 10): x for k, x in zip(u, g)})
    K = sorted(k for k in B if np.isfinite(B[k]).all() and (k[0] <= 20250630 or k in fin))
    with ProcessPoolExecutor(5) as ex:
        F = dict(ex.map(fields, K, chunksize=20))
    for d in (1, 2, 3):
        k = [q for q in K if q[1] == d and np.isfinite(F[q][0]).any()]
        np.savez(D / f"lead{d}.npz", v=np.array([q[0] for q in k]), base=np.stack([B[q] for q in k]), rain=np.stack([F[q] for q in k]),
                 fin=np.stack([np.nan_to_num(S[fin[q]])[L] if q in fin else np.full(L.sum(), np.nan) for q in k]).astype(np.float32))
        n = np.array([q[0] <= 20250630 for q in k])
        print("lead", d, "old days", n.sum(), "days with our map", (~n).sum(), "base without AIFS", sum(q[1] == d for q in K) - len(k))


def design(d):
    z = np.load(D / f"lead{d}.npz")
    s = lambda g, k: np.stack([sm(put(x), k)[L] for x in g]).astype(np.float32)
    V, b, r = z["v"], z["base"], z["rain"]
    X = [lgt(b), lgt(s(b, 1)), lgt(s(b, 2.5))]
    for i in range(5 if d == 1 else 2):
        g = np.log1p(np.nan_to_num(r[:, i])) if i < 2 else np.nan_to_num(r[:, i])
        q = [g.astype(np.float32), s(g, 1), s(g, 2)]
        if i >= 2:
            for x in q:
                x[~np.isfinite(r[:, i]).any(1)] = np.nan
        X += q
    reg = np.array(json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())["cell_region"], object).reshape(L.shape).astype(str)[L]
    p, n = place(), len(V)
    X += [np.broadcast_to(x, (n, L.sum())) for x in (p["lat"], p["lon"], p["urb"], p["relief"], np.unique(reg, return_inverse=True)[1].astype(np.float32))]
    X.append(np.repeat(np.array([int(v) // 100 % 100 for v in V], np.float32)[:, None], L.sum(), 1))
    return V, b, X, z["fin"]


def fit(d):
    import lightgbm as lgb
    V, b, X, y = design(int(d))
    old, wa, mo = V <= 20250630, np.array([warm(int(v)) for v in V]), V // 100
    use = b > .004
    i, _ = np.where(use)
    Z, t = np.stack([x[use] for x in X], 1).astype(np.float32), lgt(np.nan_to_num(y))[use]
    s = np.full(b.shape, -9., np.float32)
    o = np.full(len(i), -9., np.float32)
    P = dict(objective="l2", learning_rate=.1, num_leaves=63, min_data_in_leaf=200, lambda_l2=10, feature_fraction=.7, bagging_fraction=.6, bagging_freq=1, max_bin=127, num_threads=4, verbose=-1, seed=0)
    for m in [None, *np.unique(mo[~old])]:
        tr, te = (~old if m is None else ~old & (mo != m))[i], (old if m is None else mo == m)[i]
        o[te] = lgb.train(P, lgb.Dataset(Z[tr], t[tr]), 120).predict(Z[te], num_threads=4)
    s[use] = o
    q = np.zeros_like(b)
    for w in (True, False):                                                              # onto the outlook values of our own maps, per season
        ref, k = ~old & (wa == w), wa == w
        a, r = np.sort(s[ref].ravel()), np.sort(np.nan_to_num(y[ref]).ravel())
        q[k] = r[np.minimum((np.searchsorted(a, s[k], "left") + np.searchsorted(a, s[k], "right")) // 2, len(r) - 1)]
    np.savez_compressed(D / f"copy_{d}.npz", v=V, copy=q.astype(np.float32), fin=y, old=old)
    print("lead", d, "old days", old.sum(), "Slight / Moderate boxes a day: copy on old days", (q[old] >= .15).sum() / old.sum(), (q[old] >= .4).sum() / old.sum(), "our map", (y[~old] >= .15).sum() / (~old).sum(), (y[~old] >= .4).sum() / (~old).sum())


def check():
    from scipy.stats import spearmanr
    from scripts.s225_scorecard import REG
    from scripts.s253_ne_moderates import full_truth
    P, S, O, Y, out, E = full_truth(), [], [], [], [], 1e-6
    for d in (1, 2, 3):
        z = np.load(D / f"copy_{d}.npz")
        k = ~z["old"] & np.array([int(v) in P for v in z["v"]])
        S.append(z["copy"][k]), O.append(z["fin"][k]), Y.append(np.stack([P[int(v)][L] for v in z["v"][k]]))
        a, b, y = S[-1], O[-1], Y[-1]
        out.append(f"Day {d}, {k.sum()} days: PP Slight+ copy {csi(a >= .15 - E, y >= 2):.3f}, our map {csi(b >= .15 - E, y >= 2):.3f} | Moderate+ {csi(a >= .4 - E, y >= 3):.3f}, {csi(b >= .4 - E, y >= 3):.3f} | areas agree Marginal {csi(a >= .05, b >= .05):.3f}, Slight {csi(a >= .15 - E, b >= .15 - E):.3f}, Moderate {csi(a >= .4 - E, b >= .4 - E):.3f}")
    S, O, Y = (np.concatenate(x) for x in (S, O, Y))
    a, b, g, m = csi(S >= .15 - E, Y >= 2), csi(O >= .15 - E, Y >= 2), csi(S >= .15 - E, O >= .15 - E), csi(S >= .4 - E, O >= .4 - E)
    r = {n: (csi(S[:, q[L]] >= .15 - E, Y[:, q[L]] >= 2), csi(O[:, q[L]] >= .15 - E, Y[:, q[L]] >= 2)) for n, q in REG.items()}
    rho = spearmanr(*zip(*r.values()))[0]
    out += [f"Days 1-3: copy {a:.3f}, our map {b:.3f} = {a / b:.0%} (80-120%) | Slight areas agree {g:.3f} (.45) | regions " + ", ".join(f"{n} {x:.3f} / {y:.3f}" for n, (x, y) in r.items()) + f", rank correlation {rho:.2f} (.7) | Moderate areas agree {m:.3f} (.35)",
            f"marks {[bool(.8 <= a / b <= 1.2), bool(g >= .45), bool(rho >= .7 - 1e-9), bool(m >= .35)]}"]
    print("\n".join(out))
    (C.OUTPUT / "s273_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
