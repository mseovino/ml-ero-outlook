"""Section 207d: the 207 candidate through the summer impact nudger (VALIDATION.md 207d).
    V2A_TAG=2run python -m scripts.s207d_nudger fit | score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C, grid

O = C.PROCESSED / "s207" / "nudger_d2.npz"
WARM, sig = (6, 7, 8, 9), lambda z: 1 / (1 + np.exp(-z))


def grids(H, x):
    from scripts.early_detect_smallarea import small_rule
    o = {}
    for i, v in enumerate(H.V):
        g = np.zeros(H.L.shape, np.float32)
        g[H.IY, H.IX] = x[i]
        o[v, 2] = np.where(H.L, small_rule(g), np.nan)
    return o


def fit():
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from scripts import s114_scorecard as S, s207_update_hrrr as H
    from scripts.s115_overlay import iso_fit, office_counts, rows as srows
    from scripts.s148_office_factor import factor
    from scripts.s152_stage2 import PARAMS, SEEDS, phys
    dates, T, _ = S.load_truth()
    CWA, reg = S.offices(), S.regions()
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    OC, cw = office_counts(dates, T, CWA)
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    wo = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > .5 if ((cwf == i) & land).any() else False for i in range(len(ids))])
    Q = {"train": srows({k: v for k, v in S.ml_grids().items() if k[1] == 2}, dates, T, reg), "T1": srows(grids(H, H.p), dates, T, reg), "HR": srows(grids(H, H.q), dates, T, reg)}
    names = None
    for R in Q.values():
        st = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
        names = np.unique(st) if names is None else names
        R["oh"], R["lp"] = (st[:, None] == names[None, :]).astype(np.float32), np.log(np.clip(R["p"], 1e-3, .999) / (1 - np.clip(R["p"], 1e-3, .999)))
        R["XP"], hit = phys(R)
        R["cool"] = (R["season"] == "cool").astype(np.float32)
        print(len(R["y"]), "rows, physical inputs found", f"{hit.mean():.1%}", flush=True)
    A, y, mon = Q["train"], Q["train"]["y"], Q["train"]["month"]

    def cfac(ex):
        tot = sum(v for k, v in OC.items() if k not in ex)
        g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
        return np.where(cwf >= 0, factor("MIN30", tot, wo, g)[np.clip(cwf, 0, None)], np.log(g))
    lin = lambda R, s, cf: np.column_stack([R["lp"][s], R["u"][s], R["d30"][s], cf[R["cell"][s]], R["oh"][s]])
    tree = lambda R, s, z, cf: np.column_stack([z, R["lp"][s], R["p"][s], R["u"][s], R["d30"][s], cf[R["cell"][s]], R["cool"][s], R["XP"][s]]).astype(np.float32)
    res, ms = {k: np.full(len(Q[k]["y"]), np.nan) for k in Q}, np.unique(mon)
    for m in ms:
        if (int(str(m).replace("-", "")[-2:]) if not np.issubdtype(type(m), np.integer) else int(m) % 100) not in WARM:
            continue
        tr, cf = mon != m, cfac({m})
        lr = LogisticRegression(C=1.0, max_iter=500).fit(lin(A, tr, cf), y[tr])
        zt, tm = lr.decision_function(lin(A, tr, cf)), [x for x in ms if x != m]
        vm = [tm[2], tm[8]]
        fi, va, ci = tr & ~np.isin(mon, vm), tr & np.isin(mon, vm), cfac({m, *vm})
        li = LogisticRegression(C=1.0, max_iter=500).fit(lin(A, fi, ci), y[fi])
        zf, zv = li.decision_function(lin(A, fi, ci)), li.decision_function(lin(A, va, ci))
        Xf, Xv, Xt = tree(A, fi, zf, ci), tree(A, va, zv, ci), tree(A, tr, zt, cf)
        te = {k: R["month"] == m for k, R in Q.items()}
        ze = {k: lr.decision_function(lin(R, te[k], cf)) for k, R in Q.items()}
        P = {k: [] for k in Q}
        for s in SEEDS:
            p = {**PARAMS, "seed": s, "num_threads": 9}
            ds = lgb.Dataset(Xf, y[fi], init_score=zf)
            b = lgb.train(p, ds, 200, valid_sets=[lgb.Dataset(Xv, y[va], init_score=zv, reference=ds)], callbacks=[lgb.early_stopping(25, verbose=False)])
            bt = lgb.train(p, lgb.Dataset(Xt, y[tr], init_score=zt), min(int(b.best_iteration), 200))
            iso = iso_fit(sig(zt + bt.predict(Xt, raw_score=True)), y[tr])
            for k, R in Q.items():
                P[k].append(iso.predict(sig(ze[k] + bt.predict(tree(R, te[k], ze[k], cf), raw_score=True))))
        for k in Q:
            res[k][te[k]] = np.mean(P[k], 0)
        print(m, "done", flush=True)
    np.savez(O, **{f"{k}_{c}": Q[k][c] for k in Q for c in ("v", "d", "cell")}, **{f"{k}_P": res[k].astype(np.float32) for k in Q})
    old = np.load(C.PROCESSED / "s204" / "d2.npz")
    a = np.isfinite(res["train"])
    print("check: overnight values against section 204's OLD arm, largest difference", float(np.abs(res["train"][a] - old["OLD_p"][a]).max()))


def score():
    from ero.categories import cat_of
    from scripts import s207_update_hrrr as H
    from scripts.s115_overlay import to_grids
    from scripts.s178_refit_below_mdt import chain, regime
    z, out, F = np.load(O), [], {}
    for k, x in (("T1", H.p), ("HR", H.q)):
        g = grids(H, x)
        G = to_grids({c: z[f"{k}_{c}"] for c in ("v", "d", "cell")}, z[f"{k}_P"], g)
        F[k] = {v: np.where(H.L, cat_of(np.nan_to_num(chain(G[v, 2], g[v, 2], H.AI.get((v, 2)), H.SV.get((v, 2)), 2, H.model, regime(H.init_of(v, 2), 2, H.L)))), 0) for v in H.V if (v, 2) in G}
    V = [v for v in H.V if v in F["T1"] and v in F["HR"]]
    N = np.array([[[((f[v] >= c) & (H.P[v] >= c) & H.L).sum(), ((f[v] >= c) & H.L).sum(), ((H.P[v] >= c) & H.L).sum(), ((f[v] >= c) & (H.P[v] < 2) & H.L).sum()] for c in (1, 2, 3)] for v in V for f in F.values()], float).reshape(len(V), 2, 3, 4)
    b = np.unique([H.dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v in V], return_inverse=True)[1]
    Y = H.csi(np.stack([N[b == j].sum(0) for j in range(b.max() + 1)])[np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))].sum(1))
    pb, yr, T = (Y[:, 1] > Y[:, 0]).mean(0), np.array(V) // 10000, N.sum(0)
    for nm, k in (("all", yr > 0), ("2025", yr == 2025), ("2026", yr == 2026)):
        c = N[k].sum(0)
        out.append(f"nudger, {nm} ({k.sum()} days): " + " | ".join(f"{n} {H.csi(c)[0, j]:.3f} -> {H.csi(c)[1, j]:.3f}, drawn {c[0, j, 1]:.0f} -> {c[1, j, 1]:.0f}" for j, n in enumerate(("MRGL+", "SLGT+", "MDT+"))) + f" | false MDT+ {c[0, 2, 3]:.0f} -> {c[1, 2, 3]:.0f}")
    c = H.csi(T)
    R = {"a": c[1, 1] > c[0, 1] and pb[1] >= .9, "b": c[1, 0] >= c[0, 0] - .002 and c[1, 2] >= c[0, 2] - .010, "c": T[1, 2, 3] <= 1.1 * T[0, 2, 3], "d": all(np.diff(H.csi(N[yr == q].sum(0))[:, 1])[0] >= 0 for q in (2025, 2026))}
    out.append(f"P(better) MRGL+ {pb[0]:.0%}, SLGT+ {pb[1]:.0%}, MDT+ {pb[2]:.0%}; { {k: bool(v) for k, v in R.items()} } -> {'PASS' if all(R.values()) else 'FAIL'}")
    print("\n".join(out))
    (C.OUTPUT / "s207d.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fit() if sys.argv[1] == "fit" else score()
