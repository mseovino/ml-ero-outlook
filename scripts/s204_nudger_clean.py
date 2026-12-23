"""Section 204: summer impact nudger on corrected labels (VALIDATION.md 204).
    V2A_TAG=2run python -m scripts.s204_nudger_clean fit LEAD    -> data/processed/s204/d<lead>.npz (Jun-Sep folds, all arms)
    V2A_TAG=2run python -m scripts.s204_nudger_clean score       -> output/s204.txt
    V2A_TAG=2run python -m scripts.s204_nudger_clean match       -> output/s204b.txt (204b: remap point matched to OLD's Moderate count)"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import json
import sys

import numpy as np

from ero import config as C, grid

D, lines = C.PROCESSED / "s204", []
WARM, ARMS = (6, 7, 8, 9), {"OLD": ("old", 200), "NEW": ("clean", 200), "NEW6": ("clean", 600)}
sig = lambda z: 1 / (1 + np.exp(-z))


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def fit(d):
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import iso_fit, office_counts, rows as srows
    from scripts.s148_office_factor import factor
    from scripts.s152_stage2 import PARAMS, SEEDS, phys
    from scripts.s157_imp_intensity import cleaned_truth
    D.mkdir(exist_ok=True)
    dates, T0, _ = S.load_truth()
    ML = {k: v for k, v in S.ml_grids().items() if k[1] == d}
    CWA, out = S.offices(), {}
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    for lab in ("old", "clean"):
        T = T0 if lab == "old" else cleaned_truth(dates, T0)
        R = srows(ML, dates, T, S.regions())
        OC, cw = office_counts(dates, T, CWA)
        cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
        wo = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > .5 if ((cwf == i) & land).any() else False for i in range(len(ids))])
        XP, hit = phys(R)
        lp = np.log(np.clip(R["p"], 1e-3, .999) / (1 - np.clip(R["p"], 1e-3, .999)))
        st = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
        oh = (st[:, None] == np.unique(st)[None, :]).astype(np.float32)
        cool, y, mon = (R["season"] == "cool").astype(np.float32), R["y"], R["month"]
        arms = [a for a, (t, _) in ARMS.items() if t == lab]
        res = {a: np.full(len(y), np.nan) for a in (["B"] if lab == "old" else ["BC"]) + arms}
        rounds = {a: [] for a in arms}

        def cfac(ex):
            tot = sum(v for k, v in OC.items() if k not in ex)
            g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
            return np.where(cwf >= 0, factor("MIN30", tot, wo, g)[np.clip(cwf, 0, None)], np.log(g))
        lin = lambda s, cf: np.column_stack([lp[s], R["u"][s], R["d30"][s], cf[R["cell"][s]], oh[s]])
        tree = lambda s, z, cf: np.column_stack([z, lp[s], R["p"][s], R["u"][s], R["d30"][s], cf[R["cell"][s]], cool[s], XP[s]]).astype(np.float32)
        ms = np.unique(mon)
        for m in ms:
            mm = int(str(m).replace("-", "")[-2:]) if not np.issubdtype(type(m), np.integer) else int(m) % 100
            if mm not in WARM:
                continue
            te, tr = mon == m, mon != m
            cf = cfac({m})
            lr = LogisticRegression(C=1.0, max_iter=500).fit(lin(tr, cf), y[tr])
            zt, ze = lr.decision_function(lin(tr, cf)), lr.decision_function(lin(te, cf))
            res["B" if lab == "old" else "BC"][te] = iso_fit(sig(zt), y[tr]).predict(sig(ze))
            tm = [x for x in ms if x != m]
            vm = [tm[2], tm[8]]
            fi, va = tr & ~np.isin(mon, vm), tr & np.isin(mon, vm)
            ci = cfac({m, *vm})
            li = LogisticRegression(C=1.0, max_iter=500).fit(lin(fi, ci), y[fi])
            zf, zv = li.decision_function(lin(fi, ci)), li.decision_function(lin(va, ci))
            Xf, Xv, Xt, Xe = tree(fi, zf, ci), tree(va, zv, ci), tree(tr, zt, cf), tree(te, ze, cf)
            P = {a: [] for a in arms}
            for s in SEEDS:
                p = {**PARAMS, "seed": s, "num_threads": 3}
                ds = lgb.Dataset(Xf, y[fi], init_score=zf)
                b = lgb.train(p, ds, max(ARMS[a][1] for a in arms), valid_sets=[lgb.Dataset(Xv, y[va], init_score=zv, reference=ds)], callbacks=[lgb.early_stopping(25, verbose=False)])
                n = {a: min(int(b.best_iteration), ARMS[a][1]) for a in arms}
                bt = lgb.train(p, lgb.Dataset(Xt, y[tr], init_score=zt), max(n.values()))
                for a in arms:
                    rounds[a].append(n[a])
                    q = lambda X, z: sig(z + bt.predict(X, raw_score=True, num_iteration=n[a]))
                    P[a].append(iso_fit(q(Xt, zt), y[tr]).predict(q(Xe, ze)))
            for a in arms:
                res[a][te] = np.mean(P[a], 0)
        out.update({f"{a}_p": v.astype(np.float32) for a, v in res.items()})
        out[f"{lab}_y"] = y
        print(f"Day {d} {lab}: {len(y)} rows, impacts {int(y.sum())}, cache hit {hit.mean():.1%}, median trees { {a: int(np.median(r)) for a, r in rounds.items()} }", flush=True)
    np.savez(D / f"d{d}.npz", v=R["v"], d=R["d"], cell=R["cell"], **out)


def score(match=False):
    from scripts import impact_overlay as IO, s114_scorecard as S
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import PPV, pp_backtest
    from scripts.s164_two_tier import init_of
    from scripts.s178_refit_below_mdt import chain, regime
    from scripts.s200_score import truth
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    ML, L, W = {k: g for k, g in S.ml_grids().items() if k[1] <= 3}, grid.land_mask(), truth()[2]
    Z = {d: np.load(D / f"d{d}.npz") for d in (1, 2, 3)}
    G = {}
    for d, z in Z.items():
        m = np.isfinite(z["B_p"])
        r = {c: z[c][m] for c in ("v", "d", "cell")}
        G[d] = {a: to_grids(r, z[f"{a}_p"][m], {k: g for k, g in ML.items() if k[1] == d}) for a in ("B", *ARMS)}
    MO = {a: json.loads(json.dumps(model)) for a in ("B", *ARMS)}
    if match:   # no flood data used: same number of calibrated cells at the Moderate line as OLD
        for d in G:
            t0, use = IO.day_rules(model, d)[0], lambda a: np.sort(np.concatenate([np.nan_to_num(g[L]) for k, g in G[d][a].items() if k[0] % 10000 // 100 in WARM]))[::-1]
            n0 = int((use("OLD") >= t0).sum())
            for a in ("NEW", "NEW6"):
                x = use(a)
                MO[a]["rules"].setdefault("mdt_t", {})[str(d)] = round(float((x[n0 - 1] + x[n0]) / 2), 4)
            log(f"Day {d}: Moderate line {t0} -> " + ", ".join(f"{a} {MO[a]['rules']['mdt_t'][str(d)]}" for a in ("NEW", "NEW6")))
    ks = sorted(k for d in G for k in G[d]["B"] if k[0] % 10000 // 100 in WARM and 20250702 <= k[0] <= 20260930)
    P = pp_backtest({k[0] for k in ks})
    ks = [k for k in ks if k[0] in P and k[0] in W]
    AI, SV = aifs_grids(ks), sev_grids()
    A = {a: np.zeros((4, 3, 4)) for a in ("B", *ARMS)}   # lead, (SLGT+, MDT+, SLGT+ vs warnings), hits drawn observed false
    n = [0] * 4
    for k in ks:
        pp, R = np.where(P[k[0]] > 4, 0, P[k[0]]), regime(init_of(*k), k[1], L)
        n[k[1]] += 1
        for a in A:
            f = np.nan_to_num(chain(G[k[1]][a][k], ML[k], AI.get(k), SV.get(k), k[1], MO[a], R))
            for j, (t, o) in enumerate(((.15, pp >= 2), (.40, pp >= 3), (.15, W[k[0]]))):
                x = (f >= t) & L
                A[a][k[1], j] += (x & o).sum(), x.sum(), (o & L).sum(), (x & (pp < 2)).sum()
    csi = lambda x: x[..., 0] / (x[..., 1] + x[..., 2] - x[..., 0])
    c = {a: csi(x[1:]) for a, x in A.items()}
    log(f"PP {PPV}; Jun-Sep days per lead {n[1:]}")
    for a in A:
        log(f"{a:4s} " + " | ".join(f"Day {d + 1} SLGT+ {c[a][d, 0]:.3f} MDT+ {c[a][d, 1]:.3f} (drawn {A[a][d + 1, 1, 1]:.0f}, false {A[a][d + 1, 1, 3]:.0f}) SLGT+ vs warnings {c[a][d, 2]:.3f}" for d in range(3)) + f" | sum {c[a][:, :2].sum():.3f}")
    s, ok = {a: c[a][:, :2].sum() for a in A}, {}
    fa = {a: A[a][:, 1, 3].sum() for a in A}
    for a in ("NEW", "NEW6"):
        R = {"a": (c[a][:, 0] >= c["OLD"][:, 0] - .005).all() and (c[a][:, 1] >= c["OLD"][:, 1] - .01).all(), "b": s[a] >= s["OLD"] - .005, "c": s[a] >= s["B"] + .01,
             "d": c[a][:, 2].sum() >= c["OLD"][:, 2].sum() - .005, "e": fa[a] <= 1.1 * fa["OLD"]}
        ok[a] = all(R.values())
        log(f"{a}: false MDT+ {fa['OLD']:.0f} -> {fa[a]:.0f}; rules { {k: bool(v) for k, v in R.items()} } -> {'PASS' if ok[a] else 'FAIL'}")
    log("choice: " + ("NEW6" if ok["NEW6"] and s["NEW6"] >= s["NEW"] + .005 else "NEW" if ok["NEW"] else "none"))
    (C.OUTPUT / ("s204b.txt" if match else "s204.txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fit(int(sys.argv[2])) if sys.argv[1] == "fit" else score(sys.argv[1] == "match")
