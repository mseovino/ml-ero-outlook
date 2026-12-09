"""Section 152: Stage-2 impact nudger (the forecaster's Antigravity experiment) rebuilt inside the deployed Candidate C
(s148 candidate_c, MIN30) and scored through the s133 shadow rules vs PP v5.2 (VALIDATION.md 152, pre-registered).
Physics features come from the experiment's feature cache in NUDGER_DIR
(default ~/.gemini/antigravity/brain/747686dc-b95e-48a7-9843-f6b05c7c7ad8/scratch/cache).
    python -m scripts.s152_stage2   -> output/s152_stage2.txt
"""
import json
import os
import pathlib

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import iso_fit, office_counts, rows as srows, to_grids
from scripts.s148_office_factor import candidate_c, factor

NDIR = pathlib.Path(os.environ.get("NUDGER_DIR", pathlib.Path.home() / ".gemini/antigravity/brain/"
                                   "747686dc-b95e-48a7-9843-f6b05c7c7ad8/scratch/cache"))
OUTF = C.OUTPUT / "s152_stage2.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
SEEDS = (0, 1, 2)
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=7, max_depth=3, min_data_in_leaf=3000, lambda_l1=2.0,
              lambda_l2=50.0, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, max_bin=255, num_threads=10,
              verbose=-1)
EXTRA = ["cl_speed", "corfidi", "llj_speed", "rain_motion", "peak_frac", "comb_cape_max", "ec_ens_cape_mean", "pwat_mean",
         "aifs_tot_n7max", "aifs_axis_focus_24h", "aifs_axis_focus_6h", "aifs_minus_ag_qpf24h", "aifs_24h_to_ffg6", "ffg6",
         "aifs_pk6_x_logcape", "r_aifs_pk6_x_pwat", "hrrr_minus_aifs_24h"]
U2 = ["r_hrrr_pk1", "r_hrrr_pk3", "r_aifs_pk6", "r_ag_pk6", "aifsens_ep_p50", "aigefs_std"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def phys(R):
    """Experiment feature cache rows for R (valid, day, cell); NaN where the cache has no row."""
    m = np.load(NDIR / "meta_d13.npz")
    key = lambda v, d, c: v.astype(np.int64) * 100_000 + d.astype(np.int64) * 10_000 + c.astype(np.int64)
    mk = key(m["valid"], m["day"], m["iy"].astype(np.int64) * grid.NX + m["ix"])
    o = np.argsort(mk)
    sk = mk[o]
    xe, xu = np.load(NDIR / "X_extra_d13.npy", mmap_mode="r"), np.load(NDIR / "X_u2_d13.npy", mmap_mode="r")
    en = m["extra_names"].tolist()
    un = json.loads((C.MODELS / "stack_v20_hfa_u_2run.json").read_text())["feats"]
    blk = np.hstack([np.asarray(xe[:, [en.index(k) for k in EXTRA]], np.float32),
                     np.asarray(xu[:, [un.index(k) for k in U2]], np.float32)])
    rk = key(R["v"], R["d"], R["cell"])
    pos = np.clip(np.searchsorted(sk, rk), 0, len(sk) - 1)
    hit = sk[pos] == rk
    out = np.full((len(rk), blk.shape[1]), np.nan, np.float32)
    out[hit] = blk[o[pos[hit]]]
    return out, hit


def fit_all(R, OC, cw, west_off, XP):
    """B0 (= candidate_c MIN30, recomputed) and the nudged arms, leave-one-month-out, Days 1-3."""
    n = len(R["p"])
    B0 = np.full(n, np.nan, np.float32)
    PC = {s: np.full(n, np.nan, np.float32) for s in SEEDS}
    months = np.unique(R["month"])
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = np.unique(strata)
    lp = np.log(np.clip(R["p"], 1e-3, 0.999) / (1 - np.clip(R["p"], 1e-3, 0.999)))
    oh = (strata[:, None] == ust[None, :]).astype(np.float32)
    cool = (R["season"] == "cool").astype(np.float32)
    rounds = {s: [] for s in SEEDS}
    for d in (1, 2, 3):
        md = R["d"] == d
        for mth in months:
            te, tr = md & (R["month"] == mth), md & (R["month"] != mth)
            if not te.any():
                continue

            def cfac(excl):
                tot = sum(v for k, v in OC.items() if k not in excl)
                g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
                f = factor("MIN30", tot, west_off, g)
                return np.where(cw.ravel() >= 0, f[np.clip(cw.ravel(), 0, None)], np.log(g))

            def lin(sel, cf):
                return np.column_stack([lp[sel], R["u"][sel], R["d30"][sel], cf[R["cell"][sel]], oh[sel]])

            def tree(sel, z, cf):
                return np.column_stack([z, lp[sel], R["p"][sel], R["u"][sel], R["d30"][sel], cf[R["cell"][sel]], cool[sel],
                                        XP[sel]]).astype(np.float32)

            cf = cfac({mth})
            lr = LogisticRegression(C=1.0, max_iter=500).fit(lin(tr, cf), R["y"][tr])
            ztr, zte = lr.decision_function(lin(tr, cf)), lr.decision_function(lin(te, cf))
            sig = lambda z: 1 / (1 + np.exp(-z))
            B0[te] = iso_fit(sig(ztr), R["y"][tr]).predict(sig(zte))
            # inner early stopping on 2 training months (3rd and 9th), Candidate C refit without them
            tm = [x for x in months if x != mth and (md & (R["month"] == x)).any()]
            vm = [tm[2], tm[8]]
            fi, va = tr & ~np.isin(R["month"], vm), tr & np.isin(R["month"], vm)
            cfi = cfac({mth, *vm})
            lri = LogisticRegression(C=1.0, max_iter=500).fit(lin(fi, cfi), R["y"][fi])
            zf, zv = lri.decision_function(lin(fi, cfi)), lri.decision_function(lin(va, cfi))
            yv = R["y"][va]
            l0 = -np.mean(yv * np.log(np.clip(sig(zv), 1e-7, 1)) + (1 - yv) * np.log(np.clip(1 - sig(zv), 1e-7, 1)))
            Xtr, Xte = tree(tr, ztr, cf), tree(te, zte, cf)
            for s in SEEDS:
                p = {**PARAMS, "seed": s}
                dsf = lgb.Dataset(tree(fi, zf, cfi), R["y"][fi], init_score=zf)
                dsv = lgb.Dataset(tree(va, zv, cfi), yv, init_score=zv, reference=dsf)
                b = lgb.train(p, dsf, 200, valid_sets=[dsv], callbacks=[lgb.early_stopping(25, verbose=False)])
                bi = int(b.best_iteration) if b.best_score["valid_0"]["binary_logloss"] < l0 - 1e-6 else 0
                rounds[s].append(bi)
                if bi == 0:
                    PC[s][te] = B0[te]
                    continue
                bt = lgb.train(p, lgb.Dataset(Xtr, R["y"][tr], init_score=ztr), bi)
                rtr, rte = sig(ztr + bt.predict(Xtr, raw_score=True)), sig(zte + bt.predict(Xte, raw_score=True))
                PC[s][te] = iso_fit(rtr, R["y"][tr]).predict(rte)
        log(f"  day {d} done; rounds so far per seed: " + " | ".join(f"s{s} med {int(np.median(rounds[s]))}" for s in SEEDS))
    return B0, PC


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import HIGH_SEV, MRGL_HALO, WEST_FULL, L, pp_backtest
    from scripts.s133_d45 import shadow
    assert HIGH_SEV == 0.15 and MRGL_HALO == (3.0, 0.05) and WEST_FULL   # PP v5.2
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, REG, CWA = S.ml_grids(), S.regions(), S.offices()
    R = srows(ML, dates, T, REG)
    OC, cw = office_counts(dates, T, CWA)
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    west_off = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > 0.5 if ((cwf == i) & land).any() else False
                         for i in range(len(ids))])
    XP, hit = phys(R)
    d13 = R["d"] <= 3
    log(f"Section 152: Stage-2 nudger inside deployed Candidate C vs PP v5.2. {d13.sum():,} Day 1-3 rows; feature cache "
        f"covers {hit[d13].mean():.1%}")
    B0, PC = fit_all(R, OC, cw, west_off, XP)
    ref = candidate_c(R, OC, cw, "MIN30", west_off)
    mx = float(np.nanmax(np.abs(B0[d13] - ref[d13])))
    log(f"Reproduction: B0 vs s148.candidate_c MIN30 (Days 1-3) max |diff| {mx:.2e}")
    if not mx < 1e-6:
        log("STOP: reproduction check failed (pre-registered)")
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    arms = {"B0": ref}
    for s in SEEDS:
        arms[f"PC_s{s}"] = np.where(d13, PC[s], ref)
    arms["PC_avg3"] = np.where(d13, np.mean([PC[s] for s in SEEDS], 0), ref)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    A = {}
    for nm, vals in arms.items():
        GC = to_grids(R, vals, ML)
        A[nm] = {}
        for k in keys:
            if k not in GC:
                continue
            f = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=0.0)
            pp = np.asarray(PP[k[0]])
            row = []
            for thr, lv in ((0.15, 2), (0.40, 3)):
                fm, om = (f >= thr) & L, (pp >= lv) & L
                row += [(fm & om).sum(), fm.sum(), om.sum()]
            row.append(((f >= 0.40) & L & (pp < 2)).sum())
            A[nm][k] = row
        log(f"  scored {nm}")
    ARMS = list(arms)
    common = sorted(set.intersection(*(set(A[nm]) for nm in ARMS)))
    csi = lambda s, j: s[j] / max(s[j + 1] + s[j + 2] - s[j], 1)
    mon = lambda k: (k[0] // 100) % 100
    subsets = {"full": lambda k: True, "cool (Oct-May)": lambda k: mon(k) in COOL, "Dec-Feb": lambda k: mon(k) in (12, 1, 2),
               "warm (Jun-Sep)": lambda k: mon(k) not in COOL, "Jul-Sep 2026": lambda k: k[0] >= 20260701}
    tab = {}
    for sn, f in subsets.items():
        log(f"\n=== {sn} ===")
        for d in (1, 2, 3):
            K = [k for k in common if k[1] == d and f(k)]
            parts = []
            for nm in ARMS:
                s = np.array([A[nm][k] for k in K], float).sum(0)
                tab[(sn, nm, d)] = s
                parts.append(f"{nm} {csi(s, 0):.3f}/{csi(s, 3):.3f} (MDT {int(s[4])}, false {int(s[6])})")
            log(f"  Day {d} ({len(K)} d) SLGT+/MDT+: " + " | ".join(parts) + f" | PP MDT+ {int(s[5])}")
    log("\n=== Pre-registered rule (PC_avg3 vs B0) ===")
    t = lambda sn, nm, d, j: csi(tab[(sn, nm, d)], j)
    c1 = all(t("full", "PC_avg3", d, 0) >= t("full", "B0", d, 0) - 0.005 and t("full", "PC_avg3", d, 3) >= t("full", "B0", d, 3) - 0.01
             for d in (1, 2, 3))
    cs = "cool (Oct-May)"
    c2 = (all(t(cs, "PC_avg3", d, 0) >= t(cs, "B0", d, 0) - 0.005 for d in (1, 2, 3))
          and sum(t(cs, "PC_avg3", d, 3) for d in (1, 2, 3)) >= sum(t(cs, "B0", d, 3) for d in (1, 2, 3)))
    gain = {nm: sum(t("full", nm, d, j) - t("full", "B0", d, j) for d in (1, 2, 3) for j in (0, 3)) for nm in ARMS[1:]}
    c3 = gain["PC_avg3"] >= 0.01
    c4 = all(gain[f"PC_s{s}"] > 0 for s in SEEDS)
    log(f"  (1) full-sample per-day floors {'pass' if c1 else 'FAIL'}; (2) cool season {'pass' if c2 else 'FAIL'}; "
        f"(3) summed gain {gain['PC_avg3']:+.3f} (>= +.010) {'pass' if c3 else 'FAIL'}; "
        f"(4) seeds {({k: round(v, 3) for k, v in gain.items()})} {'pass' if c4 else 'FAIL'}")
    ok = True
    for d in (1, 2, 3):
        K = [k for k in common if k[1] == d]
        vday = np.array([k[0] for k in K])
        days = np.unique(vday)
        idx = [np.where(vday == u)[0] for u in days]
        X = np.array([A["PC_avg3"][k] for k in K], float)
        Y = np.array([A["B0"][k] for k in K], float)
        for j, nmj in ((0, "SLGT+"), (3, "MDT+")):
            for seed in (152, 2):
                rng = np.random.default_rng(seed)
                bs = []
                for _ in range(1000):
                    sel = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                    bs.append(csi(X[sel].sum(0), j) - csi(Y[sel].sum(0), j))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                ok &= lo >= -0.01
                log(f"  Day {d} {nmj} PC_avg3 - B0 {csi(X.sum(0), j) - csi(Y.sum(0), j):+.3f}, seed {seed} CI {lo:+.3f}..{hi:+.3f}")
    log(f"  (5) bootstrap {'pass' if ok else 'FAIL'}")
    log(f"=> {'PASS: next step is the final fit and the 12/06 + 12/01 replays for forecaster review' if all((c1, c2, c3, c4, ok)) else 'FAIL: recorded, no live work'}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
