"""Section 238: does the model need the AIGEFS? (VALIDATION.md 238, pre-registered).
Arms: T = live first guess with the AIGEFS, M = same model with the AIGEFS missing, N = refitted without its 11 inputs.
    V2A_TAG=2run python -m scripts.s238_no_aigefs prep D [D ..]     design tables per lead day (scratch, data/processed/s238)
    V2A_TAG=2run python -m scripts.s238_no_aigefs fit D T|N [SEED]  out-of-sample first guess; T also predicts M
    V2A_TAG=2run python -m scripts.s238_no_aigefs maps T|M|N [SEED] first-guess chain, impact calibration, area rules
    V2A_TAG=2run python -m scripts.s238_no_aigefs score [SEED]      the 225 card and the rules -> output/s238_s<SEED>.txt
    V2A_TAG=2run python -m scripts.s238_no_aigefs night 13|45 [SEED] M against N (nights without any AIGEFS)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

from ero import config as C, grid, stack

R198, D = C.PROCESSED / "s198", C.PROCESSED / "s238"
D.mkdir(exist_ok=True)
L = grid.land_mask()
ini = lambda v, d: f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}"


def ag_cols(d):
    """Columns that carry the AIGEFS: v1.2 block, and for Days 1-3 the v2.0 rate and its urban product."""
    from scripts import fit_v20, hfa
    c = [i for i, f in enumerate(stack.V12_FEATS) if "aigefs" in f]
    if d <= 3:
        n = len(stack.V12_FEATS) + 3          # + precipitation-type add-on
        e = n + len(fit_v20.NAMES)
        c += [n + fit_v20.NAMES.index("r_ag_pk6"), -len(hfa.URBAN_NAMES) + hfa.URBAN_NAMES.index("u_x_r_ag_pk6")]
        assert e > 0
    return c


def prep(days):
    """As s198_flash_refit.prep (design tables only)."""
    from scripts import fit_v12, fit_v20, hfa
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix
    df, Xc = fit_v12.load("v10")
    for d in days:
        k = np.flatnonzero((df.day == d).to_numpy())
        assert np.array_equal(k, np.load(R198 / f"rows{d}.npz")["k"])
        q = df.iloc[k].reset_index(drop=True)
        X = np.hstack([Xc[k], addon_matrix(q)[0]])
        if d <= 3:
            V = fit_v20.v20_matrix(q)
            u = hfa.urban_columns(q.iy.values, q.ix.values, V[:, fit_v20.NAMES.index("r_aifs_pk6")], V[:, fit_v20.NAMES.index("r_ag_pk6")])
            X = np.hstack([X, V, hfa.extra_columns(q), u])
        else:
            X = np.hstack([X, eps_rows(q, True)])
        c = ag_cols(d)
        miss = X[:, stack.V12_FEATS.index("aigefs_missing")] > 0
        spread = np.ptp(X[miss][:, c], axis=0) if miss.any() else None
        print(f"day {d}: {X.shape}, AIGEFS columns {c}, rows without it {miss.mean():.0%}, their column ranges {spread}", flush=True)
        np.save(D / f"X{d}.npy", X)


def fit(d, arm, seed):
    from scripts import fit_v12, fit_v20
    from scripts.stack_alternatives import lr_fit
    from sklearn.isotonic import IsotonicRegression
    r = np.load(R198 / f"rows{d}.npz")
    init, valid, k = r["init"], r["valid"], r["k"]
    y = np.load(R198 / "labels.npz")["ufvs_v2_masked"][k].astype(float)
    X, c = np.load(D / f"X{d}.npy"), ag_cols(d)
    f, Xm = lr_fit(1.0), None
    if arm == "N":
        X = np.delete(X, [i % X.shape[1] for i in c], axis=1)
    else:
        i0 = np.flatnonzero(X[:, stack.V12_FEATS.index("aigefs_missing")] > 0)
        Xm = X.copy()
        for i in c:
            Xm[:, i] = X[i0[0], i] if i0.size else 0.0
        if not i0.size:
            Xm[:, stack.V12_FEATS.index("aigefs_missing")] = 1.0
    fit_v12.rng = np.random.default_rng(seed)
    fp, hp, mo = init <= fit_v20.FIT_END, init >= fit_v20.HOLD_START, valid // 100
    oof, oom = np.zeros(len(y)), np.zeros(len(y))
    for m in np.unique(mo[fp]):
        tr, te = fp & (mo != m), fp & (mo == m)
        g = f(X[tr], y[tr])
        oof[te] = g.predict_proba(X[te])[:, 1]
        if Xm is not None:
            oom[te] = g.predict_proba(Xm[te])[:, 1]
    if d <= 3:
        _, (cx, cy) = fit_v20.capped_map(oof[fp], y[fp], valid[fp])
        cal = lambda q: np.interp(q, cx, cy)
    else:
        cal = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp]).predict
    g = f(X[fp], y[fp])
    for n, o, Z in ((arm, oof, X), ("M", oom, Xm)):
        if Z is None:
            continue
        p = np.full(len(y), np.nan)
        p[fp], p[hp] = cal(o[fp]), cal(g.predict_proba(Z[hp])[:, 1])
        np.save(D / f"oof{d}_{n}_s{seed}.npy", p)
    if arm == "T":
        ref, p = np.load(R198 / f"oof{d}_a0_s{seed}.npy"), np.load(D / f"oof{d}_T_s{seed}.npy")
        ok = np.isfinite(ref) & np.isfinite(p)
        print(f"day {d}: reproduces section 198, max difference {np.abs(ref[ok] - p[ok]).max():.1e}", flush=True)
    print(f"day {d} arm {arm} seed {seed} done", flush=True)


def first_guess(arm, seed):
    """{(valid, day): first guess after the maps and gates}, as s198_flash_refit.chain (arm 0) and ml_grids."""
    from scripts import s114_scorecard as S
    from scripts.d45_fixes import frame45
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.ec_instability import deployed
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.ne_analogs import frame
    z, lab = np.load(CACHE), np.load(R198 / "labels.npz")
    fr, f45, sev = frame(), frame45(z), None
    sev = z["sev"][fr.k.values]
    if arm != "T":
        fr["r_ag_pk6"] = fr["r_aifs_pk6"]      # live: a missing AIGEFS rate is ignored when the AIFS rate is there
        f45["ag_peak6"] = np.nan
    yo, yw = lab["ufvs_v2_masked"].astype(float), lab["ufvs_v2w_masked"].astype(float)
    p20, p45 = z["p_v20"].astype(float).copy(), z["p_v12"].astype(float).copy()
    for d in range(1, 6):
        k, raw, t = np.load(R198 / f"rows{d}.npz")["k"], np.load(D / f"oof{d}_{arm}_s{seed}.npy"), p20 if d <= 3 else p45
        m = np.isfinite(t[k])
        t[k[m]] = raw[m]
    f2 = fr.copy()
    f2["p_v20"], f2["label"] = p20[f2.k.values], yo[f2.k.values]
    a = deployed(f2, p20, yw)
    conv = gates(f2, a[f2.k.values], sev)[0]
    a = a.copy()
    a[f2.k.values[conv]] = np.minimum(a[f2.k.values[conv]], 0.39)
    q, y5 = p45[f45.k.values].copy(), yw[f45.k.values]
    west = (f45.region == "WEST").to_numpy()
    for d in (4, 5):
        i = np.flatnonzero((f45.day == d).to_numpy() & west & f45.month.isin((10, 11, 12, 1, 2, 3, 4, 5)).to_numpy() & (q >= .05) & (f45.cape_max.to_numpy() < 500))
        mo, p0, v5 = f45.valid.values[i] // 100, q[i].copy(), f45.valid.values[i]
        for mm in np.unique(mo):
            tr = mo != mm
            q[i[~tr]] = apply_map(p0[~tr], *fit_map(p0[tr], y5[i[tr]], v5[tr]), True)
    rate = np.fmax(f45.ag_peak6.to_numpy(float), f45.gf_peak6.to_numpy(float))
    with np.errstate(invalid="ignore"):
        g = (q >= .15) & (f45.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~(west & (grid.LON2D[f45.iy, f45.ix] < -117))
    q[g] = 0.14
    b = p45.copy()
    b[f45.k.values] = q
    day, valid, iy, ix = z["day"], z["valid"], z["iy"], z["ix"]
    p, out = np.where(day <= 3, a, b), {}
    i = np.flatnonzero(np.isfinite(p) & (valid >= 20250702) & (valid <= S.END))
    i = i[np.lexsort((day[i], valid[i]))]
    for g in np.split(i, np.flatnonzero(np.diff(valid[i] * 10 + day[i])) + 1):
        x = np.full(L.shape, np.nan, np.float32)
        x[iy[g], ix[g]] = p[g]
        v, d = int(valid[g[0]]), int(day[g[0]])
        if d <= 3:
            f = np.isfinite(x)
            x = np.where(f, small_rule(np.where(f, x, 0.0)), np.nan)
        out[(v, d)] = x
    return out


def maps(arm, seed):
    from scripts import impact_overlay as IO
    from scripts.build_dryness import OUT, Dryness
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s178_refit_below_mdt import VDIR, chain
    from scripts.support72 import regime_of
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    G = first_guess(arm, seed)
    have = {f.stem.split("_")[1][:8] for f in (C.DATA / "ai").glob("aigefs_*.npz")}
    ks = sorted(k for k in G if ini(*k) in have and k[0] <= 20260930)
    AI, SV, dry, out = aifs_grids([k for k in ks if k[1] <= 3]), sev_grids(), Dryness(), {}
    for v, d in ks:
        s, raw = ini(v, d), G[(v, d)]
        f = OUT / f"{s}.npz"
        d30 = np.load(f)["d30"] if f.exists() else dry.grids(dt.datetime.strptime(s, "%Y%m%d"))["d30"]
        c, rg = IO.calibrate(raw, d, v, d30, model), None
        if d <= 3:
            pv, pi = VDIR / f"{s}.npz", C.PROCESSED / "ingr_inputs" / f"{s}.npz"
            r = cape = np.full(L.shape, np.nan)
            if pv.exists():
                with np.load(pv) as q:
                    if f"{d}_r_aifs_pk6" in q.files:
                        r = q[f"{d}_r_aifs_pk6"].astype(float)
                        if arm == "T":
                            r = np.fmax(r, q[f"{d}_r_ag_pk6"].astype(float))
            if pi.exists():
                with np.load(pi) as q:
                    cape = q[f"{d}_cape_max"].astype(float) if f"{d}_cape_max" in q.files else cape
            if np.isfinite(r).any() and np.isfinite(cape).any():
                rg = (regime_of(cape, r) == "R") & L
            t = IO.day_rules(model, d)[0]
            if d in model["rules"].get("H1_days", []):
                c = IO.h1_hybrid(c, IO.calibrate_c1(raw, d, v, d30, model, r, cape), t)
        o = chain(c, raw, AI.get((v, d)), SV.get((v, d)), d, model, rg) if d <= 3 else IO.rules(IO.mdt_remap(c, IO.day_rules(model, d)[0]), model, raw, None, d)
        out[f"{v}_{d}"] = np.nan_to_num(o).astype(np.float32)
    np.savez_compressed(D / f"maps_{arm}_s{seed}.npz", **out)
    n = [sum(int((x[L] >= t).sum()) for x in out.values()) for t in (.05, .15, .40)]
    print(f"arm {arm} seed {seed}: {len(out)} maps, cells >= .05 / .15 / .40: {n}", flush=True)


def score(seed):
    from scripts.s124_pp import pp_backtest
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    Z = {a: np.load(D / f"maps_{a}_s{seed}.npz") for a in "TMN"}
    _, UR, W = truth()
    ks = sorted(tuple(map(int, k.split("_"))) for k in Z["T"].files)
    P = {int(v): np.where(x > 4, 0, x) for v, x in pp_backtest(sorted({k[0] for k in ks})).items()}
    ks = [k for k in ks if k[0] in P and k[0] in UR and k[0] in W]
    A = {a: {k: z[f"{k[0]}_{k[1]}"] for k in ks} for a, z in Z.items()}
    out, tab = [f"Section 238, seed {seed}: {len(ks)} maps, valid {ks[0][0]}..{ks[-1][0]}"], {}
    csi = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
    for lg, days in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        for se, mm in (("all", range(1, 13)), ("warm", (6, 7, 8, 9)), ("cool", (10, 11, 12, 1, 2, 3, 4, 5))):
            K = [k for k in ks if k[1] in days and k[0] // 100 % 100 in mm]
            p, u, w = np.stack([P[k[0]] for k in K]), np.stack([UR[k[0]] & L for k in K]), np.stack([W[k[0]] & L for k in K])
            for a in "TMN":
                f = np.stack([np.where(L, A[a][k], 0) for k in K])
                lo = np.stack([np.where(L, np.maximum.reduce([A[b][k] for b in "TMN"]), 1) for k in K]) < .40
                tab[lg, se, a] = [((f - u)[lo] ** 2).mean(), csi(f >= .05, (p >= 1) & L), csi(f >= .15, (p >= 2) & L), csi(f >= .40, (p >= 3) & L),
                                  csi(f >= .15, w), int((f >= .05).sum()), int((f >= .15).sum()), int((f >= .40).sum()), int(((f >= .40) & (p < 2)).sum())]
            out.append(f"\n{lg}, {se} ({len(K)} maps): Brier UFVS+reports (below .40) | PP MRGL+ SLGT+ MDT+ CSI | warnings SLGT+ CSI | cells 5 / 15 / 40% | false Moderates")
            for a in "TMN":
                t = tab[lg, se, a]
                out.append(f"  {a}: {t[0]:.6f} | {t[1]:.4f} {t[2]:.4f} {t[3]:.4f} | {t[4]:.4f} | {t[5]} / {t[6]} / {t[7]} | {t[8]}")
            for a in "MN":
                card(f"{lg} {se}: T -> {a}", {k: A["T"][k] for k in K}, {k: A[a][k] for k in K}, P, UR, W, out)
    out.append("\nRules (as good as T, both seasons):")
    for lg in ("Days 1-3", "Days 4-5"):
        for a in "MN":
            ok = []
            for se in ("warm", "cool"):
                t, x = tab[lg, se, "T"], tab[lg, se, a]
                ok.append([x[0] <= 1.0025 * t[0], x[2] >= t[2] - .003, x[1] >= t[1] - .002, x[4] >= t[4] - .003, x[3] >= t[3] - .010, x[8] <= 1.10 * t[8]])
            out.append(f"  {lg} {a}: {'PASS' if all(map(all, ok)) else 'FAIL'}  (Brier, SLGT PP, MRGL PP, warnings, MDT PP, false MDT) warm {['ok' if b else 'NO' for b in ok[0]]} cool {['ok' if b else 'NO' for b in ok[1]]}")
    s = "\n".join(map(str, out))
    (C.OUTPUT / f"s238_s{seed}.txt").write_text(s, encoding="utf-8")
    print(s)


def night(lg, seed):
    """Nights without any AIGEFS: M (what live does) against N, on the 225 card. lg 13 or 45."""
    from scripts.s124_pp import pp_backtest
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    days = (1, 2, 3) if lg == 13 else (4, 5)
    M, N = (np.load(D / f"maps_{a}_s{seed}.npz") for a in "MN")
    _, UR, W = truth()
    ks = [k for k in sorted(tuple(map(int, k.split("_"))) for k in M.files) if k[1] in days]
    P = {int(v): np.where(x > 4, 0, x) for v, x in pp_backtest(sorted({k[0] for k in ks})).items()}
    ks, out = [k for k in ks if k[0] in P and k[0] in UR and k[0] in W], []
    for se, mm in (("all", range(1, 13)), ("warm", (6, 7, 8, 9)), ("cool", (10, 11, 12, 1, 2, 3, 4, 5))):
        K = [k for k in ks if k[0] // 100 % 100 in mm]
        card(f"Days {lg // 10}-{lg % 10} {se}: M -> N", {k: M[f"{k[0]}_{k[1]}"] for k in K}, {k: N[f"{k[0]}_{k[1]}"] for k in K}, P, UR, W, out)
    s = "\n".join(map(str, out))
    (C.OUTPUT / f"s238_night{lg}_s{seed}.txt").write_text(s, encoding="utf-8")
    print(s)


if __name__ == "__main__":
    a = sys.argv[1:]
    sd = lambda i: int(a[i]) if len(a) > i else 0
    {"prep": lambda: prep([int(x) for x in a[1:]]), "fit": lambda: fit(int(a[1]), a[2], sd(3)),
     "maps": lambda: maps(a[1], sd(2)), "score": lambda: score(sd(1)), "night": lambda: night(int(a[1]), sd(2))}[a[0]]()
