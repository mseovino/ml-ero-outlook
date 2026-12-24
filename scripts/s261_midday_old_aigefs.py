"""Section 261: how old the AIGEFS in the Days 2-3 midday update may be (VALIDATION.md 261, pre-registered).
    V2A_TAG=2run python -m scripts.s261_midday_old_aigefs fields     -> data/processed/s261/ag_<init>.npz (AIGEFS fields of the older runs)
    V2A_TAG=2run python -m scripts.s261_midday_old_aigefs fit 2 | 3  -> data/processed/s261/oof{day}.npz
    V2A_TAG=2run python -m scripts.s261_midday_old_aigefs score      -> output/s261.txt"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import datetime as dt
import json
import warnings
from pathlib import Path

import numpy as np

from ero import config as C, grid

warnings.filterwarnings("ignore")
D, L, SH = C.PROCESSED / "s261", grid.land_mask(), (grid.NY, grid.NX)
U20, T1 = C.PROCESSED / "update20", C.PROCESSED / "v20_inputs_u20t1"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
AGES = {"S6": 0, "S30": 1, "S54": 2}      # arm -> days between the update and the 00Z AIGEFS run used
D.mkdir(exist_ok=True)


def fields(s):
    """The AIGEFS fields of update20_inputs.one for Days 2-3 of update s, from the 00Z run 0, 1 and 2 days before."""
    from ero import aiens, stack
    d0, R = dt.datetime.strptime(s, "%Y%m%d"), {}
    for arm, k in AGES.items():
        run = d0 - dt.timedelta(days=k)
        p = aiens.path("aigefs", run)
        if not p.exists():
            continue
        with np.load(p) as z:
            fh, q = list(z["fhrs"]), z["mem_apcp"]
        for day in (2, 3):
            win = C.day_fhrs(day + k)
            if not all(h in fh for h in win):
                continue
            for n, v in stack.ai_fields(run, day + k).items():
                if "aigefs" in n:
                    R[f"{arm}_{day}_{n}"] = np.asarray(v, np.float32)
            m6 = np.nan_to_num(q[:, [fh.index(h) for h in win]].astype(np.float32))
            R[f"{arm}_{day}_aigefs_std"], R[f"{arm}_{day}_ag_peak6"] = m6.sum(1).std(0) / 25.4, m6.max(1).mean(0) / 25.4
    np.savez(D / f"ag_{s}.npz", **R)
    return s, len(R)


class Old:
    """An input file of the update with its Days 2-3 AIGEFS fields taken from an older run (as live_update20 would build them)."""
    def __init__(self, z, a, arm):
        self.z, self.a, self.arm, self.files = z, a, arm, z.files

    def __getitem__(self, k):
        if k[0] not in "23" or not ("aigefs" in k or "ag_p" in k):
            return self.z[k]
        if k[2:] == "r_ag_pk6":
            return self.a[f"{self.arm}_{k[0]}_ag_peak6"] * 25.4 / self.z[f"{k[0]}_ffg6"]
        return self.a[f"{self.arm}_{k}"]


def fit(day):
    from scripts import fit_v12, fit_v20, hfa, update20_test as T
    from scripts.cap_calibration import capped_map
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix
    from scripts.stack_alternatives import lr_fit
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    row = np.flatnonzero((df.day == day).to_numpy())
    A = addon_matrix(df)[0][row]
    df, Xc, y = df.iloc[row].reset_index(drop=True), Xc[row], z["label"].astype(float)[row]
    AG = {}
    for i in np.unique(df.init.values):
        f = D / f"ag_{i}.npz"
        if f.exists():
            with np.load(f) as q:
                if all(f"{a}_{day}_ag_peak6" in q.files for a in AGES):
                    AG[str(i)] = {k: q[k] for k in q.files}
    allages = df.init.astype(str).isin(list(AG)).to_numpy()
    fit_v20.fit = lr_fit(1.0)
    fit_v12.rng = np.random.default_rng(0)
    real, off = np.load, Xc.shape[1] + A.shape[1]
    ir, ia = fit_v20.NAMES.index("r_aifs_pk6"), fit_v20.NAMES.index("r_ag_pk6")

    def matrix(arm):
        def load(p, *a, **k):
            f, s = real(p, *a, **k), Path(str(p)).stem
            return Old(f, AG[s], arm) if arm and s in AG and Path(str(p)).parent in (U20, T1) else f
        np.load, sfx = load, fit_v20.SFX
        try:
            X12, have = T.x12_rows(df, Xc, (day,))
            fit_v20.SFX = "_u20t1"
            V = fit_v20.v20_matrix(df)

            def g5(i):
                p = T.U20 / f"{i}.npz"
                if not p.exists():
                    return None
                u = np.load(p)
                return lambda k: u[k].astype(float) if k.endswith("g5_mean24_in") and k in u.files else None
            H = T.hfa_rows(df, T1, g5)
        finally:
            np.load, fit_v20.SFX = real, sfx
        X = np.hstack([X12, A, V, H])
        return np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + ir], X[:, off + ia])]), have
    names = json.loads((C.MODELS / "stack_u20t1.json").read_text())["feats"]
    X, have = matrix(None)
    assert X.shape[1] == len(names)
    alt = {}
    for a in AGES:
        Z = matrix(a)[0]
        ch = [j for j in range(len(names)) if np.abs(np.nan_to_num(X[allages, j]) - np.nan_to_num(Z[allages, j])).max() > 1e-6]
        assert ch and all("aig" in names[j] or "ag" in names[j] for j in ch), [names[j] for j in ch]
        r = np.corrcoef(X[allages & have][:, names.index("aigefs_mean")], Z[allages & have][:, names.index("aigefs_mean")])[0, 1]
        print(f"Day {day} {a}: {len(ch)} columns differ; mean rain against the 06Z run, correlation {r:.3f}", flush=True)
        alt[a] = (ch, Z[:, ch].copy())
        del Z
    fp, hp = (df.init <= fit_v20.FIT_END).to_numpy(), (df.init >= fit_v20.HOLD_START).to_numpy()
    mo, r = (df.valid // 100).to_numpy(), {k: np.full(len(df), np.nan) for k in ("F", *AGES)}

    def predict(g, te):
        x = X[te]
        r["F"][te] = g.predict_proba(x)[:, 1]
        for a, (ch, c) in alt.items():
            x[:, ch] = c[te]
            r[a][te] = g.predict_proba(x)[:, 1]
    for m in np.unique(mo[fp]):
        predict(fit_v20.fit(X[fp & (mo != m)], y[fp & (mo != m)]), fp & (mo == m))
    _, (cx, cy) = capped_map(r["F"][fp], y[fp], df.valid.values[fp])
    predict(fit_v20.fit(X[fp], y[fp]), hp)
    p = {k: np.interp(a, cx, cy).astype(np.float32) for k, a in r.items()}
    q = np.load(C.PROCESSED / "s260" / f"oof{day}.npz")
    ok = have & np.isfinite(q["F"]) & np.isfinite(p["F"])
    print(f"Day {day}: FULL against 260, max difference {np.abs(p['F'] - q['F'])[ok].max():.1e}; rows with every age {allages.mean():.1%}", flush=True)
    np.savez_compressed(D / f"oof{day}.npz", row=row, have=have & allages, **p)


def score():
    from scripts import impact_overlay as IO
    from scripts.build_dryness import OUT, Dryness
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.ec_instability import deployed, with_gconv
    from scripts.live_update20 import q_apply, t1_frame
    from scripts.ne_analogs import frame
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s178_refit_below_mdt import chain, regime
    from scripts.s200_score import truth
    from scripts.s213_final import ini
    from scripts.s225_scorecard import card
    from scripts.s253_ne_moderates import full_truth
    from scripts.truth_v2w_maps import truth_labels
    ARMS = ("F", *AGES)
    z, fr = np.load(CACHE), frame()
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    sev = z["sev"][fr.k.values]
    cur = np.load(C.PROCESSED / "early_detect_preds_u20_current.npz")["p_v20"].astype(float)
    raw0 = np.load(C.PROCESSED / "u20t1_oof.npz")["p_v20"].astype(float)
    m23, raw, pv = np.zeros(len(raw0), bool), {k: raw0.copy() for k in ARMS}, z["p_v20"]
    for d in (2, 3):
        q = np.load(D / f"oof{d}.npz")
        ok = q["have"] & np.isfinite(q["F"]) & np.isfinite(pv[q["row"]])
        m23[q["row"][ok]] = True
        for k in ARMS:
            raw[k][q["row"][ok]] = q[k][ok]
    day, valid, iy, ix, init = (z[k] for k in ("day", "valid", "iy", "ix", "init"))
    o = np.flatnonzero(np.isin(day, (2, 3)))
    key = valid[o].astype(np.int64) * 10 + day[o]
    o, key = o[np.argsort(key, kind="stable")], np.sort(key)
    groups = {(int(valid[i[0]]), int(day[i[0]])): i for i in np.split(o, np.flatnonzero(np.diff(key)) + 1)}
    groups = {k: i for k, i in groups.items() if m23[i].mean() > .9}

    def on_grid(a, i):
        g = np.zeros(SH, np.float32)
        g[iy[i], ix[i]] = np.nan_to_num(a[i])
        return g
    G, f1 = {"0": {k: on_grid(cur, i) for k, i in groups.items()}}, t1_frame(fr, m23)
    qmap = json.loads((C.MODELS / "qmap_u20t1.json").read_text())
    rk = [c for c in f1.columns if "ag_pk6" in c]
    for k in ARMS:
        f = f1.copy()
        if k != "F" and rk:      # the rate column of the frame, as in the maps
            for i0, j in f[m23[f.k.values] & f.day.isin([2, 3]).to_numpy()].groupby(["init", "day"]).groups.items():
                with np.load(D / f"ag_{i0[0]}.npz") as q, np.load(T1 / f"{i0[0]}.npz") as t:
                    f.loc[j, rk[0]] = (q[f"{k}_{i0[1]}_ag_peak6"] * 25.4 / t[f"{i0[1]}_ffg6"])[f.iy.loc[j], f.ix.loc[j]]
        f["p_v20"] = raw[k][f.k.values]
        dep = deployed(f, raw[k], yw)
        for (v, d), i in groups.items():
            dep[i] = q_apply(dt.datetime.strptime(str(int(init[i[0]])), "%Y%m%d"), d, on_grid(dep, i), qmap)[0][iy[i], ix[i]]
        dep = with_gconv(f, dep, sev)[0]
        G[k] = {g: on_grid(dep, i) for g, i in groups.items()}
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    P, (_, UR, W) = full_truth(), truth()
    ks = sorted(k for k in groups if k[0] in P and k[0] in UR and k[0] in W)
    AI, SV, dry, M = aifs_grids(ks), sev_grids(), Dryness(), {k: {} for k in G}
    for v, d in ks:
        si = ini(v, d)
        f = OUT / f"{si}.npz"
        d30 = np.load(f)["d30"] if f.exists() else dry.grids(dt.datetime.strptime(si, "%Y%m%d"))["d30"]
        R = regime(int(si), d, L)
        for a in G:
            g = small_rule(G[a][v, d])
            M[a][v, d] = np.nan_to_num(chain(IO.calibrate(g, d, v, d30, model), g, AI.get((v, d)), SV.get((v, d)), d, model, R)).astype(float)
    np.savez_compressed(D / "maps.npz", **{f"{a}_{v}_{d}": g.astype(np.float32) for a in M for (v, d), g in M[a].items()})
    out = [f"{len(ks)} maps, {len({k[0] for k in ks})} valid days {ks[0][0]}-{ks[-1][0]}"]
    sel = {"all": lambda k: True, "Oct-May": lambda k: k[0] // 100 % 100 in COOL, "Jun-Sep": lambda k: k[0] // 100 % 100 not in COOL, "Day 2": lambda k: k[1] == 2, "Day 3": lambda k: k[1] == 3}
    nm = {"0": "NIGHT", "F": "FULL", **{a: a for a in AGES}}
    for a in ARMS:
        card(f"{nm[a]} against NIGHT, all", {k: M["0"][k] for k in ks}, {k: M[a][k] for k in ks}, P, UR, W, out)

    def csi(a, f, t, T):
        h = n = o = 0
        for k in ks:
            if f(k):
                x, y = (M[a][k] >= t - 1e-6) & L, T(k[0]) & L
                h, n, o = h + (x & y).sum(), n + x.sum(), o + y.sum()
        return h / max(n + o - h, 1), int(n), int(o)
    r = {(a, s): (csi(a, f, .15, lambda v: P[v] >= 2), csi(a, f, .05, lambda v: P[v] >= 1), csi(a, f, .15, lambda v: W[v] > 0), csi(a, f, .40, lambda v: P[v] >= 3)) for s, f in sel.items() for a in M}
    for (a, s), x in r.items():
        out.append(f"{nm[a]:5s} {s:8s} PP SLGT+ {x[0][0]:.4f} (drawn {x[0][1]}, PP {x[0][2]}) MRGL+ {x[1][0]:.4f} | warnings SLGT+ {x[2][0]:.4f} | MDT+ {x[3][0]:.4f} (drawn {x[3][1]}, PP {x[3][2]})")
    bs = {a: sum(((np.minimum(M[a][k], .69) - (UR[k[0]] > 0)) ** 2)[L].sum() for k in ks) for a in M}
    ok, o = True, r["0", "all"]
    for a in AGES:
        n, sz = r[a, "all"], r[a, "all"][0][1] / r["F", "all"][0][1]
        m = {1: n[0][0] >= o[0][0] and all(n[i][0] >= o[i][0] - .002 for i in (1, 2)) and bs[a] <= bs["0"], 2: all(r[a, s][0][0] >= r["0", s][0][0] - .005 for s in ("Oct-May", "Jun-Sep")), 3: abs(sz - 1) <= .15}
        ok = ok and all(m.values())
        out.append(f"{a}: UFVS+reports Brier against NIGHT {bs[a] / bs['0'] - 1:+.2%} (FULL {bs['F'] / bs['0'] - 1:+.2%}); Slight+ boxes / FULL {sz:.2f}; marks { {k: bool(v) for k, v in m.items()} } => {'PASS' if all(m.values()) else 'FAIL'}; usable as the limit: {ok}")
    print("\n".join(map(str, out)))
    (C.OUTPUT / "s261.txt").write_text("\n".join(map(str, out)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "fields":
        from multiprocessing import Pool
        with Pool(4) as p:
            n = p.map(fields, sorted(f.stem for f in U20.glob("2*.npz")), chunksize=8)
        print(len(n), "updates; fields per update", {k: sum(b == k for _, b in n) for k in {b for _, b in n}})
    else:
        score() if sys.argv[1] == "score" else fit(int(sys.argv[2]))
