"""Section 260: the Days 2-3 midday update without the AIGEFS, against no update (VALIDATION.md 260, pre-registered).
    V2A_TAG=2run python -m scripts.s260_midday_no_aigefs fit 2 | 3   -> data/processed/s260/oof{day}.npz
    V2A_TAG=2run python -m scripts.s260_midday_no_aigefs score       -> output/s260.txt"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import datetime as dt
import json
import warnings

import numpy as np

from ero import config as C, grid

warnings.filterwarnings("ignore")
D, L, SH = C.PROCESSED / "s260", grid.land_mask(), (grid.NY, grid.NX)
T1 = C.PROCESSED / "v20_inputs_u20t1"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


class NoAg:
    """An input file with every AIGEFS field blank, as update20_inputs leaves it when the run is missing."""
    def __init__(self, z):
        self.z, self.files = z, z.files

    def __getitem__(self, k):
        a = self.z[k]
        if "aigefs_missing" in k:
            return np.ones_like(a)
        return np.full_like(a, np.nan) if ("aigefs" in k or "ag_p" in k) else a


def fit(day):
    from scripts import fit_v12, fit_v20, hfa, update20_test as T
    from scripts.early_detect import CACHE
    from scripts.cap_calibration import capped_map
    from scripts.fit_v12_addons import addon_matrix
    from scripts.stack_alternatives import lr_fit
    D.mkdir(exist_ok=True)
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    row = np.flatnonzero((df.day == day).to_numpy())
    A = addon_matrix(df)[0][row]
    df, Xc, y = df.iloc[row].reset_index(drop=True), Xc[row], z["label"].astype(float)[row]
    fit_v20.fit = lr_fit(1.0)
    fit_v12.rng = np.random.default_rng(0)
    real, off = np.load, Xc.shape[1] + A.shape[1]
    ir, ia = fit_v20.NAMES.index("r_aifs_pk6"), fit_v20.NAMES.index("r_ag_pk6")

    def matrix(blank):
        def load(p, *a, **k):
            f = real(p, *a, **k)
            return NoAg(f) if blank and str(p).endswith(".npz") and ("update20" in str(p) or "v20_inputs_u20t1" in str(p)) else f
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
    (Xf, have), (Xb, _) = matrix(False), matrix(True)
    names = json.loads((C.MODELS / "stack_u20t1.json").read_text())["feats"]
    ch = [n for n, a, b in zip(names, Xf.T, Xb.T) if np.nanmax(np.abs(np.nan_to_num(a) - np.nan_to_num(b))) > 1e-6]
    print(f"Day {day}: {len(df)} rows, {Xf.shape[1]} columns; changed by the blank: {ch}", flush=True)
    assert Xf.shape[1] == len(names) and ch and all("aig" in n or "ag" in n for n in ch)
    fp, hp = (df.init <= fit_v20.FIT_END).to_numpy(), (df.init >= fit_v20.HOLD_START).to_numpy()
    mo = (df.valid // 100).to_numpy()
    r = {"F": np.full(len(df), np.nan), "N": np.full(len(df), np.nan)}
    for m in np.unique(mo[fp]):
        g, te = fit_v20.fit(Xf[fp & (mo != m)], y[fp & (mo != m)]), fp & (mo == m)
        r["F"][te], r["N"][te] = g.predict_proba(Xf[te])[:, 1], g.predict_proba(Xb[te])[:, 1]
    _, (cx, cy) = capped_map(r["F"][fp], y[fp], df.valid.values[fp])
    g = fit_v20.fit(Xf[fp], y[fp])
    r["F"][hp], r["N"][hp] = g.predict_proba(Xf[hp])[:, 1], g.predict_proba(Xb[hp])[:, 1]
    p = {k: np.interp(a, cx, cy) for k, a in r.items()}
    ref = np.load(C.PROCESSED / "u20t1_oof.npz")["p_v20"][row]
    m = have & np.isfinite(ref) & np.isfinite(p["F"])
    print(f"Day {day}: against the saved midday fits, max difference {np.abs(p['F'] - ref)[m].max():.1e} on {m.sum()} rows; mean chance FULL {p['F'][m].mean():.4f}, NOAG {p['N'][m].mean():.4f}", flush=True)
    np.savez_compressed(D / f"oof{day}.npz", row=row, have=have, F=p["F"].astype(np.float32), N=p["N"].astype(np.float32))


def score():
    from scripts import impact_overlay as IO
    from scripts.build_dryness import OUT, Dryness
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.ec_instability import deployed, with_gconv
    from scripts.live_update20 import q_apply, t1_frame
    from scripts.ne_analogs import V20, frame
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s178_refit_below_mdt import chain, regime
    from scripts.s200_score import truth
    from scripts.s213_final import ini
    from scripts.s225_scorecard import card
    from scripts.s253_ne_moderates import full_truth
    from scripts.truth_v2w_maps import truth_labels
    z, fr = np.load(CACHE), frame()
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    sev = z["sev"][fr.k.values]
    cur = np.load(C.PROCESSED / "early_detect_preds_u20_current.npz")["p_v20"].astype(float)
    raw0 = np.load(C.PROCESSED / "u20t1_oof.npz")["p_v20"].astype(float)
    m23, raw = np.zeros(len(raw0), bool), {k: raw0.copy() for k in "FN"}
    for d in (2, 3):
        q = np.load(D / f"oof{d}.npz")
        ok = q["have"] & np.isfinite(q["F"]) & np.isfinite(z["p_v20"][q["row"]])
        m23[q["row"][ok]] = True
        for k in "FN":
            raw[k][q["row"][ok]] = q[k][ok]
    day, valid, iy, ix, init = (z[k] for k in ("day", "valid", "iy", "ix", "init"))
    G, f1 = {"0": {}}, t1_frame(fr, m23)
    o = np.flatnonzero(np.isin(day, (2, 3)))
    key = valid[o].astype(np.int64) * 10 + day[o]
    o, key = o[np.argsort(key, kind="stable")], np.sort(key)
    groups = {(int(valid[i[0]]), int(day[i[0]])): i for i in np.split(o, np.flatnonzero(np.diff(key)) + 1)}
    for (v, d), i in groups.items():
        if m23[i].mean() > .9:
            g = np.zeros(SH, np.float32)
            g[iy[i], ix[i]] = np.nan_to_num(cur[i])
            G["0"][v, d] = g
    qmap = json.loads((C.MODELS / "qmap_u20t1.json").read_text())
    for k in "FN":
        f = f1.copy()
        if k == "N":
            f.loc[m23[f.k.values] & f.day.isin([2, 3]).to_numpy(), [c for c in V20 if "ag_p" in c]] = np.nan
        f["p_v20"] = raw[k][f.k.values]
        dep = deployed(f, raw[k], yw)
        for (v, d) in G["0"]:      # live order: low-rate maps, Q, low-instability rule
            i = groups[v, d]
            g = np.zeros(SH, np.float32)
            g[iy[i], ix[i]] = np.nan_to_num(dep[i])
            dep[i] = q_apply(dt.datetime.strptime(str(int(init[i[0]])), "%Y%m%d"), d, g, qmap)[0][iy[i], ix[i]]
        dep = with_gconv(f, dep, sev)[0]
        G[k] = {}
        for (v, d) in G["0"]:
            i = groups[v, d]
            g = np.zeros(SH, np.float32)
            g[iy[i], ix[i]] = np.nan_to_num(dep[i])
            G[k][v, d] = g
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    P, (_, UR, W) = full_truth(), truth()
    ks = sorted(k for k in G["0"] if k[0] in P and k[0] in UR and k[0] in W)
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
    for nm, a, b in (("NOAG against NIGHT", "0", "N"), ("FULL against NIGHT", "0", "F"), ("NOAG against FULL", "F", "N")):
        for lab, f in sel.items():
            if nm.startswith("NOAG against NIGHT") or lab in ("all", "Oct-May"):
                card(f"{nm}, {lab}", {k: M[a][k] for k in ks if f(k)}, {k: M[b][k] for k in ks if f(k)}, P, UR, W, out)

    def csi(a, f, t, T):
        h = n = o = 0
        for k in ks:
            if f(k):
                x, y = (M[a][k] >= t - 1e-6) & L, T(k[0]) & L
                h, n, o = h + (x & y).sum(), n + x.sum(), o + y.sum()
        return h / max(n + o - h, 1), int(n), int(o)
    r = {(a, lab): (csi(a, f, .15, lambda v: P[v] >= 2), csi(a, f, .05, lambda v: P[v] >= 1), csi(a, f, .15, lambda v: W[v] > 0), csi(a, f, .40, lambda v: P[v] >= 3)) for a in M for lab, f in sel.items()}
    for (a, lab), x in r.items():
        out.append(f"{ {'0': 'NIGHT', 'F': 'FULL', 'N': 'NOAG'}[a]:5s} {lab:8s} PP SLGT+ {x[0][0]:.4f} (drawn {x[0][1]}, PP {x[0][2]}) MRGL+ {x[1][0]:.4f} (drawn {x[1][1]}, PP {x[1][2]}) | warnings SLGT+ {x[2][0]:.4f} | MDT+ {x[3][0]:.4f} (drawn {x[3][1]}, PP {x[3][2]})")
    bs = {a: sum(((np.minimum(M[a][k], .69) - (UR[k[0]] > 0)) ** 2)[L].sum() for k in ks) for a in M}
    out.append(f"UFVS+reports Brier against NIGHT: FULL {bs['F'] / bs['0'] - 1:+.2%}, NOAG {bs['N'] / bs['0'] - 1:+.2%}")
    n, o, sz = r["N", "all"], r["0", "all"], r["N", "all"][0][1] / r["F", "all"][0][1]
    ok = {1: all(n[i][0] >= o[i][0] - .002 for i in (0, 1, 2)) and bs["N"] <= bs["0"], 2: all(r["N", s][0][0] >= r["0", s][0][0] - .005 for s in ("Oct-May", "Jun-Sep")), 3: abs(sz - 1) <= .15}
    out.append(f"Slight+ boxes NOAG / FULL {sz:.2f}. Marks: { {k: bool(v) for k, v in ok.items()} } => {'PASS' if all(ok.values()) else 'FAIL'}")
    print("\n".join(map(str, out)))
    (C.OUTPUT / "s260.txt").write_text("\n".join(map(str, out)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    score() if sys.argv[1] == "score" else fit(int(sys.argv[2]))
