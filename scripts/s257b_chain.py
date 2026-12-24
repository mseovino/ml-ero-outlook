"""Section 257 step 2: the disagreement terms in the full live chain, Days 4-5 (VALIDATION.md 257, pre-registered).
    V2A_TAG=2run python -m scripts.s257b_chain nb DAY    -> data/processed/s257/nb{DAY}.json (blend without the GEFS, frozen as in freeze_e2)
    V2A_TAG=2run python -m scripts.s257b_chain cal DAY   -> data/processed/s257/chain{DAY}.npz (calibrated maps, leave-one-month-out + fall runs)
    V2A_TAG=2run python -m scripts.s257b_chain score     -> output/s257b.txt"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import datetime as dt
import json
import warnings

import numpy as np

from ero import config as C, grid, stack
from ero.stack import logit

warnings.filterwarnings("ignore")
D, L, SH = C.PROCESSED / "s257", grid.land_mask(), (grid.NY, grid.NX)
GEFS_COLS = ("base", "gefs_agree", "gefs_agree_nmax", "gefs_missing")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
FALL = [f.name for f in sorted((C.OUTPUT / "live").glob("2026*")) if f.name > "20261006" and (f / "day4_v12e.npz").exists()
        and (C.DATA / "ai" / f"ifsens_ep12_{f.name}00.npz").exists() and (C.DATA / "ai" / f"aifsens_ep_{f.name}00.npz").exists()
        and (C.DATA / "gefs" / f"gefs3ext_{f.name}00.npz").exists()]


def nb(day):
    from scripts import fit_v12, fit_v20
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix
    from scripts.stack_alternatives import lr_fit
    from sklearn.isotonic import IsotonicRegression
    df, Xc = fit_v12.load("v10")
    k = (df.day == day).to_numpy()
    q = df[k].reset_index(drop=True)
    feats = json.loads((C.MODELS / "stack_e2.json").read_text())["feats"]
    X = np.hstack([Xc[k], addon_matrix(q)[0], eps_rows(q, True)])
    assert X.shape[1] == len(feats)
    keep = [i for i, f in enumerate(feats) if f not in GEFS_COLS]
    X, fit, y = X[:, keep], lr_fit(1.0), q.label.to_numpy(float)
    fit_v12.rng = np.random.default_rng(0)
    fp, mo = (q.init <= fit_v20.FIT_END).to_numpy(), (q.valid // 100).to_numpy()
    oof = np.zeros(len(q))
    for m in np.unique(mo[fp]):
        oof[fp & (mo == m)] = fit(X[fp & (mo != m)], y[fp & (mo != m)]).predict_proba(X[fp & (mo == m)])[:, 1]
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
    f = fit(X, y)
    (D / f"nb{day}.json").write_text(json.dumps({"feats": [feats[i] for i in keep], "days": {str(day): dict(
        coef=f.coef_[0].tolist(), intercept=float(f.intercept_[0]), calib_x=iso.X_thresholds_.tolist(), calib_y=iso.y_thresholds_.tolist())}}))
    s = np.load(C.PROCESSED / "s188_preds.npz")
    p = stack.predict(json.loads((D / f"nb{day}.json").read_text()), day, X)
    a = {(int(v), int(c)): i for i, (v, c) in enumerate(zip(q.valid, q.iy * grid.NX + q.ix))}
    j = np.flatnonzero(s["d"] == day)[::97]
    dd = np.abs(logit(p[[a[int(s["v"][i]), int(s["cell"][i])] for i in j]]) - logit(s["NB"][j].astype(float)))
    print(f"day {day}: frozen NB against its out-of-sample values, median |logit difference| {np.median(dd):.3f}, 95% {np.quantile(dd, .95):.3f}", flush=True)


def nb_grid(day, init):
    from scripts.live_v12 import addon_A, eps_block
    m = json.loads((D / f"nb{day}.json").read_text())
    t = dt.datetime.strptime(init, "%Y%m%d")
    f = {k: v.ravel() for k, v in stack.v12_fields(t, day).items()}
    X = np.hstack([stack.v12_design(np.full(L.size, .01), f), addon_A(t, day).reshape(-1, 3), eps_block(t, day)])
    names = json.loads((C.MODELS / "stack_e2.json").read_text())["feats"]
    miss = [n for n in ("aifsens_missing", "aigefs_missing", "eps_missing") if X[0, names.index(n)] > 0]
    assert not miss, (init, day, miss)
    return stack.predict(m, day, X[:, [names.index(n) for n in m["feats"]]]).reshape(SH)


def gaps(e, n, g, east):
    a, b = np.maximum(0, logit(e) - logit(n)), np.maximum(0, logit(e) - logit(g))
    return np.column_stack([a * east, a * ~east, b * east, b * ~east])


def cal(day):
    from scripts import impact_overlay as IO, s114_scorecard as S
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    model = json.loads(IO.MODEL.read_text())
    fac, regs = np.array(model["cell_factor"]).ravel(), np.array(model["cell_region"], object).ravel()
    U, east = np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"].ravel(), ~np.isin(regs.astype(str), ("Pacific", "WEST other", ""))
    z, gb = np.load(C.PROCESSED / "s188_preds.npz"), np.load(D / "base.npz")["gefs"]
    k = z["d"] == day
    v, cell, E2, NB, G = z["v"][k], z["cell"][k], z["E2"][k].astype(float), z["NB"][k].astype(float), gb[k].astype(float)
    st = np.load(C.PROCESSED / "s251" / "stages.npz")
    dates, T, _ = S.load_truth()
    di, dry, nodry = {int(x): i for i, x in enumerate(dates)}, {}, set()

    def d30(init):
        f = C.PROCESSED / "dryness" / f"{init}.npz"
        if not f.exists():
            nodry.add(init)
            return np.zeros(L.size)
        return np.nan_to_num(np.load(f)["d30"]).ravel()
    p, y, dr, ok = np.zeros(len(v)), np.zeros(len(v)), np.zeros(len(v)), np.zeros(len(v), bool)
    o = np.argsort(v, kind="stable")
    for i in np.split(o, np.flatnonzero(np.diff(v[o])) + 1):
        a = int(v[i[0]])
        if f"raw_{a}_{day}" not in st.files or a not in di:
            continue
        c = cell[i]
        init = f"{dt.datetime.strptime(str(a), '%Y%m%d') - dt.timedelta(day - 1):%Y%m%d}"
        p[i], y[i], dr[i], ok[i] = np.minimum(st[f"raw_{a}_{day}"].ravel()[c], .69), T["I"][di[a]].ravel()[c], d30(init)[c], regs[c] != ""
    v, cell, p, y, dr, E2, NB, G = (x[ok] for x in (v, cell, p, y, dr, E2, NB, G))
    lab = lambda valid, c: np.char.add(np.char.add(regs[c].astype(str), "|"), np.where(np.isin(np.asarray(valid) // 100 % 100, COOL), "cool", "warm")).astype(object)
    X0 = IO._feats(p, U[cell], dr, fac[cell], lab(v, cell), model["strata"])
    X = {"LIVE": X0, "GAP": np.hstack([X0, gaps(E2, NB, G, east[cell])])}
    mo, out = v // 100, {}
    fall = []
    for s in FALL:
        q = lambda n: np.load(C.OUTPUT / "live" / s / f"day{day}{n}.npz")["prob"].astype(float)
        a = int(f"{dt.datetime.strptime(s, '%Y%m%d') + dt.timedelta(day - 1):%Y%m%d}")
        c = np.flatnonzero(L.ravel() & (regs != ""))
        raw = np.minimum(np.nan_to_num(q("_modelb20")), .69).ravel()
        x0 = IO._feats(raw[c], U[c], d30(s)[c], fac[c], lab(np.full(len(c), a), c), model["strata"])
        fall.append((a, c, raw, x0, np.hstack([x0, gaps(q("_v12e").ravel()[c], nb_grid(day, s).ravel()[c], q("").ravel()[c], east[c])])))
        out[f"rawfall_{a}"] = raw.reshape(SH).astype(np.float32)
    for n, A in X.items():
        def fitted(tr):
            f = LogisticRegression(C=1.0, max_iter=100, solver="newton-cholesky").fit(A[tr], y[tr])
            return f, IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(f.predict_proba(A[tr])[:, 1], y[tr])
        co = []
        for m in np.unique(mo):
            f, iso = fitted(mo != m)
            te = np.flatnonzero(mo == m)
            r = iso.predict(f.predict_proba(A[te])[:, 1])
            co.append(f.coef_[0])
            for a in np.unique(v[te]):
                g, j = np.zeros(L.size), v[te] == a
                g[cell[te[j]]] = r[j]
                out[f"{n}_{a}"] = g.reshape(SH).astype(np.float32)
        f, iso = fitted(np.ones(len(y), bool))
        for a, c, _, x0, x1 in fall:
            g = np.zeros(L.size)
            g[c] = iso.predict(f.predict_proba(x0 if n == "LIVE" else x1)[:, 1])
            out[f"{n}fall_{a}"] = g.reshape(SH).astype(np.float32)
        if n == "GAP":
            print(f"day {day}: gap slopes, mean / min / max over months", np.round(np.array(co)[:, -4:].mean(0), 2), np.round(np.array(co)[:, -4:].min(0), 2), np.round(np.array(co)[:, -4:].max(0), 2))
    print(f"day {day}: {ok.sum():,} rows, {len(np.unique(v))} days, fall runs {len(fall)}, inits without a dryness file {len(nodry)}: {sorted(nodry)[:5]}", flush=True)
    np.savez_compressed(D / f"chain{day}.npz", **out)


def finish(c, raw, v, d, model, soil, q70, box):
    from scripts import east_cool as EC, impact_overlay as IO, west_cool as WC
    c = IO.mdt_remap(c.astype(float), IO.day_rules(model, d)[0])
    f = np.nan_to_num(IO.rules(c, model, raw, None, d))
    if v // 100 % 100 in COOL and (v, d) in soil:
        f = np.nan_to_num(WC.pnw(f, c, raw, soil[v, d], q70, box, d, model))
    r = EC.apply(f, c, d, v, model)
    return f if r is None else np.nan_to_num(r[0])


def score():
    from scripts import impact_overlay as IO, west_cool as WC
    from scripts.s191_pnw_scale import soils
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    from scripts.s253_ne_moderates import full_truth
    model = json.loads(IO.MODEL.read_text())
    with np.load(WC.SOIL_Q70) as z:
        q70, box = z["q70"].astype(float), z["box"]
    soil = soils()[2]
    _, UR, W = truth()
    P = full_truth()
    st = np.load(C.PROCESSED / "s251" / "stages.npz")
    M, F = {a: {} for a in ("LIVE", "GAP")}, {a: {} for a in ("LIVE", "GAP")}
    for d in (4, 5):
        z = np.load(D / f"chain{d}.npz")
        for k in z.files:
            n, v = k.split("_")
            v = int(v)
            if n in M:
                M[n][v, d] = finish(z[k], np.minimum(st[f"raw_{v}_{d}"].astype(float), .69), v, d, model, soil, q70, box)
            elif n.endswith("fall") and n[:-4] in F:
                F[n[:-4]][v, d] = finish(z[k], z[f"rawfall_{v}"].astype(float), v, d, model, soil, q70, box)
    np.savez_compressed(D / "maps.npz", **{f"{a}_{v}_{d}": g.astype(np.float32) for a in M for (v, d), g in {**M[a], **F[a]}.items()})
    regs = np.array(model["cell_region"], object).reshape(SH).astype(str)
    west = np.isin(regs, ("Pacific", "WEST other"))
    out, V = [], {}
    sub = lambda X, f: {k: g for k, g in X.items() if f(k)}
    cut = lambda X, m: {k: np.where(m, g, 0.) for k, g in X.items()}
    tcut = lambda T, m: {v: np.where(m, np.asarray(t), 0) for v, t in T.items()}
    cool = lambda k: k[0] // 100 % 100 in COOL

    def run(name, f=lambda k: True, m=None, X=M):
        A, B = sub(X["LIVE"], f), sub(X["GAP"], f)
        a = (A, B, P, UR, W) if m is None else (cut(A, m), cut(B, m), tcut(P, m), tcut(UR, m), tcut(W, m))
        V[name] = card(name, *a, out)
    run("ALL Days 4-5")
    run("Oct-May", cool)
    run("Jun-Sep", lambda k: not cool(k))
    run("East", m=~west)
    run("West", m=west)
    run("East Oct-May", cool, ~west)
    run("West Oct-May", cool, west)
    run("Day 4", lambda k: k[1] == 4)
    run("Day 5", lambda k: k[1] == 5)
    run("Oct-May without 20260311", lambda k: cool(k) and k[0] != 20260311)
    run("FALL 2026 new runs", X=F)
    out.append("\nVerdicts: " + str(V))
    print("\n".join(out))
    (C.OUTPUT / "s257b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    score() if sys.argv[1] == "score" else {"nb": nb, "cal": cal}[sys.argv[1]](int(sys.argv[2]))
