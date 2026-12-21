"""Section 186: East cool-season ranking - office history by season, CAPE (VALIDATION.md 186).
    python -m scripts.s186_local_history fit DAY            -> data/processed/s186_d{DAY}.npz (leave-one-month-out + full fits)
    python -m scripts.s186_local_history score SITE LIVEDIR -> output/s186_local_history.txt
Run the three fits side by side, then score."""
import base64
import datetime as dt
import glob
import json
import os
import pathlib
import pickle
import sys
import warnings

import numpy as np

from ero import config as C, grid
from scripts import impact_overlay as IO
from scripts import s114_scorecard as S

warnings.filterwarnings("ignore")
OUTF = C.OUTPUT / "s186_local_history.txt"
ARMS = ("C0", "N", "OS", "CP", "OSX", "OSXC")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
is_cool = lambda v: (int(v) // 100 % 100) in COOL
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def factors(OC, skip, cw, cool):
    """(all-month MIN30 factor, same-season factor) per cell, without month `skip`."""
    use = {k: v for k, v in OC.items() if k != skip}
    tot = sum(use.values())
    g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
    cur = np.where(tot[:, 1] < 30, np.log(g), np.log((tot[:, 0] + 5 * g) / (tot[:, 1] + 5)))
    ss = sum((v for k, v in use.items() if ((k % 100) in COOL) == cool), np.zeros_like(tot))
    sea = np.log((ss[:, 0] + 30 * np.exp(cur)) / (ss[:, 1] + 30))
    f = lambda x: np.where(cw.ravel() >= 0, x[np.clip(cw.ravel(), 0, None)], np.log(g))
    return f(cur), f(sea)


def design(arm, lp, u, d30, fc, fs, cool, oh, ex):
    cols = [lp, u, d30, oh]
    if arm in ("C0", "CP"):
        cols.append(fc)
    if arm in ("OS", "OSX", "OSXC"):
        cols.append(fs)
    if arm in ("OSX", "OSXC"):
        cols += [u * cool, fs * cool]
    if arm in ("CP", "OSXC"):
        cols.append(ex)
    if arm == "OSXC":
        cols.append(ex[:, 1] * cool)
    return np.column_stack(cols).astype(np.float64)


def fit_day(d):
    from sklearn.linear_model import LogisticRegression
    from scripts.s115_overlay import iso_fit, office_counts, rows as srows
    dates, T, _ = S.load_truth()
    ML, REG, CWA = S.ml_grids(), S.regions(), S.offices()
    ML = {k: v for k, v in ML.items() if k[1] == d}
    R = srows(ML, dates, T, REG)
    OC, cw = office_counts(dates, T, CWA)
    z = np.load(C.PROCESSED / "s157_preds.npz")
    m = z["d"] == d
    assert (z["v"][m] == R["v"]).all() and (z["cell"][m] == R["cell"]).all()
    ex = np.column_stack(IO.intensity_cols(z["r"][m], z["cape"][m]))
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = np.unique(strata)
    oh = (strata[:, None] == ust[None, :]).astype(np.float64)
    lp = IO._logit(R["p"].astype(np.float64))
    cool = (R["season"] == "cool").astype(float)
    out = {a: np.full(len(lp), np.nan, np.float32) for a in ARMS}
    full = {}
    east = ~np.isin(R["reg"], ("Pacific", "WEST other"))
    for mth in [None] + sorted(np.unique(R["month"][cool > 0]).tolist()):   # only cool test months are scored
        a1, s1 = factors(OC, mth, cw, True)
        _, s0 = factors(OC, mth, cw, False)
        fc, fs = a1[R["cell"]], np.where(cool > 0, s1[R["cell"]], s0[R["cell"]])
        tr = R["month"] != mth if mth else np.ones(len(lp), bool)
        for a in ARMS:
            X = design(a, lp, R["u"], R["d30"], fc, fs, cool, oh, ex)
            lr = LogisticRegression(C=1.0, max_iter=100, solver="newton-cholesky").fit(X[tr], R["y"][tr])
            iso = iso_fit(lr.predict_proba(X[tr])[:, 1], R["y"][tr])
            if mth is None:
                full[a] = (lr.coef_[0], float(lr.intercept_[0]), iso.X_thresholds_, iso.y_thresholds_)
            else:
                te = ~tr
                out[a][te] = iso.predict(lr.predict_proba(X[te])[:, 1])
    print(f"day {d}: C0 vs s157 C0 max |diff| on cool rows {np.nanmax(np.abs(out['C0'] - z['C0'][m])[cool > 0]):.4f}, "
          f"mean {np.nanmean(np.abs(out['C0'] - z['C0'][m])[cool > 0]):.6f}", flush=True)
    a1, s1 = factors(OC, None, cw, True)
    k = (cool > 0) & east
    np.savez_compressed(C.PROCESSED / f"s186_d{d}.npz", v=R["v"][k], cell=R["cell"][k], y=R["y"][k], p=R["p"][k], fc=a1, fs=s1,
                        ust=ust.astype(str), full=np.frombuffer(pickle.dumps(full), np.uint8), **{a: out[a][k] for a in ARMS})


def auc(x, y):
    from scipy.stats import rankdata
    n1, n0 = y.sum(), (~y).sum()
    return (rankdata(x)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def score(site, livedir):
    from scripts import build_dryness as B
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s164_two_tier import init_of
    from scripts.s178_refit_below_mdt import chain, regime
    Z = {d: np.load(C.PROCESSED / f"s186_d{d}.npz") for d in (1, 2, 3)}
    REG, CWA = S.regions(), S.offices()
    EAST = L & ~np.isin(REG, ("Pacific", "WEST other"))
    PP = pp_backtest({int(v) for d in Z for v in np.unique(Z[d]["v"]) if 20250702 <= v <= 20260930})
    rec, brier = [], {a: [0.0, 0] for a in ARMS}       # rec: (src, valid, lead, {arm: auc}); fgmask .25
    offs = {"PHI/CTP/OKX": ("PHI", "CTP", "OKX"), "MOB/TAE/FFC": ("MOB", "TAE", "FFC"), "GSP": ("GSP",), "RNK/LWX": ("RNK", "LWX")}
    og = {n: [] for n in offs}
    raw = {}
    for d, z in Z.items():
        v, cell, y, p = z["v"], z["cell"], z["y"].astype(float), z["p"]
        P = {a: z[a] for a in ARMS}
        for a in ARMS:
            brier[a][0] += float(((P[a] - y) ** 2).sum()); brier[a][1] += len(y)
        for vv in np.unique(v):
            if int(vv) not in PP:
                continue
            q = np.flatnonzero((v == vv) & EAST.ravel()[cell])
            pp = np.asarray(PP[int(vv)]).ravel()[cell[q]]
            k = p[q] >= 0.25
            for n, o in offs.items():
                w = k & np.isin(CWA.ravel()[cell[q]], o)
                if w.any():
                    og[n].append(np.column_stack([y[q][w], pp[w] >= 2, pp[w] >= 3] + [P[a][q][w] for a in ARMS]))
            yy = pp[k] >= 2
            if yy.sum() >= 5 and (~yy).sum() >= 5:
                rec.append(("B", int(vv), d, {a: auc(P[a][q][k], yy) for a in ARMS}))
    # live runs
    u8 = lambda g: np.frombuffer(base64.b64decode(g), np.uint8).reshape(53, 119)
    runs = {os.path.basename(f)[:8]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(site, "2026*.json")))}
    PPL = {}
    for J in runs.values():
        for dd in J["days"].values():
            if dd.get("pp", {}).get("grid"):
                x = u8(dd["pp"]["grid"])
                PPL[int(dd["valid"].replace("-", ""))] = np.where(x == 255, 0, x).astype(int)
    B.DAILY = pathlib.Path(livedir) / "data/processed/st4_cell_daily.npz"
    DR, U = B.Dryness(), np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"]
    full = {d: pickle.loads(Z[d]["full"].tobytes()) for d in Z}
    today = None
    for r, J in runs.items():
        if r < "20261014":
            continue
        d30 = np.nan_to_num(DR.grids(dt.datetime.strptime(r, "%Y%m%d"))["d30"])
        for d in (1, 2, 3):
            f, dd = pathlib.Path(livedir) / "output/live" / r / f"day{d}_modelb20.npz", J["days"].get(str(d))
            if not f.exists() or dd is None:
                continue
            v = int(dd["valid"].replace("-", ""))
            if v not in PPL and r != "20261221":
                continue
            p = np.load(f)["prob"].astype(float)
            m = EAST & np.isfinite(p)

            def fld(n):
                q = dd["fields"].get(n)
                if not q or not q.get("grid"):
                    return np.full(p.shape, np.nan)
                a = u8(q["grid"]).astype(float)
                return np.where(a == 255, np.nan, a * J["specs"][n]["s"] + J["specs"][n]["o"])
            ex = np.column_stack(IO.intensity_cols(fld("r_pk6")[m], fld("cape")[m]))
            oh = (np.char.add(REG[m].astype(str), "|cool")[:, None] == Z[d]["ust"][None, :]).astype(float)
            G = {}
            for a in ARMS:
                X = design(a, IO._logit(p[m]), U[m], d30[m], Z[d]["fc"][np.flatnonzero(m.ravel())], Z[d]["fs"][np.flatnonzero(m.ravel())], np.ones(m.sum()), oh, ex)
                c, b, ix, iy = full[d][a]
                g = np.full(p.shape, np.nan)
                g[m] = np.interp(1 / (1 + np.exp(-(X @ c + b))), ix, iy)
                G[a] = g
            if r == "20261221" and d == 3:
                today = G
            if v in PPL:
                k = m & (p >= 0.25)
                yy = PPL[v][k] >= 2
                if yy.sum() >= 5 and (~yy).sum() >= 5:
                    rec.append(("L", v, d, {a: auc(G[a][k], yy) for a in ARMS}))
    src, vd, ld = (np.array([x[i] for x in rec]) for i in range(3))
    A = np.array([[x[3][a] for a in ARMS] for x in rec])
    log(f"Section 186: day-leads scored B {(src == 'B').sum()}, L {(src == 'L').sum()}; Day 3 B {((src == 'B') & (ld == 3)).sum()}, L {((src == 'L') & (ld == 3)).sum()}")
    log(f"{'arm':5s} {'pooled':>7s} {'gain':>7s} {'low bound (3 seeds)':>24s} {'B gain':>7s} {'L gain':>7s} {'D3 gain':>8s} {'D3 L':>7s} {'Brier %':>8s}")
    ok, ud = [], np.unique(vd)
    pos = [np.flatnonzero(vd == u) for u in ud]
    for j, a in enumerate(ARMS):
        D = A[:, j] - A[:, 0]
        lo = []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            lo.append(np.percentile([D[np.concatenate([pos[i] for i in rng.integers(0, len(ud), len(ud))])].mean() for _ in range(1000)], 2.5))
        gb, gl = D[src == "B"].mean(), D[src == "L"].mean()
        br = (brier[a][0] / brier["C0"][0] - 1) * 100
        s = j > 0 and min(lo) > 0 and gb >= 0 and gl >= 0 and br <= 1
        log(f"{a:5s} {A[:, j].mean():7.3f} {D.mean():+7.4f} {', '.join(f'{x:+.4f}' for x in lo):>24s} {gb:+7.4f} {gl:+7.4f} {D[ld == 3].mean():+8.4f} "
            f"{D[(ld == 3) & (src == 'L')].mean():+7.4f} {br:+8.2f} {'SUPPORTED' if s else ''}")
        if s:
            ok.append((a, D.mean()))
    order = ("N", "OS", "CP", "OSX", "OSXC")
    pick = min((a for a, g in ok if g >= max(x[1] for x in ok) - 0.003), key=order.index) if ok else None
    log(f"=> {'selected ' + pick if pick else 'no candidate supported'}")
    log("\nBacktest cool season, first guess >= .25: mean observed impact / PP>=SLGT / PP>=MDT vs mean forecast by arm")
    for n, x in og.items():
        x = np.concatenate(x)
        log(f"  {n:12s} n {len(x):4d} obs {x[:, 0].mean():.2f} / {x[:, 1].mean():.2f} / {x[:, 2].mean():.2f} | " + " ".join(f"{a} {x[:, 3 + i].mean():.2f}" for i, a in enumerate(ARMS)))
    log("\nOffice term, all months vs cool season: " + ", ".join(
        f"{o} {Z[3]['fc'][(CWA == o).ravel()].mean():+.2f} -> {Z[3]['fs'][(CWA == o).ravel()].mean():+.2f}" for o in ("PHI", "CTP", "OKX", "LWX", "RNK", "GSP", "FFC", "TAE", "MOB", "BMX")))
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    log("\n12/21 Day 3: cells >= .30 (MDT as shown now) / >= .40 (MDT without the remap), mean")
    LO, LA = grid.LON2D, grid.LAT2D
    for n, b in {"Panhandle/AL/SW GA": (-88, -82, 29, 32.6), "Escarp GA-NC": (-86, -80.5, 33.4, 36.4), "VA/WV": (-81.5, -77.5, 36.5, 39), "PA/NJ/NY": (-80.5, -73, 39.7, 43)}.items():
        q = EAST & (LO >= b[0]) & (LO < b[1]) & (LA >= b[2]) & (LA < b[3])
        log(f"  {n:19s} " + " | ".join(f"{a} {int((today[a][q] >= .3).sum())}/{int((today[a][q] >= .4).sum())} {np.nanmean(today[a][q]):.2f}" for a in ARMS))
    # Day 3 event score as 185 (backtest events only), remap on / off
    ML = {k: g for k, g in S.ml_grids().items() if k[1] == 3 and is_cool(k[0]) and k[0] in PP}
    model["rules"].pop("guard_R", None)
    z = Z[3]
    GA = {a: to_grids({"v": z["v"], "d": np.full(len(z["v"]), 3), "cell": z["cell"]}, z[a], ML) for a in ARMS}
    keys = sorted(k for k in ML if k in GA["C0"])
    AI, SV = aifs_grids(keys), sev_grids()
    cat = lambda g: np.digitize(np.nan_to_num(g), [0.05, 0.15, 0.40, 0.70])
    log("\nBacktest East cool Day 3 MDT: grids with MDT, cells, hits | without the remap")
    for a in ARMS:
        t = np.zeros((2, 3), int)
        for k in keys:
            rg = regime(init_of(*k), 3, L)
            f = chain(GA[a][k], ML[k], AI.get(k), SV.get(k), 3, model, rg)
            m = EAST & (np.nan_to_num(f) >= 0.4)
            m2 = m & (np.nan_to_num(GA[a][k]) >= 0.4 - 1e-6)
            for i, w in enumerate((m, m2)):
                t[i] += [w.any(), w.sum(), (w & (np.asarray(PP[k[0]]) >= 3)).sum()]
        log(f"  {a:5s} {t[0].tolist()} | {t[1].tolist()}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fit_day(int(sys.argv[2])) if sys.argv[1] == "fit" else score(*sys.argv[2:4])
