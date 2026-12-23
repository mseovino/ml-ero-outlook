"""Section 220 (diagnostic): what the cool-season Slight misses (VALIDATION.md 220).
    V2A_TAG=2run python -m scripts.s220_misses build | info | misses"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s212_seats as S
from scripts.s201_score import base, equal_area

IY, IX, L = S.IY, S.IX, S.L
D = C.PROCESSED / "s220"
out = []
G = {"RAIN": ["q24", "q24_s"], "RATE": ["q6", "q6_s", "ffg", "ffg_s", "f75_s"], "GROUND": ["d30", "d60", "ante", "soil"], "FLOW": ["usf", "usf_s"], "SNOW": ["frz"], "PLACE": ["pop", "urb", "relief", "clim"]}
season = lambda v: "cool" if 20251014 <= v <= 20260430 or v >= 20261014 else "warm" if v <= 20250930 else ""


def gs(x, s):
    w = np.maximum(ndi.gaussian_filter(L.astype(float), s), .05)
    return ndi.gaussian_filter(np.where(L, np.nan_to_num(x), 0).astype(float), s) / w


def population():
    import csv
    g = np.zeros(L.shape)
    with open(C.ROOT / "data" / "raw" / "census_cenpop" / "CenPop2020_Mean_BG.txt", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            i, j = round((50 - float(r["LATITUDE"])) * 2), round((float(r["LONGITUDE"]) + 125) * 2)
            if 0 <= i < L.shape[0] and 0 <= j < L.shape[1]:
                g[i, j] += float(r["POPULATION"])
    return g


def build():
    from ero import features3, stage4
    P0, B = np.load(C.PROCESSED / "pp_v5ext.npz"), base(1)
    pd_, pc = P0["dates"], np.where(P0["cat"] > 4, 0, P0["cat"])
    mm = pd_ // 100 % 100
    old = pd_ < 20250701
    clim = {"cool": gs((pc[old & ((mm >= 11) | (mm <= 4))] >= 1).mean(0), 1.), "warm": gs((pc[old & (mm >= 7) & (mm <= 9)] >= 1).mean(0), 1.)}
    ur, te = np.load(C.PROCESSED / "urban_frac.npz")["u_frac"], np.load(C.PROCESSED / "s132_terrain.npz")["relief_log"]
    so, sc = np.load(C.PROCESSED / "cpc_soil_cells.npz"), np.load(C.PROCESSED / "cpc_soil_clim.npz")
    si, sw, cd, cw = {int(v): i for i, v in enumerate(so["dates"])}, so["W"], sc["dates"] % 10000, sc["W"]
    PP = S.pp(sorted(v for v in B if season(v)))
    rows, V, why = {k: [] for k in ["p", "cat", *sum(G.values(), [])]}, [], {}
    pop = np.log10(population() + 1)
    for v in sorted(B):
        s = season(v)
        if not s or v not in PP:
            continue
        d = dt.datetime.strptime(str(v), "%Y%m%d").date()
        y1 = int(f"{d - dt.timedelta(1):%Y%m%d}")
        x, f, u, w, pt = stage4.load_day(d), D / f"ffg_{v}.npz", C.PROCESSED / "crest_usf" / f"usf_{v}.npz", C.PROCESSED / "dryness" / f"{v}.npz", C.PROCESSED / "ptype" / f"ptype_{v}.npz"
        lack = [n for n, ok in (("st4", x is not None), ("ffg", f.exists()), ("usf", u.exists()), ("dry", w.exists()), ("ptype", pt.exists())) if not ok]
        if lack:
            why[v] = lack
            continue
        q24, q6 = features3._to_grid(x[0])[0], features3._to_grid(x[1])[1]
        a = features3.antecedent_stage4(d)
        ff, us, dr = np.load(f), np.log1p(np.nan_to_num(np.load(u)["usf"])), np.load(w)
        near = np.abs((cd // 100 * 30.4 + cd % 100) - (d.month * 30.4 + d.day)) <= 15
        c = cw[near]
        soil = np.where(np.isfinite(sw[si[y1]]), (c < sw[si[y1]]).mean(0), np.nan) if y1 in si else np.full(L.shape, np.nan)      # days without CPC soil stay in
        z = np.load(pt)
        t, fr = (np.nan_to_num(z[k]) for k in ("typed_mm", "frozen_mm"))
        frz = np.zeros(L.shape)
        from ero import mrms as M
        ii, jj = np.round((50 - M.BOX_LATS) * 2).astype(int), np.round((M.BOX_LONS + 125) * 2).astype(int)
        I2, J2 = np.meshgrid(ii, jj, indexing="ij")
        ok = (I2 >= 0) & (I2 < L.shape[0]) & (J2 >= 0) & (J2 < L.shape[1])
        n, m = (np.bincount((I2 * L.shape[1] + J2)[ok], q[ok], L.size).reshape(L.shape) for q in (fr, t))
        frz = np.where(m > 0, n / np.maximum(m, 1e-6), 0)
        q = {"p": np.zeros(L.shape), "cat": PP[v], "q24": S.l1(q24), "q24_s": gs(S.l1(q24), 1.5), "q6": S.l1(q6), "q6_s": gs(S.l1(q6), 1.5), "ffg": np.minimum(ff["p99"], 300) / 100, "ffg_s": gs(np.minimum(ff["p99"], 200) / 100, 1.5),
             "f75_s": gs(ff["f75"], 1.5), "d30": dr["d30"], "d60": dr["d60"], "ante": S.l1(a["st4_q72_mean"]), "soil": soil, "usf": us, "usf_s": gs(us, 1.5), "frz": frz, "pop": pop, "urb": ur, "relief": te, "clim": clim[s]}
        q["p"][IY, IX] = B[v]
        for k in rows:
            rows[k].append(np.asarray(q[k])[IY, IX].astype(np.float32))
        V.append(v)
    np.savez_compressed(D / "table.npz", v=np.array(V), **{k: np.stack(x) for k, x in rows.items()})
    n = {}
    for k in why.values():
        n[tuple(k)] = n.get(tuple(k), 0) + 1
    print({s: sum(season(v) == s for v in V) for s in ("cool", "warm")}, "days; left out for lack of data", n)


def info():
    import lightgbm as lgb
    z = np.load(D / "table.npz")
    T = {k: z[k] for k in z.files}
    V = T["v"]
    for s in ("cool", "warm"):
        k = np.array([season(int(v)) == s for v in V])
        p, cat, vs = T["p"][k].astype(float), T["cat"][k].astype(int), [int(v) for v in V[k]]
        b = np.array([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 14 for v in vs])
        fold = np.searchsorted(np.unique(b), b) % 6
        for n, g in (("first guess alone", []), *G.items(), ("GROUND + SNOW + PLACE (known in advance)", G["GROUND"] + G["SNOW"] + G["PLACE"]), ("RAIN + RATE + FLOW (perfect rain)", G["RAIN"] + G["RATE"] + G["FLOW"]), ("everything", sum(G.values(), []))):
            X = np.stack([S.lgt(p), ndi.uniform_filter1d(p, 1, axis=1), *(T[c][k] for c in g)], -1)
            r = np.zeros_like(p)
            for f in range(6):
                a = fold != f
                m = lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=15, min_data_in_leaf=1500, lambda_l2=20, feature_fraction=.8, bagging_fraction=.7, bagging_freq=1, num_threads=6, verbose=-1, seed=1),
                              lgb.Dataset(X[a].reshape(-1, X.shape[-1]), (cat[a] >= 2).ravel()), 120)
                r[~a] = m.predict(X[~a].reshape(-1, X.shape[-1]), raw_score=True).reshape(-1, p.shape[1])
            c, pb = equal_area(p, r + 1e-6 * S.lgt(p), cat, vs, 14)
            out.append(f"{s} ({k.sum()} days) {n}: MRGL+ {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f}, .40 {c[0, 2]:.3f} -> {c[1, 2]:.3f}, P(better) {pb:.0%}")
            print(out[-1], flush=True)
    (C.OUTPUT / "s220_info.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def misses():
    from scripts.s124_pp import iem_flash
    from scripts.s200_score import truth
    z = np.load(D / "table.npz")
    T, W = {k: z[k] for k in z.files}, truth()[2]
    V, fl = [int(v) for v in T["v"]], iem_flash()
    nan = np.zeros(L.shape, bool)
    get = lambda q, v: np.asarray(q.get(v, nan)).astype(bool)[IY, IX] if hasattr(q, "get") else nan[IY, IX]
    w, r = np.stack([get(W, v) for v in V]), np.stack([get(fl, v) for v in V])
    imp, pop = w | r, T["pop"]
    ff, us = np.nan_to_num(T["ffg"]), np.expm1(T["usf"])
    nb = lambda a, n=3: np.stack([ndi.maximum_filter(np.pad(np.zeros(L.shape), 0) + put(x), n)[IY, IX] for x in a])

    def put(x):
        g = np.zeros(L.shape)
        g[IY, IX] = x
        return g
    F, U = nb(ff), nb(us)
    q = np.quantile(pop[0], [1 / 3, 2 / 3])
    for s in ("cool", "warm"):
        k = np.array([season(v) == s and v <= 20261129 for v in V])[:, None]      # flood reports are on hand to 11-29
        for nm, sel in (("inside our Slight", k & imp & (T["p"] >= .15)), ("our Marginal only", k & imp & (T["p"] >= .05) & (T["p"] < .15)), ("outside every risk area", k & imp & (T["p"] < .05))):
            a, n = [], sel.sum()
            c = [sel & (F >= 1), sel & (F < 1) & (F >= .5), sel & (F < .5) & (U >= 2), sel & (F < .5) & (U < 2)]
            out.append(f"{s}, warned / reported cells {nm} ({n}): rain at or above FFG nearby {c[0].sum() / n:.0%}, 50-100% of FFG {c[1].sum() / n:.0%}, only high streamflow {c[2].sum() / n:.0%}, none of these {c[3].sum() / n:.0%} | median 24-h rain {np.median(np.expm1(T['q24'][sel])):.2f} in, wetness (soil percentile) {np.nanmedian(T['soil'][sel]):.0%}, "
                       f"mostly frozen {(T['frz'][sel] > .5).mean():.0%}, warning {w[sel].mean():.0%}, report {r[sel].mean():.0%}")
        for lo, hi, nm in ((1, 1.5, "100-150% of FFG"), (1.5, 9, "150%+ of FFG")):
            m = k & (ff >= lo) & (ff < hi)
            imp3 = nb(imp.astype(float)) > 0
            out.append(f"{s}, cells with observed rain {nm} ({m.sum()}): something warned or reported within one cell {imp3[m].mean():.0%}; by population, low / middle / high third " + " / ".join(f"{imp3[m & h].mean():.0%} ({(m & h).sum()})" for h in (pop < q[0], (pop >= q[0]) & (pop < q[1]), pop >= q[1]))
                       + f"; soil dry (<33%) / wet (>67%) {imp3[m & (T['soil'] < .33)].mean():.0%} / {imp3[m & (T['soil'] > .67)].mean():.0%}")
    print("\n".join(out))
    (C.OUTPUT / "s220_misses.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def refs():
    """Fall 2026 only: what the 00Z REFS FFG odds said where a warned / reported cell fell outside our Slight."""
    from scripts.s200_score import truth
    z, W = np.load(D / "table.npz"), truth()[2]
    o = []
    for d in (1, 2):
        r = np.load(C.PROCESSED / "s215" / "refs.npz")
        for s, a, b in (("warm", 20260814, 20261013), ("cool", 20261014, 20261219)):
            V = [v for v in sorted(int(k.split("_")[1]) for k in r.files if k.startswith(f"F{d}_")) if a <= v <= b and v in W]
            B = base(d)
            V = [v for v in V if v in B]
            F, w, p = np.stack([r[f"F{d}_{v}"] for v in V]), np.stack([W[v][IY, IX] for v in V]).astype(bool), np.stack([B[v] for v in V])
            m, h, n = w & (p < .15), w & (p >= .15), ~w
            o.append(f"Day {d} {s} ({len(V)} days): warned cells outside our Slight {m.sum()} of {w.sum()}: REFS FFG odds 10%+ in {(F[m] >= .1).mean():.0%}, 25%+ in {(F[m] >= .25).mean():.0%}, under 2% in {(F[m] < .02).mean():.0%}; inside our Slight ({h.sum()}): 10%+ {(F[h] >= .1).mean():.0%}, 25%+ {(F[h] >= .25).mean():.0%} | odds 10%+ in {(F[n] >= .1).mean():.1%} of cells without a warning")
    print("\n".join(o))
    (C.OUTPUT / "s220_refs.txt").write_text("\n".join(o) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
