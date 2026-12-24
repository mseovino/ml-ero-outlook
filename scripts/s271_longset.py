"""Sections 271 / 272: a longer test set (valid 2021-09..2025-12) from the GEFS out-of-sample base model (VALIDATION.md, plan committed first).
    V2A_TAG=2run python -m scripts.s271_longset gather | hrrr | fit <lead> <arm S|P|G|X> [past] | check | places"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import json
import sys

import numpy as np

from scripts.s268_ceiling import IX, IY, L, PR, C, csi, day, ground, place, reports, shuffled, sm, vd, warm

D = PR / "s271"
GEFS = ["qpf_mean24", "qpf_mean6max", "qpf_mem_std", "cape_max", "pwat_anom", "ivt_max"]
PL = ["lat", "lon", "pop", "relief", "q2"]
A0, A1, PAST, LOCK = 20210901, 20251231, 20250630, 20240901
put = lambda x: (lambda g: (g.__setitem__((IY, IX), x), g)[1])(np.zeros(L.shape))
lgt = lambda p: np.log(np.clip(p, 1e-4, .999) / (1 - np.clip(p, 1e-4, .999)))
year = lambda v: v // 10000 - (v // 100 % 100 < 9)


def gather():
    """One file per lead: base probability and GEFS fields, days x land cells."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    P, W = full_truth(), truth()[2]
    ok = np.array([v for v in sorted(P) if A0 <= v <= A1 and v in W])
    np.savez_compressed(D / "truth.npz", v=ok, pp=np.stack([P[v][L] for v in ok.tolist()]).astype(np.uint8), w=np.stack([W[v][L] > 0 for v in ok.tolist()]))
    pos = np.full(L.shape, -1)
    pos[L] = np.arange(L.sum())
    t = pq.read_table(PR / "dataset_d15m.parquet", columns=["init", "day", "valid", "iy", "ix", *GEFS])
    for f, ds in (("oof.parquet", (1, 2, 3)), ("oof45_s64.parquet", (4, 5))):
        o = pq.read_table(PR / f, columns=["day", "valid", "iy", "ix", "prob"])
        for d in ds:
            out = {}
            for n, x, cols in (("gefs", t.filter(pc.equal(t["day"], d)), GEFS), ("base", o.filter(pc.equal(o["day"], d)), ["prob"])):
                v, c = x["valid"].to_numpy(), pos[x["iy"].to_numpy(), x["ix"].to_numpy()]
                k = np.isin(v, ok) & (c >= 0)
                i = np.searchsorted(ok, v[k])
                for m in cols:
                    g = np.full((len(ok), L.sum()), np.nan, np.float32)
                    g[i, c[k]] = x[m].to_numpy()[k]
                    out[m] = g
            np.savez(D / f"lead{d}.npz", **out)
            print("lead", d, "days with a forecast", int(np.isfinite(out["prob"]).any(1).sum()), "of", len(ok), flush=True)


def hr(v):
    from scripts.s200_rrfs_d2 import rain
    p = PR / "hrrr" / f"hrrr_d1_{v}.npz"
    if not p.exists():
        return v, None
    with np.load(p) as z:
        R = [r for r in (rain(z[f"{i}_mean"], z[f"{i}_max"]) for i in (f"{vd(v, -1)}18", f"{v}00") if f"{i}_mean" in z.files) if r is not None]
    return v, np.stack([np.log1p(np.mean([r[c] for r in R], 0)).astype(np.float32) for c in ("tot", "pk1", "pk3")]) if R else None


def hrrr():
    from concurrent.futures import ProcessPoolExecutor
    V = np.load(D / "truth.npz")["v"].tolist()
    with ProcessPoolExecutor(6) as ex:
        H = dict(ex.map(hr, V, chunksize=20))
    g = np.full((len(V), 3, L.sum()), np.nan, np.float32)
    for i, v in enumerate(V):
        if H[v] is not None:
            g[i] = H[v][:, L]
    np.savez(D / "hrrr.npz", x=g)
    print("days with an HRRR", int(np.isfinite(g[:, 0]).any(1).sum()), "of", len(V))


def columns(d, arm, V):
    z, T = np.load(D / f"lead{d}.npz"), {}
    b = z["prob"]
    s = lambda g, k: np.stack([sm(put(x), k)[L] for x in g]).astype(np.float32)
    T["base"], T["base1"], T["base2"] = lgt(b), lgt(s(b, 1)), lgt(s(b, 2.5))
    for m in GEFS:
        T[m] = z[m]
    T["q24_2"] = s(np.log1p(np.nan_to_num(z["qpf_mean24"])), 2)
    if d == 1:
        h = np.load(D / "hrrr.npz")["x"]
        miss = ~np.isfinite(h[:, 0]).any(1)
        for i, n in enumerate(("tot", "pk1", "pk3")):
            x = np.nan_to_num(h[:, i])
            for k in (1, 2):
                q = s(x, k)
                q[miss] = np.nan
                T[f"h_{n}_{k}"] = q
    n = len(V)
    reg = np.array(json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())["cell_region"], object).reshape(L.shape).astype(str)[L]
    T["region"] = np.broadcast_to(np.unique(reg, return_inverse=True)[1].astype(np.float32), (n, L.sum()))
    p = place()
    T["urb"] = np.broadcast_to(p["urb"], (n, L.sum()))
    T["month"] = np.repeat(np.array([v // 100 % 100 for v in V], np.float32)[:, None], L.sum(), 1)
    if arm != "S":
        o = shuffled() if arm == "X" else np.arange(L.sum())
        for m in PL:
            T[m] = np.broadcast_to(p[m][o], (n, L.sum()))
    if arm == "G":
        g = ground([int(v) for v in V], d + 1)                                             # only rain known when the forecast is made
        T["n30"], T["n60"] = g["n30"], g["n60"]
    return T, b


def fit(d, arm, past=""):
    """Out-of-year scores for the three lines; past: trained only on days to 2025-06-30 and applied after it (for the 271 check)."""
    import lightgbm as lgb
    d, t = int(d), np.load(D / "truth.npz")
    V, pp = t["v"], t["pp"]
    T, b = columns(d, arm, V)
    have = np.isfinite(b).any(1)
    use = np.isfinite(b) & (b > .004)
    i, j = np.where(use)
    X = np.stack([x[use] for x in T.values()], 1).astype(np.float32)
    yr, out = np.array([year(int(v)) for v in V]), {}
    folds = [(V <= PAST, V > PAST)] if past else [(yr != f, yr == f) for f in np.unique(yr)]
    for c in (1, 2, 3):
        y, o = (pp >= c)[use], np.full(len(i), -20., np.float32)
        for tr, te in folds:
            a, e = tr[i], te[i]
            m = lgb.train(dict(objective="binary", learning_rate=.08, num_leaves=31, min_data_in_leaf=600, lambda_l2=30, feature_fraction=.6, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=3, verbose=-1, seed=0),
                          lgb.Dataset(X[a], y[a]), 110)
            o[e] = m.predict(X[e], raw_score=True, num_threads=3)
        s = np.full(pp.shape, -20., np.float32)
        s[use] = o
        out[f"s{c}"] = s
    np.savez(D / f"{'past_' if past else ''}{arm}_{d}.npz", have=have, **out)
    print("lead", d, arm, past, "rows", len(i), "PP Slight boxes outside the rows", round(float(1 - (pp >= 2)[use].sum() / (pp >= 2)[have].sum()), 3), flush=True)


def lines(d, arm, V, pp):
    """Score at which each category covers as many boxes as PP, per season and scored year, from the out-of-year scores of the other years."""
    z, yr, w = np.load(D / f"{arm}_{d}.npz"), np.array([year(int(v)) for v in V]), np.array([warm(int(v)) for v in V])
    have, o = z["have"], {}
    for c in (1, 2, 3):
        s = z[f"s{c}"]
        for f in np.unique(yr):
            for t in (True, False):
                k = have & (yr != f) & (w == t)
                n = int((pp[k] >= c).sum())
                x = s[k].ravel()
                o[c, f, t] = float(np.partition(x, -n)[-n])
    return o


def cats(d, arm, V, pp, past=False):
    """Category map (0-3) of the stand-in, nested."""
    ln, z = lines(d, arm, V, pp), np.load(D / f"{'past_' if past else ''}{arm}_{d}.npz")
    yr, w, out = np.array([year(int(v)) for v in V]), np.array([warm(int(v)) for v in V]), np.zeros(pp.shape, np.uint8)
    for c in (1, 2, 3):
        cut = np.array([ln[c, f, t] for f, t in zip(yr, w)])[:, None]
        out[(z[f"s{c}"] >= cut) & ((out == c - 1) | (c == 1))] = c
    return out, z["have"]


def check():
    """Section 271: is the stand-in good enough? Against the live-chain backtest, valid 2025-07-02..12-31, Days 1-3."""
    from scipy.stats import spearmanr
    from scripts.s225_scorecard import REG
    t, m, S, O, Y, out = np.load(D / "truth.npz"), np.load(PR / "s198" / "maps.npz"), [], [], [], []
    V, pp = t["v"], t["pp"]
    for d in (1, 2, 3):
        c, have = cats(d, "S", V, pp, True)
        k = np.array([v > PAST and f"LIVE_{v}_{d}" in m.files for v in V.tolist()]) & have
        S.append(c[k])
        O.append(np.stack([np.nan_to_num(m[f"LIVE_{v}_{d}"])[L] for v in V[k].tolist()]))
        Y.append(pp[k])
        out.append(f"Day {d}, {k.sum()} days: PP Slight+ stand-in {csi(S[-1] >= 2, Y[-1] >= 2):.3f} ({(S[-1] >= 2).sum()} boxes), live chain {csi(O[-1] >= .15, Y[-1] >= 2):.3f} ({(O[-1] >= .15).sum()}), PP {(Y[-1] >= 2).sum()} | Moderate+ {csi(S[-1] >= 3, Y[-1] >= 3):.3f} against {csi(O[-1] >= .40, Y[-1] >= 3):.3f} | Slight areas agree {csi(S[-1] >= 2, O[-1] >= .15):.3f}")
    S, O, Y = (np.concatenate(x) for x in (S, O, Y))
    a, b, g = csi(S >= 2, Y >= 2), csi(O >= .15, Y >= 2), csi(S >= 2, O >= .15)
    r = {n: (csi(S[:, q[L]] >= 2, Y[:, q[L]] >= 2), csi(O[:, q[L]] >= .15, Y[:, q[L]] >= 2)) for n, q in REG.items()}
    rho = spearmanr(*zip(*r.values()))[0]
    out += [f"Days 1-3: stand-in {a:.3f}, live chain {b:.3f} = {a / b:.0%} (needs 80%) | areas agree {g:.3f} (needs .45) | regions " + ", ".join(f"{n} {x:.3f} / {y:.3f}" for n, (x, y) in r.items()) + f", rank correlation {rho:.2f} (needs .7)",
            f"marks {[bool(a >= .8 * b), bool(g >= .45), bool(rho >= .7)]}"]
    print("\n".join(out))
    (C.OUTPUT / "s271_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def places():
    """Section 272: arm P or G chosen on valid 2021-09..2024-08, scored once on 2024-09..2025-12."""
    t, F, out, res = np.load(D / "truth.npz"), reports(), [], {}
    V, pp, ws = t["v"], t["pp"], t["w"]
    rp = np.stack([F[v][L] > 0 if v in F else np.zeros(L.sum(), bool) for v in V.tolist()])
    wk, wa = np.array([day(int(v)).toordinal() // 7 for v in V]), np.array([warm(int(v)) for v in V])
    C_ = {(a, d): cats(d, a, V, pp) for a in "SPGX" for d in (1, 2, 3, 4, 5)}

    def counts(a, ds, k, T, c):
        """intersection, union per week for category c or higher."""
        u = np.unique(wk[k])
        o = np.zeros((len(u), 2))
        for d in ds:
            m, have = C_[a, d]
            q = k & have
            i = np.searchsorted(u, wk[q])
            o += np.stack([np.bincount(i, x.sum(1), len(u)) for x in ((m[q] >= c) & T[q], (m[q] >= c) | T[q])], 1)
        return o
    sc = lambda o: o[..., 0].sum(-1) / o[..., 1].sum(-1)
    truths = (("PP Slight+", pp >= 2, 2), ("PP Moderate+", pp >= 3, 3), ("PP Marginal+", pp >= 1, 1), ("warnings Slight+", ws, 2), ("flood reports alone Slight+", rp, 2))
    for part, k0 in (("2021-09..2024-08", V < LOCK), ("LOCKED 2024-09..2025-12", V >= LOCK)):
        for g, ds in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
            for sn, k in (("all", k0), ("warm", k0 & wa), ("cool", k0 & ~wa)):
                if part.startswith("LOCKED") and "pick" not in res:
                    p, q = (res["2021-09..2024-08", "Days 1-3", "all", "PP Slight+", a] for a in "PG")
                    res["pick"] = "G" if q > p else "P"
                    out.append(f"chosen on the open part: {res['pick']}")
                for n, T, c in truths:
                    H = {a: counts(a, ds, k, T, c) for a in "SPGX"}
                    for a in "SPGX":
                        res[part, g, sn, n, a] = sc(H[a])
                    R = np.random.default_rng(0).integers(0, len(H["S"]), (2000, len(H["S"])))
                    pr = {a: float(np.mean(sc(H[a][R]) > sc(H["S"][R]))) for a in "PGX"}
                    res[part, g, sn, n, "prob"] = pr
                    out.append(f"{part} {g} {sn} {n}: " + ", ".join(f"{a} {res[part, g, sn, n, a]:.4f}" + (f" ({pr[a]:.0%})" if a != "S" else "") for a in "SPGX"))
    a, r = res["pick"], lambda sn, n, x: res["LOCKED 2024-09..2025-12", "Days 1-3", sn, n, x]
    m = [r("all", "PP Slight+", a) > r("all", "PP Slight+", "S") and r("all", "PP Slight+", "prob")[a] >= .95, all(r(s, "PP Slight+", a) >= r(s, "PP Slight+", "S") for s in ("warm", "cool")),
         all(r("all", n, a) >= r("all", n, "S") - .003 for n in ("warnings Slight+", "flood reports alone Slight+")), r("all", "PP Slight+", a) > r("all", "PP Slight+", "X"), r("all", "PP Moderate+", a) >= r("all", "PP Moderate+", "S") - .005]
    out.append(f"marks for {a} on the locked part: {[bool(x) for x in m]} => {'PASS' if all(m) else 'FAIL'}")
    (C.OUTPUT / "s272.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(x for x in out if "Marginal" not in x))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
