"""Section 201 scoring (VALIDATION.md 201, pre-registered rules).
    V2A_TAG=2run python -m scripts.s201_score fit 1      -> one lead (1-5): leave-one-month-out and test-day probabilities
    V2A_TAG=2run python -m scripts.s201_score end        -> rules (a)-(d), output/s201.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import sys

import numpy as np

from ero import config as C, grid
from scripts.s200_score import IX, IY, L, REP, boot, cloud, lg, truth

D, FIT, TEST = C.PROCESSED / "s201", (20250702, 20261004), (20261015, 20261219)
day = lambda v, k=0: int(f"{dt.datetime.strptime(str(v), '%Y%m%d') + dt.timedelta(days=k):%Y%m%d}")
log1 = []


def log(s=""):
    print(s, flush=True)
    log1.append(s)


def nbm(v, d):
    p = C.PROCESSED / "nbm" / f"nbm_{day(v, 1 - d)}.npz"
    if not p.exists():
        return None
    x = np.load(p)["x"][d - 1][..., IY, IX].astype(np.float32)
    if np.isnan(x).mean() > .02:
        return None
    x = np.nan_to_num(x)
    lp = lambda q: np.log((q / 100 + .002) / (1.002 - q / 100))
    return np.column_stack([*(lp(x[i, 0]) for i in range(4)), *(lp(x[i, 1]) for i in (1, 2, 3)), np.log1p(np.maximum(x[4, 0], 0))])


def base(d):
    """{valid: raw live first guess on land cells}: out-of-sample backtest, then the season rebuild."""
    o = {}
    z = np.load(C.PROCESSED / f"early_detect_preds_s198{'' if d <= 3 else 'd45'}_a0_s0.npz")
    m = z["day"] == d
    p, v, iy, ix = z["p_v20" if d <= 3 else "p_v12"][m], z["valid"][m], z["iy"][m], z["ix"][m]
    for u in np.unique(v[np.isfinite(p)]):
        i = v == u
        g = np.zeros(L.shape, np.float32)
        g[iy[i], ix[i]] = np.nan_to_num(p[i])
        o[int(u)] = g[IY, IX]
    for q in sorted(REP.iterdir()):
        f = q / (f"day{d}_v20.npz" if d <= 3 else f"day{d}_v12e.npz")
        if q.name >= "20261014" and f.exists():
            o[day(q.name, d - 1)] = np.nan_to_num(np.load(f)["prob"])[IY, IX]
    c = cloud()
    for k in c.files:
        if k.startswith("v20_") and k.endswith(f"_{d}"):
            o[day(k[4:12], d - 1)] = np.nan_to_num(c[k])[IY, IX]
    return o


def fit(d):
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    D.mkdir(exist_ok=True)
    U, _, _ = truth()
    B = base(d)
    N = {v: nbm(v, d) for v in sorted(B) if v in U}
    vs = np.array([v for v in N if N[v] is not None and (FIT[0] <= v <= FIT[1] or TEST[0] <= v <= TEST[1])])
    n = len(IY)
    X = np.concatenate([np.column_stack([lg(B[v]), N[v]]) for v in vs]).astype(np.float32)
    mo = np.repeat(vs // 100 % 100, n)
    E = np.column_stack([X, np.tile(grid.LAT2D[IY, IX], len(vs)), np.tile(grid.LON2D[IY, IX], len(vs)), np.sin(mo * np.pi / 6), np.cos(mo * np.pi / 6)]).astype(np.float32)
    y = np.concatenate([U[v][IY, IX] for v in vs]).astype(np.int8)
    f, ym = np.repeat(vs <= FIT[1], n), np.repeat(vs // 100, n)
    mu, sd = X[f].mean(0), X[f].std(0)
    Z = (X - mu) / sd
    P = {k: np.zeros(len(y), np.float32) for k in "ABC"}
    for m in [*np.unique(ym[f]), 0]:
        tr, te = (f & (ym != m), f & (ym == m)) if m else (f, ~f)
        for k, j in (("A", slice(None)), ("C", slice(0, 1))):
            q = LogisticRegression(C=1.0, max_iter=200, tol=1e-3).fit(Z[tr][:, j], y[tr])
            P[k][te] = q.predict_proba(Z[te][:, j])[:, 1]
            if k == "A" and not m:
                print(f"Day {d} weights (standardized): " + " ".join(f"{w:+.2f}" for w in q.coef_[0]), flush=True)
        g = lgb.train(dict(objective="binary", num_leaves=15, learning_rate=.03, min_data_in_leaf=2000, num_threads=1, verbose=-1, seed=0),
                      lgb.Dataset(E[tr], y[tr], init_score=X[tr, 0].astype(float)), 200)
        P["B"][te] = 1 / (1 + np.exp(-(g.predict(E[te], raw_score=True, num_threads=1) + X[te, 0])))
    np.savez_compressed(D / f"day{d}.npz", v=vs, live=np.stack([B[v] for v in vs]), **{k: p.reshape(len(vs), n) for k, p in P.items()})
    print(f"Day {d}: {(vs <= FIT[1]).sum()} fit days, {(vs >= TEST[0]).sum()} test days", flush=True)


sk = lambda p, t: 1 - ((p - t) ** 2).sum() / ((t.mean() - t) ** 2).sum()


def equal_area(p, q, cat, v, blk, cells=slice(None)):
    """MRGL+ / SLGT+ / MDT+ CSI of live p and candidate q with live's cell counts at .05 / .15 / .40."""
    p, q, cat = p[:, cells], q[:, cells], cat[:, cells]
    A = np.zeros((len(v), 2, 3, 3))
    for j, t in enumerate((.05, .15, .40)):
        k = int((p >= t).sum())
        s = np.sort(q.ravel())[::-1][max(k - 1, 0)]
        for i, x in enumerate((p >= t, q >= s)):
            o = cat >= j + 1
            A[:, i, j] = np.stack([(x & o).sum(1), x.sum(1), o.sum(1)], 1)
    csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)
    b = np.unique(np.array([dt.datetime.strptime(str(x), "%Y%m%d").toordinal() for x in v]) // blk, return_inverse=True)[1]
    S = np.stack([A[b == i].sum(0) for i in range(b.max() + 1)])
    r = csi(S[np.random.default_rng(0).integers(0, len(S), (4000, len(S)))].sum(1))[..., :2].mean(-1)
    return csi(A.sum(0)), float((r[:, 1] > r[:, 0]).mean())


def end():
    from scripts.s124_pp import PPV, pp_backtest
    _, UR, W = truth()
    Q = {d: dict(np.load(D / f"day{d}.npz")) for d in range(1, 6)}
    PP = {int(v): g for v, g in pp_backtest(sorted({int(v) for q in Q.values() for v in q["v"] if v <= FIT[1]})).items()}
    c = cloud()
    PP.update({int(k[3:]): np.where(c[k] > 4, 0, c[k]) for k in c.files if k.startswith("PP_")})
    T = {}
    for d, q in Q.items():
        v = q["v"]
        T[d] = {"fit": v <= FIT[1], "test": v >= TEST[0], "ur": np.stack([UR[int(x)][IY, IX] for x in v]).astype(np.float32),
                "w": np.stack([W[int(x)][IY, IX] if int(x) in W else np.full(len(IY), np.nan) for x in v]).astype(np.float32)}
    pool = {k: 1 - sum(((q[k] - T[d]["ur"])[T[d]["fit"]] ** 2).sum() for d, q in Q.items()) / sum(((T[d]["ur"][T[d]["fit"]].mean() - T[d]["ur"][T[d]["fit"]]) ** 2).sum() for d in Q) for k in ("live", "C", "A", "B")}
    K = max("AB", key=pool.get)
    log(f"PP {PPV}; pooled fit-day Brier skill " + ", ".join(f"{k} {x:.4f}" for k, x in pool.items()) + f" -> candidate {K}")
    e = lambda d, k, m, t="ur": ((Q[d][k][m] - T[d][t][m]) ** 2).sum(1)
    pw = lambda d, m, r, t="ur", blk=7: boot(np.column_stack([e(d, r, m, t), e(d, K, m, t)]), Q[d]["v"][m], blk=blk)
    keep = []
    log("(a) fit days")
    for d in Q:
        m = T[d]["fit"]
        s = {k: sk(Q[d][k][m], T[d]["ur"][m]) for k in ("live", "C", "A", "B")}
        a, b = pw(d, m, "live"), pw(d, m, "C")
        ok = s[K] > max(s["live"], s["C"]) and a < .1 and b < .1
        keep += [d] * ok
        sea = {n: m & np.isin(Q[d]["v"] // 100 % 100, mm) for n, mm in (("Jun-Sep", (6, 7, 8, 9)), ("Oct-May", (10, 11, 12, 1, 2, 3, 4, 5)))}
        log(f"  Day {d} ({m.sum()} days): " + ", ".join(f"{k} {x:.4f}" for k, x in s.items()) + f"; P(worse than live) {a:.1%}, than control {b:.1%} -> {'keep' if ok else 'drop'} | "
            + "; ".join(f"{n} {sk(Q[d]['live'][x], T[d]['ur'][x]):.4f} -> {sk(Q[d][K][x], T[d]['ur'][x]):.4f} (P worse {pw(d, x, 'live'):.0%})" for n, x in sea.items()))
    R = {"a": bool(keep)}
    k3, k5 = [d for d in keep if d <= 3], [d for d in keep if d > 3]
    log("(b) test days")
    for d in Q:
        m = T[d]["test"]
        log(f"  Day {d} ({m.sum()} days): " + ", ".join(f"{k} {sk(Q[d][k][m], T[d]['ur'][m]):.4f}" for k in ("live", "C", "A", "B")) + " | " + "; ".join(
            f"{n} {sk(Q[d]['live'][m][:, j], T[d]['ur'][m][:, j]):.4f} -> {sk(Q[d][K][m][:, j], T[d]['ur'][m][:, j]):.4f}" for n, j in (("East", grid.LON2D[IY, IX] > -104), ("West", grid.LON2D[IY, IX] <= -104))))

    def pooled(ds, t, part, blk):
        v = np.unique(np.concatenate([Q[d]["v"][T[d][part]] for d in ds]))
        E = np.zeros((len(v), 3))
        for d in ds:
            m = T[d][part] & np.isfinite(T[d][t]).all(1)
            E[np.searchsorted(v, Q[d]["v"][m])] += np.column_stack([e(d, k, m, t) for k in ("live", "C", K)])
        return v, E, boot(E[:, [0, 2]], v, blk=blk), boot(E[:, [1, 2]], v, blk=blk)
    if k3:
        v, E, a, b = pooled(k3, "ur", "test", 3)
        lm = {int(u): float(E[v // 100 != u, 0].sum() - E[v // 100 != u, 2].sum()) for u in np.unique(v // 100)}
        dl = min(sk(Q[d][K][T[d]["test"]], T[d]["ur"][T[d]["test"]]) - sk(Q[d]["live"][T[d]["test"]], T[d]["ur"][T[d]["test"]]) for d in k3)
        R["b"] = a < .2 and b < .2 and dl > -.002 and min(lm.values()) > 0
        log(f"  Days {k3} pooled: P(worse than live) {a:.1%}, than control {b:.1%}; worst lead {dl:+.4f}; better with each month left out {[x > 0 for x in lm.values()]}")
    log("(c) equal area vs PP; (d) warnings")
    R["c"], R["d"] = True, True
    for part, ds, blk, need in (("test", (1, 2, 3), 3, .8), ("fit", (1, 2, 3, 4, 5), 7, .9), ("test", (4, 5), 3, None)):
        for d in ds:
            m = T[d][part] & np.array([int(x) in PP for x in Q[d]["v"]])
            cat = np.stack([PP[int(x)][IY, IX] for x in Q[d]["v"][m]])
            s, pb = equal_area(Q[d]["live"][m], Q[d][K][m], cat, Q[d]["v"][m], blk)
            w = pw(d, T[d][part] & np.isfinite(T[d]["w"]).all(1), "live", "w", blk)
            used = d in keep and ((part == "test" and d <= 3) or (part == "fit" and d > 3))
            if used:
                R["c"] &= s[1, :2].mean() > s[0, :2].mean() and pb >= need and s[1, 1] >= s[0, 1]
                R["d"] &= w < .5
            log(f"  {part} Day {d} ({m.sum()} days){' *' if used else ''}: MRGL+ {s[0, 0]:.3f} -> {s[1, 0]:.3f}, SLGT+ {s[0, 1]:.3f} -> {s[1, 1]:.3f}, MDT-level {s[0, 2]:.3f} -> {s[1, 2]:.3f}, P(better) {pb:.0%} | warnings P(worse) {w:.0%}")
    log(f"kept leads {keep}; rules { {k: bool(x) for k, x in R.items()} } -> {'PASS' if all(R.values()) else 'FAIL'}")
    (C.OUTPUT / "s201.txt").write_text("\n".join(log1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fit(int(sys.argv[2])) if sys.argv[1] == "fit" else end()
