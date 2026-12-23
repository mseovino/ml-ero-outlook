"""Section 205: NBM fields on impact labels after the impact calibration (VALIDATION.md 205).
    V2A_TAG=2run python -m scripts.s205_nbm_impact LEAD   -> output/s205_<lead>.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys

import lightgbm as lgb
import numpy as np

from ero import config as C, grid
from scripts.s200_score import IX, IY, L, boot, cloud, lg, truth
from scripts.s201_score import FIT, TEST, base, day, equal_area, nbm

PAR = dict(objective="binary", num_leaves=15, learning_rate=.03, min_data_in_leaf=2000, num_threads=2, verbose=-1, seed=0)


def season(d, B):
    """{valid: live impact calibration (before the area rules)} on the test days."""
    from scripts import impact_overlay as IO
    from scripts.build_dryness import OUT, Dryness   # read only: dryness_for would rewrite the shared daily file
    from scripts.early_detect_smallarea import small_rule
    model, o, dry = json.loads(IO.MODEL.read_text()), {}, Dryness()

    def d30(s):
        p = OUT / f"{s}.npz"
        return np.load(p)["d30"] if p.exists() else dry.grids(dt.datetime.strptime(str(s), "%Y%m%d"))["d30"]
    for v in sorted(v for v in B if TEST[0] <= v <= TEST[1]):
        g = np.zeros(L.shape, np.float32)
        g[IY, IX] = B[v]
        try:
            q = IO.calibrate(small_rule(g) if d <= 3 else g, d, v, d30(day(v, 1 - d)), model)
            o[v] = np.nan_to_num(q)[IY, IX]
        except Exception as e:
            print(f"  no calibration {v}: {str(e)[:80]}", flush=True)
    return o


def main(d, quick=False):
    from scripts.s124_pp import pp_backtest
    out = []
    log = lambda s: (print(s, flush=True), out.append(s))
    _, UR, W = truth()
    FL = {int(k): g for k, g in np.load(C.PROCESSED / "s200" / "flash.npz").items()}
    B, c = base(d), cloud()
    z = np.load(C.PROCESSED / "s198" / f"cal{d}_a0_old.npz")
    yz = np.load(C.PROCESSED / "s198" / f"cal{d}_a1_clean.npz")
    K, Y = {}, {}
    for q, key, o in ((z, "C0", K), (yz, "y", Y)):
        u, inv = np.unique(q["v"], return_inverse=True)
        g = np.zeros((len(u), L.size), np.float32)
        g[inv, q["cell"]] = np.nan_to_num(q[key])
        o.update({int(v): x.reshape(L.shape)[IY, IX] for v, x in zip(u, g)})
    KS = season(d, B)
    fit = [v for v in sorted(K) if v in Y and v in B and FIT[0] <= v <= FIT[1] and nbm(v, d) is not None]
    tst = [v for v in sorted(KS) if nbm(v, d) is not None and v in W]
    PP = {int(v): np.where(x > 4, 0, x)[IY, IX] for v, x in pp_backtest(fit).items()}
    PP.update({int(k[3:]): np.where(c[k] > 4, 0, c[k])[IY, IX] for k in c.files if k.startswith("PP_")})
    print(f"Day {d}: {len(fit)} fit days, {len(tst)} test days, PP on {sum(v in PP for v in fit)} / {sum(v in PP for v in tst)}; label rate {np.mean([Y[v].mean() for v in fit]):.4f}, "
          f"mean K {np.mean([K[v].mean() for v in fit]):.4f}, season K {np.mean([KS[v].mean() for v in tst]):.4f}", flush=True)
    if quick:
        return
    mat = lambda D, vs: np.stack([np.column_stack([lg(D[v]), lg(B[v]), nbm(v, d)]) for v in vs]).astype(np.float32)
    X, XT, y = mat(K, fit), mat(KS, tst), np.stack([Y[v] for v in fit]).astype(np.int8)
    u, mi = np.unique(np.array(fit) // 100, return_inverse=True)
    P, Q = {}, {}
    for a, j in (("N0", 2), ("N1", X.shape[-1])):
        P[a] = np.zeros(y.shape, np.float32)

        def run(tr, Z):
            g = lgb.train(PAR, lgb.Dataset(X[tr][..., :j].reshape(-1, j), y[tr].ravel(), init_score=X[tr][..., 0].ravel().astype(float)), 200)
            return (1 / (1 + np.exp(-(g.predict(Z[..., :j].reshape(-1, j), raw_score=True, num_threads=2) + Z[..., 0].ravel())))).reshape(Z.shape[:2])
        for f in range(5):
            P[a][mi % 5 == f] = run(mi % 5 != f, X[mi % 5 == f])
        Q[a] = run(np.ones(len(fit), bool), XT)
    R = {}
    for tag, vs, D, S, blk in (("fit", fit, K, P, 7), ("test", tst, KS, Q, 3)):
        k = np.array([v in PP for v in vs])
        v, cat, k0 = np.array(vs)[k], np.stack([PP[v] for v in vs if v in PP]), np.stack([D[v] for v in vs])
        w = np.stack([W[v][IY, IX] if v in W else np.full(len(IY), np.nan) for v in vs]).astype(float)
        ok = np.isfinite(w).all(1)
        r = {a: equal_area(k0[k], S[a][k], cat, v, blk) for a in S}
        pw = {a: boot(np.column_stack([((x[ok] - w[ok]) ** 2).sum(1) for x in (k0, S[a])]), np.array(vs)[ok], blk=blk) for a in S}
        for a in S:
            s, pb = r[a]
            log(f"Day {d} {tag:4s} ({k.sum()} days) {a}: MRGL+ {s[0, 0]:.3f} -> {s[1, 0]:.3f}, SLGT+ {s[0, 1]:.3f} -> {s[1, 1]:.3f}, .40 level {s[0, 2]:.3f} -> {s[1, 2]:.3f}, P(better) {pb:.0%} | warnings P(worse) {pw[a]:.0%}")
        s, pb = r["N1"]
        g, g0 = s[1, :2].mean() - s[0, :2].mean(), r["N0"][0][1, :2].mean() - s[0, :2].mean()
        if tag == "fit":
            R["a"], R["b"] = g > 0 and pb >= .95 and g > g0 and s[1, 1] >= s[0, 1] and s[1, 2] >= s[0, 2] - .01, pw["N1"] < .5
        elif d <= 3:
            R["c"] = g > 0 and pb >= .8 and s[1, 1] >= s[0, 1]
    log(f"Day {d}: rules { {a: bool(x) for a, x in R.items()} } -> {'PASS' if all(R.values()) else 'FAIL'}")
    (C.OUTPUT / f"s205_{d}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]), "quick" in sys.argv)
