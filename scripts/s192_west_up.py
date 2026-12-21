"""Section 192: rest of the West, Oct-May, Days 4-5: raise the impact scale by k, one box per call (VALIDATION.md 192).
    python -m scripts.s192_west_up A|B|C LIVE_GRIDS_NPZ"""
import json
import sys

import numpy as np

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s191_pnw_scale import COOL, LEV, score

KS = (1, 1.15, 1.3, 1.5, 1.75, 2, 2.5)


def boxes(model):
    reg = np.array(model["cell_region"], object).reshape(model["grid"]).astype(str)
    i, j = np.indices(reg.shape)
    lat, lon, W = 50 - .5 * i, -125 + .5 * j, np.isin(reg, ("Pacific", "WEST other"))
    return {"A": W & (lat < 45) & (lat >= 38) & (lon <= -119), "B": W & (lat < 38) & (lon <= -114), "C": W & (lon > -114)}


def pick(sc):
    return next(i for i in range(len(KS)) if sc[i] >= sc.max() - .003)


def main(box, live):
    from scripts.s115_overlay import to_grids
    from scripts.s124_pp import pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    model["rules"].pop("guard_R", None)
    R, ML = boxes(model)[box], S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    ks = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] in (4, 5) and k in GC and k[0] // 100 % 100 in COOL)
    P = pp_backtest({k[0] for k in ks})
    ks = [k for k in ks if k[0] in P]

    def counts(c, raw, d, pp):
        out, f0 = np.zeros((len(KS), 2, 3)), None
        for i, k in enumerate(KS):
            w = np.where(R, k, 1.)
            f = np.nan_to_num(shadow(np.minimum(c * w, np.fmax(c, .95)), np.minimum(raw * w, np.fmax(raw, .95)), None, None, d, model))
            f0 = f if f0 is None else f0
            f = np.where((f >= .40) & (f0 < .40), .39, f)
            for l, (t, lv) in enumerate(LEV):
                x, y = (f >= t) & R, (pp >= lv) & (pp <= 4) & R
                out[i, l] = (x & y).sum(), x.sum(), y.sum()
        return out
    A = np.stack([counts(GC[k], ML[k], k[1], np.asarray(P[k[0]])) for k in ks])
    days, mon = np.array([k[0] for k in ks]), np.array([k[0] // 100 for k in ks])
    n = A.sum(0)
    sc, c = score(n)
    j = pick(sc)
    z, L = np.load(live), []
    for f in z.files:
        if f.startswith("fg_imp_pre_") and f[-1] in "45":
            v, d = f.split("_")[3:]
            if f"pp_{v}" in z.files and f"fg_{v}_{d}" in z.files:
                L.append(counts(z[f].astype(float), z[f"fg_{v}_{d}"].astype(float), int(d), z[f"pp_{v}"]))
    ln = np.sum(L, 0)
    ls, lc = score(ln)
    print(f"box {box}: {R.sum()} cells, {len(ks)} backtest grids, {len(L)} grids this season")
    for i, k in enumerate(KS):
        b = lambda q: f"MRGL+ {q[1][i, 0]:.3f} (bias {q[0][i, 0, 1] / q[0][i, 0, 2]:.2f}) SLGT+ {q[1][i, 1]:.3f} (bias {q[0][i, 1, 1] / q[0][i, 1, 2]:.2f})"
        print(f"  x{k:<4} backtest {sc[i]:.3f}: {b((n, c))} | this season {ls[i]:.3f}: {b((ln, lc))}{'  <- chosen' if i == j else ''}")
    N, ch = np.zeros(A.shape[2:]), []
    for m in np.unique(mon):
        q = pick(score(A[mon != m].sum(0))[0])
        ch.append(KS[q])
        N += A[mon == m][:, q].sum(0)
    gain, ud = score(N)[0] - sc[0], np.unique(days)
    T, lo = np.stack([A[days == u].sum(0) for u in ud]), []
    for sd in (0, 1):
        g = np.random.default_rng(sd)
        b = [score(T[g.integers(0, len(ud), len(ud))].sum(0))[0] for _ in range(2000)]
        lo.append(np.percentile([x[j] - x[0] for x in b], 2.5))
    bias = n[j, :, 1] / n[j, :, 2]
    ok = [bool(gain >= .010), bool(min(lo) > 0), bool((c[j] >= c[0]).all() and (bias <= 1.25).all()), bool(ls[j] >= ls[0] and (lc[j] >= lc[0] - .01).all())]
    print(f"  nested gain {gain:+.3f} (picked {sorted(set(ch))}); lower bounds {lo[0]:+.4f} / {lo[1]:+.4f}; criteria 1-4 {ok} -> {'PASS' if all(ok) else 'FAIL'}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
