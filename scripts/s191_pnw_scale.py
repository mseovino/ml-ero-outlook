"""Section 191: Pacific Northwest box only, Oct-May: scale the impact layer by k_dry / k_wet (VALIDATION.md 191).
    python -m scripts.s191_pnw_scale [live grids npz]   -> output/s191_pnw_scale.txt when redirected"""
import glob
import json
import sys

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s190_pnw_soil import region

COOL = (10, 11, 12, 1, 2, 3, 4, 5)
KD, KW = (1, .85, .7, .5, .35), (1, .85, .7, .5)
PAIRS = [(a, b) for b in KW for a in KD if a <= b]
LEV = ((.05, 1), (.15, 2))


def soils():
    R = region()
    t = ds.dataset("data/processed/dataset_d15m.parquet").to_table(
        columns=["soilw", "iy", "ix", "day", "valid"], filter=(pc.field("iy") <= 10) & (pc.field("ix") <= 10)).to_pandas()
    t["v"] = t["valid"].astype(str).str.replace("-", "").str[:8].astype(int)
    t = t[(t.v // 100 % 100).isin(COOL) & np.isfinite(t.soilw)]
    q70 = np.full(R.shape, np.nan)
    g = t[t.day == 4].groupby(["iy", "ix"]).soilw.quantile(.7)
    q70[[int(a) for a, _ in g.index], [int(b) for _, b in g.index]] = g.values
    s = {}
    for (v, d), x in t[t.v >= 20250702].groupby(["v", "day"]):
        a = np.full(R.shape, np.nan)
        a[x.iy.astype(int), x.ix.astype(int)] = x.soilw
        s[int(v), int(d)] = a
    for f in glob.glob("data/processed/s191_soil/*.npz"):
        with np.load(f) as z:
            for k in z.files:
                v, d = k.split("_")
                s[int(v), int(d)] = z[k]
    return R, q70, s


def score(a):
    c = a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)
    return c.mean(-1), c


def pick(sc):
    best = sc.max()
    ok = [i for i in range(len(PAIRS)) if sc[i] >= best - .003]
    return max(ok, key=lambda i: (sum(PAIRS[i]), sc[i]))


def judge(lab, A, keys):
    """A: grid x pair x level x (hits, forecast, observed)"""
    days, mon = np.array([k[0] for k in keys]), np.array([k[0] // 100 for k in keys])
    sc, c = score(A.sum(0))
    n = A.sum(0)
    j = pick(sc)
    print(f"\n{lab}: {len(keys)} grids, {len(set(days))} days")
    for i, p in enumerate(PAIRS):
        print(f"  dry x{p[0]:<4} wet x{p[1]:<4} score {sc[i]:.3f} | MRGL+ CSI {c[i, 0]:.3f} bias {n[i, 0, 1] / n[i, 0, 2]:.2f} hits {n[i, 0, 0]:.0f}/{n[0, 0, 0]:.0f} | SLGT+ CSI {c[i, 1]:.3f} bias {n[i, 1, 1] / n[i, 1, 2]:.2f} hits {n[i, 1, 0]:.0f}/{n[0, 1, 0]:.0f}{'   <- chosen' if i == j else ''}")
    N, ch = np.zeros(A.shape[2:]), []
    for m in np.unique(mon):
        k = pick(score(A[mon != m].sum(0))[0])
        ch.append(PAIRS[k])
        N += A[mon == m][:, k].sum(0)
    gain = score(N)[0] - sc[0]
    lo = []
    ud = np.unique(days)
    T = np.stack([A[days == u].sum(0) for u in ud])
    for sd in (0, 1):
        g = np.random.default_rng(sd)
        b = [score(T[g.integers(0, len(ud), len(ud))].sum(0))[0] for _ in range(2000)]
        lo.append(np.percentile([x[j] - x[0] for x in b], 2.5))
    lost = [k for i, k in enumerate(keys) if A[i, 0, 1, 2] >= 5 and A[i, 0, 1, 0] >= 5 and A[i, j, 1, 0] == 0]
    kept = n[j, 1, 0] / max(n[0, 1, 0], 1)
    C_ = [gain >= .010, min(lo) > 0, kept >= .85 and not lost, bool((c[j] >= c[0]).all())]
    print(f"  chosen {PAIRS[j]}: gain {sc[j] - sc[0]:+.3f}; nested gain {gain:+.3f} (picked {sorted(set(ch))}); lower bounds {lo[0]:+.4f} / {lo[1]:+.4f}; SLGT+ hits kept {kept:.0%}, storms lost {lost}; CSI by level {c[0].round(3)} -> {c[j].round(3)}")
    print("  criteria 1-4:", C_, "->", "PASS" if all(C_) else "FAIL")
    return j


def main(live=None):
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    model["rules"].pop("guard_R", None)
    R, q70, s = soils()
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    ks = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k in GC and k[0] // 100 % 100 in COOL)
    P = pp_backtest({k[0] for k in ks})
    ks = [k for k in ks if k[0] in P]
    AI, SV = aifs_grids([k for k in ks if k[1] <= 3]), sev_grids()
    print("grids", len(ks), "without soil", sum(k not in s for k in ks))

    def counts(c, raw, k, pp, ai=None, sv=None):
        dry = R & (s[k] < q70) if k in s else np.zeros(R.shape, bool)
        out = np.zeros((len(PAIRS), 2, 3))
        for i, (a, b) in enumerate(PAIRS):
            w = np.where(R, np.where(dry, a, b), 1.)
            f = np.nan_to_num(shadow(c * w, raw * w, ai, sv, k[1], model))
            for l, (t, lv) in enumerate(LEV):
                x, y = (f >= t) & R, (pp >= lv) & (pp <= 4) & R
                out[i, l] = (x & y).sum(), x.sum(), y.sum()
        return out
    J = {}
    for lab, ld in (("191a Days 4-5", (4, 5)), ("191b Days 1-3", (1, 2, 3))):
        kk = [k for k in ks if k[1] in ld]
        J[ld] = judge(lab, np.stack([counts(GC[k], ML[k], k, np.asarray(P[k[0]]), AI.get(k), SV.get(k)) for k in kk]), kk)
    if live:
        z = np.load(live)
        for ld, j in J.items():
            n = np.zeros((len(PAIRS), 2, 3))
            for f in z.files:
                if f.startswith("fg_imp_pre_"):
                    v, d = map(int, f.split("_")[3:])
                    if d in ld and f"pp_{v}" in z.files and f"fg_{v}_{d}" in z.files:
                        n += counts(z[f].astype(float), z[f"fg_{v}_{d}"].astype(float), (v, d), z[f"pp_{v}"])
            print(f"this season (context, approximate re-chain) Days {ld}: false MRGL+ cells {n[0, 0, 1]:.0f} -> {n[j, 0, 1]:.0f}, SLGT+ {n[0, 1, 1]:.0f} -> {n[j, 1, 1]:.0f}; PP cells {n[0, 0, 2]:.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
