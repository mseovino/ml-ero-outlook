"""Section 199: the 198 refit (B3) only in the interior West on Oct-May valid days (VALIDATION.md 199, pre-registered).
    V2A_TAG=2run python -m scripts.s199_west_only   -> output/s199.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from ero.categories import cat_of
from scripts.s198_flash_refit import COOL, D, flash_grids

L = grid.land_mask()
REG = np.array(json.loads((C.MODELS / "impact_overlay.json").read_text())["cell_region"], object).reshape(L.shape).astype(str)
W = L & (REG == "WEST other")
ST = np.ones((3, 3))
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def csi(q):
    return q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)


def table(M, T, lv):
    """{valid: 2 x 3 hits / forecast / observed in W}; T(v) bool truth or None."""
    o = {}
    for (v, d), g in M.items():
        t = T(v)
        if t is None:
            continue
        q = o.setdefault(v, np.zeros((2, 3)))
        for i in (0, 1):
            f = (g[i] >= lv) & W
            q[i] += (f & t & W).sum(), f.sum(), (t & W).sum()
    return o


def test(o, seeds=3):
    v = np.array(sorted(o))
    A = np.stack([o[x] for x in v])
    n = np.array([dt.datetime.strptime(str(x), "%Y%m%d").toordinal() for x in v])
    b = np.unique(n // 3, return_inverse=True)[1]
    B = np.stack([A[b == k].sum(0) for k in range(b.max() + 1)])
    x = csi(A.sum(0))
    P = []
    for s in range(seeds):
        r = np.random.default_rng(s).integers(0, len(B), (2000, len(B)))
        y = csi(B[r].sum(1))
        P.append(y[:, 1] - y[:, 0])
    d = lambda q: float(np.diff(csi(q))[0])
    mo = {m: d(A[v // 100 != m].sum(0)) for m in np.unique(v // 100)}
    blk = min(d(np.delete(B, k, 0).sum(0)) for k in range(len(B)))
    day3 = min(d(A[(n < k) | (n > k + 2)].sum(0)) for k in range(n.min(), n.max() + 1))
    tot = A.sum(0)
    return dict(live=x[0], new=x[1], better=[float((p > 0).mean()) for p in P], worse=float((P[0] < 0).mean()), lo=float(np.percentile(P[0], 2.5)), hi=float(np.percentile(P[0], 97.5)),
                month=min(mo.values()), month_id=int(min(mo, key=mo.get)), block=blk, day3=day3, bias=tot[:, 1] / np.maximum(tot[:, 2], 1), right=tot[:, 0] / np.maximum(tot[:, 1], 1), cells=tot[:, 1])


def show(n, r):
    log(f"  {n:34s} {r['live']:.3f} -> {r['new']:.3f} ({r['new'] - r['live']:+.3f}, 95% {r['lo']:+.3f}..{r['hi']:+.3f}, P(better) {'/'.join(f'{p:.0%}' for p in r['better'])}, P(worse) {r['worse']:.0%}) | "
        f"cells {r['cells'][0]:.0f} -> {r['cells'][1]:.0f}, right {r['right'][0]:.0%} -> {r['right'][1]:.0%}, bias {r['bias'][0]:.2f} -> {r['bias'][1]:.2f} | smallest change: month out {r['month']:+.3f} ({r['month_id']}), 3 days out {r['day3']:+.3f}")


def main():
    from scripts.s124_pp import pp_backtest
    z = np.load(D / "maps2.npz")
    ks = sorted((int(n.split("_")[1]), int(n.split("_")[2])) for n in z.files if n.startswith("LIVE_"))
    P = pp_backtest({k[0] for k in ks})
    P = {v: np.where(np.asarray(p) > 4, 0, p) for v, p in P.items()}
    ks = [k for k in ks if k[0] in P and k[0] // 100 % 100 in COOL]
    cat = lambda g: np.where(L, cat_of(np.nan_to_num(g)), 0).astype(np.int8)
    M = {k: [cat(z[f"{a}_{k[0]}_{k[1]}"]) for a in ("LIVE", "B3")] for k in ks}

    def tr(name):
        q = np.load(C.PROCESSED / f"{name}.npz")
        return dict(zip(q["dates"].tolist(), q["obs"].astype(bool)))
    U0, Uc, F = tr("ufvs_v2_masked"), tr("ufvs_v2c_masked"), tr("ffw_truth")
    log(f"Backtest: {len(ks)} grids, Oct-May valid {ks[0][0]}..{ks[-1][0]}; interior West")
    R = {}
    a = test(table(M, lambda v: P[v] >= 2, 2)); show("SLGT+ vs PP v5.3", a)
    R["a"] = a["new"] > a["live"] and min(a["better"]) >= .9 and a["month"] > 0 and a["block"] > 0
    u, f = test(table(M, U0.get, 2)), test(table(M, F.get, 2))
    show("SLGT+ vs UFVS as served", u); show("SLGT+ vs warnings alone", f); show("SLGT+ vs UFVS with reports", test(table(M, Uc.get, 2)))
    R["b"] = u["worse"] < .5 and f["worse"] < .5
    m1, m3 = test(table(M, lambda v: P[v] >= 1, 1)), test(table(M, lambda v: P[v] >= 3, 3))
    show("MRGL+ vs PP v5.3", m1); show("MDT+ vs PP v5.3", m3)
    fm = [sum(int(((g[i] >= 3) & W & (P[k[0]] < 2)).sum()) for k, g in M.items()) for i in (0, 1)]
    allm = sum(int(((cat(z[f"LIVE_{n[5:]}"]) >= 3) & L & (P[int(n.split('_')[1])] < 2)).sum()) for n in z.files if n.startswith("LIVE_") and int(n.split("_")[1]) in P)
    log(f"  false MDT+ cells in the interior West {fm[0]} -> {fm[1]} (nationwide, all months, live {allm})")
    R["c"] = m1["worse"] < .9 and m3["right"][1] >= m3["right"][0] - .03 and fm[1] - fm[0] <= .05 * allm
    R["d"] = a["bias"][1] <= 1
    for d in range(1, 6):
        show(f"  Day {d} SLGT+ vs PP v5.3", test(table({k: g for k, g in M.items() if k[1] == d}, lambda v: P[v] >= 2, 2)))
    newfalse = lostfalse = better = worse = 0
    for (v, d), g in M.items():
        y = (P[v] >= 2) & L
        Y = ndi.binary_dilation(y, ST, 2)
        big = []
        for i in (0, 1):
            lab, n = ndi.label((g[i] >= 2) & W, ST)
            big.append([lab == k for k in range(1, n + 1) if (lab == k).sum() >= 8])
        fa = [[b for b in B if not (b & Y).any()] for B in big]
        newfalse += sum(not any((b & c).any() for c in fa[0]) for b in fa[1])
        lostfalse += sum(not any((b & c).any() for c in fa[1]) for b in fa[0])
        lab, n = ndi.label(y & W, ST)
        for k in range(1, n + 1):
            e = lab == k
            if e.sum() >= 8:
                h = [((g[i] >= 2) & e).sum() / e.sum() for i in (0, 1)]
                better += h[1] > h[0] + .1
                worse += h[1] < h[0] - .1
    log(f"  events: caught better by 10+ points {better}, worse {worse}; false Slight areas new {newfalse}, removed {lostfalse}")
    R["e"] = newfalse - lostfalse <= better - worse and newfalse <= better
    edge = [(a_, b_) for ax in (0, 1) for a_, b_ in [((slice(None, -1), slice(None)), (slice(1, None), slice(None))) if ax == 0 else ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))]]
    jump = 0
    for g in M.values():
        w = np.where(W, g[1], g[0])
        c = [sum(int((L[p] & L[q] & (W[p] != W[q]) & (np.abs(x[p] - x[q]) >= 2)).sum()) for p, q in edge) for x in (g[0], w)]
        jump += c[1] > c[0]
    log(f"  seam: grids that gain a 2+ category jump at the border {jump} of {len(M)} ({jump / len(M):.1%})")
    R["g"] = jump / len(M) <= .01
    S, SP, FL = {}, {}, flash_grids()
    for q in sorted((D / "season").glob("ufvs_2026*.npz")):
        with np.load(q) as y:
            S.update({int(k): y[k].astype(bool) for k in y.files})
    for q in (C.PROCESSED / "pp_live").glob("2026*.npz"):
        with np.load(q) as y:
            SP[int(q.stem)] = np.where(y["cat"] > 4, 0, y["cat"])
    Q = {}
    for p in sorted((D / "replay" / "B3").iterdir()):
        for d in range(1, 6):
            v = int((dt.datetime.strptime(p.name, "%Y%m%d") + dt.timedelta(days=d - 1)).strftime("%Y%m%d"))
            Q[(int(p.name), d)] = v, [cat(np.load(D / "replay" / n / p.name / f"day{d}_impactov.npz")["prob"]) for n in ("LIVE", "B3")]
    log("\nSeason replay (10/14-11/13), interior West")
    M2 = {(v, i * 10 + d): g for (i, d), (v, g) in Q.items()}
    r = [test(table(M2, t, 2)) for t in (lambda v: SP[v] >= 2, lambda v: S[v] | FL.get(v, np.zeros_like(L)), S.get)]
    for n, x in zip(("SLGT+ vs PP v5.3", "SLGT+ vs UFVS with reports", "SLGT+ vs UFVS as served"), r):
        show(n, x)
    show("MDT+ vs PP v5.3", test(table(M2, lambda v: SP[v] >= 3, 3)))
    R["f"] = all(x["new"] > x["live"] and x["day3"] >= 0 for x in r)
    log(f"\nrules { {k: bool(R[k]) for k in sorted(R)} } -> {'PASS' if all(R.values()) else 'FAIL'}")
    (C.OUTPUT / "s199.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
