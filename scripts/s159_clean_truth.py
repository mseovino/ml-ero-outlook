"""Section 159: rebuild phase 0 - clean impact truth and the lower-chain refit (VALIDATION.md 159; pre-registered).
    python -m scripts.s159_clean_truth   -> output/s159_clean_truth.txt (+ data/processed/s159_preds.npz)
Candidate C (MIN30) refit on the impact truth with the UFVS LSRFLASH (gauge copy) cells replaced by IEM flash LSRs (P0),
vs the deployed fit (C0) through the live chain vs PP v5.3; office factor checked against FFW significant tags (AUC).
"""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import office_counts, rows as srows, to_grids
from scripts.s157_imp_intensity import cleaned_truth, fit_arm
from scripts.s158_layer_audit import boot, counts, csi, fit_no_office, sig

OUTF = C.OUTPUT / "s159_clean_truth.txt"
PRED = C.PROCESSED / "s159_preds.npz"
SEEDS = (159, 2)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def auc_boot(p_a, p_b, y, day_idx, nd, seeds=SEEDS, n=1000):
    """Paired day-block bootstrap of AUC(p_a) - AUC(p_b); ties handled exactly (per-unique-value sums)."""
    def prep(p):
        u, inv = np.unique(p, return_inverse=True)
        return inv, len(u)

    ia, na = prep(p_a)
    ib, nb = prep(p_b)

    def auc(inv, k, w):
        wp = np.bincount(inv, weights=w * y, minlength=k)
        wn = np.bincount(inv, weights=w * (1 - y), minlength=k)
        below = np.cumsum(wn) - wn
        return float((wp * (below + 0.5 * wn)).sum() / max(wp.sum() * wn.sum(), 1e-12))

    one = np.ones(len(y))
    point = auc(ia, na, one) - auc(ib, nb, one), auc(ia, na, one), auc(ib, nb, one)
    out = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        ds = []
        for _ in range(n):
            w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[day_idx].astype(float)
            ds.append(auc(ia, na, w) - auc(ib, nb, w))
        out[seed] = np.percentile(ds, [2.5, 97.5])
    return point, out


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import FLASH_SRC, L, PPV, pp_backtest
    from scripts.s133_d45 import shadow
    assert PPV == "v5" and FLASH_SRC == "iem", "PP v5.3 expected"
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, REG, CWA = S.ml_grids(), S.regions(), S.offices()
    T3 = cleaned_truth(dates, T)
    R3 = srows(ML, dates, T3, REG)
    z = np.load(C.PROCESSED / "s157_preds.npz")
    assert (R3["v"] == z["v"]).all() and (R3["cell"] == z["cell"]).all() and (R3["d"] == z["d"]).all()
    ny = int(R3["y"].sum())
    log(f"Section 159: clean impact truth: impact rows {ny:,} (pre-registered check 95,546)")
    if ny != 95546:
        log("STOP: truth check failed (pre-registered)")
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    if PRED.exists():
        zz = np.load(PRED)
        P0, P0n = zz["P0"], zz["P0n"]
        log("  P0 / P0n loaded from s159_preds.npz")
    else:
        OC3, cw = office_counts(dates, T3, CWA)
        ids = sorted(set(CWA[S.LAND].tolist()) - {""})
        cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
        west_off = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > 0.5 if ((cwf == i) & land).any() else False
                             for i in range(len(ids))])
        P0, co = fit_arm(R3, OC3, cw, west_off, None, False)
        log("  P0 fitted; Day 1-3 mean coef (logit p, urban, d30, office): " +
            "; ".join(f"D{d} " + " ".join(f"{c:+.2f}" for c in co[d][:4]) for d in (1, 2, 3)))
        P0n = fit_no_office(R3)
        np.savez_compressed(PRED, P0=P0, P0n=P0n)

    # ---- lower-chain rule: P0 vs C0 through the live chain vs PP v5.3
    Rk = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    GC, GP = to_grids(Rk, z["C0"], ML), to_grids(Rk, P0, ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP and k in GC and k in GP]
    AI, SV = aifs_grids(keys), sev_grids()
    A = {"C0": [], "P0": []}
    for k in keys:
        pp = np.asarray(PP[k[0]])
        for a, G in (("C0", GC), ("P0", GP)):
            A[a].append(counts(shadow(G[k], ML[k], AI.get(k), SV.get(k), k[1], model), pp, L))
    A = {a: np.array(v, float) for a, v in A.items()}
    kd = np.array([k[1] for k in keys])
    mon = np.array([(k[0] // 100) % 100 for k in keys])
    cool = np.isin(mon, (10, 11, 12, 1, 2, 3, 4, 5))
    log(f"\n=== Live chain on C0 vs P0, {len(keys)} grids: CSI MRGL+ / SLGT+ / MDT+ / HIGH | cells SLGT+ MDT+ HIGH | false MDT+ | false HIGH ===")
    for sn, sm in (("full", np.ones(len(keys), bool)), ("cool", cool), ("warm", ~cool)):
        for d in (1, 2, 3):
            m = sm & (kd == d)
            for a in A:
                s = A[a][m].sum(0)
                log(f"  {sn:4s} D{d} {a}: {csi(s, 0):.3f} / {csi(s, 1):.3f} / {csi(s, 2):.3f} / {csi(s, 3):.3f} | "
                    f"{int(s[4]):6d} {int(s[7]):5d} {int(s[10]):4d} | {int(s[12]):5d} | {int(s[13]):4d}")
    ok = True
    log("\n=== Lower-chain rule: CSI(P0) - CSI(C0), bootstrap CI (seeds 159, 2) ===")
    for d in (1, 2, 3):
        m = kd == d
        b = boot(A["P0"][m], A["C0"][m], seeds=SEEDS)
        for j, nm in ((0, "MRGL+"), (1, "SLGT+"), (2, "MDT+"), (3, "HIGH")):
            dd = csi(A["P0"][m].sum(0), j) - csi(A["C0"][m].sum(0), j)
            ci = " ".join(f"s{s} {b[s][0][j]:+.3f}..{b[s][1][j]:+.3f}" for s in SEEDS)
            log(f"  D{d} {nm:5s} {dd:+.3f}  {ci}{'' if j < 2 else '  (reported)'}")
            if j < 2:
                ok &= all(b[s][0][j] >= -0.01 for s in SEEDS)
    log(f"=> lower-chain rule: {'PASS - the clean-truth fit becomes the rebuild lower chain (deployed with phase 4)' if ok else 'FAIL - recorded; keep the deployed fit'}")

    # ---- office question on FFW significant tags
    F = np.load(C.PROCESSED / "ffw_truth.npz")
    fi = {int(v): i for i, v in enumerate(F["dates"])}
    st = np.ones((3, 3), bool)
    sigc = {}
    log("\n=== Office factor vs FFW significant tags (AUC of the calibrated value, P0 vs P0n) ===")
    res = []
    for d in (1, 2, 3):
        m = (R3["d"] == d) & np.isfinite(P0) & np.isfinite(P0n)
        vs = R3["v"][m]
        y = np.zeros(m.sum())
        for v in np.unique(vs):
            if v not in sigc:
                g = ndi.binary_dilation(F["sig"][fi[v]].astype(bool), st) & L if v in fi else np.zeros_like(L)
                sigc[v] = g.ravel()
            sel = vs == v
            y[sel] = sigc[v][R3["cell"][m][sel]]
        days, didx = np.unique(vs, return_inverse=True)
        (dd, a1, a0), b = auc_boot(P0[m].astype(np.float64), P0n[m].astype(np.float64), y, didx, len(days))
        pos = all(b[s][0] > 0 for s in SEEDS)
        neg = all(b[s][1] < 0 for s in SEEDS)
        res.append(1 if pos else -1 if neg else 0)
        log(f"  D{d}: {int(y.sum()):,} sig-near rows of {len(y):,}; AUC with office {a1:.4f}, without {a0:.4f}, diff {dd:+.4f}; "
            + " ".join(f"s{s} {b[s][0]:+.4f}..{b[s][1]:+.4f}" for s in SEEDS))
    v = "REAL SKILL" if sum(r == 1 for r in res) >= 2 else "NEGATIVE" if sum(r == -1 for r in res) >= 2 else "NOT SHOWN"
    log(f"=> office factor on FFW significant tags: {v}")
    log("   caveat: sig tags come from the same offices' warnings (independent of LSR report density, not of warning habits)")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
