"""Section 150: Stage-1 nudger (N2_phys_cap, the forecaster's local experiment) through the deployed impact chain vs PP v5.1
(VALIDATION.md 150). Reads the experiment's out-of-fold live-chain predictions (no refit) from NUDGER_DIR
(default ~/.gemini/antigravity/brain/747686dc-b95e-48a7-9843-f6b05c7c7ad8/scratch/cache).
    python -m scripts.s150_nudger   -> output/s150_nudger.txt
"""
import json
import os
import pathlib

import numpy as np

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import office_counts, rows as srows, to_grids
from scripts.s148_office_factor import candidate_c

NDIR = pathlib.Path(os.environ.get("NUDGER_DIR", pathlib.Path.home() / ".gemini/antigravity/brain/"
                                   "747686dc-b95e-48a7-9843-f6b05c7c7ad8/scratch/cache"))
OUTF = C.OUTPUT / "s150_nudger.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def grids(arr, meta):
    """Days 1-3 first-guess grids from per-row live-chain probabilities (same assembly as S.ml_grids)."""
    from scripts.early_detect_smallarea import small_rule
    day, valid, iy, ix = meta["day"], meta["valid"], meta["iy"], meta["ix"]
    m = np.isfinite(arr) & (valid >= S.START) & (valid <= S.END)
    idx = np.where(m)[0]
    idx = idx[np.lexsort((day[idx], valid[idx]))]
    keys = valid[idx] * 10 + day[idx]
    out = {}
    for g in np.split(idx, np.flatnonzero(np.diff(keys)) + 1):
        a = np.full((grid.NY, grid.NX), np.nan, np.float32)
        a[iy[g], ix[g]] = arr[g].astype(np.float32)
        fin = np.isfinite(a)
        out[(int(valid[g[0]]), int(day[g[0]]))] = np.where(fin, small_rule(np.where(fin, a, 0.0)), np.nan).astype(np.float32)
    return out


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import HIGH_SEV, L, pp_backtest
    from scripts.s133_d45 import shadow
    assert HIGH_SEV == 0.15
    meta = {k: np.load(NDIR / "meta_d13.npz")[k] for k in ("day", "valid", "iy", "ix")}
    l0, lp, l1 = (np.load(NDIR / "ckpts" / f) for f in ("live_s0.npz", "live_s0_phys.npz", "live_s1_3seed.npz"))
    PC = {"PC_s0": lp["N2_phys_cap"], "PC_s1": l1["PC_s1"], "PC_s2": l1["PC_s2"]}
    PC["PC_avg3"] = (PC["PC_s0"] + PC["PC_s1"] + PC["PC_s2"]) / 3.0
    ML = S.ml_grids()
    b0 = grids(l0["B0"], meta)
    mx = max(float(np.nanmax(np.abs(b0[k] - ML[k]))) for k in b0)
    log(f"Section 150: nudger through the deployed chain vs PP v5.1. Reproduction: nudger-run B0 seed 0 vs S.ml_grids Days 1-3 "
        f"({len(b0)} grids) max |diff| {mx:.2e}; key sets equal {set(b0) == {k for k in ML if k[1] <= 3}}")
    if not (mx < 1e-6 and set(b0) == {k for k in ML if k[1] <= 3}):
        log("STOP: reproduction check failed (pre-registered)")
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    ARMS = ["B0"] + list(PC)
    MLs = {"B0": ML}
    for nm, arr in PC.items():
        g = grids(arr, meta)
        MLs[nm] = {**{k: v for k, v in ML.items() if k[1] > 3}, **g}
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    REG, CWA = S.regions(), S.offices()
    OC, cw = office_counts(dates, T, CWA)
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    west_off = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > 0.5 if ((cwf == i) & land).any() else False
                         for i in range(len(ids))])
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    A = {}
    for nm in ARMS:
        R = srows(MLs[nm], dates, T, REG)
        GC = to_grids(R, candidate_c(R, OC, cw, "MIN30", west_off), MLs[nm])
        A[nm] = {}
        for k in keys:
            if k not in GC:
                continue
            f = np.nan_to_num(shadow(GC[k], MLs[nm][k], AI.get(k), SV.get(k), k[1], model), nan=0.0)
            pp = np.asarray(PP[k[0]])
            row = []
            for thr, lv in ((0.15, 2), (0.40, 3)):
                fm, om = (f >= thr) & L, (pp >= lv) & L
                row += [(fm & om).sum(), fm.sum(), om.sum()]
            row.append(((f >= 0.40) & L & (pp < 2)).sum())
            A[nm][k] = row
        log(f"  scored {nm}")
    common = sorted(set.intersection(*(set(A[nm]) for nm in ARMS)))
    csi = lambda s, j: s[j] / max(s[j + 1] + s[j + 2] - s[j], 1)
    mon = lambda k: (k[0] // 100) % 100
    subsets = {"full": lambda k: True, "cool (Oct-May)": lambda k: mon(k) in COOL, "Dec-Feb": lambda k: mon(k) in (12, 1, 2),
               "warm (Jun-Sep)": lambda k: mon(k) not in COOL, "held Jul-Sep 2026": lambda k: k[0] >= 20260701}
    tab = {}
    for sn, f in subsets.items():
        log(f"\n=== {sn} ===")
        for d in (1, 2, 3):
            K = [k for k in common if k[1] == d and f(k)]
            parts = []
            for nm in ARMS:
                s = np.array([A[nm][k] for k in K], float).sum(0)
                tab[(sn, nm, d)] = s
                parts.append(f"{nm} {csi(s, 0):.3f}/{csi(s, 3):.3f} (MDT {int(s[4])}, false {int(s[6])})")
            log(f"  Day {d} ({len(K)} d) SLGT+/MDT+: " + " | ".join(parts) + f" | PP MDT+ {int(s[5])}")
    log("\n=== Pre-registered rule (PC_avg3 vs B0) ===")
    t = lambda sn, nm, d, j: csi(tab[(sn, nm, d)], j)
    c1 = all(t("full", "PC_avg3", d, 0) >= t("full", "B0", d, 0) - 0.005 and t("full", "PC_avg3", d, 3) >= t("full", "B0", d, 3) - 0.01
             for d in (1, 2, 3))
    cs = "cool (Oct-May)"
    c2 = (all(t(cs, "PC_avg3", d, 0) >= t(cs, "B0", d, 0) - 0.005 for d in (1, 2, 3))
          and sum(t(cs, "PC_avg3", d, 3) for d in (1, 2, 3)) >= sum(t(cs, "B0", d, 3) for d in (1, 2, 3)))
    gain = {nm: sum(t("full", nm, d, j) - t("full", "B0", d, j) for d in (1, 2, 3) for j in (0, 3)) for nm in PC}
    c3 = gain["PC_avg3"] >= 0.01
    c4 = all(gain[s] > 0 for s in ("PC_s0", "PC_s1", "PC_s2"))
    log(f"  (1) full-sample per-day floors {'pass' if c1 else 'FAIL'}; (2) cool season {'pass' if c2 else 'FAIL'}; "
        f"(3) summed gain {gain['PC_avg3']:+.3f} (>= +.010) {'pass' if c3 else 'FAIL'}; "
        f"(4) seeds {({k: round(v, 3) for k, v in gain.items()})} {'pass' if c4 else 'FAIL'}")
    ok = True
    for d in (1, 2, 3):
        K = [k for k in common if k[1] == d]
        vday = np.array([k[0] for k in K])
        days = np.unique(vday)
        idx = [np.where(vday == u)[0] for u in days]
        X = np.array([A["PC_avg3"][k] for k in K], float)
        Y = np.array([A["B0"][k] for k in K], float)
        for j, nmj in ((0, "SLGT+"), (3, "MDT+")):
            for seed in (150, 2):
                rng = np.random.default_rng(seed)
                bs = []
                for _ in range(1000):
                    sel = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                    bs.append(csi(X[sel].sum(0), j) - csi(Y[sel].sum(0), j))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                ok &= lo >= -0.01
                log(f"  Day {d} {nmj} PC_avg3 - B0 {csi(X.sum(0), j) - csi(Y.sum(0), j):+.3f}, seed {seed} CI {lo:+.3f}..{hi:+.3f}")
    log(f"  (5) bootstrap {'pass' if ok else 'FAIL'}")
    log(f"=> {'PASS: next step is the final fit and the 12/06 replay for forecaster review' if all((c1, c2, c3, c4, ok)) else 'FAIL: recorded, no live work'}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
