"""Section 144: low-rate maps with vs without, through the live chain, vs PP v5 (VALIDATION.md 144).
    python -m scripts.s144_lowrate_v5   -> output/s144_lowrate_v5.txt
"""
import json
import os
from collections import Counter

import numpy as np

from ero import config as C, grid

SRC = C.PROCESSED / "early_detect_preds_s71_D2b.npz"
NOMAP = C.PROCESSED / "research" / "early_detect_preds_s144_nomap.npz"
OUTF = C.OUTPUT / "s144_lowrate_v5.txt"
LV = np.array([0.05, 0.15, 0.40])
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def build_nomap():
    z = np.load(SRC)
    o = np.load(C.PROCESSED / "hfa_u_oof.npz")["p_v20"]
    p = z["p_v20"].astype(float)
    m = (z["day"] <= 3) & np.isfinite(p) & np.isfinite(o)
    low = m & (p < o - 1e-6)
    cap = low & np.isclose(p, 0.39, atol=5e-4) & (o >= 0.40)             # the D2b low-instability cap stays
    q = np.where(low & ~cap, o, p)
    NOMAP.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NOMAP, **{k: z[k] for k in z.files if k != "p_v20"}, p_v20=q)
    return int(low.sum()), int(cap.sum())


def cat(g):
    return np.searchsorted(LV, np.nan_to_num(g, nan=0.0), side="right")


def main():
    nlow, ncap = build_nomap()
    from scripts import s114_scorecard as S
    from scripts.impact_overlay import calibrate
    from scripts.s115_overlay import init_map
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    MLm = {k: a for k, a in S.ml_grids().items() if k[1] <= 3}
    os.environ["S114_D13_PREDS"] = str(NOMAP.relative_to(C.PROCESSED)) if NOMAP.is_relative_to(C.PROCESSED) else str(NOMAP)
    MLn = {k: a for k, a in S.ml_grids().items() if k[1] <= 3}
    del os.environ["S114_D13_PREDS"]
    PP = pp_backtest(sorted({k[0] for k in MLm if 20250702 <= k[0] <= 20260930}))
    keys = sorted(k for k in MLm if k[0] in PP and k in MLn)
    AI, SV, IM = aifs_grids(keys), sev_grids(), init_map()
    dry = {}
    west = grid.LON2D <= -104
    log(f"Section 144: low-rate maps vs PP v5. Map-lowered rows restored {nlow - ncap} (D2b .39 cap kept on {ncap}).")
    regs = {"West cool": (west, True), "West warm": (west, False), "East cool": (~west, True), "East warm": (~west, False)}
    for d in (1, 2, 3):
        K = [k for k in keys if k[1] == d]
        A = {"MAP": [], "NOMAP": []}
        tally = Counter()
        hurt_days = Counter()
        for k in K:
            v = k[0]
            init = IM.get(k)
            if init not in dry:
                f = C.PROCESSED / "dryness" / f"{init}.npz"
                dry[init] = np.load(f)["d30"] if f.exists() else np.zeros((grid.NY, grid.NX))
            cool = (v // 100 % 100) in COOL
            fins = {}
            for nm, ML in (("MAP", MLm), ("NOMAP", MLn)):
                cal = calibrate(ML[k], d, v, dry[init], model)
                fins[nm] = shadow(cal, ML[k], AI.get(k), SV.get(k), d, model)
                row = []
                for rn, (rm, rc) in regs.items():
                    on = L & rm if rc == cool else np.zeros_like(L)
                    for t, thr in ((1, 0.05), (2, 0.15), (3, 0.40)):
                        f, o = (np.nan_to_num(fins[nm], nan=0.0) >= thr) & on, (PP[v] >= t) & on
                        row += [(f & o).sum(), f.sum(), o.sum()]
                A[nm].append(row)
            cm, cn = cat(fins["MAP"]), cat(fins["NOMAP"])
            diff = (cm != cn) & L
            if diff.any():
                pv = PP[v]
                for rn, (rm, rc) in regs.items():
                    if rc != cool:
                        continue
                    dd = diff & rm
                    help_ = dd & (pv <= np.minimum(cm, cn))
                    hurt = dd & (pv >= np.maximum(cm, cn))
                    tally[(rn, "help")] += int(help_.sum())
                    tally[(rn, "hurt")] += int(hurt.sum())
                    tally[(rn, "between")] += int((dd & ~help_ & ~hurt).sum())
                    tally[(rn, "lowered")] += int((dd & (cm < cn)).sum())
                    if hurt.any():
                        hurt_days[(v, rn)] += int(hurt.sum())
        A = {nm: np.array(a, float) for nm, a in A.items()}
        vday = np.array([k[0] for k in K])
        days = np.unique(vday)
        idx = [np.where(vday == u)[0] for u in days]
        log(f"\n================ Day {d} ({len(K)} grids) ================")
        log("  region      | CSI MRGL+ / SLGT+ / MDT+: MAP -> NOMAP | SLGT+ NOMAP-MAP CI (seed 127; seed 2) | verdict")
        csi = lambda a, j: a[..., j] / np.maximum(a[..., j + 1] + a[..., j + 2] - a[..., j], 1)
        for r, rn in enumerate(regs):
            b = 9 * r
            M, N = A["MAP"][:, b:b + 9], A["NOMAP"][:, b:b + 9]
            sm, sn = M.sum(0), N.sum(0)
            if sm[5] == 0 and sm[4] == 0:
                continue
            cis = []
            for seed in (127, 2):
                rng = np.random.default_rng(seed)
                bs = []
                for _ in range(1000):
                    j = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                    bs.append(csi(N[j].sum(0), 3) - csi(M[j].sum(0), 3))
                cis.append(np.percentile(bs, [2.5, 97.5]))
            harm = all(c[0] > 0 for c in cis) and csi(sn, 0) >= csi(sm, 0) - 0.005 and csi(sn, 6) >= csi(sm, 6) - 0.005
            helpful = all(c[1] < 0 for c in cis)
            verdict = "HARMFUL (map off?)" if harm else "helpful" if helpful else "neutral"
            log(f"  {rn:11s} | {csi(sm, 0):.3f}->{csi(sn, 0):.3f}  {csi(sm, 3):.3f}->{csi(sn, 3):.3f}  {csi(sm, 6):.3f}->{csi(sn, 6):.3f}"
                f" | [{cis[0][0]:+.3f},{cis[0][1]:+.3f}]; [{cis[1][0]:+.3f},{cis[1][1]:+.3f}] | {verdict}"
                f"  (SLGT+ area MAP {int(sm[4])} / NOMAP {int(sn[4])} / PP {int(sm[5])})")
        log("  help / hurt tally (cell-days where the final category differs):")
        for rn in regs:
            h, u, bt = tally[(rn, "help")], tally[(rn, "hurt")], tally[(rn, "between")]
            if h + u + bt:
                log(f"    {rn:11s}: map helped {h}, map hurt {u}, in between {bt} (map lowered the category on {tally[(rn, 'lowered')]})")
        top = sorted(hurt_days.items(), key=lambda x: -x[1])[:8]
        log("  days with the most map-hurt cells: " + ", ".join(f"{v} {rn} {n}" for (v, rn), n in top))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
