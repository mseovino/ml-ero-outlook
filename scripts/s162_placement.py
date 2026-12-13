"""Section 162 (descriptive): where do the live impact-scale MDT / HIGH areas go wrong? (VALIDATION.md 162)
    python -m scripts.s162_placement   -> output/s162_placement.txt
Each 8-connected area >= .40 (MDT+) and >= .70 (HIGH) of the live chain, Days 1-3, 2025-07-02 .. 2026-09-30, is
"verified" if PP >= MDT (resp. MDT for HIGH areas: PP >= MDT; plus PP HIGH reported) within 2 cells, "wrong" if PP <= SLGT
there. Attributes compared: region, season, size, raw coverage peak, calibrated peak, office-driven (not >= .40 without
the office factor, 158 L1 chain), AI peak 6-h / FFG, CAPE.
"""
import json
from collections import Counter

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s158_layer_audit import SW_ALL, chain

OUTF = C.OUTPUT / "s162_placement.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import TAU, sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML, REG = S.ml_grids(), S.regions()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    Rk = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    GC = to_grids(Rk, z["C0"], ML)
    G1 = to_grids(Rk, np.load(C.PROCESSED / "s158_preds.npz")["L1"], ML)
    RG, CG = to_grids(Rk, z["r"].astype(np.float32), ML), to_grids(Rk, z["cape"].astype(np.float32), ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC and k in G1)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    rows = []
    for k in keys:
        v, d = k
        f = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model), nan=0.0)
        fo = np.nan_to_num(chain(G1[k], ML[k], AI.get(k), SV.get(k), d, model, SW_ALL, TAU), nan=0.0)
        pp, raw, cal = np.asarray(PP[v]), np.nan_to_num(ML[k]), np.nan_to_num(GC[k])
        r, cape = np.nan_to_num(RG.get(k, np.zeros_like(f))), np.nan_to_num(CG.get(k, np.zeros_like(f)))
        for lvl, thr in (("MDT", 0.40), ("HIGH", 0.70)):
            lab, n = ndi.label((f >= thr) & L, K3)
            for j in range(1, n + 1):
                m = lab == j
                near = ndi.binary_dilation(m, K3, iterations=2) & L
                regs = Counter(REG[m].tolist()).most_common(1)[0][0] or "?"
                rows.append(dict(lvl=lvl, d=d, v=v, cool=(v // 100 % 100) in COOL, reg=regs, n=int(m.sum()),
                                 ppmax=int(pp[near].max()), raw=float(raw[m].max()), cal=float(cal[m].max()),
                                 office=not bool((fo[m] >= thr).any()), r=float(r[m].max()), cape=float(cape[m].max())))
    log(f"Section 162 (descriptive): {len(keys)} Days 1-3 grids; {sum(r['lvl'] == 'MDT' for r in rows)} MDT+ areas, "
        f"{sum(r['lvl'] == 'HIGH' for r in rows)} HIGH areas")
    for lvl in ("MDT", "HIGH"):
        R = [r for r in rows if r["lvl"] == lvl]
        ok = lambda r: r["ppmax"] >= (4 if lvl == "HIGH" else 3)
        wrong = lambda r: r["ppmax"] <= 2
        log(f"\n=== {lvl} areas: verified (PP {'HIGH' if lvl == 'HIGH' else '>= MDT'} near) / PP MDT only (HIGH areas) / wrong (PP <= SLGT near) ===")
        for d in (1, 2, 3):
            Rd = [r for r in R if r["d"] == d]
            mid = sum(1 for r in Rd if r["ppmax"] == 3) if lvl == "HIGH" else 0
            log(f"  Day {d}: {len(Rd)} areas; verified {sum(map(ok, Rd))}, " + (f"MDT only {mid}, " if lvl == "HIGH" else "")
                + f"wrong {sum(map(wrong, Rd))}")
        def summ(S_, nm):
            if not S_:
                log(f"    {nm}: none")
                return
            a = lambda key: np.median([r[key] for r in S_])
            log(f"    {nm:9s} n {len(S_):4d} | cool {np.mean([r['cool'] for r in S_]):4.0%} | office-driven {np.mean([r['office'] for r in S_]):4.0%} "
                f"| median size {a('n'):4.0f} | raw peak {a('raw'):.2f} | cal peak {a('cal'):.2f} | AI pk6/FFG {a('r'):.2f} | CAPE {a('cape'):5.0f}")
        log("  Attributes (median), all leads:")
        summ([r for r in R if ok(r)], "verified")
        summ([r for r in R if wrong(r)], "wrong")
        log("  Wrong-area share by region x season (wrong / all):")
        cells = Counter((r["reg"], "cool" if r["cool"] else "warm") for r in R)
        bad = Counter((r["reg"], "cool" if r["cool"] else "warm") for r in R if wrong(r))
        for (rg, sn), nall in sorted(cells.items(), key=lambda x: -x[1]):
            if nall >= 5:
                log(f"    {rg:8s} {sn}: {bad[(rg, sn)]:3d} / {nall:3d} ({bad[(rg, sn)] / nall:.0%})")
        log("  Office-driven areas: " + ", ".join(f"{nm} {sum(1 for r in S_ if r['office'])}/{len(S_)}" for nm, S_ in
                                                    (("verified", [r for r in R if ok(r)]), ("wrong", [r for r in R if wrong(r)]))))
        for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 99)):
            S_ = [r for r in R if lo <= r["r"] < hi]
            if S_:
                log(f"  AI peak 6-h/FFG {lo:.1f}-{hi:.1f}: {len(S_):4d} areas, wrong {np.mean([wrong(r) for r in S_]):.0%}, "
                    f"verified {np.mean([ok(r) for r in S_]):.0%}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
