"""Section 141: Days 2-3 HIGH when the pre-cap value (>= .70) and the GEFS extremeness flag agree (VALIDATION.md 141).
    python -m scripts.s141_d23_high   -> output/s141_d23_high.txt
"""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import impact_overlay as IO
from scripts.s137_highsep import VARS, K3, L, pct, qgrid
from scripts.s140_highposs import PARAMS, _inputs, score

lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def high_area(pre, m, mx, d, v, P):
    """Cells where HIGH is issued (bool grid) and the region scores [(score, flagged)]."""
    p = P["days"][str(d)]
    cand = (np.nan_to_num(pre) >= 0.70) & L
    out, regs = np.zeros_like(L), []
    if not cand.any():
        return out, regs
    m, mx = np.nan_to_num(m), np.nan_to_num(mx)
    q998, q99, r998 = qgrid(d, VARS[0], v, 0.998), qgrid(d, VARS[0], v, 0.99), qgrid(d, VARS[1], v, 0.998)
    clim = np.isfinite(q998) & np.isfinite(q99) & np.isfinite(r998)
    hot = (pct(m, d, VARS[0], v) >= 0.90) & clim
    lab, n = ndi.label(ndi.binary_dilation(cand, K3, iterations=4) & L)
    for j in range(1, n + 1):
        reg = lab == j
        a = reg & hot
        if not a.any():
            regs.append((0.0, False))
            continue
        ext = a & (m > np.maximum(q99, 0.01))
        x = [max(float(np.max((m / np.maximum(q998, 0.01))[a])), 1e-3), float(ext.sum()),
             max(float(np.max((mx / np.maximum(r998, 1e-3))[a])), 1e-3)]
        s = score(x, p)
        f = s >= p["threshold"]
        regs.append((s, bool(f)))
        if f:
            out |= cand & reg
    gl, gn = ndi.label(out, np.ones((3, 3)))
    for j in range(1, gn + 1):
        if (gl == j).sum() < 3:
            out[gl == j] = False
    return out, regs


def main():
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import rows as srows, to_grids
    from scripts.s124_pp import pp_backtest
    P = json.loads(PARAMS.read_text())
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, REG = S.ml_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    GC = to_grids(R, np.load(C.PROCESSED / "s115_C.npz")["p"], ML)
    PP = pp_backtest(sorted({k[0] for k in GC if 20250702 <= k[0] <= 20260930}))
    log("Section 141: Days 2-3 HIGH = pre-cap value >= .70 AND the frozen GEFS extremeness flag; backtest 2025-07-02.."
        "2026-09-30 vs PP v5.")
    crit3 = {2: 0.30, 3: 0.20}
    for d in (2, 3):
        t, _ = IO.day_rules(model, d)
        nh = caught = iss = iss_h = iss_m = cand_days = 0
        hits, miss, rows = [], [], []
        for v, c in sorted(PP.items()):
            hi = (c >= 4).any()
            nh += hi
            k, x = (v, d), _inputs(v, d)
            if k not in GC or x is None:
                if hi:
                    miss.append(f"{v}(no input)")
                continue
            pre = np.fmax(np.nan_to_num(ML[k], nan=0.0), np.nan_to_num(IO.mdt_remap(GC[k], t), nan=0.0))
            cand_days += bool(((pre >= 0.70) & L).any())
            h, regs = high_area(pre, x[0], x[1], d, v, P)
            near = ndi.binary_dilation(h, K3, iterations=2) & L
            if h.any():
                iss += 1
                ph, pm = bool((near & (c >= 4)).any()), bool((near & (c >= 3)).any())
                iss_h += ph
                iss_m += pm
                rows.append(f"{v}: {int(h.sum())} cells; PP max near {int(c[near].max())}; scores " +
                            ",".join(f"{s:.2f}" for s, f in regs if f))
            if hi:
                if h.any() and (near & (c >= 4)).any():
                    caught += 1
                    hits.append(v)
                else:
                    why = "no pre-cap .70" if not ((pre >= 0.70) & L).any() else ("not flagged" if not h.any() else "elsewhere")
                    miss.append(f"{v}({why})")
        r1, r2, r3 = iss_h / max(iss, 1), iss_m / max(iss, 1), caught / max(nh, 1)
        log(f"\n=== Day {d}: {len(PP)} days; {nh} PP HIGH days; days with pre-cap >= .70: {cand_days}; HIGH issued on {iss} days ===")
        log(f"  (1) issuances with PP HIGH near: {iss_h}/{iss} = {r1:.0%} [>= 50%]")
        log(f"  (2) issuances with PP MDT+ near: {iss_m}/{iss} = {r2:.0%} [>= 90%]")
        log(f"  (3) PP HIGH days caught: {caught}/{nh} = {r3:.0%} [>= {crit3[d]:.0%}]")
        log("  issuances:")
        for r in rows:
            log("    " + r)
        log("  caught: " + " ".join(map(str, hits)))
        log("  missed: " + " ".join(miss))
        ok = iss > 0 and r1 >= 0.5 and r2 >= 0.9 and r3 >= crit3[d]
        log(f"  => Day {d} {'PASS' if ok else 'FAIL'}")
    (C.OUTPUT / "s141_d23_high.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
