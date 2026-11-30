"""Section 126: where the shadow loses MDT, step by step vs PP v4 (VALIDATION.md 126). Descriptive.
    python -m scripts.s126_mdt_steps   -> output/s126_mdt_steps.txt
"""
import json

import numpy as np

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows as srows, to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s115l_rules import _small, chain, guard_cap, keep_corroborated, rule_v
from scripts.s124_pp import L, pp_v4, reports, tags

OUTF = C.OUTPUT / "s126_mdt_steps.txt"
STEPS = ["S0 overlay", "S1 SLGT small", "S2 MDT small", "S3 keep_corr", "S4 floors/cap", "S5 rule V' (shadow)"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def steps(c, raw, aifs, sev, day, model, mode="K2", cool=False):
    """chain() of s115l_rules, returning every intermediate grid."""
    r = model["rules"]
    out = [c]
    c1 = _small(c, 0.15, 0.40, 0.149, r["S_n"], r["buf_km"]); out.append(c1)
    c2 = _small(c1, 0.40, 0.70, 0.399, r["D_n"], r["buf_km"]); out.append(c2)
    c2 = keep_corroborated(c2, c1, aifs, raw, mode, cool); out.append(c2)
    c3 = np.where(np.isfinite(c2) & (c2 >= r["M_t"]) & (c2 < 0.05), 0.05, c2)
    c3 = guard_cap(c3, raw)
    if aifs is not None:
        mq = np.isfinite(c3) & (np.nan_to_num(raw, nan=0.0) >= r["Q_r"]) & (np.nan_to_num(aifs, nan=0.0) >= r["Q_in"]) & (c3 < 0.15)
        c3 = np.where(mq, 0.15, c3)
    out.append(c3)
    out.append(rule_v(c3, c, sev, day))
    return out


def main():
    dates, T, _ = S.load_truth()
    ML, REG = S.ml_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = {k: a for k, a in to_grids(R, zc["p"], ML).items() if k[1] <= 3}
    AI, SV = aifs_grids(list(GC)), sev_grids()
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    TG, RP = tags(), reports()
    di = {v: i for i, v in enumerate(dates)}
    z0 = np.zeros_like(L)
    PP = {}
    for v in {k[0] for k in GC}:
        if v in TG and v in di:
            con, cat = TG[v]
            rep, s2 = RP.get(v, (z0, z0))
            PP[v] = pp_v4(T["I"][di[v]].astype(bool) & L, con, cat, rep, s2)[1]
    log("Section 126: shadow chain step by step vs PP v4 (descriptive). Backtest, rows with PP v4.")
    dmax = 0.0
    regs = sorted(np.unique(REG[L]))
    for d in (1, 2, 3):
        K = sorted(k for k in GC if k[1] == d and k[0] in PP)
        A = {t: np.zeros((len(STEPS), 3)) for t in (2, 3)}           # hits, fcst, obs
        RM = {t: np.zeros((len(STEPS), 4)) for t in (2, 3)}          # removed, removed&PP, added, added&PP
        RG = np.zeros((len(STEPS), len(regs), 3))
        for k in K:
            G = steps(GC[k], ML[k], AI.get(k), SV.get(k), d, model)
            if k[0] % 7 == 0:
                ref = chain(GC[k], ML[k], AI.get(k), SV.get(k), d, model, "K2", False)
                dmax = max(dmax, float(np.nanmax(np.abs(np.nan_to_num(ref) - np.nan_to_num(G[-1])))))
            pp = PP[k[0]]
            for t, thr in ((2, 0.15), (3, 0.40)):
                o = (pp >= t) & L
                prev = None
                for j, g in enumerate(G):
                    f = (np.nan_to_num(g, nan=0.0) >= thr) & L
                    A[t][j] += ((f & o).sum(), f.sum(), o.sum())
                    if prev is not None:
                        rm, ad = prev & ~f, f & ~prev
                        RM[t][j] += (rm.sum(), (rm & o).sum(), ad.sum(), (ad & o).sum())
                    prev = f
                    if t == 3 and d == 1:
                        for ri, r in enumerate(regs):
                            m = REG == r
                            RG[j, ri] += ((f & o & m).sum(), (f & m).sum(), (o & m).sum())
        n = len(K)
        log(f"\n-- Day {d} ({n} grids) --")
        for t, nm in ((3, "MDT+"), (2, "SLGT+")):
            log(f"  {nm}: {'step':22s} {'cells/day':>9s} {'bias':>5s} {'CSI':>6s} {'POD':>5s} {'FAR':>5s} | removed (PP share)  added (PP share)")
            for j, s in enumerate(STEPS):
                h, f, o = A[t][j]
                csi = h / max(f + o - h, 1)
                rm = RM[t][j]
                extra = "" if j == 0 else f"| {int(rm[0]):7d} ({rm[1] / max(rm[0], 1):.2f})  {int(rm[2]):7d} ({rm[3] / max(rm[2], 1):.2f})"
                log(f"        {s:22s} {f / n:9.1f} {f / max(o, 1):5.2f} {csi:6.3f} {h / max(o, 1):5.2f} {1 - h / max(f, 1):5.2f} {extra}")
        if d == 1:
            log("  Day 1 MDT+ by region: CSI / bias at S0 -> S2 -> S5 (PP MDT+ cells)")
            for ri, r in enumerate(regs):
                o = RG[0, ri, 2]
                log(f"    {str(r):12s} ({int(o):5d}): " + " -> ".join(
                    f"{RG[j, ri, 0] / max(RG[j, ri, 1] + o - RG[j, ri, 0], 1):.3f} / {RG[j, ri, 1] / max(o, 1):.2f}" for j in (0, 2, 5)))
    log(f"\ncheck: S5 vs chain() on every 7th-date grid: max |diff| {dmax:.2e}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
