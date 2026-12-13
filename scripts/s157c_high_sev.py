"""Section 157c: impact-scale HIGH needs Model B severity (VALIDATION.md 157c; pre-registered before any number).
    python -m scripts.s157c_high_sev   -> output/s157c_high_sev.txt
Deployed chain (C0 from data/processed/s157_preds.npz, = deployed Candidate C) -> S1 (cell) / S2 (cluster) HIGH step.
"""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids

OUTF = C.OUTPUT / "s157c_high_sev.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def high_step(f, sev, tau, mode):
    """Cells >= .70 keep HIGH only with severity >= tau (S1 per cell; S2 per 8-connected cluster), else min(f, .69)."""
    hi = np.nan_to_num(f, nan=0.0) >= 0.70
    if not hi.any():
        return f
    ok = np.nan_to_num(sev, nan=0.0) >= tau if sev is not None else np.zeros_like(hi)
    keep = hi & ok
    if mode == "S2":
        lab, n = ndi.label(hi, structure=np.ones((3, 3)))
        keep = np.isin(lab, np.unique(lab[hi & ok])) & hi
    return np.where(hi & ~keep, np.minimum(f, 0.69), f)


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import TAU, sev_grids
    from scripts.s124_pp import FLASH_SRC, L, PPV, pp_backtest
    from scripts.s133_d45 import shadow
    assert PPV == "v5" and FLASH_SRC == "iem"
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    R = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    GC = to_grids(R, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP and k in GC]
    AI, SV = aifs_grids(keys), sev_grids()
    A = {a: {} for a in ("C0", "S1", "S2")}
    same = True
    for k in keys:
        f0 = shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model)
        pp = np.asarray(PP[k[0]])
        for a in A:
            f = f0 if a == "C0" else high_step(f0, SV.get(k), TAU[k[1]], a)
            f = np.nan_to_num(f, nan=0.0)
            if a != "C0":
                g0 = np.nan_to_num(f0, nan=0.0)
                same &= bool(np.array_equal((f >= .40) & L, (g0 >= .40) & L) and np.array_equal((f >= .15) & L, (g0 >= .15) & L))
            fm, om = (f >= 0.70) & L, (pp >= 4) & L
            A[a][k] = [(fm & om).sum(), fm.sum(), om.sum(), (fm & (pp < 3)).sum(), fm.any()]
    csi = lambda s: s[0] / max(s[1] + s[2] - s[0], 1)
    mon = lambda k: (k[0] // 100) % 100
    log(f"Section 157c: {len(keys)} Days 1-3 grids; MDT+ / SLGT+ unchanged in S1 / S2: {same}")
    tab = {}
    for sn, fsel in (("full", lambda k: True), ("cool (Oct-May)", lambda k: mon(k) in COOL), ("warm (Jun-Sep)", lambda k: mon(k) not in COOL)):
        log(f"\n=== {sn} ===  HIGH hits / forecast cells / PP HIGH cells, false HIGH (PP < MDT), HIGH days, CSI")
        for d in (1, 2, 3):
            K = [k for k in keys if k[1] == d and fsel(k)]
            parts = []
            for a in A:
                s = np.array([A[a][k] for k in K], float).sum(0)
                tab[(sn, a, d)] = s
                parts.append(f"{a} {int(s[0])}/{int(s[1])}/{int(s[2])} fH {int(s[3])} Hd {int(s[4])} CSI {csi(s):.3f}")
            log(f"  Day {d} ({len(K)} d): " + " | ".join(parts))
    log("\n=== Pre-registered rule ===")
    passed, sc = [], {}
    c0f = sum(tab[("full", "C0", d)][3] for d in (1, 2, 3))
    c0c = sum(tab[("cool (Oct-May)", "C0", d)][3] for d in (1, 2, 3))
    c0s = sum(csi(tab[("full", "C0", d)]) for d in (1, 2, 3))
    for a in ("S1", "S2"):
        fh = sum(tab[("full", a, d)][3] for d in (1, 2, 3))
        cf = sum(tab[("cool (Oct-May)", a, d)][3] for d in (1, 2, 3))
        sc[a] = sum(csi(tab[("full", a, d)]) for d in (1, 2, 3))
        r = [same, fh <= 0.7 * c0f, sc[a] >= c0s, cf <= c0c]
        for d in (1, 2, 3):
            K = [k for k in keys if k[1] == d]
            vd = np.array([k[0] for k in K]); days = np.unique(vd); idx = [np.where(vd == u)[0] for u in days]
            X, Y = np.array([A[a][k] for k in K], float), np.array([A["C0"][k] for k in K], float)
            for seed in (150, 2):
                rng = np.random.default_rng(seed)
                bs = [csi(X[s_].sum(0)) - csi(Y[s_].sum(0)) for s_ in
                      (np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))]) for _ in range(1000))]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                log(f"  {a} Day {d} HIGH CSI diff {csi(X.sum(0)) - csi(Y.sum(0)):+.3f}, seed {seed} CI {lo:+.3f}..{hi:+.3f}")
        log(f"  {a}: (1) {'pass' if r[0] else 'FAIL'}; (2) false HIGH {int(fh)} vs {int(c0f)} {'pass' if r[1] else 'FAIL'}; "
            f"(3) summed HIGH CSI {sc[a]:.3f} vs {c0s:.3f} {'pass' if r[2] else 'FAIL'}; (4) cool false HIGH {int(cf)} vs {int(c0c)} "
            f"{'pass' if r[3] else 'FAIL'}")
        if all(r):
            passed.append(a)
    if not passed:
        log("=> NONE PASS: recorded, no live change")
    else:
        best = max(sc[a] for a in passed)
        log(f"=> PASS: {passed}; selected {'S2' if 'S2' in passed and sc['S2'] >= best - 0.005 else 'S1'}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
