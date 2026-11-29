"""VALIDATION.md section 115i: Model B severity override (sev >= tau and raw >= .40 -> shadow >= .40), Days 1-3.
    python -m scripts.s115i_sev   -> output/s115i_sev.txt
"""
import datetime as dt
import json

import numpy as np

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows, to_grids
from scripts.s115c_rules import verdict_c
from scripts.s115d_fix import at_rows
from scripts.s115g_rules import aifs_grids, case_aifs
from scripts.impact_overlay import calibrate, rules

OUTF = C.OUTPUT / "s115j_sev.txt"
TAU = {1: 0.4050632911392405, 2: 0.4, 3: 0.13307984790874525}
L = grid.land_mask()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def sev_grids():
    z = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")
    sev, day, valid, iy, ix = z["sev"], z["day"], z["valid"], z["iy"], z["ix"]
    m = np.isin(day, (1, 2, 3)) & np.isfinite(sev) & (valid >= S.START) & (valid <= S.END)
    idx = np.where(m)[0]
    out = {}
    keys = valid[idx] * 10 + day[idx]
    order = np.argsort(keys, kind="stable")
    idx, keys = idx[order], keys[order]
    for g in np.split(idx, np.flatnonzero(np.diff(keys)) + 1):
        a = np.full((grid.NY, grid.NX), np.nan, np.float32)
        a[iy[g], ix[g]] = sev[g]
        out[(int(valid[g[0]]), int(day[g[0]]))] = a
    return out


def rule_v(c, cal, sev, day):
    """V' (115j): sev >= tau and calibration-only >= .40 -> final = max(final, calibration-only)."""
    if sev is None or day not in TAU:
        return c
    m = np.isfinite(c) & (np.nan_to_num(sev, nan=0.0) >= TAU[day]) & (np.nan_to_num(cal, nan=0.0) >= 0.40)
    return np.where(m, np.maximum(c, cal), c)


def main():
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    assert (zc["v"] == R["v"]).all() and (zc["cell"] == R["cell"]).all()
    GC = to_grids(R, zc["p"], ML)
    AI = aifs_grids(list(GC))
    SV = sev_grids()
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    log(f"Section 115j, {dt.datetime.now():%Y-%m-%d %H:%M}; severity grids {len(SV)}")
    base = {k: rules(a, model, ML[k], AI.get(k)) for k, a in GC.items()}
    V = {k: rule_v(base[k], GC[k], SV.get(k), k[1]) for k in base}
    di = {v: i for i, v in enumerate(dates)}
    nchg, hit, rd = 0, 0, set()
    for k in V:
        ch = np.isfinite(V[k]) & (V[k] != base[k])
        if ch.any() and k[0] in di:
            nchg += int(ch.sum()); hit += int(T["I"][di[k[0]]][ch].sum()); rd.add(k)
    log(f"V changes {nchg} cells on {len(rd)} valid-day x lead grids; impact frequency of changed cells {hit / max(nchg, 1):.3f}")
    # case: 11/29 Day 3 (live grids + cloud pre) -> does V restore MDT?
    try:
        import os
        D = os.path.join(os.environ["TEMP"], "collab", "h1129")
        z = np.load(os.path.join(D, "day3_modelb20.npz")); zi = np.load(os.path.join(D, "day3_impactov.npz"))
        v1 = rule_v(zi["prob"], zi["pre"], z["severity"], 3)
        box = L & (grid.LAT2D >= 32.5) & (grid.LAT2D <= 35) & (grid.LON2D >= -120) & (grid.LON2D <= -116.5)
        log(f"12/01 Day 3 (00Z 11/29): published shadow MDT cells in SoCal box {int((box & (zi['prob'] >= .40)).sum())} -> with V "
            f"{int((box & (v1 >= .40)).sum())}")
    except Exception as e:
        log(f"case check skipped: {e}")
    res = {}
    for name, G in (("v3", base), ("v3+V", V)):
        log(f"\n######## {name}")
        res[name] = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(G, W, dates, T, REG, CWA, tr, full=(tr == "I"))
            if tr == "I":
                S.lines.clear(); S.report(R_, meta, tr); lines.extend(S.lines); S.lines.clear()
                log(f"  Days 1-3 BSS {R_['Days 1-3']['bss_ML']:.4f}")
            ok, lead = verdict_c(R_)
            res[name][tr] = ok
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items()))
    okI = res["v3+V"]["I"]
    rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0") if any(res["v3+V"][tr][k] != okI[k] for k in okI if k[1].startswith(("P2", "P4")))]
    passed = all(okI.values()) and not rev
    log(f"\nVERDICT (115j): v3+V {'PASSES' if passed else 'FAILS'} 114.4 on I; reversals {rev or 'none'} "
        "(P6 / P7' unaffected: V only raises cells to MDT)")
    if passed:
        for sd in (1, 2):
            R_ = S.score(V, W, dates, T, REG, CWA, "I", full=False, seed=sd)
            ok, _ = verdict_c(R_)
            log(f"  seed {sd}: {'PASS' if all(ok.values()) else 'FAIL'} " + "; ".join(f"{a} {b}" for (a, b), v in ok.items() if not v))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
