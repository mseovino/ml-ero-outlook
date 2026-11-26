"""VALIDATION.md section 115e: C + S(15) + MDT rule (D10 / D20 / +K peak .50) + M(.025) + guard G' (floor capped at SLGT).
    python -m scripts.s115e_rules   -> output/s115e_rules.txt
"""
import datetime as dt
import json

import numpy as np

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows, to_grids
from scripts.s115c_rules import verdict_c
from scripts.s115d_fix import at_rows, BOT
from scripts.impact_overlay import _small, calibrate

OUTF = C.OUTPUT / "s115e_rules.txt"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def guard_cap(c, raw):
    rc = np.searchsorted(S.THR, np.nan_to_num(raw, nan=0.0), side="right")
    fc = np.searchsorted(S.THR, np.nan_to_num(c, nan=0.0), side="right")
    floor = np.minimum(np.maximum(rc - 1, 0), 2)
    return np.where(np.isfinite(c) & (fc < floor), BOT[floor], c)


def chain(c, raw, n_mdt, peak_rule):
    c = _small(c, 0.15, 0.40, 0.149, 15, 60.0)
    c = _small(c, 0.40, 0.70, 0.399, n_mdt, 60.0)
    if peak_rule:
        c = _small(c, 0.40, 0.50, 0.399, 10 ** 9, 60.0)
    c = np.where(np.isfinite(c) & (c >= 0.025) & (c < 0.05), 0.05, c)
    return guard_cap(c, raw)


VARIANTS = {"D10": (10, False), "D20": (20, False), "D10+K": (10, True), "D20+K": (20, True)}


def main():
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    assert (zc["v"] == R["v"]).all() and (zc["cell"] == R["cell"]).all()
    GC = to_grids(R, zc["p"], ML)
    model_c = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    live_p = np.load(C.OUTPUT / "s115d_case" / "day2_modelb20.npz")["prob"].astype(np.float32)
    d30_case = np.load(C.PROCESSED / "dryness" / "20261124.npz")["d30"]
    cal_case = calibrate(live_p, 2, 20261125, d30_case, model_c)
    box = (grid.LAT2D >= 34) & (grid.LAT2D <= 36.6) & (grid.LON2D >= -78.5) & (grid.LON2D <= -75.3) & (np.nan_to_num(live_p) >= 0.33)
    fac_all = np.array(model_c["cell_factor"])[R["cell"]]
    strong = (R["p"] >= 0.25) & (R["d"] <= 3)
    dry_cut, off_cut = np.quantile(R["d30"][strong], 0.10), np.quantile(fac_all[strong], 0.25)
    subsets = {"all": strong, "driest decile": strong & (R["d30"] <= dry_cut),
               "office bottom quartile": strong & (fac_all <= off_cut), "cool season": strong & (R["season"] == "cool")}
    log(f"Section 115e, {dt.datetime.now():%Y-%m-%d %H:%M}")
    res_all = {}
    for name, (n_mdt, pk) in VARIANTS.items():
        G = {k: chain(a, ML[k], n_mdt, pk) for k, a in GC.items()}
        log(f"\n######## {name}")
        res = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(G, W, dates, T, REG, CWA, tr, full=(tr == "I"))
            if tr == "I":
                S.lines.clear(); S.report(R_, meta, tr); lines.extend(S.lines); S.lines.clear()
                bssI = R_["Days 1-3"]["bss_ML"]
            ok, lead = verdict_c(R_)
            res[tr] = ok
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items())
                + f" | SLGT+ lead mean {lead[0]:+.2f}, earlier {lead[1]:.0%}, later {lead[2]:.0%}")
        vals = at_rows(G, R)
        p6 = True
        for sn, sm in subsets.items():
            dem = sm & (np.nan_to_num(vals, nan=0) < 0.15)
            f = R["y"][dem].mean() if dem.any() else float("nan")
            okk = dem.sum() < 200 or f < 0.15
            p6 &= okk
            log(f"  P6 {sn}: demoted {int(dem.sum()):,} of {int(sm.sum()):,}, impact frequency {f:.3f} -> {'pass' if okk else 'FAIL'}")
        cg = chain(cal_case, live_p, n_mdt, pk)
        p7 = bool(((cg >= 0.15) & box).any())
        log(f"  P7 Carolina case: SLGT+ {int(((cg >= 0.15) & box).sum())} of {int(box.sum())} -> {'pass' if p7 else 'FAIL'}")
        okI = res["I"]
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0") if any(res[tr][k] != okI[k] for k in okI if k[1].startswith(("P2", "P4")))]
        allok = all(okI.values()) and p6 and p7 and not rev
        res_all[name] = (allok, bssI)
        log(f"  => {name}: 114.4 {'pass' if all(okI.values()) else 'FAIL'}; P6 {'pass' if p6 else 'FAIL'}; P7 {'pass' if p7 else 'FAIL'}; "
            f"reversals {rev or 'none'} -> {'PASS' if allok else 'FAIL'}; Days 1-3 BSS {bssI:.4f}")
    order = list(VARIANTS)
    passers = [k for k in order if res_all[k][0]]
    if passers:
        best = max(res_all[k][1] for k in passers)
        pick = next(k for k in order if k in passers and res_all[k][1] >= best - 0.002)
        log(f"\nSELECTION (115e.2): passers {passers}; selected {pick}")
        n_mdt, pk = VARIANTS[pick]
        G = {k: chain(a, ML[k], n_mdt, pk) for k, a in GC.items()}
        for sd in (1, 2):
            R_ = S.score(G, W, dates, T, REG, CWA, "I", full=False, seed=sd)
            ok, _ = verdict_c(R_)
            log(f"  seed {sd}: 114.4 on I {'PASS' if all(ok.values()) else 'FAIL'} " + "; ".join(f"{a} {b}" for (a, b), v in ok.items() if not v))
    else:
        log("\nSELECTION (115e.2): no variant passes; none selected")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
