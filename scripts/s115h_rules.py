"""VALIDATION.md section 115h: D20 exemptions (cool-season / peak >= .50 / both) on the deployed v3 chain.
    python -m scripts.s115h_rules   -> output/s115h_rules.txt
"""
import datetime as dt
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows, to_grids
from scripts.s115c_rules import verdict_c
from scripts.s115d_fix import at_rows
from scripts.s115g_rules import qpf_floor, aifs_grids, case_aifs
from scripts.impact_overlay import _small, calibrate, guard_cap

OUTF = C.OUTPUT / "s115h_rules.txt"
L = grid.land_mask()
lines = []
VARIANTS = {"E-peak": "peak", "E-warm": "warm", "E-both": "both"}


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def d20_exempt(c, mode, cool):
    """D20 MDT small-area rule with exemptions: mode 'peak' keeps groups with peak >= .50, 'warm' applies D20 only
    in Jun-Sep (cool=True -> no D20), 'both' = either."""
    if mode in ("warm", "both") and cool and mode == "warm":
        return c
    q = np.where(np.isfinite(c), c, 0.0)
    m = (q >= 0.40) & L
    if not m.any():
        return c
    b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=60.0) & L
    lab, n = ndi.label(b, structure=np.ones((3, 3)))
    out = c.copy()
    for k in range(1, n + 1):
        g = (lab == k) & m
        if g.sum() >= 20 or q[g].max() >= 0.70:
            continue
        if mode in ("peak", "both") and q[g].max() >= 0.50:
            continue
        if mode == "both" and cool:
            continue
        out[g] = np.minimum(out[g], 0.399)
    return out


def chain_h(c, raw, aifs, mode, cool):
    c = _small(c, 0.15, 0.40, 0.149, 15, 60.0)
    c = d20_exempt(c, mode, cool)
    c = np.where(np.isfinite(c) & (c >= 0.025) & (c < 0.05), 0.05, c)
    c = guard_cap(c, raw)
    return qpf_floor(c, raw, aifs, 0.30, 2.0)


def main():
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    assert (zc["v"] == R["v"]).all() and (zc["cell"] == R["cell"]).all()
    GC = to_grids(R, zc["p"], ML)
    AI = aifs_grids(list(GC))
    model_c = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    live_p = np.load(C.OUTPUT / "s115d_case" / "day2_modelb20.npz")["prob"].astype(np.float32)
    d30_case = np.load(C.PROCESSED / "dryness" / "20261124.npz")["d30"]
    cal_case = calibrate(live_p, 2, 20261125, d30_case, model_c)
    q_case = case_aifs()
    box = (grid.LAT2D >= 34) & (grid.LAT2D <= 36.6) & (grid.LON2D >= -78.5) & (grid.LON2D <= -75.3) & (np.nan_to_num(live_p) >= 0.33)
    fac_all = np.array(model_c["cell_factor"])[R["cell"]]
    strong = (R["p"] >= 0.25) & (R["d"] <= 3)
    dry_cut, off_cut = np.quantile(R["d30"][strong], 0.10), np.quantile(fac_all[strong], 0.25)
    subsets = {"all": strong, "driest decile": strong & (R["d30"] <= dry_cut),
               "office bottom quartile": strong & (fac_all <= off_cut), "cool season": strong & (R["season"] == "cool")}
    is_cool = lambda v: (v // 100 % 100) in (10, 11, 12, 1, 2, 3, 4, 5)
    log(f"Section 115h, {dt.datetime.now():%Y-%m-%d %H:%M}")
    res_all, Gs = {}, {}
    for name, mode in VARIANTS.items():
        G = {k: chain_h(a, ML[k], AI.get(k), mode, is_cool(k[0])) for k, a in GC.items()}
        Gs[name] = G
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
        # MDT busts by season (Days 1-3, truth I): ML-only vs WPC-only
        di = {v: i for i, v in enumerate(dates)}
        regs = [r for r in np.unique(REG) if r]
        bs = {"cool": [0, 0], "warm": [0, 0]}
        for (v, d), a in G.items():
            if d > 3 or v not in di or (v, d) not in W:
                continue
            y, w = T["I"][di[v]], W[(v, d)]
            c = np.searchsorted(S.THR, np.nan_to_num(a, nan=0.0), side="right"); c[~np.isfinite(a)] = 0
            for r in regs:
                rm = (REG == r) & np.isfinite(a)
                bm = ((rm & (c >= 3)).sum() >= 3) and y[rm & (c >= 3)].mean() < 0.15
                bw = ((rm & (w >= 3)).sum() >= 3) and y[rm & (w >= 3)].mean() < 0.15
                s = "cool" if is_cool(v) else "warm"
                if bm and not bw:
                    bs[s][0] += 1
                if bw and not bm:
                    bs[s][1] += 1
        log(f"  MDT+ busts ML-only / WPC-only by season (Days 1-3): cool {bs['cool'][0]} / {bs['cool'][1]}, warm {bs['warm'][0]} / {bs['warm'][1]}")
        vals = at_rows(G, R)
        p6 = True
        for sn, sm in subsets.items():
            dem = sm & (np.nan_to_num(vals, nan=0) < 0.15)
            f = R["y"][dem].mean() if dem.any() else float("nan")
            okk = dem.sum() < 200 or f < 0.15
            p6 &= okk
            log(f"  P6 {sn}: demoted {int(dem.sum()):,} of {int(sm.sum()):,}, impact frequency {f:.3f} -> {'pass' if okk else 'FAIL'}")
        cg = chain_h(cal_case, live_p, q_case, mode, True)
        share = float(((cg >= 0.15) & box).sum() / max(box.sum(), 1))
        p7 = share >= 0.75
        log(f"  P7' Carolina case: SLGT+ {int(((cg >= 0.15) & box).sum())} of {int(box.sum())} ({share:.0%}) -> {'pass' if p7 else 'FAIL'}")
        okI = res["I"]
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0") if any(res[tr][k] != okI[k] for k in okI if k[1].startswith(("P2", "P4")))]
        allok = all(okI.values()) and p6 and p7 and not rev
        res_all[name] = (allok, bssI)
        log(f"  => {name}: 114.4 {'pass' if all(okI.values()) else 'FAIL'}; P6 {'pass' if p6 else 'FAIL'}; P7' {'pass' if p7 else 'FAIL'}; "
            f"reversals {rev or 'none'} -> {'PASS' if allok else 'FAIL'}; Days 1-3 BSS {bssI:.4f}")
    order = list(VARIANTS)
    passers = [k for k in order if res_all[k][0]]
    if passers:
        best = max(res_all[k][1] for k in passers)
        pick = next(k for k in order if k in passers and res_all[k][1] >= best - 0.002)
        log(f"\nSELECTION (115h): passers {passers}; selected {pick} (parallel display layer only)")
        for sd in (1, 2):
            R_ = S.score(Gs[pick], W, dates, T, REG, CWA, "I", full=False, seed=sd)
            ok, _ = verdict_c(R_)
            log(f"  seed {sd}: 114.4 on I {'PASS' if all(ok.values()) else 'FAIL'} " + "; ".join(f"{a} {b}" for (a, b), v in ok.items() if not v))
    else:
        log("\nSELECTION (115h): no variant passes; v3 stays alone")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
