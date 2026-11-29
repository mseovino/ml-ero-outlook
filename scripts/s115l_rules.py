"""VALIDATION.md section 115l: keep D20-removed MDT groups corroborated by AIFS Single >= 2 in (K2 / K2c / K2r).
    python -m scripts.s115l_rules   -> output/s115l_rules.txt
"""
import datetime as dt
import json

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.impact_overlay import _small, guard_cap
from scripts.s115_overlay import rows, to_grids
from scripts.s115c_rules import verdict_c
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s115j_sev import rule_v

OUTF = C.OUTPUT / "s115l_rules.txt"
L = grid.land_mask()
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
VARIANTS = ("K2", "K2c", "K2r")
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def keep_corroborated(c2, c1, aifs, raw, mode, cool, q_in=2.0, n_min=20, buf=60.0):
    """Restore D20-removed MDT groups of c1 (the grid before D20) whose cells reach AIFS >= q_in somewhere."""
    if mode is None or aifs is None:
        return c2
    if mode == "K2c" and not cool:
        return c2
    q = np.where(np.isfinite(c1), c1, 0.0)
    m = (q >= 0.40) & L
    if not m.any():
        return c2
    b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=buf) & L
    lab, n = ndi.label(b, structure=np.ones((3, 3)))
    out = c2.copy()
    a = np.nan_to_num(aifs, nan=0.0)
    for k in range(1, n + 1):
        g = (lab == k) & m
        if not g.any() or g.sum() >= n_min or q[g].max() >= 0.70:
            continue
        if not (a[g] >= q_in).any():
            continue
        if mode == "K2r" and not (np.nanmean(raw[g]) >= 0.50):
            continue
        out[g] = c1[g]
    return out


def chain(c, raw, aifs, sev, day, model, mode, cool):
    r = model["rules"]
    c1 = _small(c, 0.15, 0.40, 0.149, r["S_n"], r["buf_km"])
    c2 = _small(c1, 0.40, 0.70, 0.399, r["D_n"], r["buf_km"])
    c2 = keep_corroborated(c2, c1, aifs, raw, mode, cool)
    c3 = np.where(np.isfinite(c2) & (c2 >= r["M_t"]) & (c2 < 0.05), 0.05, c2)
    c3 = guard_cap(c3, raw)
    if aifs is not None:
        mq = np.isfinite(c3) & (np.nan_to_num(raw, nan=0.0) >= r["Q_r"]) & (np.nan_to_num(aifs, nan=0.0) >= r["Q_in"]) & (c3 < 0.15)
        c3 = np.where(mq, 0.15, c3)
    return rule_v(c3, c, sev, day)


def main():
    from scripts.s115l_search import p4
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
    is_cool = lambda v: (v // 100 % 100) in COOL
    log(f"Section 115l, {dt.datetime.now():%Y-%m-%d %H:%M}")
    G = {name: {k: chain(a, ML[k], AI.get(k), SV.get(k), k[1], model, None if name == "v3.2" else name, is_cool(k[0]))
                for k, a in GC.items()} for name in ("v3.2",) + VARIANTS}
    # check: the base reproduces the deployed chain (rules + V')
    from scripts.impact_overlay import rules
    dmax = max(float(np.nanmax(np.abs(G["v3.2"][k] - rule_v(rules(a, model, ML[k], AI.get(k)), a, SV.get(k), k[1]))))
               for k, a in list(GC.items())[::40])
    log(f"base vs deployed rules()+V' on every 40th grid: max |diff| {dmax:.2e}")
    di = {v: i for i, v in enumerate(dates)}
    co = pd.read_parquet(C.PROCESSED / "s115l_cand_oos.parquet")
    ro = pd.read_parquet(C.PROCESSED / "s115l_regday_oos.parquet")
    oos_sel = {"K2": co.aifs_max >= 2.0, "K2c": co.cool & (co.aifs_max >= 2.0), "K2r": (co.aifs_max >= 2.0) & (co.raw_mean >= 0.5)}
    base_oos = p4(co.iloc[0:0], ro)
    res = {}
    for name in ("v3.2",) + VARIANTS:
        g = G[name]
        log(f"\n######## {name}")
        if name != "v3.2":
            ch = [(k, np.isfinite(g[k]) & (g[k] != G["v3.2"][k])) for k in g]
            n = sum(int(m.sum()) for _, m in ch)
            h = sum(int(T["I"][di[k[0]]][m].sum()) for k, m in ch if k[0] in di)
            log(f"  changed cells {n} on {sum(1 for _, m in ch if m.any())} grids; impact frequency {h / max(n, 1):.3f}")
        ok_tr = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(g, W, dates, T, REG, CWA, tr, full=(tr == "I"))
            if tr == "I":
                S.lines.clear(); S.report(R_, meta, tr); lines.extend(S.lines); S.lines.clear()
                bss = R_["Days 1-3"]["bss_ML"]
                b3 = {lv: (sum(R_["busts"][(lv, d)]["ML only"] for d in (1, 2, 3)), sum(R_["busts"][(lv, d)]["WPC only"] for d in (1, 2, 3))) for lv in (2, 3)}
                b45 = {lv: (sum(R_["busts"][(lv, d)]["ML only"] for d in (4, 5)), sum(R_["busts"][(lv, d)]["WPC only"] for d in (4, 5))) for lv in (2, 3)}
                log(f"  Days 1-3 BSS {bss:.4f}; P4 busts ML-only/WPC-only SLGT+ {b3[2]}, MDT+ {b3[3]}; Days 4-5 MDT+ {b45[3]}")
            ok, lead = verdict_c(R_)
            ok_tr[tr] = ok
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items())
                + f" | SLGT+ lead mean {lead[0]:+.2f}")
        okI = ok_tr["I"]
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0") if any(ok_tr[tr][k] != okI[k] for k in okI if k[1].startswith(("P2", "P4")))]
        oos_ok, oos_txt = True, ""
        if name != "v3.2":
            k_ = co[oos_sel[name]]
            mo, wo = p4(k_, ro)
            f = k_.hits.sum() / max(k_.n.sum(), 1)
            oos_ok = (mo - base_oos[0] <= 2) and f >= 0.40
            oos_txt = f"; OOS kept {len(k_)} groups at {f:.2f}, MDT+ busts {mo}/{wo} (v3.2 {base_oos[0]}/{base_oos[1]}) -> {'pass' if oos_ok else 'FAIL'}"
        allok = all(okI.values()) and not rev and oos_ok
        res[name] = (allok, bss)
        log(f"  => {name}: 114.4 {'pass' if all(okI.values()) else 'FAIL'}; reversals {rev or 'none'}{oos_txt} -> {'PASS' if allok else 'FAIL'}"
            " (P6 / P7' unaffected: K only raises cells to their calibrated MDT values)")
    passers = [k for k in VARIANTS if res[k][0]]
    if passers:
        kept = {k: sum(int((T["I"][di[kk[0]]] & (np.nan_to_num(G[k][kk]) >= 0.40) & ~(np.nan_to_num(G["v3.2"][kk]) >= 0.40)).sum())
                       for kk in G[k] if kk[0] in di) for k in passers}
        best = max(kept.values())
        pick = next(k for k in VARIANTS if k in passers and kept[k] >= 0.95 * best)
        log(f"\nSELECTION (115l): passers {passers}; retained impact cells {kept}; selected {pick}")
        for sd in (1, 2):
            R_ = S.score(G[pick], W, dates, T, REG, CWA, "I", full=False, seed=sd)
            ok, _ = verdict_c(R_)
            log(f"  seed {sd}: {'PASS' if all(ok.values()) else 'FAIL'} " + "; ".join(f"{a} {b}" for (a, b), v in ok.items() if not v))
    else:
        log("\nSELECTION (115l): no variant passes; v3.2 stays")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
