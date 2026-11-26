"""VALIDATION.md section 115g: 115e D20 chain + QPF-conditioned SLGT floor (raw p >= r and AIFS 24-h >= q in).
    python -m scripts.s115g_rules   -> output/s115g_rules.txt
"""
import base64
import datetime as dt
import json

import numpy as np

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows, to_grids, init_map
from scripts.s115c_rules import verdict_c
from scripts.s115d_fix import at_rows
from scripts.s115e_rules import chain
from scripts.impact_overlay import calibrate

OUTF = C.OUTPUT / "s115g_rules.txt"
lines = []
VARIANTS = {"Q3": (0.25, 3.0), "Q2b": (0.30, 2.0), "Q2": (0.25, 2.0)}


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def qpf_floor(c, raw, aifs_in, r, q):
    if aifs_in is None:
        return c
    m = np.isfinite(c) & (np.nan_to_num(raw, nan=0.0) >= r) & (np.nan_to_num(aifs_in, nan=0.0) >= q) & (c < 0.15)
    return np.where(m, 0.15, c)


def aifs_grids(keys):
    IM = init_map()
    cache, out = {}, {}
    for v, d in keys:
        if d > 3:
            continue
        init = IM.get((v, d))
        f = C.PROCESSED / "v20_inputs_2run" / f"{init}.npz"
        if init not in cache:
            cache[init] = np.load(f) if f.exists() else None
        z = cache[init]
        k = f"{d}_aifs_tot"
        out[(v, d)] = z[k] / 25.4 if z is not None and k in z.files else None
    return out


def case_aifs():
    d = json.load(open(C.ROOT / "output" / "s115d_case" / "map20261124.json"))
    sp = d["specs"]["q_aifs"]
    g = np.frombuffer(base64.b64decode(d["days"]["2"]["fields"]["q_aifs"]["grid"]), np.uint8).reshape(d["ny"], d["nx"]).astype(float)
    assert (d["ny"], d["nx"]) == (grid.NY, grid.NX)
    return np.where(g == 255, np.nan, g * sp["s"] + sp["o"])


def main():
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    assert (zc["v"] == R["v"]).all() and (zc["cell"] == R["cell"]).all()
    GC = to_grids(R, zc["p"], ML)
    AI = aifs_grids(list(GC))
    log(f"Section 115g, {dt.datetime.now():%Y-%m-%d %H:%M}: AIFS available for {sum(v is not None for v in AI.values())} of {len(AI)} Day 1-3 grids")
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
    res_all, Gs = {}, {}
    for name, (r, q) in VARIANTS.items():
        G = {k: qpf_floor(chain(a, ML[k], 20, False), ML[k], AI.get(k), r, q) for k, a in GC.items()}
        Gs[name] = G
        log(f"\n######## {name} (raw >= {r}, AIFS >= {q} in)")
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
        cg = qpf_floor(chain(cal_case, live_p, 20, False), live_p, q_case, r, q)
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
        log(f"\nSELECTION (115g): passers {passers}; selected {pick}")
        for sd in (1, 2):
            R_ = S.score(Gs[pick], W, dates, T, REG, CWA, "I", full=False, seed=sd)
            ok, _ = verdict_c(R_)
            log(f"  seed {sd}: 114.4 on I {'PASS' if all(ok.values()) else 'FAIL'} " + "; ".join(f"{a} {b}" for (a, b), v in ok.items() if not v))
    else:
        log("\nSELECTION (115g): no variant passes; none selected")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
