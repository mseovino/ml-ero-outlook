"""Section 182 (descriptive): where live East MDT comes from (VALIDATION.md 182).
    python -m scripts.s182_mdt_source SITE_JSON_DIR   -> output/s182_mdt_source.txt
SITE_JSON_DIR: published run JSONs <init>.json (2026-10-14 .. 2026-12-21)."""
import base64
import glob
import json
import os
import sys

import numpy as np

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids

OUTF = C.OUTPUT / "s182_mdt_source.txt"
T_DAY = {1: 0.40, 2: 0.35, 3: 0.30}
BINS = [(0.15, 0.30), (0.30, 0.40), (0.40, 0.55), (0.55, 0.70), (0.70, 1.01)]
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def unremap(q, t):
    """Inverse of impact_overlay.mdt_remap for one lead (values in [.15, .70) mapped back)."""
    if t == 0.40:
        return q
    c = q.copy()
    lo = np.isfinite(q) & (q >= 0.15) & (q < 0.40)
    hi = np.isfinite(q) & (q >= 0.40) & (q < 0.70)
    c[lo] = 0.15 + (q[lo] - 0.15) * ((t - 0.15) / 0.25)
    c[hi] = t + (q[hi] - 0.40) * ((0.70 - t) / 0.30)
    return c


def main(site):
    from scripts.s124_pp import L
    REG = S.regions()
    EAST = L & ~np.isin(REG, ("Pacific", "WEST other"))
    u8 = lambda g: np.frombuffer(base64.b64decode(g), np.uint8).reshape(53, 119)

    def fld(J, dd, k):
        v = dd["fields"].get(k) if k != "fg" else dd.get("fg")
        if v is None or not v.get("grid"):
            return None
        sp = J["specs"].get(k, {"s": 0.01, "o": 0.0})
        a = u8(v["grid"]).astype(float)
        m = a == 255
        a = a * sp["s"] + sp["o"]
        a[m] = np.nan
        return a
    runs = {os.path.basename(p)[:8]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(site, "2026*.json")))}
    log(f"Section 182: {len(runs)} published runs {min(runs)} .. {max(runs)}")
    # ---- 182a + live side of 182b/c
    att = {d: {"rules": 0, "remap": 0, "cal": 0} for d in range(1, 6)}
    cov_live = {d: [] for d in (1, 2, 3)}
    calbin_live = {d: [[] for _ in BINS] for d in (1, 2, 3)}
    hc = {"AIGEFS present": [0, 0], "AIGEFS missing": [0, 0]}
    today = []
    for r, J in runs.items():
        for dk, dd in J["days"].items():
            d = int(dk)
            f, pre, fg = fld(J, dd, "fg_imp"), fld(J, dd, "fg_imp_pre"), fld(J, dd, "fg")
            if f is None:
                continue
            fm = (np.nan_to_num(f) >= 0.40) & EAST
            if pre is not None:
                raw = unremap(pre, T_DAY.get(d, 0.40))
                a_rules = fm & (np.nan_to_num(pre) < 0.40)
                a_cal = fm & ~a_rules & (np.nan_to_num(raw) >= 0.40 - 1e-6)
                a_remap = fm & ~a_rules & ~a_cal
                att[d]["rules"] += int(a_rules.sum()); att[d]["remap"] += int(a_remap.sum()); att[d]["cal"] += int(a_cal.sum())
                if r == "20261221" and d in (3, 4):
                    today.append((d, int(fm.sum()), int(a_rules.sum()), int(a_remap.sum()), int(a_cal.sum())))
                if d <= 3 and fg is not None:
                    for bi, (lo, hi) in enumerate(BINS):
                        m = EAST & (fg >= lo) & (fg < hi) & np.isfinite(raw)
                        calbin_live[d][bi].extend(raw[m].tolist())
            if d <= 3 and fg is not None:
                cov_live[d].append(((np.nan_to_num(fg) >= 0.40) & EAST).sum())
                qa = fld(J, dd, "q_aigefs")
                key = "AIGEFS present" if qa is not None and np.isfinite(qa).any() else "AIGEFS missing"
                hc[key][0] += 1
                hc[key][1] += int(fm.sum())
    log("\n=== 182a: live final MDT+ East cells by the step that made them ===")
    for d in range(1, 6):
        a = att[d]
        n = sum(a.values())
        if n:
            log(f"  Day {d}: {n} cells: calibration {a['cal']} ({a['cal'] / n:.0%}), MDT remap {a['remap']} ({a['remap'] / n:.0%}), "
                f"rules {a['rules']} ({a['rules'] / n:.0%})")
    log(f"  12/21 run (day, MDT cells, rules, remap, calibration): {today}")
    # ---- backtest side of 182b
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    win = lambda v: 20251014 <= v <= 20251231
    coolm = lambda v: (v // 100 % 100) in COOL
    log("\n=== 182b: East land cells per run with coverage first guess >= .40 (mean per grid) ===")
    for d in (1, 2, 3):
        bw = [((np.nan_to_num(ML[k]) >= 0.40) & EAST).sum() for k in GC if k[1] == d and win(k[0])]
        bc = [((np.nan_to_num(ML[k]) >= 0.40) & EAST).sum() for k in GC if k[1] == d and coolm(k[0])]
        log(f"  Day {d}: live {np.mean(cov_live[d]):.1f} (n {len(cov_live[d])}) | backtest same window {np.mean(bw):.1f} (n {len(bw)}) | "
            f"backtest all cool {np.mean(bc):.1f} (n {len(bc)})")
    log("\n=== 182b: mean calibrated value (before MDT remap) by coverage bin, East: live | backtest all cool months ===")
    for d in (1, 2, 3):
        parts = []
        for bi, (lo, hi) in enumerate(BINS):
            bt = np.concatenate([GC[k][EAST & (np.nan_to_num(ML[k]) >= lo) & (np.nan_to_num(ML[k]) < hi) & np.isfinite(GC[k])]
                                 for k in GC if k[1] == d and coolm(k[0])])
            lv = np.array(calbin_live[d][bi])
            parts.append(f"[{lo:.2f},{hi:.2f}) {np.mean(lv) if lv.size else np.nan:.3f} (n {lv.size}) | {np.mean(bt):.3f} (n {bt.size}), "
                         f">=.40: {np.mean(lv >= .40) if lv.size else np.nan:.2f} | {np.mean(bt >= .40):.2f}")
        log(f"  Day {d}:\n    " + "\n    ".join(parts))
    log("\n=== 182c: live East Days 1-3 MDT+ cells per grid by AIGEFS field presence (lag cannot be seen in the JSON) ===")
    for kk, (n, m) in hc.items():
        log(f"  {kk}: grids {n}, MDT cells {m} ({m / max(n, 1):.2f} per grid)")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
