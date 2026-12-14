"""Section 175: lead-dependent MRGL line (VALIDATION.md 175).
    python -m scripts.s175_mrgl_line [SITE_JSON_DIR]   -> output/s175_mrgl_line.txt
The MRGL-line rule raises cells with t <= p < .05 to .05; later rules only raise values to category floors (>= .05),
so the final field for any t equals final0 (chain with the rule off) with cells t <= final0 < .05 set to .05.
This identity is checked against the full chain at t = .025 before any number is reported.
"""
import base64
import copy
import datetime as dt
import glob
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids

OUTF = C.OUTPUT / "s175_mrgl_line.txt"
TS = [0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
I25 = TS.index(0.025)
EAST = ("NE", "SE", "MDWST")
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def with_t(f0, t):
    return np.where(np.isfinite(f0) & (f0 >= t) & (f0 < 0.05), 0.05, f0)


def main(site=None):
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    from scripts.s160_ingredients import ingredients
    from scripts.s164_two_tier import init_of
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    m0 = copy.deepcopy(model)
    m0["rules"]["M_t"] = 0.05                     # rule off
    ML, REG, WG = S.ml_grids(), S.regions(), S.wpc_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 5 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    log(f"Section 175: {len(keys)} grids; by lead " + " ".join(f"D{d} {sum(k[1] == d for k in keys)}" for d in range(1, 6)))
    # identity check
    bad = 0
    for k in keys[::40]:
        full = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=-1)
        f0 = shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], m0)
        bad += not np.allclose(np.nan_to_num(with_t(f0, 0.025), nan=-1), full)
    log(f"  identity check at t = .025 on {len(keys[::40])} grids: {bad} mismatches")
    if bad:
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raise SystemExit("identity failed; stop")
    EASTM = np.isin(REG, EAST) & L
    CNT = np.zeros((len(keys), len(TS), 3))       # MRGL+: hits, forecast, observed
    CNTE = np.zeros((len(keys), len(TS), 3))      # East, low CAPE
    SL = np.zeros((len(keys), 2))                 # SLGT+ forecast cells at .025 vs .050 (must match)
    WP = {}
    for i, k in enumerate(keys):
        f0 = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], m0), nan=0.0)
        pp = np.asarray(PP[k[0]])
        o = (pp >= 1) & L
        try:
            G = ingredients(init_of(*k), k[1])
            low = EASTM & (np.nan_to_num(G["cape_max"], nan=9e9) < 250) if G is not None else np.zeros_like(L)
        except Exception:
            low = np.zeros_like(L)
        for j, t in enumerate(TS):
            f = (with_t(f0, t) >= 0.05) & L
            CNT[i, j] = [(f & o).sum(), f.sum(), o.sum()]
            CNTE[i, j] = [(f & o & low).sum(), (f & low).sum(), (o & low).sum()]
        SL[i] = [((with_t(f0, 0.025) >= 0.15) & L).sum(), ((f0 >= 0.15) & L).sum()]
        if k[1] <= 3 and k in WG:
            w = (np.asarray(WG[k]) >= 1) & L
            WP.setdefault(k[1], np.zeros(2))
            WP[k[1]] += [(w & o).sum(), o.sum()]
    kd = np.array([k[1] for k in keys])
    days = np.array([k[0] for k in keys])
    csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)
    bias = lambda a: a[..., 1] / np.maximum(a[..., 2], 1)
    pod = lambda a: a[..., 0] / np.maximum(a[..., 2], 1)
    log(f"  SLGT+ unchanged by the rule: {bool((SL[:, 0] == SL[:, 1]).all())}")
    log("\n=== MRGL+ vs PP by lead and t (CSI / bias / POD) ===")
    for d in range(1, 6):
        a = CNT[kd == d].sum(0)
        log(f"  Day {d}: " + "; ".join(f"{t:.3f} {csi(a[j]):.3f}/{bias(a[j]):.2f}/{pod(a[j]):.2f}" for j, t in enumerate(TS)))
    b1 = bias(CNT[kd == 1].sum(0)[I25])
    choice = {1: 0.025}
    for d in range(2, 6):
        a = CNT[kd == d].sum(0)
        gap = np.array([abs(bias(a[j]) - b1) for j in range(len(TS))])
        best = gap.min()
        cand = [j for j in range(len(TS)) if gap[j] <= best + 0.02]
        choice[d] = TS[min(cand, key=lambda j: abs(TS[j] - 0.025))]
    log(f"\n  Day 1 bias at .025 = {b1:.2f}; chosen t by lead: " + ", ".join(f"D{d} {t:.3f}" for d, t in choice.items()))
    log("\n=== Criterion 1: CSI change at the chosen t vs live (.025), day-block bootstrap ===")
    ud = np.unique(days)
    pos = {u: np.flatnonzero(days == u) for u in ud}
    ok1 = True
    for d in range(2, 6):
        jd = TS.index(choice[d])
        sel = kd == d
        diff = csi(CNT[sel].sum(0)[jd]) - csi(CNT[sel].sum(0)[I25])
        if jd == I25:
            log(f"  Day {d}: unchanged"); continue
        los = []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            bs = []
            for _ in range(1000):
                idx = np.concatenate([pos[u] for u in rng.choice(ud, len(ud))])
                idx = idx[kd[idx] == d]
                a = CNT[idx].sum(0)
                bs.append(csi(a[jd]) - csi(a[I25]))
            los.append(np.percentile(bs, 2.5))
        good = diff >= -0.005 and min(los) > -0.010
        ok1 &= good
        log(f"  Day {d}: t {choice[d]:.3f}: CSI {csi(CNT[sel].sum(0)[I25]):.3f} -> {csi(CNT[sel].sum(0)[jd]):.3f} ({diff:+.4f}); "
            f"95% lower bounds {', '.join(f'{x:+.4f}' for x in los)} {'ok' if good else 'FAIL'}")
    sel = kd >= 2
    live = CNT[sel][:, I25].sum(0)
    new = sum(CNT[(kd == d)][:, TS.index(choice[d])].sum(0) for d in range(2, 6))
    ok2 = csi(new) >= csi(live)
    log(f"\n=== Criterion 2: pooled Days 2-5 MRGL+ CSI {csi(live):.4f} -> {csi(new):.4f} {'ok' if ok2 else 'FAIL'} ===")
    log("\n=== Reported: bias / POD by lead, live vs chosen; WPC MRGL+ POD (context) ===")
    for d in range(1, 6):
        a = CNT[kd == d].sum(0); jd = TS.index(choice[d])
        e = CNTE[kd == d].sum(0)
        wp = f"; WPC POD {WP[d][0] / max(WP[d][1], 1):.2f}" if d in WP else ""
        log(f"  Day {d}: bias {bias(a[I25]):.2f} -> {bias(a[jd]):.2f}, POD {pod(a[I25]):.2f} -> {pod(a[jd]):.2f}{wp} | "
            f"East low-CAPE: bias {bias(e[I25]):.2f} -> {bias(e[jd]):.2f}, CSI {csi(e[I25]):.3f} -> {csi(e[jd]):.3f}")
    if site:
        log("\n=== Descriptive: fall 2026 published maps (approximate; pre-rule field at 1% precision) ===")
        def u8(g): return np.frombuffer(base64.b64decode(g), np.uint8).reshape(grid.NY, grid.NX)
        acc = {d: np.zeros((2, 3)) for d in range(1, 6)}
        for p in sorted(glob.glob(str(site).rstrip("/") + "/2026*.json")):
            J = json.load(open(p))
            for d in range(1, 6):
                dd = J["days"].get(str(d))
                if not dd or "pp" not in dd or "fg_imp" not in dd["fields"] or "fg_imp_pre" not in dd["fields"]:
                    continue
                dec = lambda k: (lambda g: np.where(g == 255, np.nan, g * J["specs"][k].get("s", .01)))(u8(dd["fields"][k]["grid"]).astype(float))
                pub, pre = np.nan_to_num(dec("fg_imp")), np.nan_to_num(dec("fg_imp_pre"))
                g = u8(dd["pp"]["grid"]).astype(int); g[g == 255] = 0
                o = (g >= 1) & L
                promoted = (pre >= 0.02) & (pre < 0.05) & (pub >= 0.05) & (pub < 0.06)
                base = (pub >= 0.05) & ~promoted
                for r, t in enumerate((0.025, choice[d])):
                    f = (base | ((pre >= t - 0.005) & (pre < 0.05) & (pub >= 0.05))) & L
                    acc[d][r] += [(f & o).sum(), f.sum(), o.sum()]
        for d in range(1, 6):
            a = acc[d]
            log(f"  Day {d}: bias {bias(a[0]):.2f} -> {bias(a[1]):.2f}; CSI {csi(a[0]):.3f} -> {csi(a[1]):.3f}")
    log("\n=== Pre-declared reading ===")
    log("=> PASS: offer per-lead MRGL lines" if ok1 and ok2 else "=> FAIL: recorded, no change")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
