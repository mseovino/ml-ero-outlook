"""Section 176: regime-dependent MRGL line (VALIDATION.md 176).
    python -m scripts.s176_regime_mrgl [live]   -> output/s176_regime_mrgl.txt (live: _live.txt)
live: CAPE from the live ingredient files (data/processed/ingr_inputs, GEFS mean CAPE, max over the day), as the live
layer reads it, instead of the c00 two-time CAPE of section 174 (94% cell agreement on CAPE < 250).
In regime R cells (CAPE < 250 J/kg and peak 6-h AI rain < .5 x FFG6) the MRGL line is max(lead line, x); elsewhere the
live per-lead line (175). Same identity as 175: the final field for any line equals the chain with the rule off, with
cells line <= p < .05 raised to .05 (checked against the full live chain first).
"""
import copy
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s160_ingredients import ingredients
from scripts.s164_two_tier import init_of
from scripts.support72 import regime_of

LIVE_CAPE = len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "live"
OUTF = C.OUTPUT / ("s176_regime_mrgl_live.txt" if LIVE_CAPE else "s176_regime_mrgl.txt")
VDIR = C.PROCESSED / "v20_inputs_2run"
XS = [0.030, 0.035, 0.040, 0.045, 0.050]
EAST = ("NE", "SE", "MDWST")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def promote(f0, t):
    """t: scalar or grid of MRGL lines."""
    return np.where(np.isfinite(f0) & (f0 >= t) & (f0 < 0.05), 0.05, f0)


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    LINE = {d: model["rules"].get("M_t_day", {}).get(str(d), model["rules"]["M_t"]) for d in (1, 2, 3)}
    m0 = copy.deepcopy(model)
    m0["rules"]["M_t"] = 0.05
    m0["rules"].pop("M_t_day", None)
    ML, REG, WG = S.ml_grids(), S.regions(), S.wpc_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    log(f"Section 176: {len(keys)} Days 1-3 grids; live lines {LINE}")
    bad = 0
    for k in keys[::40]:
        full = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=-1)
        f0 = shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], m0)
        bad += not np.allclose(np.nan_to_num(promote(f0, LINE[k[1]]), nan=-1), full)
    log(f"  identity check (live per-lead line) on {len(keys[::40])} grids: {bad} mismatches")
    if bad:
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raise SystemExit("identity failed; stop")
    EASTM = np.isin(REG, EAST) & L
    nc = len(XS) + 1                       # column 0 = live
    A = np.zeros((len(keys), nc, 3))       # all cells MRGL+: hits, fcst, obs
    E = np.zeros((len(keys), nc, 3))       # East R cells
    RV = np.zeros((len(keys), nc, 2))      # R cells: fcst MRGL+, fcst MRGL+ within 2 cells of PP MRGL+
    W = np.zeros((len(keys), 2))           # WPC MRGL+ in R: fcst, verified (2 cells)
    LOST = {}
    noreg, slgt_ok = 0, True
    for i, k in enumerate(keys):
        v, d = k
        ini = init_of(v, d)
        f0 = shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, m0)
        R = np.zeros_like(L)
        G, vf = ingredients(ini, d), VDIR / f"{ini}.npz"
        if LIVE_CAPE:
            lf = C.PROCESSED / "ingr_inputs" / f"{ini}.npz"
            G = None
            if lf.exists():
                with np.load(lf) as zl:
                    G = {"cape_max": zl[f"{d}_cape_max"].astype(float)} if f"{d}_cape_max" in zl.files else None
        if G is not None and vf.exists():
            with np.load(vf) as zv:
                if f"{d}_r_aifs_pk6" in zv.files:
                    ratio = np.fmax(zv[f"{d}_r_aifs_pk6"].astype(float), zv[f"{d}_r_ag_pk6"].astype(float))
                    R = (regime_of(G["cape_max"].astype(float), ratio) == "R") & L
                else:
                    noreg += 1
        else:
            noreg += 1
        pp = np.asarray(PP[v])
        o = (pp >= 1) & L
        near = ndi.binary_dilation(o, K3, iterations=2)
        live = np.nan_to_num(promote(f0, LINE[d]), nan=0.0)
        for j in range(nc):
            if j == 0:
                f = live
            else:
                t = np.where(R, max(LINE[d], XS[j - 1]), LINE[d])
                f = np.nan_to_num(promote(f0, t), nan=0.0)
                slgt_ok &= bool(((f >= 0.15) == (live >= 0.15)).all())
                lost = o & R & (live >= 0.05) & (f < 0.05)
                for rg in np.unique(REG[lost]):
                    LOST.setdefault(j, {}).setdefault(rg, 0)
                    LOST[j][rg] += int((lost & (REG == rg)).sum())
            fm = (f >= 0.05) & L
            A[i, j] = [(fm & o).sum(), fm.sum(), o.sum()]
            E[i, j] = [(fm & o & R & EASTM).sum(), (fm & R & EASTM).sum(), (o & R & EASTM).sum()]
            RV[i, j] = [(fm & R).sum(), (fm & R & near).sum()]
        if k in WG:
            w = (np.asarray(WG[k]) >= 1) & L & R
            W[i] = [w.sum(), (w & near).sum()]
    log(f"  grids without regime inputs (live chain kept): {noreg}; SLGT+ unchanged: {slgt_ok}")
    kd = np.array([k[1] for k in keys])
    days = np.array([k[0] for k in keys])
    cool = np.array([(k[0] // 100 % 100) in COOL for k in keys])
    csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)
    bias = lambda a: a[..., 1] / np.maximum(a[..., 2], 1)
    pod = lambda a: a[..., 0] / np.maximum(a[..., 2], 1)
    names = ["live"] + [f"x {x:.3f}" for x in XS]
    log("\n=== MRGL+ vs PP, all cells (CSI / bias / POD) ===")
    for lab, sel in [("Days 1-3", kd > 0)] + [(f"Day {d}", kd == d) for d in (1, 2, 3)] + [("cool", cool), ("warm", ~cool)]:
        a = A[sel].sum(0)
        log(f"  {lab:8s}: " + "; ".join(f"{n} {csi(a[j]):.4f}/{bias(a[j]):.2f}/{pod(a[j]):.2f}" for j, n in enumerate(names)))
    log("\n=== Regime R cells: MRGL+ forecast cells and verification (within 2 cells of PP MRGL+) ===")
    r = RV.sum(0)
    log("  " + "; ".join(f"{n} {int(r[j, 0])} cells, verif {r[j, 1] / max(r[j, 0], 1):.3f}" for j, n in enumerate(names)))
    w = W.sum(0)
    log(f"  WPC MRGL+ in R (context): {int(w[0])} cells, verif {w[1] / max(w[0], 1):.3f}")
    log("\n=== East R cells (CSI / bias / POD) ===")
    for lab, sel in [("Days 1-3", kd > 0)] + [(f"Day {d}", kd == d) for d in (1, 2, 3)] + [("cool", cool), ("warm", ~cool)]:
        e = E[sel].sum(0)
        log(f"  {lab:8s}: " + "; ".join(f"{n} {csi(e[j]):.3f}/{bias(e[j]):.2f}/{pod(e[j]):.2f}" for j, n in enumerate(names)))
    log("\n=== PP MRGL+ cells in R lost from our MRGL+ (by region) ===")
    for j in range(1, nc):
        log(f"  {names[j]}: " + ", ".join(f"{rg} {n}" for rg, n in sorted(LOST.get(j, {}).items(), key=lambda t: -t[1])))
    log("\n=== Criterion 1 and selection ===")
    ud = np.unique(days)
    pos = {u: np.flatnonzero(days == u) for u in ud}
    base = csi(A.sum(0)[0])
    passing = []
    for j in range(1, nc):
        dp = csi(A.sum(0)[j]) - base
        dl = [csi(A[kd == d].sum(0)[j]) - csi(A[kd == d].sum(0)[0]) for d in (1, 2, 3)]
        los = []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            bs = []
            for _ in range(1000):
                idx = np.concatenate([pos[u] for u in rng.choice(ud, len(ud))])
                a = A[idx].sum(0)
                bs.append(csi(a[j]) - csi(a[0]))
            los.append(np.percentile(bs, 2.5))
        ok = dp >= -0.002 and min(dl) >= -0.005 and min(los) > -0.010
        if ok:
            passing.append(j)
        log(f"  {names[j]}: pooled CSI {dp:+.4f}; by lead {', '.join(f'{x:+.4f}' for x in dl)}; "
            f"95% lower bounds {', '.join(f'{x:+.4f}' for x in los)} -> {'ok' if ok else 'fails'}")
    if not passing:
        log("\n=> FAIL: no candidate meets criterion 1; recorded, no change")
    else:
        best = max(csi(A.sum(0)[j]) for j in passing)
        ch = max(j for j in passing if csi(A.sum(0)[j]) >= best - 0.001)
        c2 = RV.sum(0)[ch, 1] / max(RV.sum(0)[ch, 0], 1) > RV.sum(0)[0, 1] / max(RV.sum(0)[0, 0], 1)
        log(f"  chosen: {names[ch]}; criterion 2 (R verification rises): {c2}; criterion 3 (SLGT+ unchanged): {slgt_ok}")
        log("\n=> PASS: offer the regime MRGL line" if c2 and slgt_ok else "\n=> FAIL: recorded, no change")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
