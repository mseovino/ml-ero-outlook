"""Section 174: are impact-layer MRGL / SLGT areas too large in regime R (low instability, rain well under FFG)?
(VALIDATION.md 174)
    python -m scripts.s174_regime_r   -> output/s174_regime_r.txt
R = GEFS c00 day-max CAPE < 250 J/kg and max(AIFS ENS, AIGEFS) peak 6-h < .5 x FFG6 (support72.regime_of).
"""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s160_ingredients import ingredients
from scripts.s164_two_tier import init_of
from scripts.support72 import regime_of

OUTF = C.OUTPUT / "s174_regime_r.txt"
VDIR = C.PROCESSED / "v20_inputs_2run"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
LV = {1: "MRGL+", 2: "SLGT+"}
SPLITS = {"East": ("NE", "SE", "MDWST"), "Plains": ("PLAINS",), "West": ("Pacific", "WEST other")}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML, REG, WG = S.ml_grids(), S.regions(), S.wpc_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    recs = []   # per key: dict of counts
    miss = 0
    for k in keys:
        v, d = k
        ini = init_of(v, d)
        G, vf = ingredients(ini, d), VDIR / f"{ini}.npz"
        if G is None or not vf.exists():
            miss += 1
            continue
        with np.load(vf) as zv:
            if f"{d}_r_aifs_pk6" not in zv.files:
                miss += 1
                continue
            ratio = np.fmax(zv[f"{d}_r_aifs_pk6"].astype(float), zv[f"{d}_r_ag_pk6"].astype(float))
        cape = G["cape_max"].astype(float)
        ok = L & np.isfinite(cape) & np.isfinite(ratio)
        rg = regime_of(cape, ratio)
        f = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model), nan=0.0)
        fc = np.searchsorted([0.05, 0.15, 0.40, 0.70], f, "right")
        pp = np.asarray(PP[v])
        w = np.asarray(WG[k]) if k in WG else None
        cool = (v // 100 % 100) in COOL
        r = {"v": v, "d": d, "cool": cool}
        for lvl in (1, 2):
            near = ndi.binary_dilation(pp >= lvl, K3)
            for reg_nm, reg_set in [("all", None)] + list(SPLITS.items()):
                rm = ok if reg_set is None else ok & np.isin(REG, reg_set)
                for R in ("R", "O"):
                    m = rm & ((rg == "R") if R == "R" else (rg != "R"))
                    key = (lvl, reg_nm, R)
                    r[key] = [int((m & (fc >= lvl)).sum()), int((m & (pp >= lvl)).sum()), int((m & (fc >= lvl) & near).sum()),
                              -1 if w is None else int((m & (w >= lvl)).sum()), -1 if w is None else int((m & (w >= lvl) & near).sum())]
        recs.append(r)
    log(f"Section 174: {len(recs)} Days 1-3 grids with regime inputs ({miss} without)")
    days = np.array([r["v"] for r in recs])
    ud = np.unique(days)
    pos = {u: np.flatnonzero(days == u) for u in ud}

    def stats(idx, lvl, reg_nm, sel):
        a = {R: np.zeros(5) for R in ("R", "O")}
        for i in idx:
            if sel[i]:
                for R in a:
                    a[R] += np.asarray(recs[i][(lvl, reg_nm, R)], float)
        return a

    def summary(a):
        bR, bO = a["R"][0] / max(a["R"][1], 1), a["O"][0] / max(a["O"][1], 1)
        vR, vO = a["R"][2] / max(a["R"][0], 1), a["O"][2] / max(a["O"][0], 1)
        return bR, bO, vR, vO

    allsel = np.ones(len(recs), bool)
    res = {}
    for lvl in (1, 2):
        log(f"\n=== {LV[lvl]} ===")
        for reg_nm in ["all"] + list(SPLITS):
            for snm, sel in (("all", allsel), ("cool", np.array([r["cool"] for r in recs])), ("warm", ~np.array([r["cool"] for r in recs])),
                             ("Day 1", np.array([r["d"] == 1 for r in recs])), ("Day 2", np.array([r["d"] == 2 for r in recs])),
                             ("Day 3", np.array([r["d"] == 3 for r in recs]))):
                if reg_nm != "all" and snm.startswith("Day"):
                    continue
                a = stats(range(len(recs)), lvl, reg_nm, sel)
                bR, bO, vR, vO = summary(a)
                wsel = [i for i in range(len(recs)) if sel[i] and recs[i][(lvl, reg_nm, "R")][3] >= 0]
                aw = stats(wsel, lvl, reg_nm, allsel)
                wbR = aw["R"][3] / max(aw["R"][1], 1)
                wvR = aw["R"][4] / max(aw["R"][3], 1)
                log(f"  {reg_nm:6s} {snm:5s}: R fc {int(a['R'][0]):6d} PP {int(a['R'][1]):6d} bias {bR:.2f} verif {vR:.2f} | "
                    f"O bias {bO:.2f} verif {vO:.2f} | WPC in R bias {wbR:.2f} verif {wvR:.2f}")
                if reg_nm == "all" and snm == "all":
                    res[lvl] = (bR, vR, vO)
    log("\n=== Pre-declared reading (pooled Days 1-3, all regions) ===")
    over, notover = [], []
    for lvl in (1, 2):
        los, his = [], []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            bs = []
            for _ in range(1000):
                idx = np.concatenate([pos[u] for u in rng.choice(ud, len(ud))])
                a = stats(idx, lvl, "all", allsel)
                bs.append(a["R"][0] / max(a["R"][1], 1))
            lo, hi = np.percentile(bs, [2.5, 97.5]); los.append(lo); his.append(hi)
            log(f"  {LV[lvl]} seed {seed}: R bias 95% CI [{lo:.2f}, {hi:.2f}]")
        bR, vR, vO = res[lvl]
        c1, c2 = min(los) > 1.25, vR <= 0.75 * vO
        log(f"  {LV[lvl]}: R bias {bR:.2f} (lower bound > 1.25 all seeds: {c1}); verif R {vR:.2f} vs O {vO:.2f} (<= .75x: {c2})")
        over.append(c1 and c2); notover.append(max(his) < 1.25)
    log("=> OVER-FORECAST IN R" if all(over) else ("=> NOT OVER-FORECAST" if all(notover) else "=> MIXED"))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
