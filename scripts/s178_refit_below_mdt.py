"""Section 178: intensity refit below MDT only (VALIDATION.md 178).
    python -m scripts.s178_refit_below_mdt   -> output/s178_refit_below_mdt.txt
Live chain (175, 176 with live CAPE, guard as live) on three calibrations: C0 (live), H1 / H3 (157's C1 / C3 below the
MDT remap point t_d, C0 at and above it), Days 1-3.
"""
import json

import numpy as np

from ero import config as C
from scripts import impact_overlay as IO
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s164_two_tier import init_of
from scripts.support72 import regime_of

OUTF = C.OUTPUT / "s178_refit_below_mdt.txt"
VDIR = C.PROCESSED / "v20_inputs_2run"
EAST = ("NE", "SE", "MDWST")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
CANDS = ["live", "H1", "H3"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def regime(ini, d, L):
    lf, vf = C.PROCESSED / "ingr_inputs" / f"{ini}.npz", VDIR / f"{ini}.npz"
    if not (lf.exists() and vf.exists()):
        return None
    with np.load(lf) as zl, np.load(vf) as zv:
        if f"{d}_cape_max" not in zl.files or f"{d}_r_aifs_pk6" not in zv.files:
            return None
        ratio = np.fmax(zv[f"{d}_r_aifs_pk6"].astype(float), zv[f"{d}_r_ag_pk6"].astype(float))
        return (regime_of(zl[f"{d}_cape_max"].astype(float), ratio) == "R") & L


def chain(c, raw, aifs, sev, d, model, R):
    from scripts.s133_d45 import TAU
    t, _ = IO.day_rules(model, d)
    cal = IO.mdt_remap(c, t)
    fin = IO.rules(cal, model, raw, aifs, d, R)
    if sev is not None and d in TAU:
        fin = IO.sev_override(fin, cal, sev, TAU[d])
    return fin


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    base = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    base["rules"].pop("guard_R", None)
    models = {g: base for g in CANDS}
    ML, REG = S.ml_grids(), S.regions()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    GA = {"H1": to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C1"], ML),
          "H3": to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C3"], ML)}

    def hyb(k, g):
        c0 = GC[k]
        if g == "live":
            return c0
        t = IO.day_rules(base, k[1])[0]
        return np.where(np.isfinite(c0) & (c0 >= t), c0, np.minimum(GA[g][k], t - 1e-6))
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    log(f"Section 178: {len(keys)} Days 1-3 grids; live rules M_t_day {base['rules'].get('M_t_day')}, M_t_R {base['rules'].get('M_t_R')}")
    # check: with R = None the chain equals the backtest shadow (no regime rules)
    bad = sum(not np.allclose(np.nan_to_num(chain(GC[k], ML[k], AI.get(k), SV.get(k), k[1], base, None), nan=-1),
                              np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], base), nan=-1)) for k in keys[::40])
    log(f"  chain check vs s133 shadow on {len(keys[::40])} grids: {bad} mismatches")
    if bad:
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raise SystemExit("chain check failed")
    EASTM = np.isin(REG, EAST) & L
    nc = len(CANDS)
    A = np.zeros((len(keys), nc, 3, 3))    # level (MRGL+, SLGT+, MDT+) x (hits, fcst, obs), all cells
    E = np.zeros((len(keys), nc, 2, 3))    # East R: MRGL+, SLGT+
    LOST = np.zeros((nc, 2))
    noreg, mdt_ok = 0, True
    for i, k in enumerate(keys):
        v, d = k
        R = regime(init_of(v, d), d, L)
        if R is None:
            noreg += 1
        pp = np.asarray(PP[v])
        fs = [np.nan_to_num(chain(hyb(k, g), ML[k], AI.get(k), SV.get(k), d, models[g], R), nan=0.0) for g in CANDS]
        for j, f in enumerate(fs):
            for li, (thr, lv) in enumerate(((0.05, 1), (0.15, 2), (0.40, 3))):
                fm, o = (f >= thr) & L, (pp >= lv) & L
                A[i, j, li] = [(fm & o).sum(), fm.sum(), o.sum()]
                if li < 2 and R is not None:
                    E[i, j, li] = [(fm & o & R & EASTM).sum(), (fm & R & EASTM).sum(), (o & R & EASTM).sum()]
                    LOST[j, li] += ((pp >= lv) & L & (fs[0] >= thr) & (f < thr)).sum()
            mdt_ok &= bool(((f >= 0.40) == (fs[0] >= 0.40)).all())
    log(f"  grids without regime inputs (live chain): {noreg}; MDT+ unchanged: {mdt_ok}")
    kd = np.array([k[1] for k in keys])
    days = np.array([k[0] for k in keys])
    cool = np.array([(k[0] // 100 % 100) in COOL for k in keys])
    csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)
    bias = lambda a: a[..., 1] / np.maximum(a[..., 2], 1)
    pod = lambda a: a[..., 0] / np.maximum(a[..., 2], 1)
    score = lambda a: (csi(a[..., 0, :]) + csi(a[..., 1, :])) / 2
    for li, nm in ((0, "MRGL+"), (1, "SLGT+")):
        log(f"\n=== {nm} vs PP, all cells (CSI / bias / POD) ===")
        for lab, sel in [("Days 1-3", kd > 0)] + [(f"Day {d}", kd == d) for d in (1, 2, 3)] + [("cool", cool), ("warm", ~cool)]:
            a = A[sel].sum(0)[:, li]
            log(f"  {lab:8s}: " + "; ".join(f"{g} {csi(a[j]):.4f}/{bias(a[j]):.2f}/{pod(a[j]):.2f}" for j, g in enumerate(CANDS)))
        log(f"  East R cells:")
        for lab, sel in [("Days 1-3", kd > 0), ("cool", cool), ("warm", ~cool)]:
            e = E[sel].sum(0)[:, li]
            log(f"    {lab:8s}: " + "; ".join(f"{g} {csi(e[j]):.3f}/{bias(e[j]):.2f}/{pod(e[j]):.2f}" for j, g in enumerate(CANDS)))
        log(f"  PP {nm} cells in R no longer covered: " + ", ".join(f"{g} {int(LOST[j, li])}" for j, g in enumerate(CANDS) if j))
    log("\n=== Criteria and selection (score = mean of MRGL+ and SLGT+ CSI) ===")
    ud = np.unique(days)
    pos = {u: np.flatnonzero(days == u) for u in ud}
    s0 = score(A.sum(0)[0])
    log(f"  live score {s0:.4f}")
    ok = {}
    for j in range(1, nc):
        dl = [[csi(A[kd == d].sum(0)[j, li]) - csi(A[kd == d].sum(0)[0, li]) for d in (1, 2, 3)] for li in (0, 1)]
        gain = score(A.sum(0)[j]) - s0
        los = []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            bs = []
            for _ in range(1000):
                idx = np.concatenate([pos[u] for u in rng.choice(ud, len(ud))])
                a = A[idx].sum(0)
                bs.append(score(a[j]) - score(a[0]))
            los.append(np.percentile(bs, 2.5))
        ok[j] = gain > 0.002 and min(los) > 0 and min(min(x) for x in dl) >= -0.005 and mdt_ok
        log(f"  {CANDS[j]}: score {score(A.sum(0)[j]):.4f} ({gain:+.4f}); by lead MRGL+ {', '.join(f'{x:+.4f}' for x in dl[0])}, "
            f"SLGT+ {', '.join(f'{x:+.4f}' for x in dl[1])}; 95% lower bounds {', '.join(f'{x:+.4f}' for x in los)} -> {'PASS' if ok[j] else 'fails'}")
    cand = [j for j in ok if ok[j]]
    if not cand:
        log("\n=> FAIL: no candidate passes; recorded, no change")
    else:
        best = max(score(A.sum(0)[j]) for j in cand)
        j = 1 if 1 in cand and score(A.sum(0)[1]) >= best - 0.001 else max(cand, key=lambda j: score(A.sum(0)[j]))
        log(f"\n=> PASS: {CANDS[j]}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
