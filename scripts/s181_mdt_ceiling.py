"""Section 181: MDT ceiling for low instability and low rain rate, by season and East / West (VALIDATION.md 181).
    python -m scripts.s181_mdt_ceiling   -> output/s181_mdt_ceiling.txt
Backtest: s157 C0 through the live chain exactly as s179 (Days 1-3 with 176 regime line and 178 H1; Days 4-5 via s133).
Rule (after the chain): land cell with final in [.40, .70), CAPE_max < c and peak 6-h rain / FFG6 < x -> .39.
"""
import json

import numpy as np

from ero import config as C
from scripts import impact_overlay as IO
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s164_two_tier import init_of
from scripts.s178_refit_below_mdt import chain, regime

OUTF = C.OUTPUT / "s181_mdt_ceiling.txt"
VDIR, IDIR, DDIR = C.PROCESSED / "v20_inputs_2run", C.PROCESSED / "ingr_inputs", C.PROCESSED / "d45_inputs"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
CS, XS = (100, 250, 500), (0.35, 0.50, 0.75)
CANDS = [(c, x) for c in CS for x in XS]
STRATA = ("East cool", "East warm", "West cool", "West warm")
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def ingredients(ini, d):
    """(cape, ratio) for lead d from the run's input files, or (None, None)."""
    vf = VDIR / f"{ini}.npz"
    if not vf.exists():
        return None, None
    with np.load(vf) as zv:
        if d <= 3:
            lf = IDIR / f"{ini}.npz"
            if not lf.exists() or f"{d}_r_aifs_pk6" not in zv.files:
                return None, None
            with np.load(lf) as zl:
                if f"{d}_cape_max" not in zl.files:
                    return None, None
                cape = zl[f"{d}_cape_max"].astype(float)
            return cape, np.fmax(zv[f"{d}_r_aifs_pk6"].astype(float), zv[f"{d}_r_ag_pk6"].astype(float))
        if "1_ffg6" not in zv.files:
            return None, None
        ffg = zv["1_ffg6"].astype(float)
    df = DDIR / f"{ini}.npz"
    if not df.exists():
        return None, None
    with np.load(df) as z4:
        if f"{d}_cape_max" not in z4.files:
            return None, None
        pk = np.fmax(z4[f"{d}_ag_peak6"].astype(float), z4[f"{d}_gf_peak6"].astype(float)) * 25.4
        with np.errstate(invalid="ignore", divide="ignore"):
            return z4[f"{d}_cape_max"].astype(float), np.where(ffg > 0, pk / ffg, np.nan)


def ceil(f, cape, r, c, x, L):
    if cape is None:
        return f
    fn = np.nan_to_num(f)
    with np.errstate(invalid="ignore"):
        m = L & (fn >= 0.40) & (fn < 0.70) & np.isfinite(cape) & np.isfinite(r) & (cape < c) & (r < x)
    return np.where(m, 0.39, f), m


csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    model["rules"].pop("guard_R", None)
    ML, REG = S.ml_grids(), S.regions()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    rows = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    GC, G1 = to_grids(rows, z["C0"], ML), to_grids(rows, z["C1"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 5 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids([k for k in keys if k[1] <= 3]), sev_grids()
    WEST = np.isin(REG, ("Pacific", "WEST other")) & L
    EAST = L & ~WEST
    log(f"Section 181: {len(keys)} grids; by lead " + " ".join(f"D{d} {sum(k[1] == d for k in keys)}" for d in range(1, 6)))

    def live(k):
        d = k[1]
        if d >= 4:
            return shadow(GC[k], ML[k], None, None, d, model)
        t = IO.day_rules(model, d)[0]
        c0 = GC[k]
        h = np.where(np.isfinite(c0) & (c0 >= t), c0, np.minimum(G1[k], t - 1e-6)) if d in model["rules"].get("H1_days", []) else c0
        return chain(h, ML[k], AI.get(k), SV.get(k), d, model, regime(init_of(*k), d, L))

    nc = len(CANDS) + 1
    # per grid: stratum-region (E/W) x cand x (h, f, o) for MDT+; changed-cell counts; removed cells with PP >= 2
    A = np.zeros((len(keys), 2, nc, 3))
    CH = np.zeros((len(keys), 2, nc), int)
    RM2 = np.zeros((len(keys), 2, nc), int)
    noinp = np.zeros(6, int)
    slgt_ok = True
    for i, k in enumerate(keys):
        v, d = k
        pp = np.asarray(PP[v])
        f = live(k)
        cape, r = ingredients(init_of(v, d), d)
        if cape is None:
            noinp[d] += 1
        o = pp >= 3
        for ri, Rm in enumerate((EAST, WEST)):
            fm = (np.nan_to_num(f) >= 0.40) & Rm
            A[i, ri, 0] = [(fm & o).sum(), fm.sum(), (o & Rm).sum()]
        for j, (c, x) in enumerate(CANDS, 1):
            if cape is None:
                g, m = f, np.zeros_like(L)
            else:
                g, m = ceil(f, cape, r, c, x, L)
            slgt_ok &= bool(((np.nan_to_num(g) >= .15) == (np.nan_to_num(f) >= .15)).all())
            for ri, Rm in enumerate((EAST, WEST)):
                fm = (np.nan_to_num(g) >= 0.40) & Rm
                A[i, ri, j] = [(fm & o).sum(), fm.sum(), (o & Rm).sum()]
                CH[i, ri, j] = (m & Rm).sum()
                RM2[i, ri, j] = (m & Rm & (pp >= 2)).sum()
    log(f"grids without ingredient inputs (unchanged) by lead: {dict(enumerate(noinp))}; MRGL+/SLGT+ unchanged: {slgt_ok}")
    vd = np.array([k[0] for k in keys])
    ld = np.array([k[1] for k in keys])
    cool = np.array([(v // 100 % 100) in COOL for v in vd])
    names = ["live"] + [f"c<{c} x<{x:.2f}" for c, x in CANDS]
    decided = {}
    for sn in STRATA:
        ri = 0 if sn.startswith("East") else 1
        sel = cool if sn.endswith("cool") else ~cool
        Ast, CHs, RMs = A[sel, ri], CH[sel, ri], RM2[sel, ri]
        days, lds = vd[sel], ld[sel]
        tot = Ast.sum(0)
        b13, b45 = Ast[lds <= 3].sum(0), Ast[lds >= 4].sum(0)
        log(f"\n=== {sn}: {sel.sum()} grids; MDT+ vs PP, pooled Days 1-5 (CSI, fcst, hits, obs) | Days 1-3 CSI | Days 4-5 CSI ===")
        ud = np.unique(days)
        pos = {u: np.flatnonzero(days == u) for u in ud}
        passing = []
        for j, n in enumerate(names):
            a = tot[j]
            msg = (f"  {n:16s} CSI {csi(a):.3f} ({csi(a) - csi(tot[0]):+.3f}) fcst {int(a[1]):5d} hits {int(a[0]):4d} obs {int(a[2]):5d} "
                   f"bias {a[1] / max(a[2], 1):.2f} POD {a[0] / max(a[2], 1):.2f} | D1-3 {csi(b13[j]):.3f} | D4-5 {csi(b45[j]):.3f}")
            if j:
                chd = len({days[q] for q in np.flatnonzero(CHs[:, j] > 0)})
                removed, rm2 = int(CHs[:, j].sum()), int(RMs[:, j].sum())
                los = []
                for seed in (0, 1, 2):
                    rng = np.random.default_rng(seed)
                    bs = []
                    for _ in range(1000):
                        idx = np.concatenate([pos[u] for u in rng.choice(ud, len(ud))])
                        s = Ast[idx].sum(0)
                        bs.append(csi(s[j]) - csi(s[0]))
                    los.append(np.percentile(bs, 2.5))
                c1 = csi(a) - csi(tot[0]) >= 0.005 and min(los) > 0
                c2 = csi(b13[j]) >= csi(b13[0]) - 0.01 and csi(b45[j]) >= csi(b45[0]) - 0.01
                c3 = chd >= 10
                ok = c1 and c2 and c3
                if ok:
                    passing.append(j)
                msg += (f"; changed days {chd}, cells removed {removed} (PP>=SLGT {rm2}, {rm2 / max(removed, 1):.0%}); "
                        f"lower bounds {', '.join(f'{q:+.4f}' for q in los)} -> {'ok' if ok else 'fails'} ({int(c1)}{int(c2)}{int(c3)})")
            log(msg)
        if passing:
            best = max(csi(tot[j]) for j in passing)
            near = [j for j in passing if csi(tot[j]) >= best - 0.003]
            ch = min(near, key=lambda j: CHs[:, j].sum())
            decided[sn] = CANDS[ch - 1]
            log(f"  => {sn} PASS: {names[ch]}")
        else:
            log(f"  => {sn} FAIL: no candidate passes")
    log(f"\nDecision (union of passing strata): {decided if decided else 'none; no change'}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
