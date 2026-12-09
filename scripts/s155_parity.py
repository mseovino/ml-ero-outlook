"""Section 155 parity: the live nudger path (scripts/impact_nudger) vs the training cache, Jun-Sep 2026 inits.
(1) the 17 EXTRA inputs rebuilt from the per-init files vs the cache rows; (2) the Candidate C logit path reproduces
impact_overlay.calibrate exactly; (3) nudged probabilities with rebuilt inputs vs cache inputs (max |diff| < 1e-4).
    python -m scripts.s155_parity   -> output/s155_parity.txt
"""
import datetime as dt
import json

import numpy as np

from ero import config as C, grid
from scripts import impact_nudger as N
from scripts.impact_overlay import _feats, _strata_grid, calibrate
from scripts.s152_stage2 import NDIR

RES = C.PROCESSED / "research" / "impact_nudger"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    model = json.loads((C.MODELS / "impact_overlay.json").read_text())
    m = np.load(NDIR / "meta_d13.npz")
    xe, xu = np.load(NDIR / "X_extra_d13.npy", mmap_mode="r"), np.load(NDIR / "X_u2_d13.npy", mmap_mode="r")
    en = m["extra_names"].tolist()
    un = json.loads((C.MODELS / "stack_v20_hfa_u_2run.json").read_text())["feats"]
    from scripts import s114_scorecard as S
    ML = S.ml_grids()
    U = np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"]
    fac = np.array(model["cell_factor"], float).reshape(grid.NY, grid.NX)
    inits = sorted({int(i) for i in np.unique(m["init"]) if 20260601 <= i <= 20260929})[::4]
    worst = {k: 0.0 for k in N.EXTRA}
    zmax, pmax, n = 0.0, 0.0, 0
    for init in inits:
        s = str(init)
        ld = lambda sub: np.load(C.PROCESSED / sub / f"{s}.npz") if (C.PROCESSED / sub / f"{s}.npz").exists() else None
        v20, ingr, ec, ece, v12 = (ld(x) for x in ("v20_inputs_2run", "ingr_inputs", "ec_cape", "ec_ens_cape", "v12_inputs"))
        dry = ld("dryness")
        d30g = np.nan_to_num(dry["d30"]) if dry is not None else np.zeros((grid.NY, grid.NX))
        for day in (1, 2, 3):
            valid = int((dt.datetime.strptime(s, "%Y%m%d") + dt.timedelta(days=day - 1)).strftime("%Y%m%d"))
            if (valid, day) not in ML:
                continue
            ag = v12[f"{day}_aigefs_mean"].astype(np.float32) if (v12 is not None and f"{day}_aigefs_mean" in v12.files) else None
            F = N.extra_grids(day, v20, ingr, ec, ece, ag)
            sel = np.where((m["init"] == init) & (m["day"] == day))[0]
            iy, ix = m["iy"][sel], m["ix"][sel]
            for k in N.EXTRA:
                a, b = F[k][iy, ix], np.asarray(xe[sel, en.index(k)])
                both = np.isfinite(a) & np.isfinite(b)
                mis = int((np.isfinite(a) != np.isfinite(b)).sum())
                dk = float(np.max(np.abs(a[both] - b[both]) / np.maximum(np.abs(b[both]), 1.0))) if both.any() else 0.0
                worst[k] = max(worst[k], dk + mis)
            # Candidate C logit on the grid vs impact_overlay.calibrate
            p = ML[(valid, day)]
            mm = np.isfinite(p) & S.LAND
            regs = np.array(model["cell_region"], object).reshape(grid.NY, grid.NX)
            st = _strata_grid(valid, regs)
            X = _feats(p[mm], U[mm], d30g[mm], fac[mm], st[mm], model["strata"])
            dm = model["days"][str(day)]
            z = X @ np.array(dm["coef"]) + dm["intercept"]
            ref = calibrate(p, day, valid, d30g, model)
            zmax = max(zmax, float(np.max(np.abs(np.interp(N.sig(z), dm["iso_x"], dm["iso_y"]) - ref[mm]))))
            # nudged: rebuilt EXTRA vs cache EXTRA (U2 from the cache in both)
            cell = {c: j for j, c in enumerate(iy.astype(int) * grid.NX + ix.astype(int))}
            flat = np.flatnonzero(mm.ravel())
            j = np.array([cell.get(c, -1) for c in flat])
            ok = j >= 0
            u2 = np.full((len(flat), len(N.U2)), np.nan, np.float32)
            u2[ok] = np.asarray(xu[sel[j[ok]]][:, [un.index(k) for k in N.U2]])
            ex_live = np.column_stack([F[k].ravel()[flat] for k in N.EXTRA])
            ex_cache = np.full_like(ex_live, np.nan)
            ex_cache[ok] = np.asarray(xe[sel[j[ok]]][:, [en.index(k) for k in N.EXTRA]])
            args = (p[mm], z, fac[mm], d30g[mm], U[mm], valid // 100 % 100, day)
            a = N.apply(*args, np.hstack([ex_live, u2]), d=RES)
            b = N.apply(*args, np.hstack([ex_cache, u2]), d=RES)
            pmax = max(pmax, float(np.max(np.abs(a - b))))
            n += 1
    log(f"Section 155 parity on {n} Jun-Sep 2026 grids ({len(inits)} inits, every 4th)")
    log("(1) EXTRA inputs, max relative diff + missing mismatches: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    log(f"(2) Candidate C logit path vs impact_overlay.calibrate: max |diff| {zmax:.2e}")
    log(f"(3) nudged probability, rebuilt vs cache inputs: max |diff| {pmax:.2e} -> {'PASS' if pmax < 1e-4 else 'FAIL'}")
    (C.OUTPUT / "s155_parity.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")



def missing():
    """Missing-input sensitivity on the same grids: share of nudged MDT (>= .40) cells kept when inputs drop out."""
    import pandas as pd
    model = json.loads((C.MODELS / "impact_overlay.json").read_text())
    m = np.load(NDIR / "meta_d13.npz")
    xe, xu = np.load(NDIR / "X_extra_d13.npy", mmap_mode="r"), np.load(NDIR / "X_u2_d13.npy", mmap_mode="r")
    en = m["extra_names"].tolist()
    un = json.loads((C.MODELS / "stack_v20_hfa_u_2run.json").read_text())["feats"]
    from scripts import s114_scorecard as S
    ML = S.ml_grids()
    U = np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"]
    fac = np.array(model["cell_factor"], float).reshape(grid.NY, grid.NX)
    regs = np.array(model["cell_region"], object).reshape(grid.NY, grid.NX)
    E = lambda ks: [N.EXTRA.index(k) for k in ks]
    drops = {"ECMWF CAPE (HRES + ENS)": E(["comb_cape_max", "ec_ens_cape_mean", "aifs_pk6_x_logcape"]),
             "AIGEFS (mean, std)": E(["aifs_minus_ag_qpf24h"]) + [17 + N.U2.index("aigefs_std")],
             "ingredients (ne_fix)": E(["cl_speed", "corfidi", "llj_speed", "rain_motion", "peak_frac", "pwat_mean"]),
             "HRRR (Day 1)": E(["hrrr_minus_aifs_24h"]) + [17 + N.U2.index("r_hrrr_pk1"), 17 + N.U2.index("r_hrrr_pk3")],
             "all 23 physics inputs": list(range(23))}
    tot = {k: [0, 0, 0] for k in ["Candidate C"] + list(drops)}
    inits = sorted({int(i) for i in np.unique(m["init"]) if 20260601 <= i <= 20260929})[::4]
    for init in inits:
        s = str(init)
        dry = np.load(C.PROCESSED / "dryness" / f"{s}.npz") if (C.PROCESSED / "dryness" / f"{s}.npz").exists() else None
        d30g = np.nan_to_num(dry["d30"]) if dry is not None else np.zeros((grid.NY, grid.NX))
        for day in (1, 2, 3):
            valid = int((dt.datetime.strptime(s, "%Y%m%d") + dt.timedelta(days=day - 1)).strftime("%Y%m%d"))
            if (valid, day) not in ML:
                continue
            p = ML[(valid, day)]
            mm = np.isfinite(p) & S.LAND
            sel = np.where((m["init"] == init) & (m["day"] == day))[0]
            cell = {c: j for j, c in enumerate(m["iy"][sel].astype(int) * grid.NX + m["ix"][sel].astype(int))}
            flat = np.flatnonzero(mm.ravel())
            j = np.array([cell.get(c, -1) for c in flat]); ok = j >= 0
            ph = np.full((len(flat), 23), np.nan, np.float32)
            ph[ok, :17] = np.asarray(xe[sel[j[ok]]][:, [en.index(k) for k in N.EXTRA]])
            ph[ok, 17:] = np.asarray(xu[sel[j[ok]]][:, [un.index(k) for k in N.U2]])
            X = _feats(p[mm], U[mm], d30g[mm], fac[mm], _strata_grid(valid, regs)[mm], model["strata"])
            dm = model["days"][str(day)]
            z = X @ np.array(dm["coef"]) + dm["intercept"]
            args = (p[mm], z, fac[mm], d30g[mm], U[mm], valid // 100 % 100, day)
            full = N.apply(*args, ph, d=RES) >= 0.40
            cc = np.interp(N.sig(z), dm["iso_x"], dm["iso_y"]) >= 0.40
            tot["Candidate C"][0] += (cc & full).sum(); tot["Candidate C"][1] += full.sum(); tot["Candidate C"][2] += cc.sum()
            for k, cols in drops.items():
                q = ph.copy(); q[:, cols] = np.nan
                a = N.apply(*args, q, d=RES) >= 0.40
                tot[k][0] += (a & full).sum(); tot[k][1] += full.sum(); tot[k][2] += a.sum()
    log("\nMissing-input check (nudged MDT >= .40 cells, same grids): overlap with full-input MDT / full MDT cells / degraded MDT cells")
    for k, (o, f, a) in tot.items():
        log(f"  {k}: kept {o / max(f, 1):.0%} of {f} full-input MDT cells; degraded run has {a} MDT cells")
    with open(C.OUTPUT / "s155_parity.txt", "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines[-(len(tot) + 1):]) + "\n")


if __name__ == "__main__":
    import sys
    missing() if "missing" in sys.argv[1:] else main()
