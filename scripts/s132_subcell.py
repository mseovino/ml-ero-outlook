"""Section 132: sub-cell features for the impact-scale calibration (VALIDATION.md 132).
    python -m scripts.s132_subcell terrain   -> data/processed/s132_terrain.npz (relief_log, slope_p90; static)
    python -m scripts.s132_subcell ffg       -> data/processed/s132_ffg.npz (dates, p5_in, f_lt1 for 3-h FFG; daily 00Z)
    python -m scripts.s132_subcell run       -> output/s132_subcell.txt
"""
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, grid

TERR = C.PROCESSED / "s132_terrain.npz"
FFGF = C.PROCESSED / "s132_ffg.npz"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def terrain():
    """Per 0.5-deg cell (center +/- .25 deg), land pixels of ETOPO1 (altitude > 0): log(1 + elevation std, m) and the 90th
    percentile of slope (%), slope from centred differences on the 1-arcmin grid."""
    import xarray as xr
    d = xr.open_dataset(C.RAW / "dem_etopo1" / "etopo1_conus.nc")
    z = d["altitude"].values.astype(np.float64)
    la, lo = d["latitude"].values, d["longitude"].values
    dy = 6371000 * np.deg2rad(abs(la[1] - la[0]))
    dx = 6371000 * np.deg2rad(abs(lo[1] - lo[0])) * np.cos(np.deg2rad(la))[:, None]
    gy, gx = np.gradient(z)
    slope = 100 * np.hypot(gx / dx, gy / dy)
    iy = np.rint((grid.LATS[0] - la) / C.RES).astype(int)
    ix = np.rint((lo - grid.LONS[0]) / C.RES).astype(int)
    rel = np.full((grid.NY, grid.NX), np.nan)
    sp = np.full((grid.NY, grid.NX), np.nan)
    for j in range(grid.NY):
        rows = np.flatnonzero(iy == j)
        if not len(rows):
            continue
        for i in range(grid.NX):
            cols = np.flatnonzero(ix == i)
            if not len(cols):
                continue
            zz = z[np.ix_(rows, cols)]
            land = zz > 0
            if land.sum() < 10:
                continue
            rel[j, i] = np.log1p(zz[land].std())
            sp[j, i] = np.percentile(slope[np.ix_(rows, cols)][land], 90)
    np.savez_compressed(TERR, relief_log=rel.astype(np.float32), slope_p90=sp.astype(np.float32))
    L = grid.land_mask()
    print(f"wrote {TERR}: land cells with values {int(np.isfinite(rel[L]).sum())} of {int(L.sum())}; "
          f"relief_log {np.nanmin(rel):.2f}..{np.nanmax(rel):.2f}, slope_p90 {np.nanmin(sp):.1f}..{np.nanmax(sp):.1f} %")


def _ffg_one(path):
    import eccodes
    from ero import ffg as F
    out = None
    with open(path, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            try:
                if eccodes.codes_get(h, "stepRange") != "0-3":
                    continue
                v = eccodes.codes_get_values(h)
                flat = F._cell_index(h)
                ok = (flat >= 0) & (v > 0) & (v < 2000)
                p5 = np.full(grid.NY * grid.NX, np.nan, np.float32)
                f1 = np.full(grid.NY * grid.NX, np.nan, np.float32)
                order = np.argsort(flat[ok], kind="stable")
                cells, vals = flat[ok][order], v[ok][order]
                b = np.flatnonzero(np.diff(cells)) + 1
                for c, ch in zip(cells[np.r_[0, b]], np.split(vals, b)):
                    p5[c] = np.percentile(ch, 5) / 25.4
                    f1[c] = (ch < 25.4).mean()
                out = (p5.reshape(grid.NY, grid.NX), f1.reshape(grid.NY, grid.NX))
            finally:
                eccodes.codes_release(h)
    return out


def ffg():
    files = sorted((C.RAW / "ffg").glob("5kmffg_*00.grb2"))
    dates, P5, F1 = [], [], []
    with ProcessPoolExecutor(4) as ex:
        for p, r in zip(files, ex.map(_ffg_one, files, chunksize=8)):
            if r is None:
                continue
            dates.append(int(p.stem.split("_")[1][:8]))
            P5.append(r[0]); F1.append(r[1])
    np.savez_compressed(FFGF, dates=np.array(dates), p5_in=np.array(P5, np.float16), f_lt1=np.array(F1, np.float16))
    print(f"wrote {FFGF}: {len(dates)} days {dates[0]}..{dates[-1]} of {len(files)} files")


def _fit(R, OC, cw, strata, ust, sel_days, extra=None):
    """Overlay candidate C (s115_overlay.candidates, leave-one-month-out) with optional extra columns: each extra enters
    as a main effect and as an interaction with logit p. extra: [n, k] standardized array or None."""
    from sklearn.linear_model import LogisticRegression
    from scripts.s115_overlay import iso_fit
    n = len(R["p"])
    out = np.full(n, np.nan, np.float32)
    months = np.unique(R["month"])
    coefs = []
    for d in sel_days:
        md = R["d"] == d
        for mth in months:
            te, tr = md & (R["month"] == mth), md & (R["month"] != mth)
            if not te.any():
                continue
            tot = sum(v for k, v in OC.items() if k != mth)
            g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
            fac = np.log((tot[:, 0] + 5 * g) / (tot[:, 1] + 5))
            cell_fac = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))

            def X(s):
                lp = np.log(np.clip(R["p"][s], 1e-3, 0.999) / (1 - np.clip(R["p"][s], 1e-3, 0.999)))
                oh = (strata[s][:, None] == ust[None, :]).astype(np.float32)
                cols = [lp, R["u"][s], R["d30"][s], cell_fac[R["cell"][s]], oh]
                if extra is not None:
                    cols += [extra[s], extra[s] * lp[:, None]]
                return np.column_stack(cols)

            lr = LogisticRegression(C=1.0, max_iter=500 if extra is None else 2000)
            xtr = X(tr)
            lr.fit(xtr, R["y"][tr])
            rc = iso_fit(lr.predict_proba(xtr)[:, 1], R["y"][tr])
            out[te] = rc.predict(lr.predict_proba(X(te))[:, 1])
            coefs.append(lr.coef_[0])
    return out, coefs


def run():
    import json
    from scripts import s114_scorecard as S
    from scripts import impact_overlay as IO
    from scripts.s115_overlay import init_map, office_counts, rows, to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s127_mdt_tune import chain_v, cnt, csi, remap
    from scripts.s124_pp import pp_backtest
    dates, T, _ = S.load_truth()
    ML, REG, CWA = S.ml_grids(), S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    assert (zc["v"] == R["v"]).all() and (zc["cell"] == R["cell"]).all()
    OC, cw = office_counts(dates, T, CWA)
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = np.unique(strata)
    log(f"Section 132: sub-cell features in the impact-scale calibration. Rows {len(R['p'])} (Days 1-5; scored Days 1-3)")
    # features
    Z = np.load(TERR)
    rel, slp = Z["relief_log"].ravel(), Z["slope_p90"].ravel()
    Fz = np.load(FFGF)
    fi = {int(v): i for i, v in enumerate(Fz["dates"])}
    p5, f1 = Fz["p5_in"].astype(np.float32), Fz["f_lt1"].astype(np.float32)
    med5, med1 = np.nanmedian(p5, 0).ravel(), np.nanmedian(f1, 0).ravel()
    IM = init_map()
    init = np.array([IM.get((int(v), int(d)), 0) for v, d in zip(R["v"], R["d"])])
    cell = R["cell"]
    a5 = np.full(len(cell), np.nan, np.float32)
    a1 = np.full(len(cell), np.nan, np.float32)
    have = np.array([i in fi for i in init])
    for i0 in np.unique(init[have]):
        m = init == i0
        a5[m] = p5[fi[i0]].ravel()[cell[m]]
        a1[m] = f1[fi[i0]].ravel()[cell[m]]
    a5 = np.where(np.isfinite(a5), a5, med5[cell])
    a1 = np.where(np.isfinite(a1), a1, med1[cell])
    E = np.column_stack([rel[cell], slp[cell], np.log(np.clip(a5, 0.05, None)), a1]).astype(np.float64)
    for j in range(E.shape[1]):
        col = E[:, j]
        col[~np.isfinite(col)] = np.nanmedian(col)
        E[:, j] = (col - col.mean()) / max(col.std(), 1e-9)
    log(f"FFG low tail from the init's 00Z file for {have.mean():.1%} of rows (else the cell's median); "
        f"terrain missing on {int((~np.isfinite(rel[cell])).sum())} rows (filled)")
    days = (1, 2, 3)
    pc, _ = _fit(R, OC, cw, strata, ust, days)
    m3 = R["d"] <= 3
    log(f"check: refit C vs stored s115_C (Days 1-3): max |diff| {float(np.nanmax(np.abs(pc[m3] - zc['p'][m3]))):.2e}")
    pn, coefs = _fit(R, OC, cw, strata, ust, days, E)
    cf = np.array(coefs)
    nm = ["relief", "slope90", "log ffg3 p5", "ffg3 <1in"]
    log("mean coefficients over folds (standardized; main / x logit p): " +
        ", ".join(f"{n} {cf[:, -8 + j].mean():+.3f} / {cf[:, -4 + j].mean():+.3f}" for j, n in enumerate(nm)))
    # ---- Brier vs impact truth I
    y = R["y"].astype(np.float64)
    west = (grid.LON2D.ravel()[cell] <= -104)
    cool = R["season"] == "cool"
    bc, bn = (pc - y) ** 2, (pn - y) ** 2

    def gain(sel, seeds=(132, 2)):
        v = R["v"][sel]
        ud, inv = np.unique(v, return_inverse=True)
        sc, sn, nn = (np.bincount(inv, w, len(ud)) for w in (bc[sel], bn[sel], np.ones(sel.sum())))
        g = (sc.sum() - sn.sum()) / sc.sum()
        cis = []
        for s in seeds:
            rng = np.random.default_rng(s)
            bs = []
            for _ in range(1000):
                j = rng.integers(0, len(ud), len(ud))
                bs.append((sc[j].sum() - sn[j].sum()) / sc[j].sum())
            cis.append(np.percentile(bs, [2.5, 97.5]))
        return g, cis, sc.sum() / nn.sum(), sn.sum() / nn.sum()

    def show(lab, sel):
        g, cis, b0, b1 = gain(sel)
        log(f"  {lab:22s} Brier C {b0:.5f} -> new {b1:.5f}  gain {g:+.2%}  CI seed132 [{cis[0][0]:+.2%}, {cis[0][1]:+.2%}]"
            f"  seed2 [{cis[1][0]:+.2%}, {cis[1][1]:+.2%}]")
        return g, cis

    log("\nOut-of-fold Brier vs impact truth I (gain = relative improvement over C):")
    g1, c1 = show("Days 1-3 pooled", m3)
    perday = {d: show(f"Day {d}", R["d"] == d) for d in days}
    g2, c2 = show("West (lon <= -104)", m3 & west)
    show("East", m3 & ~west)
    gw, _ = show("warm (Jun-Sep)", m3 & ~cool)
    gc, _ = show("cool (Oct-May)", m3 & cool)
    p1 = g1 > 0 and all(ci[0] > 0 for ci in c1) and all(perday[d][0] > -0.005 for d in days)
    p2 = all(ci[0] > 0 for ci in c2)
    p3 = gw > -0.005 and gc > -0.005
    # ---- after the chain, CSI vs PP v5
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    sub = {k: x[m3] for k, x in R.items()}
    GC, GN = to_grids(sub, pc[m3], ML), to_grids(sub, pn[m3], ML)
    AI, SV = aifs_grids(list(GC)), sev_grids()
    PP = pp_backtest({k[0] for k in GC})
    p4 = True
    log("\nAfter the shadow chain (as deployed, incl. the Day 3 MDT rule), CSI vs PP v5:")
    for d in days:
        K = [k for k in GC if k[1] == d and k[0] in PP]
        t, dn = IO.day_rules(model, d)
        A = {nm_: np.array([cnt(chain_v(remap(G[k], t), ML[k], AI.get(k), SV.get(k), d, model, dn), PP[k[0]]) for k in K], float).sum(0)
             for nm_, G in (("C", GC), ("new", GN))}
        ds, dm = csi(A["new"], 0) - csi(A["C"], 0), csi(A["new"], 3) - csi(A["C"], 3)
        ok = ds >= -0.005 and dm >= -0.01
        p4 &= ok
        log(f"  Day {d}: SLGT+ {csi(A['C'], 0):.3f} -> {csi(A['new'], 0):.3f} ({ds:+.3f}); MDT+ {csi(A['C'], 3):.3f} -> "
            f"{csi(A['new'], 3):.3f} ({dm:+.3f}) {'ok' if ok else 'FAIL'}")
    log(f"\nCriteria C+F1F2: (1) pooled {'pass' if p1 else 'FAIL'}; (2) West {'pass' if p2 else 'FAIL'}; "
        f"(3) seasons {'pass' if p3 else 'FAIL'}; (4) PP v5 CSI {'pass' if p4 else 'FAIL'} => {'PASS' if p1 and p2 and p3 and p4 else 'FAIL'}")
    log("F3 (burn scars): not run (perimeter download pending approval).")
    np.savez_compressed(C.PROCESSED / "s132_preds.npz", v=R["v"][m3], d=R["d"][m3], cell=cell[m3], p_c=pc[m3], p_new=pn[m3])
    (C.OUTPUT / "s132_subcell.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"terrain": terrain, "ffg": ffg, "run": run}[sys.argv[1]]()
