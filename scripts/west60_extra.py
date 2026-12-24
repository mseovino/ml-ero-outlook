"""Section 60 promised reports: full-data map fits (CAPE 500 must reproduce the deployed 36c map), WEST Oct-May MDT
counts / hit rates on the evaluation set, and the 2026-10-28 Days 2-3 live replay."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import datetime as dt, json
import numpy as np
from ero import config as C, grid


def main():
    from scripts import hfa
    from scripts.early_detect import CACHE
    from scripts.ec_instability import COOL
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    from scripts import live_modelb as LM
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    q = fr.copy(); q["label"] = yw[q.k.values]
    cfg = json.loads(LM.LOWRATE.read_text())
    dep = cfg["seasonal"]["WEST"]["maps"]
    maps = {}
    for lim in (500, 1000, None):
        for day in (1, 2, 3):
            d = q[(q.day == day) & (q.p_v20 >= 0.05) & (q.region == "WEST") & q.month.isin(COOL)]
            if day == 1:
                from scripts.lowrate_cal import regime
                m = regime(1, d).to_numpy()
            else:
                m = ((d.r_ag_pk6 < 0.5) & (d.r_aifs_pk6 < 0.5)).to_numpy()
                if lim is not None:
                    m = m & (d.cape_max < lim).to_numpy()
            d = d[m]
            maps[(lim, day)] = fit_map(d.p_v20.values, d.label.values, d.valid.values)
            print(f"map CAPE<{lim} day {day}: n={len(d)} a,b={maps[(lim, day)]}  deployed={dep[str(day)]}")
    for lim in (500,):
        for day in (1, 2, 3):
            print(f"  reproduction day {day}: max |param diff| {np.abs(np.array(maps[(lim, day)]) - np.array(dep[str(day)])).max():.2e}")

    # Evaluation set: WEST Oct-May >= 40% counts and hit rates, Days 1-3
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(z["p_v20"])); imp[fr.k.values] = lab
    sel = (fr.region == "WEST").to_numpy() & fr.month.isin(COOL).to_numpy() & (fr.day <= 3).to_numpy()
    kk = fr.k.values[sel]
    for name in ("current", "Gm", "W1k", "Wr"):
        p = np.load(C.PROCESSED / f"early_detect_preds_s60_{name}.npz")["p_v20"][kk]
        mdt = p >= 0.40
        print(f"WEST Oct-May >= 40% (Days 1-3) {name:8s}: cell-days {int(mdt.sum())}, v2w hit {yw[kk][mdt].mean():.3f}, "
              f"impact hit {imp[kk][mdt].mean():.3f}; 15-40%: {int(((p >= 0.15) & ~mdt).sum())}")

    # 2026-10-28 live replay, Days 2-3 (valid Oct 29 / Oct 30)
    init = dt.datetime(2026, 10, 28)
    ii = 20261028
    v = np.load(LM.V20_INPUTS / f"{ii}.npz")
    from scripts.ne_fix import OUT_DIR as INGR
    ing = np.load(INGR / f"{ii}.npz")
    grp = group_of(grid.LAT2D, grid.LON2D)
    L = grid.land_mask()
    az = (grid.LAT2D > 31) & (grid.LAT2D < 37.2) & (grid.LON2D > -115) & (grid.LON2D < -109) & L
    for day in (2, 3):
        pa = np.load(f"output/live/{init:%Y%m%d}/day{day}_v20.npz")["prob"].astype(float)
        fin = np.load(f"output/live/{init:%Y%m%d}/day{day}_modelb20.npz")["prob"]
        g = lambda k: v[f"{day}_{k}"].astype(float) if f"{day}_{k}" in v.files else np.full(pa.shape, np.nan)
        cape = ing[f"{day}_cape_max"].astype(float)
        ag, ai = g("r_ag_pk6"), g("r_aifs_pk6")
        with np.errstate(invalid="ignore"):
            ok = np.where(np.isfinite(ag), ag < 0.5, True) & np.where(np.isfinite(ai), ai < 0.5, True) & (np.isfinite(ag) | np.isfinite(ai))
            rate = np.fmax(ai * g("ffg6"), ag * g("ffg6"))
        out = {}
        for name, lim in (("current", 500), ("W1k", 1000), ("Wr", None)):
            m = ok & (pa >= 0.05) & (grp == "WEST")
            if lim is not None:
                m &= cape < lim
            a, b = (dep[str(day)] if name == "current" else maps[(lim, day)])
            o = pa.copy(); o[m] = apply_map(pa[m], a, b, True)
            o, info = LM.doctrine(init, day, o.astype(np.float32), np.zeros_like(pa, np.float32), None, False)
            out[name] = o.astype(float)
        gm = out["current"].copy()
        with np.errstate(invalid="ignore"):
            cap = (grp == "WEST") & (gm >= 0.40) & ~(rate >= 25.4)
        gm[cap] = 0.39
        out["Gm"] = gm
        # reproduction of the live first guess (Model B gate / small-area rule can differ only where they acted)
        dd = np.abs(out["current"] - fin)[L]
        print(f"Day {day}: replayed current vs live first guess: max |diff| {dd.max():.3f}, cells differing > 1e-6: {int((dd > 1e-6).sum())}")
        for name, o in out.items():
            print(f"  Day {day} {name:8s}: AZ box max {o[az].max():.2f}, AZ cells >= 40% {int((o[az] >= 0.40).sum())}, "
                  f">= 15% {int((o[az] >= 0.15).sum())}; WEST >= 40% {int(((o >= 0.40) & (grp == 'WEST') & L).sum())}")
        sel = az & (pa >= 0.40)
        print(f"  Day {day} AZ cells with v2.0 >= 40%: n={int(sel.sum())}, CAPE {np.nanmin(cape[sel]) if sel.any() else np.nan:.0f}-{np.nanmax(cape[sel]) if sel.any() else np.nan:.0f}, "
              f"rate {np.nanmin(rate[sel]) if sel.any() else np.nan:.1f}-{np.nanmax(rate[sel]) if sel.any() else np.nan:.1f} mm, in rate regime {int((ok & sel).sum())}")


if __name__ == "__main__":
    main()
