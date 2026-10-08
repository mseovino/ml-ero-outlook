"""Collect every number the performance page shows into output/report/report_data.json.

ML and WPC come from our validated scorer (UFVS truth, 2025 forward test + 2026 holdout). CSU-MLP (and a matching
WPC column) come from the scores WPC's verification site prints on its daily images (scripts/read_site_scores.py).
"""
import json

import numpy as np
import pandas as pd

from ero import config as C, grid, verify

OUT = C.OUTPUT / "report"
OUT.mkdir(parents=True, exist_ok=True)
SETS = {"2025": C.PROCESSED / "v3" / "blend_clean_pred.parquet", "2026": C.OUTPUT / "sealed_2026" / "blend_pred_2026.parquet"}
THR = np.array([0.05, 0.15, 0.40, 0.70])
PP = {}
PP_SIGMA = 2.5  # grid cells (~125 km), about the smoothing SPC uses for practically perfect fields


def practically_perfect():
    """Max over CONUS land of the smoothed UFVS field per day: the category the day verified at."""
    from scipy import ndimage as ndi
    from ero import ufvs
    land = grid.land_mask().astype(float)
    norm = ndi.gaussian_filter(land, PP_SIGMA)
    out = {}
    for d, g in ufvs.load().items():
        pp = ndi.gaussian_filter(np.where(land > 0, g.astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        out[d] = float(pp[land > 0].max())
    return out


def load(path):
    df = pd.read_parquet(path)
    df["prob_s"] = verify.smooth_oof(df)
    df = df[(df.wpc_cat >= 0) & (df.valid >= verify.ERO_DEFS_CHANGED)]
    df = verify._apply_ufvs_truth(df)
    df["clim"] = verify._climatology(df)
    df["recal"] = df.groupby(["day", "wpc_cat"]).label.transform("mean")
    df["ml_cat"] = np.searchsorted(THR, df.prob_s.to_numpy(), side="right")
    return df


def main():
    PP.update(practically_perfect())
    res = {"headline": [], "months": [], "rings": [], "regions": [], "bigdays": []}
    for name, path in SETS.items():
        df = load(path)
        y = df.label.to_numpy().astype(float)
        df["e_ml"] = (df.prob_s - y) ** 2
        df["e_wr"] = (df.recal - y) ** 2
        df["e_wn"] = (verify.WPC_NOMINAL[df.wpc_cat.to_numpy()] - y) ** 2
        df["e_cl"] = (df.clim - y) ** 2
        for day, g in df.groupby("day"):
            g = g.copy()
            # fair format: the ML drawn as categories, each given its observed frequency (as WPC best-case is)
            g["e_mc"] = (g.groupby("ml_cat").label.transform("mean") - g.label) ** 2
            bc = g.e_cl.mean()
            daily = g.groupby("valid").agg(ml=("e_ml", "sum"), wr=("e_wr", "sum"), mc=("e_mc", "sum"), cl=("e_cl", "sum"))
            days = daily.index.to_numpy()
            bl = [days[i:i + 14] for i in range(0, len(days), 14)]
            rng = np.random.default_rng(0)
            wins = 0
            for _ in range(1000):
                b = daily.loc[np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])]
                wins += b.mc.sum() < b.wr.sum()
            res["headline"].append(dict(period=name, day=int(day), bss_ml=1 - g.e_ml.mean() / bc,
                                        bss_ml_cat=1 - g.e_mc.mean() / bc,
                                        bss_wpc_best=1 - g.e_wr.mean() / bc, bss_wpc_issued=1 - g.e_wn.mean() / bc,
                                        pct_days_ml_better=float((daily.ml < daily.wr).mean()),
                                        pct_days_mlcat_better=float((daily.mc < daily.wr).mean()),
                                        p_mlcat_better=wins / 1000, n_days=len(daily)))
            m = g.assign(month=g.valid // 100).groupby("month").agg(ml=("e_ml", "mean"), wr=("e_wr", "mean"),
                                                                    cl=("e_cl", "mean"))
            for month, r in m.iterrows():
                res["months"].append(dict(period=name, day=int(day), month=int(month),
                                          bss_ml=1 - r.ml / r.cl, bss_wpc=1 - r.wr / r.cl))
            for src, col in (("ML", "ml_cat"), ("WPC", "wpc_cat")):
                for k, lab in enumerate(["MRGL", "SLGT", "MDT", "HIGH"], start=1):
                    sel = g[col] == k
                    if sel.sum() > 50:
                        res["rings"].append(dict(period=name, day=int(day), source=src, cat=lab,
                                                 obs=float(g.label[sel].mean()), area_pct=float(100 * sel.mean())))
            rg = grid.region_of(grid.LATS[g.iy.values], grid.LONS[g.ix.values])
            for r in grid.REGIONS:
                s = rg == r
                if g.label[s].sum() == 0:
                    continue
                bc_r = g.e_cl[s].mean()
                res["regions"].append(dict(period=name, day=int(day), region=r, bss_ml=1 - g.e_ml[s].mean() / bc_r,
                                           bss_wpc=1 - g.e_wr[s].mean() / bc_r))
            per = g.groupby("valid").agg(ml=("e_mc", "sum"), wr=("e_wr", "sum"), n=("e_ml", "size"),
                                         obs=("label", "mean"), wmax=("wpc_cat", "max"), mlmax=("ml_cat", "max"))
            per["pp"] = [PP.get(int(v), np.nan) for v in per.index]
            for lab, sel in (("All days", per.obs >= 0), ("WPC issued Moderate or High", per.wmax >= 3),
                             ("Verified like a Moderate (PP ≥ 40%)", per.pp >= 0.40),
                             ("Verified like a High (PP ≥ 70%)", per.pp >= 0.70),
                             ("Top 10% flood days", per.obs >= per.obs.quantile(0.9))):
                s = per[sel]
                if len(s):
                    res["bigdays"].append(dict(period=name, day=int(day), subset=lab, n=len(s),
                                               pct_ml_better=float((s.ml < s.wr).mean()),
                                               rel_brier=float(1 - s.ml.sum() / s.wr.sum()),
                                               wpc_had_mdt=float((s.wmax >= 3).mean()),
                                               ml_had_mdt=float((s.mlmax >= 3).mean())))
    site = C.PROCESSED / "site_scores.csv"
    if site.exists():
        sc = pd.read_csv(site)
        piv = sc.pivot_table(index=["valid", "day"], columns="product", values="BSS")
        res["site"] = []
        for day in (1, 2, 3):
            p = piv.xs(day, level="day").dropna()
            row = dict(day=day, n_days=len(p))
            for prod in ("WPC", "CSU_UFVS", "CSU"):
                if prod in p:
                    row[f"mean_bss_{prod}"] = float(p[prod].mean())
                    row[f"median_bss_{prod}"] = float(p[prod].median())
            for prod in ("CSU_UFVS", "CSU"):
                if prod in p and "WPC" in p:
                    row[f"pct_{prod}_better"] = float((p[prod] > p["WPC"]).mean())
            res["site"].append(row)
        res["site_rings"] = []
        for (prod, day), g in sc.groupby(["product", "day"]):
            for lab in ("MRGL", "SLGT", "MDT"):
                v = g[lab].dropna()
                if len(v) >= 5:
                    res["site_rings"].append(dict(source=prod, day=int(day), cat=lab, obs=float(v.mean()), n=len(v)))
        res["site_ml"] = []
        days = set(sc.valid.unique())
        for name, path in SETS.items():
            df = load(path)
            df = df[df.valid.isin(days)]
            y = df.label.to_numpy().astype(float)
            full = load(path)  # categorical ML gets its observed frequency per (day, category) from the full sample
            rate = full.groupby(["day", "ml_cat"]).label.mean()
            mc = np.array([rate.get((d, c), 0.0) for d, c in zip(df.day, df.ml_cat)])
            per = df.assign(ml=(df.prob_s - y) ** 2, wr=(df.recal - y) ** 2, mc=(mc - y) ** 2)                 .groupby(["day", "valid"])[["ml", "wr", "mc"]].sum()
            for day, g in per.groupby(level="day"):
                res["site_ml"].append(dict(period=name, day=int(day), n=len(g), pct_ml_better=float((g.ml < g.wr).mean()),
                                           pct_mlcat_better=float((g.mc < g.wr).mean())))
    (OUT / "report_data.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(pd.DataFrame(res["headline"]).round(3).to_string(index=False))
    print(pd.DataFrame(res["bigdays"]).round(3).to_string(index=False))
    if res.get("site"):
        print(pd.DataFrame(res["site"]).round(3).to_string(index=False))
        print(pd.DataFrame(res["site_ml"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
