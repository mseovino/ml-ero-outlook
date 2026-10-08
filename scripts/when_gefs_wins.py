"""On days where GEFS and AIGEFS disagree, are there signs of when GEFS (not the AI) will be right? EXPLORATORY.

Per (init, lead), Days 1-3, upper half of disagreement (1 - corr of GEFS vs AIGEFS P(>1in) maps): which source had
the lower Brier error that day (each isotonic-calibrated per lead, leave-one-month-out). Win rates of the AI split by
candidate signals known at forecast time. Many splits on ~350 cases: treat as leads to test, not rules.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ero import config as C, grid, verify


def main():
    z = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    land = grid.land_mask()
    iy, ix = np.nonzero(land)
    lat, lon = grid.LATS[iy], grid.LONS[ix]
    rows, info = [], {}
    for p in sorted((C.PROCESSED / "v12_inputs").glob("*.npz")):
        init = int(p.stem)
        f = np.load(p)
        a_add = np.load(C.PROCESSED / "v12_addons" / p.name)
        for day in (1, 2, 3):
            v = int((pd.Timestamp(str(init)) + pd.Timedelta(days=day - 1)).strftime("%Y%m%d"))
            if v not in U:
                continue
            g = np.nan_to_num(f[f"{day}_gefs_agree_nmax"].astype(np.float32)[land])
            a = np.nan_to_num(f[f"{day}_aigefs_p25_nmax"].astype(np.float32)[land])
            e = np.nan_to_num(f[f"{day}_aifsens_ep_p25_nmax"].astype(np.float32)[land])
            sd = np.nan_to_num(f[f"{day}_aigefs_std"].astype(np.float32)[land])
            m = (g > 0.1) | (a > 0.1)
            if m.sum() < 20:
                continue
            r_ga, r_ae = np.corrcoef(g[m], a[m])[0, 1], np.corrcoef(a[m], e[m])[0, 1]
            if not (np.isfinite(r_ga) and np.isfinite(r_ae)):
                continue
            w = a + g + 1e-6
            info[(init, day)] = dict(dis=1 - r_ga, ai_ai_corr=r_ae, gefs_conf=float(g[m].mean()),
                                     aigefs_spread=float(sd[m].mean()), lon=float((lon * w).sum() / w.sum()),
                                     tc=bool((a_add[f"{day}_nhc_dist_km"] < 500).any()), month=v // 100 % 100)
            rows.append(pd.DataFrame({"init": init, "day": day, "valid": v, "iy": iy, "ix": ix, "g": g, "a": a,
                                      "label": U[v][land]}))
    df = pd.concat(rows, ignore_index=True)
    y = df.label.to_numpy().astype(float)
    month = (df.valid // 100).to_numpy()
    for src in ("g", "a"):
        out = np.zeros(len(df))
        for d in (1, 2, 3):
            md = (df.day == d).to_numpy()
            for mo in np.unique(month[md]):
                tr, te = md & (month != mo), md & (month == mo)
                out[te] = IsotonicRegression(out_of_bounds="clip").fit(df[src].values[tr], y[tr]).predict(df[src].values[te])
        df["e_" + src] = (out - y) ** 2
    per = df.groupby(["init", "day"])[["e_g", "e_a"]].sum()
    case = pd.DataFrame.from_dict(info, orient="index")
    case.index = pd.MultiIndex.from_tuples(case.index, names=["init", "day"])
    case = case.join(per)
    case["ai_wins"] = case.e_a < case.e_g
    hi = case[case.dis >= case.dis.median()]
    print(f"{len(case)} Day 1-3 maps; upper-half disagreement: {len(hi)}; AI wins {hi.ai_wins.mean():.0%} overall\n")

    def split(name, s, labels):
        print(name)
        for lab, sel in labels:
            sub = hi[sel(hi)]
            if len(sub) >= 15:
                print(f"   {lab:44s} AI wins {sub.ai_wins.mean():.0%}  (n={len(sub)})")
    split("Do AIGEFS and AIFS ENS agree with each other?", None,
          [("AI models agree (corr >= median)", lambda t: t.ai_ai_corr >= t.ai_ai_corr.median()),
           ("AI models disagree with each other", lambda t: t.ai_ai_corr < t.ai_ai_corr.median())])
    split("Season", None, [("warm (May-Sep)", lambda t: t.month.isin([5, 6, 7, 8, 9])),
                           ("cool (Oct-Apr)", lambda t: ~t.month.isin([5, 6, 7, 8, 9]))])
    split("GEFS confidence (mean member agreement where rain is)", None,
          [("GEFS confident (top half)", lambda t: t.gefs_conf >= t.gefs_conf.median()),
           ("GEFS unsure (bottom half)", lambda t: t.gefs_conf < t.gefs_conf.median())])
    split("AIGEFS spread", None, [("AIGEFS tight (bottom half spread)", lambda t: t.aigefs_spread < t.aigefs_spread.median()),
                                  ("AIGEFS spread out (top half)", lambda t: t.aigefs_spread >= t.aigefs_spread.median())])
    split("Where the rain is", None, [("West (centroid west of 105W)", lambda t: t.lon < -105),
                                      ("Central/East", lambda t: t.lon >= -105)])
    split("Tropical system within 500 km", None, [("yes", lambda t: t.tc), ("no", lambda t: ~t.tc)])
    split("Lead", None, [(f"Day {d}", (lambda d: lambda t: t.index.get_level_values("day") == d)(d)) for d in (1, 2, 3)])


if __name__ == "__main__":
    main()
