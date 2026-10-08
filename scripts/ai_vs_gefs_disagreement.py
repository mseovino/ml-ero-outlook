"""When GEFS and the AI ensembles disagree, which verifies better?

Per (init, lead): disagreement = 1 - spatial correlation between GEFS P(>1 in) and AIGEFS P(>1 in) (5x5 nbhd max)
over land cells where either exceeds 10%. Days split into terciles of disagreement. Each source's probability is
isotonic-calibrated (leave-one-month-out) and scored (Brier skill vs climatology, fair categorical format) on each
tercile; AIFS ENS P(>25 mm) is shown too. Sample: 00Z inits 2025-07-02..2026-10-06, Days 1-5, masked full UFVS.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ero import config as C, grid, verify

THR = np.array([0.05, 0.15, 0.40, 0.70])


def main():
    z = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    land = grid.land_mask()
    iy, ix = np.nonzero(land)
    rows, dis = [], {}
    for p in sorted((C.PROCESSED / "v12_inputs").glob("*.npz")):
        init = int(p.stem)
        f = np.load(p)
        for day in (1, 2, 3, 4, 5):
            v = int((pd.Timestamp(str(init)) + pd.Timedelta(days=day - 1)).strftime("%Y%m%d"))
            if v not in U:
                continue
            g = f[f"{day}_gefs_agree_nmax"].astype(np.float32)[land]
            a = f[f"{day}_aigefs_p25_nmax"].astype(np.float32)[land]
            e = f[f"{day}_aifsens_ep_p25_nmax"].astype(np.float32)[land]
            if np.isnan(g).all() or np.isnan(a).all():
                continue
            m = (np.nan_to_num(g) > 0.1) | (np.nan_to_num(a) > 0.1)
            if m.sum() < 20:
                continue
            r = np.corrcoef(np.nan_to_num(g[m]), np.nan_to_num(a[m]))[0, 1]
            if not np.isfinite(r):
                continue  # one map constant over the region: correlation undefined
            dis[(init, day)] = 1 - r
            rows.append(pd.DataFrame({"init": init, "day": day, "valid": v, "iy": iy, "ix": ix, "gefs": np.nan_to_num(g),
                                      "aigefs": np.nan_to_num(a), "aifs": np.nan_to_num(e), "label": U[v][land]}))
    df = pd.concat(rows, ignore_index=True)
    df["dis"] = [dis[(i, d)] for i, d in zip(df.init, df.day)]
    df["clim"] = verify._climatology(df)
    y = df.label.to_numpy().astype(float)
    month = (df.valid // 100).to_numpy()
    for src in ("gefs", "aigefs", "aifs"):
        out = np.zeros(len(df))
        for d in (1, 2, 3, 4, 5):
            md = (df.day == d).to_numpy()
            for mo in np.unique(month[md]):
                tr, te = md & (month != mo), md & (month == mo)
                out[te] = IsotonicRegression(out_of_bounds="clip").fit(df[src].values[tr], y[tr]).predict(df[src].values[te])
        cat = np.searchsorted(THR, out, side="right")
        df["e_" + src] = (pd.Series(y).groupby([df.day.values, cat]).transform("mean").to_numpy() - y) ** 2
    df["e_c"] = (df.clim - y) ** 2
    keys = pd.DataFrame(list(dis.items()), columns=["k", "dis"])
    q = np.quantile(keys.dis.to_numpy(), [1 / 3, 2 / 3])
    df["tercile"] = np.digitize(df.dis.to_numpy(), q)
    names = {0: "GEFS & AIGEFS agree", 1: "middle", 2: "strongly DISAGREE"}
    print(f"{len(dis)} (init, lead) maps; disagreement terciles at {q.round(2)}")
    for (lead_grp, sel) in (("Days 1-3", df.day <= 3), ("Days 4-5", df.day >= 4)):
        print(f"\n{lead_grp}")
        for t in (0, 1, 2):
            g = df[sel & (df.tercile == t)]
            per = g.groupby("valid")[["e_gefs", "e_aigefs", "e_aifs", "e_c"]].sum()
            b = {s: 1 - per["e_" + s].sum() / per.e_c.sum() for s in ("gefs", "aigefs", "aifs")}
            wins = (per.e_aigefs < per.e_gefs).mean()
            print(f"  {names[t]:22s}: BSS GEFS {b['gefs']:.3f} | AIGEFS {b['aigefs']:.3f} | AIFS ENS {b['aifs']:.3f}"
                  f"  (AIGEFS beats GEFS on {wins:.0%} of days, n={len(per)})")


if __name__ == "__main__":
    main()
