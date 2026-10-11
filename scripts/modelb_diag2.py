"""Model B diagnostic 2: profile SLGT / MDT / HIGH days and find, in hindsight, MDTs that looked like HIGHs and SLGTs
that looked like MDTs (by WPC's own HIGH/MDT days).

Day 1 08Z outlooks 2021-2025 with max category >= SLGT. Inside the day's top-category area (land cells): observed
Stage IV cell-max 24-h / 6-h, ratio to Atlas 14 100-yr, share of cells >= 100-yr, area; Storm Events "Flash Flood" +
"Flood" entries within 40 km of the area that day: reports, deaths+injuries, damage.
"Looks like" scores: logistic regression HIGH vs MDT (and MDT vs SLGT) on standardized observed features, out-of-fold
(5-fold) so no day is scored by a model that saw it. Hindsight only - not what was forecastable.
    python -m scripts.modelb_diag2      -> output/modelb_diag2.csv
"""
import datetime as dt

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ero import atlas14, config as C, features3, grid, stage4
from scripts.modelb_diag import damage

L = grid.land_mask()
FEATS = ["max24_in", "max6_in", "maxratio24", "maxratio6", "frac100", "log_cells", "log_reports", "harm", "log_dmg"]


def storm_events():
    import glob
    parts = []
    for f in sorted(glob.glob(str(C.RAW / "StormEvents_details-ftp_v1.0_d202[1-5]_*.csv.gz"))):
        d = pd.read_csv(f, usecols=["EVENT_TYPE", "BEGIN_DATE_TIME", "CZ_TIMEZONE", "DAMAGE_PROPERTY", "DEATHS_DIRECT",
                                    "INJURIES_DIRECT", "BEGIN_LAT", "BEGIN_LON"], low_memory=False)
        parts.append(d[d.EVENT_TYPE.isin(["Flash Flood", "Flood"])])
    d = pd.concat(parts, ignore_index=True).dropna(subset=["BEGIN_LAT", "BEGIN_LON"])
    t = pd.to_datetime(d.BEGIN_DATE_TIME, format="%d-%b-%y %H:%M:%S")
    off = d.CZ_TIMEZONE.str.extract(r"(-?\d+)$")[0].astype(float)
    d["valid"] = ((t - pd.to_timedelta(off, unit="h")) - pd.Timedelta(hours=12)).dt.strftime("%Y%m%d").astype(int)
    d["harm"] = d.DEATHS_DIRECT.fillna(0) + d.INJURIES_DIRECT.fillna(0)
    d["dmg"] = d.DAMAGE_PROPERTY.map(damage)
    return d


def main():
    a14 = atlas14.load()
    z = np.load(C.PROCESSED / "wpc_ero.npz")
    se = storm_events()
    rows = []
    for v, day, cat in zip(z["valid"], z["day"], z["cat"]):
        top = int(cat[L].max()) if day == 1 else 0
        if day != 1 or v > 20251231 or top < 2:
            continue
        d = dt.datetime.strptime(str(v), "%Y%m%d").date()
        x = stage4.load_day(d)
        if x is None:
            continue
        q24 = features3._to_grid(x[0].astype(np.float32))[1]
        q6 = features3._to_grid(x[1].astype(np.float32))[1]
        A = L & (cat >= top)
        r24, r6 = q24 / a14["ari100_24h"], q6 / a14["ari100_6h"]
        e = se[se.valid == v]
        if len(e):
            iy = np.clip(np.rint((grid.LATS[0] - e.BEGIN_LAT.values) / C.RES).astype(int), 0, grid.NY - 1)
            ix = np.clip(np.rint((e.BEGIN_LON.values - grid.LONS[0]) / C.RES).astype(int), 0, grid.NX - 1)
            e = e[grid.points_within(grid.LAT2D[A], grid.LON2D[A])[iy, ix]]
        rows.append(dict(valid=v, top={2: "SLGT", 3: "MDT", 4: "HIGH"}[top], cells=int(A.sum()),
                         max24_in=float(np.nanmax(q24[A]) / 25.4), max6_in=float(np.nanmax(q6[A]) / 25.4),
                         maxratio24=float(np.nanmax(r24[A])), maxratio6=float(np.nanmax(r6[A])),
                         frac100=float(np.nanmean((r24[A] >= 1) | (r6[A] >= 1))), reports=len(e),
                         harm=float(e.harm.sum()), dmg_m=float(e.dmg.sum() / 1e6)))
    df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).fillna(0)
    df["log_cells"], df["log_reports"], df["log_dmg"] = np.log1p(df.cells), np.log1p(df.reports), np.log1p(df.dmg_m)
    df["significant"] = (df.harm >= 1) | (df.dmg_m >= 1)
    print(f"{len(df)} Day-1 SLGT+ days 2021-2025: " + ", ".join(f"{k} {n}" for k, n in df.top.value_counts().items()))
    cols = ["cells", "max24_in", "max6_in", "maxratio24", "frac100", "reports", "harm", "dmg_m", "significant"]
    print("\nmedians by WPC top category (significant = share of days):")
    print(df.groupby("top")[cols].agg({**{c: "median" for c in cols[:-1]}, "significant": "mean"})
          .reindex(["SLGT", "MDT", "HIGH"]).round(2).to_string())
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced"))
    for lo, hi in (("MDT", "HIGH"), ("SLGT", "MDT")):
        s = df[df.top.isin([lo, hi])].copy()
        s["like"] = cross_val_predict(model, s[FEATS], (s.top == hi).astype(int), cv=5, method="predict_proba")[:, 1]
        df.loc[s.index, f"like_{hi}"] = s.like
        cand = s[s.top == lo].sort_values("like", ascending=False)
        ref = s[s.top == hi].like
        print(f"\n{lo} days that looked most like {hi} days (out-of-fold score; median {hi} day scores {ref.median():.2f}, "
              f"{int((cand.like >= ref.median()).sum())} of {len(cand)} {lo} days at or above it):")
        print(cand.head(15)[["valid", "like", "cells", "max24_in", "max6_in", "maxratio24", "frac100", "reports", "harm",
                             "dmg_m"]].round(2).to_string(index=False))
    df.to_csv(C.OUTPUT / "modelb_diag2.csv", index=False)


if __name__ == "__main__":
    main()
