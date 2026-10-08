"""Underdispersion check: is the ML overconfident when the GEFS members agree?

For every forecast point, GEFS 31-member agreement on heavy rain = share of members with > 1 in on that ERO day,
within the 5x5-cell neighbourhood (max). Points are split by member agreement and, within each group, forecast vs
observed frequency is compared by category bin. Underdispersion would show up as forecasts verifying LOWER than
stated when the members agree (high agreement), i.e. the ensemble is too confident.
Data: v1.0 (2025 forward test) and v1.1 held-out (leave-one-month-out) predictions, masked full UFVS.
"""
import datetime as dt

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, gefs, verify

K = ["init", "day", "iy", "ix"]
BINS = [0.05, 0.15, 0.40, 0.70, 1.01]
NAMES = ["5-15%", "15-40%", "40-70%", "70%+"]


def agreement(df):
    out = np.full(len(df), np.nan)
    for (init, day), idx in df.groupby(["init", "day"]).indices.items():
        c = gefs.load_cycle(dt.datetime.strptime(str(init), "%Y%m%d"), ext=False)
        fh = list(c["fhrs"])
        ii = [fh.index(f) for f in C.day_fhrs(day)]
        q = np.nan_to_num(c["mem_apcp"][:, ii].astype(np.float32)).sum(1)
        frac = ndi.maximum_filter((q > 25.4).mean(0), size=5, mode="nearest")
        out[idx] = frac[df.iy.values[idx], df.ix.values[idx]]
    return out


def table(df, col, label):
    print(f"\n{label}")
    groups = [("members disagree (heavy-rain share 1-30%)", (df.agree > 0) & (df.agree <= 0.3)),
              ("mixed (31-70%)", (df.agree > 0.3) & (df.agree <= 0.7)),
              ("members agree (>70%)", df.agree > 0.7)]
    for gname, m in groups:
        d = df[m]
        c = pd.cut(d[col], BINS, labels=NAMES, right=False)
        g = d.groupby(c, observed=False).agg(n=("label", "size"), fc=(col, "mean"), obs=("label", "mean"))
        print(f"  {gname:42s} " + " | ".join(f"{k}: fc {r.fc:.2f} obs {r.obs:.2f} (n={int(r.n)})"
                                             for k, r in g.iterrows() if r.n >= 30))


def main():
    z = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    v1 = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    v1 = v1[(v1.wpc_cat >= 0) & v1.valid.isin(list(U))].copy()
    v1["p"] = verify.smooth_oof(v1)
    lab = np.empty(len(v1), np.int8)
    for v, idx in v1.groupby("valid").indices.items():
        lab[idx] = U[v][v1.iy.values[idx], v1.ix.values[idx]]
    v1["label"] = lab
    v1["agree"] = agreement(v1)
    for day in (1, 2, 3):
        table(v1[v1.day == day], "p", f"v1.0, 2025 forward test, Day {day}")
    for day in (1, 2, 3):
        o = pd.read_parquet(C.OUTPUT / "ai_firstlook_no_ifs" / f"oof_day{day}.parquet")
        o["agree"] = agreement(o)
        table(o, "p_stack", f"v1.1-style stack (held-out months, Jul 2025-Oct 2026), Day {day}")
        table(o, "p_ctrl", f"   same sample, v1.0 recalibrated, Day {day}")


if __name__ == "__main__":
    main()
