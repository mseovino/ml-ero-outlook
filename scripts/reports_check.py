"""Reports-only truth (LSR flash flood / flood reports + USGS gauges within 40 km; no rainfall layers) by region and
regime, next to the full truth (informal; VALIDATION.md section 9 truth unchanged).

Question: in TC cores and the cool-season West, the full truth fires far above WPC's nominal ranges and the ML follows
it. Do real-impact reports agree, or is the rainfall-based part of the truth doing the firing there?
Caveat: reports depend on population/gauge density (sparse in the West), so compare report/full ratios, not levels.
    python -m scripts.reports_check
"""
import datetime as dt
import json

import numpy as np
import pandas as pd

from ero import config as C, grid, stack, ufvs
from scripts.fit_v12 import HOLD_START, load
from scripts.fit_v12_addons import addon_matrix

REP = C.PROCESSED / "ufvs_reports.npz"
if not REP.exists():
    ufvs.build(dt.date(2024, 6, 15), dt.date(2026, 10, 4), layers=["LSRFLASH", "LSRREG", "USGS"], out=REP)
z = np.load(REP)
R = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))

df, Xc = load("v10")
rep = np.full(len(df), -1, np.int8)
for v, idx in df.groupby("valid").indices.items():
    if v in R:
        rep[idx] = R[v][df.iy.values[idx], df.ix.values[idx]]
has = rep >= 0
y = df.label.to_numpy()
west = grid.LONS[df.ix.values] < -105
warm = (df.valid // 100 % 100).isin([6, 7, 8, 9]).to_numpy()
print(f"rows with reports truth: {has.mean():.1%}")


def line(sel, tag):
    s = sel & has
    if s.sum() == 0:
        return f"{tag} -"
    f, r = y[s].mean(), rep[s].mean()
    return f"{tag} full {f:.2f} reports {r:.2f} (ratio {r / f if f else float('nan'):.2f}, n={s.sum()})"


print("\n1) WPC 08Z categories, Day 1 (reports/full ratio is the comparable number)")
for per, P in (("Jun-Sep", warm), ("Oct-May", ~warm)):
    for reg, G in (("West", west), ("East", ~west)):
        s = P & G & (df.day == 1).to_numpy()
        print(f"  {per} {reg}: " + " | ".join(line(s & (df.wpc_cat.values == c), nm)
                                           for c, nm in ((1, "MRGL"), (2, "SLGT"), (3, "MDT"))))

print("\n2) Frozen v1.2 on held-back Jul-Oct 2026 by bin")
A, _, tc = addon_matrix(df)
X12 = np.hstack([Xc, A])
m = json.loads((C.MODELS / "stack_v12.json").read_text())
hp = (df.init >= HOLD_START).to_numpy()
p = np.zeros(len(df))
for day in (1, 2, 3, 4, 5):
    s = hp & (df.day == day).to_numpy()
    p[s] = stack.predict(m, day, X12[s])
for day in (1, 2, 3):
    for reg, G in (("West", west), ("East", ~west)):
        s = hp & G & (df.day == day).to_numpy()
        print(f"  Day {day} {reg}: " + " | ".join(line(s & (p >= lo) & (p < hi), f"{int(lo*100)}-{int(min(hi,1)*100)}%")
                                                  for lo, hi in ((0.15, 0.25), (0.25, 0.40), (0.40, 1.01))))

print("\n3) TC-affected rows (NHC add-on flag), WPC categories, all days")
tcm = np.zeros(len(df), bool)
tcm[tc] = True
for c, nm in ((2, "SLGT"), (3, "MDT"), (4, "HIGH")):
    print("  " + line(tcm & (df.wpc_cat.values == c), f"TC {nm}") + " || " + line(~tcm & (df.wpc_cat.values == c), f"non-TC {nm}"))

print("\n4) Big TC days (output/tc_coverage.csv, UFVS era): WPC Day 1 MDT/HIGH areas")
tcd = pd.read_csv(C.OUTPUT / "tc_coverage.csv")
for r in tcd[tcd.ufvs_ver.fillna(0) >= 20].itertuples():
    v = int(r.valid.replace("-", ""))
    s = (df.valid.values == v) & (df.day == 1).to_numpy()
    if not s.any():
        print(f"  {r.name} {r.valid}: not in the dataset period")
        continue
    print(f"  {r.name:9s} {r.valid}: " + " | ".join(line(s & (df.wpc_cat.values == c), nm) for c, nm in ((3, "MDT"), (4, "HIGH"))))
