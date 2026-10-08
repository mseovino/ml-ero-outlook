"""How much fit-period support is there for high 'observed 72-h rain x AIGEFS P(peak 6-h > 1 in)' at Day 2,
and how often did it verify -- overall and when almost no AIGEFS member exceeds the local 6-h 5-yr ARI? (informal)"""
import numpy as np

from scripts.fit_v12 import FIT_END, load
from scripts.fit_v14 import NAMES, v14_matrix

df, _ = load("v10")
M = v14_matrix(df)
a, pr = M[:, NAMES.index("ante_x_agp6")], M[:, NAMES.index("ag_pari6_nmax")]
d = (df.day == 2).to_numpy() & (df.init <= FIT_END).to_numpy()
y = df.label.to_numpy()
for lo, hi in ((0, .5), (.5, 1), (1, 1.5), (1.5, 2), (2, 9)):
    s = d & (a >= lo) & (a < hi)
    t = s & (pr < -5)
    print(f"ante_x_agp6 {lo}-{hi}: {s.sum():6d} cells / {df.valid[s].nunique():3d} days, observed "
          f"{y[s].mean() if s.sum() else float('nan'):.2f} | almost no AIGEFS member over local 6-h 5-yr ARI: "
          f"{t.sum():5d} cells / {df.valid[t].nunique():3d} days, observed {y[t].mean() if t.sum() else float('nan'):.2f}",
          flush=True)
s = d & (a >= 2)
print("days with ante_x_agp6 >= 2:", df[s].groupby("valid").label.agg(["size", "mean"]).round(2).to_dict("index"))
