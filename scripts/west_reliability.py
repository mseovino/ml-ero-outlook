"""Held-back (Jul-Oct 2026, never used for fitting) reliability of the frozen v1.2 / v1.4c high bins: West vs East."""
import json

import numpy as np

from ero import config as C, grid, stack
from scripts.fit_v12 import HOLD_START, load
from scripts.fit_v12_addons import addon_matrix
from scripts.fit_v14 import v14_matrix

df, Xc = load("v10")
y = df.label.to_numpy()
A, _, _ = addon_matrix(df)
X12 = np.hstack([Xc, A])
X14 = np.hstack([X12, v14_matrix(df)])
hp = (df.init >= HOLD_START).to_numpy()
west = grid.LONS[df.ix.values] < -105
for name, path, X in (("v1.2", "stack_v12.json", X12), ("v1.4c", "stack_v14c.json", X14)):
    m = json.loads((C.MODELS / path).read_text())
    for day in (1, 2, 3, 4, 5):
        s = hp & (df.day == day).to_numpy()
        p = np.zeros(len(df))
        p[s] = stack.predict(m, day, X[s])
        for reg, R in (("West", west), ("East", ~west)):
            out = []
            for lo, hi in ((0.25, 0.40), (0.40, 0.55), (0.55, 1.01)):
                k = s & R & (p >= lo) & (p < hi)
                out.append(f"{int(lo*100)}-{int(min(hi,1)*100)}%: fc {p[k].mean():.2f} obs {y[k].mean():.2f} "
                           f"(n={k.sum()}, {df.valid[k].nunique()}d)" if k.sum() else f"{int(lo*100)}%+: none")
            print(f"{name} Day {day} {reg}: " + " | ".join(out), flush=True)
