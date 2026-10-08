"""Why is v1.4c so high on 00Z 2026-10-08 Day 2? (informal diagnostic)
1) Which fit-period days fill Day 2's top calibration block, and how often did they verify?
2) Which inputs push the Oct 8 cells >= 70% above v1.2 (logit contributions vs. typical top-block training cells)?"""
import datetime as dt
import json

import numpy as np

from ero import config as C, grid, plot, stack
from scripts import build_v14_inputs as B
from scripts.apply_v14 import MODEL
from scripts.fit_v12 import FIT_END, load
from scripts.fit_v12_addons import addon_matrix
from scripts.fit_v14 import NAMES, PROB, logit, v14_matrix
from scripts.live_v12 import addon_A
from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows

DAY = 2
m = json.loads(MODEL.read_text())
md = m["days"][str(DAY)]
coef, b0 = np.array(md["coef"]), md["intercept"]
lo_top = md["calib_x"][-2]
feats = m["feats"]
df, Xc = load("v10")
A, _, tc = addon_matrix(df)
X = np.hstack([Xc, A, v14_matrix(df)])
d = (df.day == DAY).to_numpy() & (df.init <= FIT_END).to_numpy()
raw = 1 / (1 + np.exp(-(X[d] @ coef + b0)))
top = raw >= lo_top
sub = df[d][top].assign(raw=raw[top])
print(f"Day {DAY} top block: raw >= {lo_top:.3f} -> {md['calib_y'][-1]:.2f}; {top.sum()} cells, "
      f"{sub.valid.nunique()} valid days, observed {sub.label.mean():.2f}")
g = sub.groupby("valid").agg(cells=("label", "size"), hit=("label", "mean")).sort_values("cells", ascending=False)
tcd = set(df.valid.values[tc & (df.day == DAY).to_numpy()])
print("top-block days (cells, observed frac, TC-affected):")
for v, r in g.head(15).iterrows():
    print(f"  {v}  {int(r.cells):4d}  {r.hit:.2f}  {'TC' if v in tcd else ''}")
xt = X[d][top].mean(0)
# Oct 8 init, Day 2
init = dt.datetime(2026, 10, 8)
B._init(); B.OUT = C.PROCESSED / "v14_live"; B.one(init)
f14 = np.load(B.OUT / "20261008.npz")
_init_worker(PLAN["v10"])
r = base_rows(init); r = r[r.day == DAY]
base = np.zeros((grid.NY, grid.NX), np.float32); base[r.iy.values, r.ix.values] = r.prob.values
base = plot.smooth_prob(base)
f = stack.v12_fields(init, DAY)
X12 = np.hstack([stack.v12_design(base.ravel(), {k: v.ravel() for k, v in f.items()}), addon_A(init, DAY).reshape(-1, 3)])
X14 = np.column_stack([logit(np.nan_to_num(f14[f"{DAY}_{k}"].ravel())) if k in PROB else np.nan_to_num(f14[f"{DAY}_{k}"].ravel())
                       for k in NAMES])
Xo = np.hstack([X12, X14])
p = stack.predict(m, DAY, Xo)
hi = (p >= 0.70) & grid.land_mask().ravel()
xo = Xo[hi].mean(0)
n12 = len(stack.V12_FEATS) + 3
c = coef * (xo - xt)
print(f"\nOct 8 Day 2 cells >= 70%: {hi.sum()}; mean logit {np.mean(Xo[hi] @ coef + b0):.2f} vs top-block training "
      f"{np.mean(X[d][top] @ coef + b0):.2f}")
print("logit contribution of each input: total (coef*value) for Oct 8 cells | difference vs training top block")
tot = coef * xo
for k in np.argsort(-np.abs(tot))[:14]:
    print(f"  {feats[k]:24s} {'v14' if k >= n12 else 'v12'}  value {xo[k]:7.3f} (train top {xt[k]:7.3f})  "
          f"contrib {tot[k]:+.2f}  diff {c[k]:+.2f}")
print(f"v1.4-only inputs sum: {tot[n12:].sum():+.2f} logit for Oct 8 cells (training top block {(coef*xt)[n12:].sum():+.2f})")
