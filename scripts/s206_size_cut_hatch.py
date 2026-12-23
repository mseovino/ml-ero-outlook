"""Section 206: do Moderate areas cut by the size rule verify better than ordinary Slights? (VALIDATION.md 206)
    V2A_TAG=2run python -m scripts.s206_size_cut_hatch"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json

import numpy as np

from ero import config as C
from scripts import impact_overlay as IO
from scripts.s115_overlay import to_grids
from scripts.s124_pp import pp_backtest
from scripts.s198_flash_refit import D, ml_grids
from scripts.s202_keep_prev_mdt import L, areas, near

model, z, ML, out = json.loads(IO.MODEL.read_text()), np.load(D / "maps.npz"), ml_grids(0), []
F = {(int(n.split("_")[1]), int(n[-1])): z[n] for n in z.files if n.startswith("LIVE_") and n[-1] in "123"}
P, rows, ar = pp_backtest({k[0] for k in F}), [], []
for d in (1, 2, 3):
    q = np.load(D / f"cal{d}_a0_old.npz")
    G0 = to_grids({c: q[c] for c in ("v", "d", "cell")}, q["C0"], {k: g for k, g in ML.items() if k[1] == d})
    for k in sorted(k for k in F if k[1] == d and k in G0 and k[0] in P):
        f, pp = F[k], np.where(P[k[0]] > 4, 0, P[k[0]])
        cal = np.nan_to_num(IO.mdt_remap(G0[k], IO.day_rules(model, d)[0]))
        cut = L & (cal >= .40) & (cal < .70) & (np.abs(f - .399) < 1e-3)
        o, s = (pp >= 3) & L, L & (f >= .15) & (f < .40) & ~cut
        rows.append((dt.datetime.strptime(str(k[0]), "%Y%m%d").toordinal() // 7, d, cut.sum(), (cut & o).sum(), (cut & (pp >= 2)).sum(), s.sum(), (s & o).sum(), (s & (pp >= 2)).sum(), (s & (cal >= .30)).sum(), (s & (cal >= .30) & o).sum()))
        ar += [(k[0], d, int(g.sum()), int((g & o).sum()), bool((near(g) & o).any())) for g in areas(cut)]
A = np.array(rows, float)
for nm, m in (("Days 1-3", A[:, 1] > 0), *((f"Day {d}", A[:, 1] == d) for d in (1, 2, 3))):
    c = A[m].sum(0)
    x = [a for a in ar if nm == "Days 1-3" or a[1] == int(nm[-1])]
    out.append(f"{nm}: cut {c[2]:.0f} cells in {len(x)} areas, MDT+ {c[3] / max(c[2], 1):.3f}, SLGT+ {c[4] / max(c[2], 1):.2f} | other Slight cells {c[5]:.0f}, MDT+ {c[6] / c[5]:.3f}, SLGT+ {c[7] / c[5]:.2f} | "
               f"calibrated >= .30 but not Moderate: {c[8]:.0f}, MDT+ {c[9] / max(c[8], 1):.3f} | areas with a MDT+ cell inside or within 60 km {np.mean([a[4] for a in x]) if x else 0:.0%}")
b = np.unique(A[:, 0], return_inverse=True)[1]
Y = np.stack([A[b == j].sum(0) for j in range(b.max() + 1)])[np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))].sum(1)
c, pr = A.sum(0), float((Y[:, 3] / np.maximum(Y[:, 2], 1) > Y[:, 6] / Y[:, 5]).mean())
R = {"1.5x": bool(c[3] / c[2] >= 1.5 * c[6] / c[5]), "P(higher)": pr >= .9, "1 in 4 areas": bool(np.mean([a[4] for a in ar]) >= .25)}
out.append(f"ratio {c[3] / c[2] / (c[6] / c[5]):.2f}, P(higher) {pr:.0%}; {R} -> {'PASS' if all(R.values()) else 'FAIL'}")
print("\n".join(out))
(C.OUTPUT / "s206.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
