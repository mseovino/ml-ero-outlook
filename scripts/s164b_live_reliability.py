"""Section 164b (descriptive): reliability of the live impact-scale chain by value bin, 2025-07-02 .. 2026-09-30, Days 1-3
    python -m scripts.s164b_live_reliability   (prints; VALIDATION.md 164 result)
For cells with live value >= .05: rate of PP >= SLGT in the cell, PP >= MDT within 1 cell, PP HIGH within 1 cell.
"""
import json, numpy as np
from scipy import ndimage as ndi
from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s124_pp import L, pp_backtest
from scripts.s133_d45 import shadow
K3 = np.ones((3, 3), bool); COOL = (10, 11, 12, 1, 2, 3, 4, 5)
model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
ML = S.ml_grids(); z = np.load(C.PROCESSED / "s157_preds.npz")
GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
PP = pp_backtest({k[0] for k in keys}); keys = [k for k in keys if k[0] in PP]
AI, SV = aifs_grids(keys), sev_grids()
F, YM, YH, YS, D, CO = [], [], [], [], [], []
for k in keys:
    f = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=0.0); pp = np.asarray(PP[k[0]])
    m = L & (f >= 0.05)
    F.append(f[m]); YS.append(pp[m] >= 2)
    YM.append(ndi.binary_dilation(pp >= 3, K3)[m]); YH.append(ndi.binary_dilation(pp >= 4, K3)[m])
    D.append(np.full(m.sum(), k[1])); CO.append(np.full(m.sum(), (k[0] // 100 % 100) in COOL))
F, YM, YH, YS, D, CO = map(np.concatenate, (F, YM, YH, YS, D, CO))
bins = [(.05, .15), (.15, .25), (.25, .32), (.32, .40), (.40, .50), (.50, .60), (.60, .70), (.70, 1.01)]
for nm, sel in (("all", np.ones(len(F), bool)), ("cool", CO), ("warm", ~CO), ("Day1", D == 1), ("Day2", D == 2), ("Day3", D == 3)):
    print(nm + ": " + "; ".join(f"{a:.2f}-{b:.2f} n {int(((F >= a) & (F < b) & sel).sum())} PP>=SLGT {YS[(F >= a) & (F < b) & sel].mean():.2f} "
          f"MDTnear {YM[(F >= a) & (F < b) & sel].mean():.2f} HIGHnear {YH[(F >= a) & (F < b) & sel].mean():.2f}"
          for a, b in bins if ((F >= a) & (F < b) & sel).sum()))
