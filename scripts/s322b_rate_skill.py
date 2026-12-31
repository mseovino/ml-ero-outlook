"""Section 322b (exploratory, after the 322 result): how well is the 6-hour rate of East cool-season storms forecast?
    V2A_TAG=2run python -m scripts.s322b_rate_skill"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from ero import config as C
from scripts.s253_ne_moderates import full_truth
from scripts.s268_ceiling import IX, IY
from scripts.s306_storms import L, N8, REG
from scripts.s322_steady_rain import D, PR

P, z, o = full_truth(), dict(np.load(D / "rain.npz")), np.load(PR / "s268" / "table.npz")          # dict: unpack once, not once per day
at, q24, q6 = {int(t): n for n, t in enumerate(o["v"])}, np.expm1(o["q24"]) / 25.4, np.expm1(o["q6"]) / 25.4
out = []
for k in ("h1", "g1", "g2", "g3"):
    S = []
    for n, t in enumerate(z["v"]):
        if int(t) not in at or int(t) not in P or not np.isfinite(z[k][n, 0]).all():
            continue
        f = np.zeros((2, *L.shape)); f[:, REG] = z[k][n]
        a, b = np.zeros(L.shape), np.zeros(L.shape)
        a[IY, IX], b[IY, IX] = np.nan_to_num(q24[at[int(t)]]), np.nan_to_num(q6[at[int(t)]])
        m = REG & (f[0] >= 1.25)
        if m.sum() >= 25:
            S.append((f[0][m].mean(), f[1][m].mean(), a[m].mean(), b[m].mean(), ((P[int(t)] >= 3) & ndi.binary_dilation(m, N8) & REG).sum() >= 4))
    S = np.array(S, float)
    lo = lambda j: S[:, j] < np.quantile(S[:, j], .18)
    s = lambda m: f"{S[m, 4].sum():.0f} of {m.sum()} ({S[m, 4].mean():.0%})"
    out.append(f"{k}: {len(S)} storm days; rank correlation forecast-observed: 24-h rain {spearmanr(S[:, 0], S[:, 2])[0]:.2f}, 6-h rate {spearmanr(S[:, 1], S[:, 3])[0]:.2f}; of the 18% lowest forecast rates {lo(3)[lo(1)].mean():.0%} were also lowest observed; "
               f"PP Moderate: forecast rate low {s(lo(1))} / rest {s(~lo(1))}; observed rate low {s(lo(3))} / rest {s(~lo(3))}; observed 24-h low {s(lo(2))} / rest {s(~lo(2))}")
print("\n".join(out))
(C.OUTPUT / "s322b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
