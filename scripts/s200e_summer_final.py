"""Section 200e: the summer HRRR / RRFS step through the impact calibration and area rules (VALIDATION.md 200e).
    V2A_TAG=2run python -m scripts.s200e_summer_final"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json

import numpy as np

from ero import config as C
from ero.categories import cat_of
from scripts import impact_overlay as IO, s200c_summer_pp as Z
from scripts.build_dryness import OUT, Dryness
from scripts.early_detect_smallarea import small_rule
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s164_two_tier import init_of
from scripts.s178_refit_below_mdt import chain, regime
from scripts.s200_score import IX, IY, L

model = json.loads(IO.MODEL.read_text())
model["rules"].pop("guard_R", None)
dry, out = Dryness(), []
SETS = {"HRRR Day 2": [(v, 2, Z.B[v], Z.M[v // 100].predict_proba(x)[:, 1]) for v, x in zip(Z.D["H"], Z.X["H"])],
        "RRFS Days 2-3": [(v, 2, Z.B[v], Z.M[v // 100].predict_proba(x)[:, 1]) for v, x in zip(Z.D["U"], Z.X["U"])] + [(v, 3, p, q) for v, p, q in Z.Z3]}
PP = Z.pp_backtest(sorted({v for s in SETS.values() for v, *_ in s}))
KS = sorted({(v, d) for s in SETS.values() for v, d, *_ in s})
AI, SV = aifs_grids(KS), sev_grids()


def final(p, v, d):
    g = np.zeros(L.shape, np.float32)
    g[IY, IX] = p
    g = small_rule(g)
    s = init_of(v, d)
    f = OUT / f"{s}.npz"
    d30 = np.load(f)["d30"] if f.exists() else dry.grids(dt.datetime.strptime(str(s), "%Y%m%d"))["d30"]
    c = IO.calibrate(g, d, v, d30, model)
    return np.where(L, cat_of(np.nan_to_num(chain(c, g, AI.get((v, d)), SV.get((v, d)), d, model, regime(s, d, L)))), 0)


csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
res = []
for nm, S in SETS.items():
    need, blk = (.9, 7) if nm.startswith("HRRR") else (.8, 3)
    A, V, DD = [], [], []
    for v, d, p, q in S:
        if v not in PP:
            continue
        t = np.where(PP[v] > 4, 0, PP[v])
        K = [final(x, v, d) for x in (p, q)]
        A.append([[[((k >= c) & (t >= c) & L).sum(), ((k >= c) & L).sum(), ((t >= c) & L).sum(), ((k >= c) & (t < 2) & L).sum()] for c in (1, 2, 3)] for k in K])
        V.append(dt.datetime.strptime(str(v), "%Y%m%d").toordinal())
        DD.append(d)
    A, V, DD = np.array(A, float), np.array(V), np.array(DD)
    b = np.unique(V // blk, return_inverse=True)[1]
    y = csi(np.stack([A[b == j].sum(0) for j in range(b.max() + 1)])[np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))].sum(1))
    pb = (y[:, 1] > y[:, 0]).mean(0)
    for tag, m in ((nm, DD > 0), *((f"  Day {d}", DD == d) for d in np.unique(DD) if len(np.unique(DD)) > 1)):
        q = A[m].sum(0)
        out.append(f"{tag} ({m.sum()} grids): " + " | ".join(f"{n} {csi(q)[0, j]:.3f} -> {csi(q)[1, j]:.3f}, drawn {q[0, j, 1]:.0f} -> {q[1, j, 1]:.0f} (observed {q[0, j, 2]:.0f})" for j, n in enumerate(("MRGL+", "SLGT+", "MDT+"))) + f" | false MDT+ {q[0, 2, 3]:.0f} -> {q[1, 2, 3]:.0f}")
    q = A.sum(0)
    R = {"SLGT": csi(q)[1, 1] > csi(q)[0, 1] and pb[1] >= need, "MRGL": csi(q)[1, 0] >= csi(q)[0, 0] - .002, "false MDT": q[1, 2, 3] <= 1.1 * q[0, 2, 3]}
    res.append(all(R.values()))
    out.append(f"  P(better) MRGL+ {pb[0]:.0%}, SLGT+ {pb[1]:.0%}, MDT+ {pb[2]:.0%}; rules { {k: bool(x) for k, x in R.items()} }")
out.append("PASS" if all(res) else "FAIL")
print("\n".join(out))
(C.OUTPUT / "s200e.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
