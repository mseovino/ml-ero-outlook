"""Section 224: the REFS FFG step applied last to the finished ~17Z Days 2-3 update (VALIDATION.md 224, pre-registered).
    V2A_TAG=2run python -m scripts.s224_midday_last"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json

import numpy as np

from ero import config as C
from scripts import impact_overlay as IO, s212_seats as S
from scripts.build_dryness import OUT, Dryness
from scripts.early_detect_smallarea import small_rule
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s178_refit_below_mdt import chain, regime
from scripts.s200_score import truth
from scripts.s213_final import ini
from scripts.s222_last import IX, IY, L, score

R, A, W = np.load(C.PROCESSED / "s217" / "fields.npz"), np.load(C.PROCESSED / "s217" / "finished.npz"), truth()[2]
P, out = S.pp(sorted({int(k.split("_")[1]) for k in R.files})), []
model = json.loads(IO.MODEL.read_text())
model["rules"].pop("guard_R", None)
dry, SV, GS = Dryness(), sev_grids(), {}
for d in (2, 3):
    V = [v for v in sorted(int(k.split("_")[1]) for k in R.files if k.startswith(f"F{d}_")) if v in P and v in W and v <= 20261219]
    warm, G = [v for v in V if v <= 20260930], {}
    AI = aifs_grids([(v, d) for v in warm])
    for v in warm:
        g, si = np.zeros(L.shape, np.float32), ini(v, d)
        g[IY, IX] = R[f"p{d}_{v}"]
        g, f = small_rule(g), OUT / f"{si}.npz"
        d30 = np.load(f)["d30"] if f.exists() else dry.grids(dt.datetime.strptime(si, "%Y%m%d"))["d30"]
        G[v] = np.nan_to_num(chain(IO.calibrate(g, d, v, d30, model), g, AI.get((v, d)), SV.get((v, d)), d, model, regime(int(si), d, L)))
    for v in V:
        k = f"u20_{ini(v, d)}_{d}"
        if v >= 20261014 and k in A.files:
            G[v] = A[k]
    out.append(f"Day {d}: {len(warm)} warm days, {len(G) - len(warm)} cool days")
    GS[d] = G
    score(G, R, P, W, d, out)
print("\n".join(out))
(C.OUTPUT / "s224.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
