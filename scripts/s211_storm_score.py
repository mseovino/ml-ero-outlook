"""Section 211: the 12/22-12/24/2026 storm, LIVE vs B3 vs WIDE (VALIDATION.md 211). First: python -m scripts.pp_live 6
    V2A_TAG=2run python -m scripts.s211_storm_score [mock]     (mock: 11/26 truth on every day, only to test the code)"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C, grid
from scripts import s114_scorecard as G7
from scripts.s201_score import day

DAYS, MOCK, out = (20261222, 20261223, 20261224), sys.argv[1:] == ["mock"], []
L, R7 = grid.land_mask(), G7.regions().astype(str)
REG = {"country": L, "Southeast": L & (R7 == "SE"), "Northeast": L & (R7 == "NE")}
FAC = {1: 1.25, 2: 1.25, 3: 1.5, 4: 1.75, 5: 1.75}
S = C.PROCESSED / "s198"
a, b = np.load(S / "storm.npz"), np.load(S / "run1222.npz")
F, P, st = {n: {} for n in ("LIVE", "B3", "WIDE", "ARCH")}, {}, {}
for s in (20261219, 20261220, 20261221, 20261222):
    for d in FAC:
        v = day(str(s), d - 1)
        if v not in DAYS:
            continue
        for n in ("LIVE", "B3", "ARCH"):
            z, k = (b, f"{s}_{d}_impactov_prob" if n != "B3" else f"B3_{s}_{d}") if s == 20261222 else (a, f"{n}_{s}_{d}")
            if k in z.files:
                F[n][v, d] = np.nan_to_num(z[k])
        if (v, d) in F["LIVE"]:
            g = F["LIVE"][v, d]
            F["WIDE"][v, d] = np.where(REG["Southeast"] & (g >= .05) & (g < .40), np.clip(g * FAC[d], .05, .39), g)
for v in DAYS:
    p = C.PROCESSED / "pp_live" / f"{20261126 if MOCK else v}.npz"
    if not p.exists():
        raise SystemExit(f"no practically perfect for {v} yet: run  python -m scripts.pp_live 6")
    with np.load(p) as z:
        P[v], st[v] = np.where(z["cat"] > 4, 0, z["cat"]), str(z["status"])
out.append(("MOCK TRUTH, NOT A RESULT | " if MOCK else "") + "PP status " + ", ".join(f"{v}: {x}" for v, x in st.items()))
cnt = lambda n, ks, m, t, c: np.sum([[((F[n][k] >= t) & (P[k[0]] >= c) & m).sum(), ((F[n][k] >= t) & m).sum(), ((P[k[0]] >= c) & m).sum()] for k in ks], 0) if ks else np.zeros(3)
csi = lambda q: q[0] / max(q[1] + q[2] - q[0], 1)
ks = sorted(k for k in F["LIVE"] if k in F["B3"])
for r, m in REG.items():
    for lab, t, c in (("SLGT+", .15, 2), ("MDT+", .40, 3)):
        out.append(f"{r} {lab}")
        for nm, sel in (("all", ks), *((f"Day {d}", [k for k in ks if k[1] == d]) for d in FAC), *((f"valid {v}", [k for k in ks if k[0] == v]) for v in DAYS)):
            q = {n: cnt(n, [k for k in sel if k in F[n]], m, t, c) for n in F}
            out.append(f"  {nm:14s} " + " | ".join(f"{n} {csi(x):.3f} ({x[0]:.0f}/{x[1]:.0f})" for n, x in q.items()) + f" | observed {q['LIVE'][2]:.0f}")
m = REG["Southeast"]
l, w = cnt("LIVE", ks, m, .15, 2), cnt("WIDE", ks, m, .15, 2)
sh, ad = l[0] / max(l[1], 1), (w[0] - l[0]) / max(w[1] - l[1], 1)
out.append(f"WIDE, Southeast: CSI {csi(l):.3f} -> {csi(w):.3f}; cells already drawn verify {sh:.0%}, added cells {ad:.0%} -> {'show it to the forecaster as a choice' if csi(w) > csi(l) and ad >= .5 * sh else 'stays off'}")
print("\n".join(out))
if not MOCK:
    (C.OUTPUT / "s211.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
