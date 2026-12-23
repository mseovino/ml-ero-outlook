"""Section 223b (exploratory, after the 223 result): the Southeast factors alone (W), Days 1-3, by event and by lead.
    V2A_TAG=2run python -m scripts.s223b_events"""
import datetime as dt

import numpy as np

from ero import config as C
from scripts.s124_pp import pp_backtest
from scripts.s200_score import REP, truth
from scripts.s201_score import day
from scripts.s206_unseen_fall import F, pps
from scripts.s223_small_slights import K, L, SE, csi, last_season, tri, wide

_, UR, W = truth()
last, y, G, out = {k: x[0] for k, x in last_season().items()}, np.load(F), {}, []
for q in sorted(REP.iterdir()):
    for d in K:
        f = q / f"day{d}_impactov.npz"
        if f.exists() and q.name >= "20261014":
            G[day(q.name, d - 1), d] = np.nan_to_num(np.load(f)["prob"])
for m in y.files:
    if m.startswith("LIVE_impactov_") and m[-1] in "123":
        i, d = m.split("_")[2:]
        G[day(i, int(d) - 1), int(d)] = np.nan_to_num(y[m])
PB = {int(k): np.where(x > 4, 0, x) for k, x in pp_backtest(sorted({k[0] for k in last})).items()}
for nm, G, P in (("last season", last, PB), ("this fall", G, pps())):
    ks = sorted(k for k in G if k[0] in P and k[0] in UR and k[0] in W and k[0] <= 20261219)
    A = np.array([[[tri((f >= .15) & SE, t & SE) for t in (P[v] >= 2, UR[v].astype(bool), W[v].astype(bool))] for f in (G[v, d], wide(G[v, d], d))] for v, d in ks], float)
    od, dd = np.array([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() for v, _ in ks]), np.array([k[1] for k in ks])
    g = np.unique(od // 7, return_inverse=True)[1]
    Y = csi(np.stack([A[g == j].sum(0) for j in range(g.max() + 1)])[np.random.default_rng(0).integers(0, g.max() + 1, (4000, g.max() + 1))].sum(1))
    t = A.sum(0)
    out.append(f"{nm}, Southeast only: " + "; ".join(f"{n} {csi(t)[0, i]:.3f} -> {csi(t)[1, i]:.3f} (P better {(Y[:, 1, i] > Y[:, 0, i]).mean():.0%})" for i, n in enumerate(("PP", "UFVS+reports", "warnings"))) + f"; size/observed {t[0, 0, 1] / t[0, 0, 2]:.2f} -> {t[1, 0, 1] / t[0, 0, 2]:.2f}")
    for d in K:
        q = csi(A[dd == d].sum(0))
        out.append(f"  Day {d}: " + "; ".join(f"{n} {q[0, i]:.3f} -> {q[1, i]:.3f}" for i, n in enumerate(("PP", "UFVS+reports", "warnings"))))
    act = np.unique(od[(A[:, 1, 0, 1] > 0) | (A[:, 0, 0, 2] > 0)])
    R = []
    for e in np.split(act, np.flatnonzero(np.diff(act) > 1) + 1):
        m = np.isin(od, e)
        a = A[m].sum(0)
        r = csi(A[~m].sum(0))
        R.append((e, csi(a)[:, 0], csi(a)[:, 1], a[1, 0, 1] - a[0, 0, 1], r[1] - r[0]))
    for i, n in ((1, "PP"), (2, "UFVS+reports")):
        s = np.array([np.sign(np.round(r[i][1] - r[i][0], 4)) for r in R])
        lo = min(R, key=lambda r: r[4][i - 1])
        out.append(f"  events vs {n}: better {(s > 0).sum()}, worse {(s < 0).sum()}, same {(s == 0).sum()}; gain without its best event {lo[4][i - 1]:+.3f} (all {csi(t)[1, i - 1] - csi(t)[0, i - 1]:+.3f})")
    if nm == "this fall":
        f = lambda o: dt.date.fromordinal(int(o)).strftime("%m-%d")
        out += [f"    {f(r[0][0])}..{f(r[0][-1])}: PP {r[1][0]:.2f} -> {r[1][1]:.2f}, UFVS+reports {r[2][0]:.2f} -> {r[2][1]:.2f}, added {r[3]:.0f}" for r in R if r[3] > 0]
print("\n".join(out))
(C.OUTPUT / "s223b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
