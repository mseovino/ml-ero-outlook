"""Section 207b: double checks of the 12Z HRRR step in the ~17Z Day 2 update (VALIDATION.md 207b).
    V2A_TAG=2run python -m scripts.s207b_checks"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C
from scripts import s114_scorecard as G7, s207_update_hrrr as H
from scripts.s200_score import IX, IY, L, cols, fitb

V, mo, out = H.V, H.mo, []
yr = np.array(V) // 10000


def step(X, groups):
    q = np.full(H.p.shape, np.nan)
    for tr, te in groups:
        M = fitb(X[tr].reshape(-1, X.shape[-1]), H.y[tr].ravel())
        r = {i: M.predict_proba(X[i])[:, 1] for i in np.flatnonzero(tr | te)}
        ref, tgt = np.sort(np.concatenate([r[i] for i in np.flatnonzero(tr)])), np.sort(H.p[tr].ravel())
        for i in np.flatnonzero(te):
            q[i] = np.interp(np.searchsorted(ref, r[i]) / len(ref), np.linspace(0, 1, len(tgt)), tgt)
    return q


def slight(q, days):
    """(right, drawn, observed) Slight or higher per day and cell set, live update and candidate."""
    return np.array([[[((k >= 2) & (H.P[V[i]] >= 2) & R).sum(), ((k >= 2) & R).sum(), ((H.P[V[i]] >= 2) & R).sum()] for R in REG.values()] for i in days for k in (H.final(H.p[i], V[i]), H.final(q[i], V[i]))], float).reshape(len(days), 2, len(REG), 3)


R7 = G7.regions().astype(str)
REG = {"all": L, **{r: L & (R7 == r) for r in sorted(set(R7[L]))}}
lomo = [(mo != u, mo == u) for u in np.unique(mo)]
have, ALL = {v: i for i, v in enumerate(V)}, np.arange(len(V))
lag = [have.get(H.vd(v, -7)) for v in V]
X0 = H.X[..., :1]
X7 = np.stack([H.X[i] if j is None else np.concatenate([H.X[i][:, :1], H.X[j][:, 1:]], 1) for i, j in enumerate(lag)])
N = {n: slight(q, ALL) for n, q in (("HRRR", H.q), ("no HRRR", step(X0, lomo)), ("HRRR 7 days old", step(X7, lomo)))}
use = {"HRRR": ALL >= 0, "no HRRR": ALL >= 0, "HRRR 7 days old": np.array([j is not None for j in lag])}
gain, ok = {}, {}
for n, x in N.items():
    c, h = H.csi(np.insert(x[use[n]].sum(0)[:, 0], 3, 0, -1)), H.csi(np.insert(N["HRRR"][use[n]].sum(0)[:, 0], 3, 0, -1))
    gain[n] = (c[1] - c[0]) / (h[1] - h[0])
    out.append(f"{n} ({use[n].sum()} days): SLGT+ {c[0]:.3f} -> {c[1]:.3f}, share of the HRRR gain {gain[n]:.0%}")
ok["controls"] = gain["no HRRR"] < 1 / 3 and gain["HRRR 7 days old"] < 1 / 3
i26 = np.flatnonzero(yr == 2026)
c = H.csi(slight(step(H.X, [(yr == 2025, yr == 2026)]), i26).sum(0)[:, 0])
ok["forward"] = c[1] > c[0]
out.append(f"fitted on 2025, scored on 2026 ({len(i26)} days): SLGT+ {c[0]:.3f} -> {c[1]:.3f}")
x = N["HRRR"]
wk = [np.diff(H.csi(x[H.o != w].sum(0)[:, 0]))[0] for w in np.unique(H.o)]
ok["any week out"] = min(wk) > 0
out.append(f"SLGT+ gain with one week removed: {min(wk):+.4f} to {max(wk):+.4f}")
bad = []
for j, r in enumerate(REG):
    t = x[:, :, j].sum(0)
    c = H.csi(t)
    bad += [r] if t[0, 1] >= 300 and c[1] < c[0] - .010 else []
    out.append(f"  {r:12s} SLGT+ {c[0]:.3f} -> {c[1]:.3f}, right/drawn {t[0, 0]:.0f}/{t[0, 1]:.0f} -> {t[1, 0]:.0f}/{t[1, 1]:.0f}, observed {t[0, 2]:.0f}")
ok["regions"] = not bad
out.append(f"{ {k: bool(v) for k, v in ok.items()} } -> {'ALL HOLD' if all(ok.values()) else 'NOT CONFIRMED'}")
print("\n".join(out))
(C.OUTPUT / ("s209b_checks.txt" if H.NIGHT else "s207b.txt")).write_text("\n".join(out) + "\n", encoding="utf-8")
