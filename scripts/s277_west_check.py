"""Section 277: the live West Coast Moderate rule (251d) on the 273 copy, winter 2024-25, ingredient model refitted without it (VALIDATION.md 277, plan first).
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s277_west_check [live]"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import json

import numpy as np

from scripts import impact_overlay as IO, s251_west_coast as S, west_area as WA
from scripts.s268_ceiling import L, PR, C, IX, IY, csi, day

E, A0, A1 = 1e-6, 20241001, 20250531


def unmap(q, t):
    """The Days 2-3 Moderate remap taken back."""
    if t == .40:
        return q
    c = np.where((q >= .15) & (q < .40), .15 + (q - .15) * (t - .15) / .25, q)
    return np.where((q >= .40) & (q < .70), t + (q - .40) * (.70 - t) / .30, c)


def main(live=False):
    from scripts.s253_ne_moderates import full_truth
    model, P = json.loads(IO.MODEL.read_text()), full_truth()
    F = dict(np.load(WA.FIT))
    area, out, M = np.asarray(F["area"]).reshape(L.shape), [], {}
    t = np.load(S.D / "truth.npz")
    PT = {int(v): c for v, c in zip(t["dates"], t["cat"])}
    from scipy import ndimage as ndi
    for d in (1, 2, 3):
        v, i, a, X = S.loadx(d)
        ok = np.isin(v, list(PT))
        v, i, a, X = v[ok], i[ok], a[ok], X[ok]
        nr = {int(x): ndi.maximum_filter(PT[int(x)] >= 3, 3).ravel() for x in np.unique(v)}
        y = np.array([nr[int(x)][j] for x, j in zip(v, i)])
        tr, te, La = v < A0, (v >= A0) & (v <= A1), np.full(len(v), np.nan)
        for k in range(1, 8):
            m = a == k
            q = m if len(np.unique(v[m & tr & y])) >= 8 else ((a >= 6) if k == 7 else (a > 0))
            if (m & te).any():
                La[m & te] = S.Logit().fit(S.design(X[q & tr], a[q & tr], S.SETS["G2"][0], False), y[q & tr]).lin(S.design(X[m & te], a[m & te], S.SETS["G2"][0], False))
        z = np.load(PR / "s273" / f"copy_{d}.npz")
        n = 0
        for x, g in zip(z["v"].tolist(), z["copy"]):
            if not (A0 <= x <= A1) or x not in P:
                continue
            f = np.zeros(L.shape)
            f[IY, IX] = g
            r = np.flatnonzero(v == x)
            n += len(r) > 0
            G = np.full((3, L.size), np.nan)
            G[2, i[r]] = La[r]
            cal = f if live else unmap(f, IO.day_rules(model, d)[0])                       # live: after the Days 2-3 stretch, as the site's code passes it (278)
            new = WA.moderates(f, WA.scores(f, cal, G, F[f"bars_{d}_0"], area), area, d, model, S.aifs_in(x, d))
            M[x, d] = (np.nan_to_num(f) >= .40 - E, np.nan_to_num(new) >= .40 - E)
        out.append(f"Day {d}: {n} days with ingredients, trained on {len(np.unique(v[tr]))} days")
    W = {"West Coast": area > 0, "California": (area >= 1) & (area <= 5), "Oregon / Washington": area >= 6}
    ks = sorted(M)
    ds = sorted({k[0] for k in ks})
    for n, w in W.items():
        w = w & L
        for lab, days in (("Days 1-3", (1, 2, 3)), ("Day 1", (1,)), ("Day 2", (2,)), ("Day 3", (3,))):
            k = [q for q in ks if q[1] in days]
            y = np.stack([P[q[0]][w] >= 3 for q in k])
            a, b = (np.stack([M[q][j][w] for q in k]) for j in (0, 1))
            c = lambda x: (int(x.sum()), int((x & y).sum()), csi(x, y))
            if n == "West Coast" and lab == "Days 1-3":
                A, B = c(a), c(b)
            out.append(f"{n} {lab}: Moderate boxes (right) threat: without {c(a)[0]} ({c(a)[1]}) {c(a)[2]:.3f}, with the rule {c(b)[0]} ({c(b)[1]}) {c(b)[2]:.3f}, PP {y.sum()}")
    w = W["West Coast"] & L
    on = [d for d in ds if (P[d][w] >= 3).any() or any(M[d, k][j][w].any() for k in (1, 2, 3) if (d, k) in M for j in (0, 1))]
    lost = 0
    for e in np.split(np.array(on), np.flatnonzero(np.diff([day(d).toordinal() for d in on]) > 1) + 1):
        q = np.zeros((2, 2), int)
        for d in e.tolist():
            for k in (1, 2, 3):
                if (d, k) in M:
                    for j in (0, 1):
                        q[j] += (M[d, k][j][w].sum(), (M[d, k][j][w] & (P[d][w] >= 3)).sum())
        lost += q[0, 1] > 0 and q[1, 1] == 0
        out.append(f"   {e[0]}..{e[-1]}: without {q[0, 0]} ({q[0, 1]}), with {q[1, 0]} ({q[1, 1]}), PP Moderate boxes {sum(int((P[d][w] >= 3).sum()) for d in e.tolist())}")
    mk = [2 * B[1] - B[0] >= 2 * A[1] - A[0], B[2] >= A[2] - .010, lost <= 1]
    out.append(f"marks {[bool(x) for x in mk]} => {'STANDS' if all(mk) else 'DOES NOT STAND'}")
    print("\n".join(out))
    (C.OUTPUT / ("s277_live.txt" if live else "s277.txt")).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import sys
    main("live" in sys.argv)
