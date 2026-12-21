"""Section 195: blend with the previous run's map for the same valid day, Days 1-4, equal area (VALIDATION.md 195).
Same inputs as s193_slight_line.
    python -m scripts.s195_prev_run_blend DIR"""
import sys

import numpy as np

from scripts.s193_slight_line import COOL, csi, load

WS = (0, .2, .35, .5)
LEV = ((.05, 1), (.15, 2))
lg = lambda p: np.log(p / (1 - p))


def stack(F, P, keys, land):
    a = np.stack([F[k][land] for k in keys])
    b = np.stack([F[k[0], k[1] + 1][land] for k in keys])
    y = np.stack([P[k[0]][land] for k in keys])
    s = [(1 - w) * lg(np.clip(a, .002, .98)) + w * lg(np.clip(b, .002, .98)) for w in WS]
    return a, np.where(y > 4, 0, y), [np.where(a >= .395, 9., x).astype(np.float32) for x in s]


def lines(a, S, tr):
    """per w: s-lines with as many cells as the current map has at each level over grids tr"""
    out = []
    for i, s in enumerate(S):
        if i == 0:
            out.append([lg(np.float32(t)) - 1e-5 for t, _ in LEV])
            continue
        q = np.sort(s[tr].ravel())[::-1]
        out.append([q[max(int((a[tr] >= t).sum()) - 1, 0)] for t, _ in LEV])
    return out


def counts(y, S, L):
    A = np.zeros((len(y), len(WS), len(LEV), 3))
    for i, s in enumerate(S):
        for j, (_, c) in enumerate(LEV):
            x, o = s >= L[i][j], y >= c
            A[:, i, j] = np.stack([(x & o).sum(1), x.sum(1), o.sum(1)], 1)
    return A


def pick(m):
    return next(i for i in range(len(WS)) if m[i] >= m.max() - .002)


def main(D):
    F, P, F2, P2, REG = load(D)
    land = sum(REG.values()) > 0
    land |= np.load(f"{D}/live_45.npz")["land"]
    for sea in ("Oct-May", "Jun-Sep"):
        for d in (1, 2, 3, 4):
            keys = sorted(k for k in F if k[1] == d and (k[0], d + 1) in F and (k[0] // 100 % 100 in COOL) == (sea == "Oct-May"))
            a, y, S = stack(F, P, keys, land)
            day, mon = np.array([k[0] for k in keys]), np.array([k[0] // 100 for k in keys])
            L = lines(a, S, np.ones(len(keys), bool))
            A = counts(y, S, L)
            c = csi(A.sum(0))
            m = c.mean(-1)
            j = pick(m)
            N, ch = np.zeros((len(LEV), 3)), []
            for u in np.unique(mon):
                tr, te = mon != u, mon == u
                Lt = lines(a, S, tr)
                k = pick(csi(counts(y[tr], [s[tr] for s in S], Lt).sum(0)).mean(-1))
                ch.append(WS[k])
                N += counts(y[te], [s[te] for s in S], Lt)[:, k].sum(0)
            gain = csi(N).mean() - m[0]
            lo = []
            for sd in (0, 1):
                g = np.random.default_rng(sd)
                W = np.stack([np.bincount(g.integers(0, len(day), len(day)), minlength=len(day)) for _ in range(4000)])
                s = csi(np.einsum("wd,dklm->wklm", W, A[:, [0, j]])).mean(-1)
                lo.append(np.percentile(s[:, 1] - s[:, 0], .5))
            ok = [gain >= .005, min(lo) > 0, bool((c[j] >= c[0] - .002).all())]
            t2 = ""
            if sea == "Oct-May":
                k2 = sorted(k for k in F2 if k[1] == d and (k[0], d + 1) in F2)
                _, y2, S2 = stack(F2, P2, k2, land)
                n2 = counts(y2, S2, L).sum(0)
                c2 = csi(n2)
                ok.append(bool(c2[j].mean() >= c2[0].mean()))
                t2 = " | this season " + " ".join(f"w{w}: {c2[i, 0]:.3f}/{c2[i, 1]:.3f}" for i, w in enumerate(WS))
            print(f"{sea} Day {d} ({len(keys)} days) CSI MRGL+/SLGT+ " + " ".join(f"w{w}: {c[i, 0]:.3f}/{c[i, 1]:.3f}" for i, w in enumerate(WS))
                  + f" | chosen {WS[j]} nested {gain:+.4f} (w {sorted(set(ch))}) low {min(lo):+.4f}{t2} | {''.join('Y' if q else 'n' for q in ok)} {'ADOPT' if j and all(ok) else '-'}")


if __name__ == "__main__":
    main(sys.argv[1])
