"""Section 315b, reading only: is it the office or the ground? Observed / expected (s315) in two strips of two boxes that touch: across an office border, and the same step inside one office.
    V2A_TAG=2run python -m scripts.s315b_borders        -> output/s315b.txt"""
import numpy as np

from ero import config as C
from scripts.s268_ceiling import IX, IY, L
from scripts.s315_offices import NAMES, offices

B = 200


def main():
    z, E = np.load(C.PROCESSED / "s307" / "s315_rows.npz"), np.load(C.PROCESSED / "s307" / "s315_expected.npz")
    w = offices()
    c, dd, di = z["c"], *np.unique(z["d"], return_inverse=True)
    D = np.maximum(np.abs(IY[:, None] - IY[None]), np.abs(IX[:, None] - IX[None]))
    near = {q: np.where((w == q)[None], D, 999).min(1) for q in np.unique(w)}          # distance of every cell to each office
    S, across, inside = [], [], []
    def strip(m):
        S.append(m)
        return len(S) - 1
    O = np.unique(w)
    for a in O:
        for b in O:
            if a == b:
                continue
            s1, s2 = (w == a) & (near[b] <= 2), (w == a) & (near[b] >= 3) & (near[b] <= 4)
            if s1.sum() < 4:
                continue
            i = strip(s1)
            if a < b:
                t = (w == b) & (near[a] <= 2)
                if t.sum() >= 4:
                    across.append((i, strip(t)))
            if s2.sum() >= 4:
                inside.append((i, strip(s2)))
    M = np.array(S).T.astype(np.float32)                                              # cells x strips
    rng = np.random.default_rng(1)
    W = rng.multinomial(len(dd), np.ones(len(dd)) / len(dd), B).astype(np.float32)
    out = [f"{len(across)} borders, {len(inside)} steps inside an office; typical jump in observed / expected (x or /), noise from few storms removed; range from resampling the borders",
           "  kind of evidence         across a border       inside an office"]
    n = len(w)
    for k in NAMES:
        y, e = (np.zeros((len(dd), n), np.float32) for _ in range(2))
        y[di, c], e[di, c] = z[f"y_{k}"], E[k]
        o, x = y @ M, e @ M
        f = np.log((o.sum(0) + .5) / (x.sum(0) + .5))
        g = np.log((W @ o + .5) / (W @ x + .5))
        r = []
        for P in (across, inside):
            i, j = np.array(P).T
            ok = (x.sum(0)[i] >= 8) & (x.sum(0)[j] >= 8)
            i, j = i[ok], j[ok]
            q = (f[i] - f[j]) ** 2 - (g[:, i] - g[:, j]).var(0)
            t = lambda v: np.exp(np.sqrt(max(v, 0)))
            u = [q[rng.integers(0, len(q), len(q))].mean() for _ in range(1000)]
            r.append(f"x{t(q.mean()):.2f} ({t(np.percentile(u, 5)):.2f}-{t(np.percentile(u, 95)):.2f}, {len(q)})")
        out.append(f"  {NAMES[k]:22s} {r[0]:>22s} {r[1]:>22s}")
        print(out[-1], flush=True)
    (C.OUTPUT / "s315b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
