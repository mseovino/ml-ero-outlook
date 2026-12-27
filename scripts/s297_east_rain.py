"""Section 297: East winter Moderates on Days 1-2 only with enough forecast rain (VALIDATION.md 297, plan committed first).
    V2A_TAG=2run python -m scripts.s297_east_rain"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from scripts.s268_ceiling import L, PR, C, day
from scripts.s279_east_options import E, samples, setup

T = (1.5, 2.0, 2.5, 3.0)


def rain(d):
    """{valid: GEFS 5-member mean 24-h rain, highest in the box or a neighbour (in)} of the runs of lead d."""
    z = np.load(PR / "s282" / f"table_{d}.npz")
    v, i, x = z["v"], z["i"], z["X"][:, 1].astype(float)
    k = v > 20200101
    v, i, x = v[k], i[k], x[k]
    e = np.flatnonzero(np.diff(v, prepend=-1, append=-1))
    out = {}
    for a, b in zip(e[:-1], e[1:]):
        g = np.zeros(L.size)
        g[i[a:b]] = np.nan_to_num(x[a:b])
        out[int(v[a])] = g.reshape(L.shape)
    return out


def main():
    P, model, rest, east, *_ = setup()
    ne, rows, out, miss = east & ~rest, [], [], []
    for d in (1, 2):
        Q = rain(d)
        for s, days in samples(d).items():
            for v, g in days if s != "copy2" else []:
                g = np.nan_to_num(g.astype(float))
                m = east & (g >= .40 - E)
                if not m.any():
                    continue
                if v not in Q:
                    miss.append((d, v, int(m.sum())))
                    continue
                for a in np.flatnonzero(m):
                    rows.append((d, {"fresh": 0, "copy": 1, "ours": 2}[s], v, a, Q[v].flat[a], P[v].flat[a] >= 3, ne.flat[a], g.flat[a]))
    A = np.array(rows, float)
    d, s, v, _, q, y, n, _ = A.T
    y, n = y > 0, n > 0
    out.append(f"no GEFS rain for: {miss}")
    val = lambda k: y[k].sum() - .5 * (~y[k]).sum()
    show = lambda k: f"{k.sum():4d} ({y[k].sum():4d}, {100 * y[k].mean() if k.any() else 0:.0f}%) {val(k):7.1f}"
    for nm, m in (("fresh", s == 0), ("copy", s == 1), ("ours", s == 2), ("fresh+copy", s < 2)):
        for ar, a in (("East", n | ~n), ("NE", n), ("rest", ~n)):
            out.append(f"{nm:10s} {ar:4s} all {show(m & a)} | " + " | ".join(f"T{t} {show(m & a & (q >= t))}" for t in T))
    for ar, a in (("NE", n), ("rest", ~n)):
        out.append(f"by rain, all samples, {ar}: " + ", ".join(f"{lo}-{hi} in {show(a & (q >= lo) & (q < hi))}" for lo, hi in ((0, 1), (1, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 4), (4, 99))))
    best = max(T, key=lambda t: val((s < 2) & (q >= t)))
    wk = np.array([day(int(x)).toordinal() // 7 for x in v])
    w = np.unique(wk[s < 2], return_inverse=True)[1]
    c = np.where(y, 1, -.5)[s < 2]
    b0, b1 = np.bincount(w, c), np.bincount(w, c * (q[s < 2] >= best))
    K = np.random.default_rng(0).integers(0, len(b0), (4000, len(b0)))
    p = np.mean(b1[K].sum(1) > b0[K].sum(1))
    kept = y[(s < 2) & (q >= best)].sum() / y[s < 2].sum()
    out.append(f"chosen T {best}: higher in {p:.0%} of resamples; right boxes kept {kept:.0%}; our own maps {val(s == 2):.1f} -> {val((s == 2) & (q >= best)):.1f}; marks 1-3 {[bool(val((s < 2) & (q >= best)) > val(s < 2) and p >= .8), bool(val((s == 2) & (q >= best)) > val(s == 2)), bool(kept >= .8)]}")
    print("\n".join(out))
    (C.OUTPUT / "s297.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
