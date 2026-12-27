"""Section 319b, reading: California Days 4-5, October-May.
1. Is the size of the base model right there in other winters too? Out-of-sample base model (GEFS), Slight or higher (.15) against PP, winters 2021-22 to 2024-25.
2. The parked raise (194, 294 C: x1.5 inside .05-.39, no new Marginal, no Moderate) in northern and central California: how many of the added Slight boxes had flooding that was reported or measured?
    V2A_TAG=2run python -m scripts.s319b_days45        -> output/s319b.txt"""
import numpy as np

from ero import config as C
from scripts import score_record as R
from scripts.s268_ceiling import day
from scripts.s294_west_check import area, rows

L, E = R.L, 1e-6


def main():
    out = []
    say = lambda *x: (print(*x), out.append(" ".join(str(q) for q in x)))
    csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
    t, a = np.load(C.PROCESSED / "s316" / "truth.npz"), R.pieces()[L]
    V, pp = t["v"], t["pp"]
    w = V // 10000 - (V // 100 % 100 < 9)
    say("1. Base model alone, Days 4-5, Slight or higher over PP's Slight or higher, and threat score, by winter")
    for n, m in (("California", a == 0), ("Oregon and Washington", a == 1), ("rest of the country", a > 1)):
        r = []
        for y in (2021, 2022, 2023, 2024):
            q = np.zeros(3)
            for d in (4, 5):
                g = np.load(C.PROCESSED / "s316" / f"lead{d}.npz")["prob"]
                k = (w == y) & ~np.isin(V // 100 % 100, (6, 7, 8, 9)) & np.isfinite(g).any(1)
                f, p = np.nan_to_num(g[k][:, m]) >= .15 - E, pp[k][:, m] >= 2
                q += [(f & p).sum(), f.sum(), p.sum()]
            r.append(f"{y}-{(y + 1) % 100}: {q[1] / max(q[2], 1):.2f}x {csi(q):.3f} (PP {int(q[2])})")
        say(f"   {n:22s} " + " | ".join(r))
    X, A = [r for r in rows() if r[2] >= 4], area()[L]
    S = R.seen(sorted({x[1] for x in X}))
    say("\n2. The raise on Days 4-5: Slight or higher over PP, threat score, added boxes: PP Slight or higher, any observed flooding, reported or measured; map-days better / worse")
    for gn, ks in (("northern and central", (2, 3, 4)), ("Los Angeles, San Diego and the south", (1, 5))):
        m, all_ = np.isin(A, ks), []
        for s in "WF":
            r = [x for x in X if x[0] == s]
            H, add, z = np.zeros((len(r), 2, 3)), np.zeros(4), [0, 0]
            for j, (_, v, d, g, p, u, _) in enumerate(r):
                f0 = g >= .15 - E
                f1 = f0 | ((g >= .10 - E) & (g < .40 - E))
                y = p >= 2
                for i, f in enumerate((f0, f1)):
                    H[j, i] = (f & y & m).sum(), (f & m).sum(), (y & m).sum()
                n = f1 & ~f0 & m
                add += (n.sum(), (n & y).sum(), 0 if u is None else (n & u).sum(), (n & S[v][L]).sum())
                c = csi(H[j])
                z = [z[0] + (c[1] > c[0] + 1e-9), z[1] + (c[1] < c[0] - 1e-9)]
            all_.append((np.array([day(x[1]).toordinal() // 7 for x in r]), H))
            q = H.sum(0)
            say(f"   {gn:38s} {'winter 2025-26' if s == 'W' else 'this fall':14s} {q[0, 1] / q[0, 2]:.2f}x -> {q[1, 1] / q[1, 2]:.2f}x | {csi(q)[0]:.3f} -> {csi(q)[1]:.3f} | added {int(add[0])}: PP {add[1] / add[0]:.0%}, any {add[2] / add[0]:.0%}, reported or measured {add[3] / add[0]:.0%} | {z[0]} / {z[1]}")
        wk, H = np.concatenate([x[0] for x in all_]), np.concatenate([x[1] for x in all_])
        u = np.unique(wk, return_inverse=True)[1]
        c = np.stack([np.bincount(u, H[:, i, k]) for i in range(2) for k in range(3)], 1).reshape(-1, 2, 3)
        b = csi(c[np.random.default_rng(0).integers(0, len(c), (4000, len(c)))].sum(1))
        e = b[:, 1] - b[:, 0]
        say(f"   {gn:38s} both seasons   {csi(H.sum(0))[0]:.3f} -> {csi(H.sum(0))[1]:.3f}, better in {(e > 0).mean():.0%} of whole-week resamples, 2.5% bound {np.percentile(e, 2.5):+.3f}")
    (C.OUTPUT / "s319b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
