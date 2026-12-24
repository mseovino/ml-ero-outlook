"""Section 256: Northeast cool-season Marginals, same size but placed with the long-record trees (VALIDATION.md 256). Research only.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s256_ne_marginals   -> output/s256.txt"""
import numpy as np

from ero import config as C

D4 = C.PROCESSED / "s254"


def main():
    from scripts import s225_scorecard as S
    from scripts.s200_score import truth
    from scripts.s251_west_coast import lgt
    from scripts.s253_ne_moderates import full_truth
    from scripts.s254_ne_footprint import live_maps
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    P, maps, NE = full_truth(), live_maps(), np.load(D4 / "area.npy") > 0
    live = {k: g[1] for k, g in maps.items() if k[0] // 100 % 100 not in (6, 7, 8, 9)}
    cand = {}
    for d in range(1, 6):
        z = np.load(D4 / f"dry_{d}.npz")
        k = z["v"] >= 20251001
        v, i, a, t = z["v"][k], z["i"][k], z["a"][k], lgt(z["T_1_all"][k].astype(float))
        cal, fin = np.full(len(v), np.nan), np.full(len(v), np.nan)
        for x in np.unique(v):
            if (int(x), d) in live:
                r = np.flatnonzero(v == x)
                cal[r], fin[r] = lgt(maps[int(x), d][0].ravel()[i[r]]), live[int(x), d].ravel()[i[r]]
        win, mon = (v <= 20260531) & np.isfinite(cal), v // 100
        for (x, dd), f in live.items():
            r = np.flatnonzero(v == x)
            if dd != d or not len(r):
                continue
            q, mm = f.copy().ravel(), (x // 100 if x <= 20260531 else 0)
            for p in (1, 2):
                b, w = win & (a == p) & (mon != mm), r[a[r] == p]
                s = lambda j: sum((y[j] - y[b].mean()) / (y[b].std() + 1e-6) for y in (cal, t)) / 2
                n = int((fin[b] >= .05 - 1e-6).sum())
                bar = np.sort(s(np.flatnonzero(b)))[::-1][n - 1]
                c = q[i[w]]
                q[i[w]] = np.where(c >= .15 - 1e-6, c, np.where(s(w) >= bar, np.clip(c, .05, .149), np.minimum(c, .049)))
            cand[x, d] = q.reshape(f.shape)
    ks0 = sorted(k for k in cand if k[0] in P)
    _, UR, FW = truth()
    m = lambda g: (g >= .05 - 1e-6) & NE
    per = {"winter": (20251001, 20260531), "fall": (20261001, 20261220)}
    for grp in ((1, 2, 3), (4, 5)):
        ok, T, V = [], [], []
        for lab, (lo, hi) in per.items():
            ks = [k for k in ks0 if lo <= k[0] <= hi and k[1] in grp]
            t = np.array([[S.tri(m(g[k]), (P[k[0]] >= 1) & NE) for g in (live, cand)] for k in ks], float)
            T.append(t)
            V += [k[0] for k in ks]
            c = S.csi(t.sum(0))
            lost = [k for k, e in zip(ks, t) if e[0, 2] >= 20 and e[0, 0] > 0 and e[1, 0] == 0]
            say(f"\nDays {grp[0]}-{grp[-1]}, {lab}: {len(ks)} maps; Marginal or higher drawn {t[:, 0, 1].sum():.0f} -> {t[:, 1, 1].sum():.0f} (PP {t[:, 0, 2].sum():.0f}), right {t[:, 0, 0].sum():.0f} -> {t[:, 1, 0].sum():.0f}, CSI {c[0]:.3f} -> {c[1]:.3f}; days that lose all: {lost}")
            r = []
            S.card(f"M {lab}", {k: live[k] for k in ks}, {k: cand[k] for k in ks}, P, UR, FW, r)
            for x in r[:3]:
                say("  " + x)
            u = "'UFVS probability': True" in r[0] and "'warnings': True" in r[0]
            ok += [c[1] - c[0] >= (.010 if lab == "winter" else 0), u, not lost]
        T, (u, j) = np.concatenate(T), np.unique(V, return_inverse=True)
        D = np.zeros((len(u), 2, 3))
        np.add.at(D, j, T)
        B = S.csi(D[np.random.default_rng(0).integers(0, len(u), (4000, len(u)))].sum(1))
        p = (B[:, 1] > B[:, 0]).mean()
        ok.append(p >= .9)
        say(f"  both periods: CSI {S.csi(T.sum(0))[0]:.3f} -> {S.csi(T.sum(0))[1]:.3f}, better in {p:.0%} of draws\n  DAYS {grp[0]}-{grp[-1]}: {'PASS' if all(ok) else 'FAIL'} {[bool(x) for x in ok]} (winter CSI, UFVS and warnings, no day lost; fall the same; draws)")
    (C.OUTPUT / "s256.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
