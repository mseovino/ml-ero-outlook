"""Section 290: size of Marginals and Slights corrected from how the last weeks verified (VALIDATION.md 290).
    V2A_TAG=2run python -m scripts.s290_self_size     -> output/s290.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C
from scripts.s283_five_years import AREAS, E, LINES, areas, day, judge, load, season, th, truths

WS, LAG, C0 = (30, 60, 90), 5, 100.


def main():
    Q, A, out = load(truths(), (1, 2, 3)), areas(), []
    v, d, st, g = Q["v"], Q["d"], Q["set"], Q["m"]
    o = np.array([day(int(x)).toordinal() for x in v])
    o0, n = o.min(), o.max() - o.min() + 1
    run = o - (d - 1) - o0                                                                # day the run is made
    se, wk = season(v), o // 7
    for li, (t, nx, _, c) in LINES.items():
        if c == 3:
            continue
        y, live = Q["p"] >= c, g >= t - E
        B = np.zeros((2, 7, n + 1))                                                       # drawn, PP; area; running sum over valid days
        for a in range(7):
            for q, x in enumerate((live, y)):
                B[q, a, 1:] = np.cumsum(np.bincount(o - o0, x[:, A == a].sum(1), minlength=n))

        def past(end, W):
            """Boxes over the W valid days before day `end` (that day not included)."""
            hi, lo = np.clip(end, 0, n), np.clip(end - W, 0, n)
            return B[:, :, hi] - B[:, :, lo]
        fac = {W: np.clip(((lambda b: (b[1] + C0) / (b[0] + C0))(past(run - LAG + 1, W))) ** .5, .5, 2.).T for W in WS}          # row, area
        # placebo: same calendar day one season earlier
        old = run - 365
        old = np.where(old < 60, run + 3 * 365, old)
        pla = {W: np.clip(((lambda b: (b[1] + C0) / (b[0] + C0))(past(old - LAG + 1, W))) ** .5, .5, 2.).T for W in WS}
        pick = lambda f: (g >= t / f[:, A] - E) | (g >= nx - E)
        N, X = {W: pick(fac[W]) for W in WS}, {W: pick(pla[W]) for W in WS}
        r = lambda W, s: np.log((lambda b: (b[1] + C0) / (b[0] + C0))(past(np.arange(W, n - W, 15) + s, W)))
        a1, a2 = r(30, 0), r(30, 30 + LAG)
        dm = lambda x: x - x.mean(1, keepdims=True)
        out.append(f"{li}: size error of the last 30 days against the next 30 (from {LAG} days on), correlation within areas: " + ", ".join(f"{an} {np.corrcoef(a1[i], a2[i])[0, 1]:.2f}" for i, an in enumerate(AREAS)) + f"; all {np.corrcoef(dm(a1).ravel(), dm(a2).ravel())[0, 1]:.2f}")
        for ln, ld in (("Days 1-2", (1, 2)), ("Day 3", (3,))):
            k = np.isin(d, ld)
            H = {W: np.stack([(N[W] & y).sum(1), N[W].sum(1), y.sum(1)], 1).astype(float) for W in WS}
            choose = lambda m: max(WS, key=lambda W: th(H[W][m].sum(0)))
            new, plc, best = live.copy(), live.copy(), choose(k & (st == 0))
            for x in np.unique(se[k & (st == 0)]):
                m = k & (st == 0) & (se == x)
                W = choose(k & (st == 0) & (se != x))
                new[m], plc[m] = N[W][m], X[W][m]
            m = k & (st == 1)
            new[m], plc[m] = N[best][m], X[best][m]
            z = [q[k] for q in (y, Q["u"], Q["w"])]
            m, txt, q = judge((live[k], new[k]), *z, st[k], se[k], wk[k], False, f"{ln} {li} W {best}")
            _, tx2, q2 = judge((live[k], plc[k]), *z, st[k], se[k], wk[k], False, "placebo")
            m.append(all(q[s]["pp"][1] - q[s]["pp"][0] > q2[s]["pp"][1] - q2[s]["pp"][0] for s in (0, 1)))
            out += [f"{'PASS' if all(m) else 'no'} {''.join('Yn'[not i] for i in m)} {txt}", "      " + tx2]
            out.append("      factors, 10 / 50 / 90 percentile by area: " + ", ".join(f"{an} " + "/".join(f"{i:.2f}" for i in np.percentile(fac[best][k][:, a], (10, 50, 90))) for a, an in enumerate(AREAS)))
    print("\n".join(out))
    (C.OUTPUT / "s290.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
