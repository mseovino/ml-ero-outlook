"""Section 302, fifth round: the recipe of 251 (half our value, half the long record, one bar per region) in every region (plan in VALIDATION.md first).
    V2A_TAG=2run python -m scripts.s302e_regions          -> output/s302e.txt"""
import pickle

from scripts.s302_moderate_model import *                      # noqa: F401,F403
from scripts.s302d_category_check import REG, RN, grids


def by_region(M, P):
    """{(region, season, group): counts}: areas and PP areas go to the region most of their boxes lie in."""
    from scripts.s301_trust import groups
    c = {}
    add = lambda r, k, x: c.__setitem__((r, not cool(k[0]), GROUP[k[1]]), c.get((r, not cool(k[0]), GROUP[k[1]]), np.zeros(4)) + x)
    reg = lambda q: np.bincount(REG[q][REG[q] >= 0], minlength=7).argmax()
    for k, g in M.items():
        t = (P[k[0]] >= 3) & L
        n3, G = near(t, 2), groups(g)
        for q in G:
            add(reg(q), k, [1, (q & n3).any(), 0, 0])
        lab, n = ndi.label(t, BOX)
        for j in range(1, n + 1):
            q = lab == j
            if q.sum() >= 3:
                add(reg(q), k, [0, 0, any((near(q, 2) & a).any() for a in G), 1])
    return c


def main():
    R, S = pickle.load(open(D / "rows.pkl", "rb")), pickle.load(open(D / "scores.pkl", "rb"))
    O, P = today()
    M = {(v, d): O[v, d] for d in R for v in R[d]["days"] if (v, d) in O and v in P}
    B = {d: grids(R, S, d, ["L"]) for d in R}
    N = {k: np.where(g >= .70 - E6, g, np.minimum(g, .399)) for k, g in M.items()}
    for g in ("D1-2", "D3", "D4-5"):
        for w in (False, True):
            K = [k for k in M if GROUP[k[1]] == g and cool(k[0]) != w and k[0] in B[k[1]]]
            dev = [k for k in K if k[0] <= LAST_DEV]
            for r in range(7):
                q = (REG == r) & L
                n = sum(int((M[k][q] >= .40 - E6).sum()) for k in dev)
                if n == 0:
                    continue
                ok = lambda k: np.where(q & (M[k] >= .15 - E6), np.nan_to_num(B[k[1]][k[0]]["L"], nan=-99), -99)
                x = np.sort(np.concatenate([ok(k)[q] for k in dev]))[::-1]
                bar = x[max(int(.8 * n) - 1, 0)]
                for k in K:
                    m = q & (ok(k) >= bar)
                    N[k] = np.where(m & (N[k] < .70 - E6), np.clip(M[k], .40, .69), N[k])
    A = {"now": M, "size 4 / 15": {k: small(g, 4 if cool(k[0]) else 15) for k, g in M.items()}, "region bars": {k: small(g, 4 if cool(k[0]) else 15) for k, g in N.items()}}
    T = {n: by_region(m, P) for n, m in A.items()}
    out = []
    say = lambda s: (out.append(s), print(s))
    thr = lambda c: c[2] / max(c[3] + c[0] - c[1], 1)
    for g in ("D1-2", "D3", "D4-5"):
        for w in (False, True):
            say(f"\n{g} {'Jun-Sep' if w else 'Oct-May'}: right / drawn, PP areas touched, area threat")
            for r in [*range(7), None]:
                c = {n: sum((x for k, x in t.items() if (r is None or k[0] == r) and k[1] == w and k[2] == g), np.zeros(4)) for n, t in T.items()}
                a, z, b = c["now"], c["size 4 / 15"], c["region bars"]
                ok = a[0] >= 10 and b[1] / max(b[0], 1) >= a[1] / a[0] + .10 and b[2] >= .95 * a[2] and thr(b) > thr(z)
                say(f"  {'all' if r is None else RN[r]:10s} " + " | ".join(f"{n} {x[1]:3.0f} / {x[0]:3.0f}, {x[2]:3.0f} of {x[3]:3.0f}, {thr(x):.3f}" for n, x in c.items()) + ("  PASS" if ok else ""))
    _, C = pickle.load(open(D / "check.pkl", "rb"))
    a, b = by_region(C["now"], P), by_region(C["301b"], P)
    say("\nOct-Dec 2026, Days 1-3: now | 301b")
    for r in range(7):
        x, y = (sum((q for k, q in t.items() if k[0] == r and not k[1]), np.zeros(4)) for t in (a, b))
        say(f"  {RN[r]:10s} {x[1]:3.0f} / {x[0]:3.0f}, {x[2]:3.0f} of {x[3]:3.0f} | {y[1]:3.0f} / {y[0]:3.0f}, {y[2]:3.0f} of {y[3]:3.0f}")
    from ero import config
    (config.OUTPUT / "s302e.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
