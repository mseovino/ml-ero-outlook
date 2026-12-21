"""Section 193b: SE Oct-May size-matched Slight line, then the offered package on all land (VALIDATION.md 193b).
    python -m scripts.s193b_se_and_package DIR"""
import sys

import numpy as np

from scripts.s193_slight_line import COOL, KS, LEADS, csi, load, table


def boot(A, day, j, b, q):
    ud, lo = np.unique(day), []
    T = np.stack([A[day == u].sum(0) for u in ud])
    for sd in (0, 1):
        g = np.random.default_rng(sd)
        W = np.stack([np.bincount(g.integers(0, len(ud), len(ud)), minlength=len(ud)) for _ in range(4000)])
        s = csi(np.einsum("wd,dkm->wkm", W, T[:, [b, j]]))
        lo.append(np.percentile(s[:, 1] - s[:, 0], q))
    return min(lo)


def main(D):
    F, P, F2, P2, REG = load(D)
    b, F = KS.index(1), {k: v for k, v in F.items() if k[0] // 100 % 100 in COOL}
    se = {}
    for ln, ld in LEADS.items():
        ks, k2 = sorted(k for k in F if k[1] in ld), sorted(k for k in F2 if k[1] in ld)
        A, B = table(F, P, ks, REG["SE"]), table(F2, P2, k2, REG["SE"])
        n, m = A.sum(0), B.sum(0)
        bi, b2 = n[:, 1] / n[:, 2], m[:, 1] / m[:, 2]
        j = max(i for i in range(len(KS)) if bi[i] <= 1.2)
        lo = boot(A, np.array([k[0] for k in ks]), j, b, .5)
        ad = [(x[j, 0] - x[b, 0]) / max(x[j, 1] - x[b, 1], 1) for x in (n, m)]
        ok = [lo > 0, csi(m)[j] >= csi(m)[b] and b2[j] <= 1.3, min(ad) >= 1 / 3]
        if j > b and all(ok):
            se[ln] = KS[j]
        print(f"SE {ln}: k {KS[j]} CSI {csi(n)[b]:.3f}->{csi(n)[j]:.3f} low {lo:+.3f} bias {bi[b]:.2f}->{bi[j]:.2f} | this season {csi(m)[b]:.3f}->{csi(m)[j]:.3f} bias {b2[b]:.2f}->{b2[j]:.2f} | added cells verifying {ad[0]:.0%} / {ad[1]:.0%} | {[bool(x) for x in ok]}")
    print("SE adopted:", se)
    land = sum(REG.values()) > 0
    for kw in (1.5, 2):
        print(f"\nPackage, West Days 4-5 k {kw}, SE {se}: all land outside the Pacific Northwest box, SLGT+")
        for lab, f, p in (("last season", F, P), ("this season", F2, P2)):
            for ln, ld in LEADS.items():
                t = np.zeros((2, 3))
                for k in f:
                    if k[1] not in ld:
                        continue
                    g = f[k].copy()
                    for r, c in ([("SE", se[ln])] if ln in se else []) + ([("Pacific rest", kw), ("WEST other", kw)] if ln == "D4-5" else []):
                        q = REG[r] & (g >= .05) & (g < .40)
                        g[q] = np.clip(g[q] * c, .05, .39)
                    y = (p[k[0]] >= 2) & (p[k[0]] <= 4) & land
                    for i, x in enumerate((f[k] >= .15, g >= .15)):
                        t[i] += (x & y).sum(), (x & land).sum(), y.sum()
                print(f"  {lab} {ln:4s} CSI {csi(t)[0]:.3f}->{csi(t)[1]:.3f} bias {t[0, 1] / t[0, 2]:.2f}->{t[1, 1] / t[1, 2]:.2f} caught {t[0, 0] / t[0, 2]:.0%}->{t[1, 0] / t[1, 2]:.0%} verified {t[0, 0] / t[0, 1]:.0%}->{t[1, 0] / t[1, 1]:.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
