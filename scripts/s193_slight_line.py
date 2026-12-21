"""Section 193: Slight line by region, season and lead (VALIDATION.md 193). Needs live_1/2/3/45.npz from scripts/s193_chain_maps.py and the
published maps of this season (live2.npz) in DIR.
    python -m scripts.s193_slight_line DIR"""
import sys

import numpy as np

KS = (.7, .85, 1, 1.25, 1.5, 1.75, 2)
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
LEADS = {"D1-2": (1, 2), "D3": (3,), "D4-5": (4, 5)}
csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)


def pick(c):
    return min((i for i in range(len(KS)) if c[i] >= c.max() - .003), key=lambda i: abs(np.log(KS[i])))


def load(D):
    F, P = {}, {}
    for part in ("1", "2", "3", "45"):
        z = np.load(f"{D}/live_{part}.npz")
        reg, land = z["reg"], z["land"]
        for k in z.files:
            if k.startswith("f_"):
                F[tuple(map(int, k.split("_")[1:]))] = z[k]
            elif k.startswith("pp_"):
                P[int(k[3:])] = z[k]
    z = np.load(f"{D}/live2.npz")
    P2 = {int(k[3:]): z[k] for k in z.files if k.startswith("pp_")}
    F2 = {tuple(map(int, k.split("_")[2:])): np.nan_to_num(z[k]) for k in z.files if k.startswith("fg_imp_") and "pre" not in k}
    i, j = np.indices(reg.shape)
    pnw = land & (50 - .5 * i >= 45) & (-125 + .5 * j <= -120)
    R = {("Pacific rest" if r == "Pacific" else r): land & (reg == r) & ~pnw for r in ("Pacific", "WEST other", "MDWST", "NE", "PLAINS", "SE")}
    return F, P, {k: v for k, v in F2.items() if k[0] in P2}, P2, R


def table(F, P, keys, R):
    A = np.zeros((len(keys), len(KS), 3))
    for n, k in enumerate(keys):
        f, p = F[k][R], P[k[0]][R]
        y, mid = (p >= 2) & (p <= 4), (f >= .05) & (f < .40)
        for i, c in enumerate(KS):
            x = np.where(mid, np.clip(f * c, .05, .39), f) >= .15
            A[n, i] = (x & y).sum(), x.sum(), y.sum()
    return A


def main(D):
    F, P, F2, P2, REG = load(D)
    b = KS.index(1)
    ad = []
    for sea in ("Oct-May", "Jun-Sep"):
        for r, R in REG.items():
            for ln, ld in LEADS.items():
                keys = sorted(k for k in F if k[1] in ld and (k[0] // 100 % 100 in COOL) == (sea == "Oct-May"))
                A = table(F, P, keys, R)
                day, mon = np.array([k[0] for k in keys]), np.array([k[0] // 100 for k in keys])
                n = A.sum(0)
                c = csi(n)
                j = pick(c)
                N = sum(A[mon == m][:, pick(csi(A[mon != m].sum(0)))].sum(0) for m in np.unique(mon))
                gain, ud = csi(N) - c[b], np.unique(day)
                T, lo = np.stack([A[day == u].sum(0) for u in ud]), []
                for sd in (0, 1):
                    g = np.random.default_rng(sd)
                    W = np.stack([np.bincount(g.integers(0, len(ud), len(ud)), minlength=len(ud)) for _ in range(4000)])
                    s = csi(np.einsum("wd,dkm->wkm", W, T[:, [b, j]]))
                    lo.append(np.percentile(s[:, 1] - s[:, 0], .5))
                bi = n[:, 1] / np.maximum(n[:, 2], 1)
                ok = [gain >= .010, min(lo) > 0, bool((.5 <= bi[j] <= 1.2) or (abs(bi[j] - 1) < abs(bi[b] - 1) and bi[j] <= 1.2))]
                s2 = ""
                if sea == "Oct-May":
                    m = table(F2, P2, [k for k in F2 if k[1] in ld], R).sum(0)
                    c2 = csi(m)
                    ok.append(bool(c2[j] >= c2[b]))
                    s2 = f" | this season CSI {c2[b]:.3f}->{c2[j]:.3f} bias {m[b, 1] / max(m[b, 2], 1):.2f}->{m[j, 1] / max(m[j, 2], 1):.2f}"
                v = "ADOPT" if j != b and all(ok) else "-"
                if v == "ADOPT":
                    ad.append((sea, r, ln, KS[j]))
                print(f"{sea} {r:12s} {ln:4s} k {KS[j]:<4} CSI {c[b]:.3f}->{c[j]:.3f} nested {gain:+.3f} low {min(lo):+.3f} bias {bi[b]:.2f}->{bi[j]:.2f} hits {n[b, 0]:.0f}->{n[j, 0]:.0f}{s2} | {''.join('Y' if q else 'n' for q in ok)} {v}")
    print("\nadopted:", *ad, sep="\n  ")


if __name__ == "__main__":
    main(sys.argv[1])
