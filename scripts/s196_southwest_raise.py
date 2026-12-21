"""Section 196: the Days 4-5 raise only in S CA and AZ / NM, scored without the three biggest days of each season (VALIDATION.md 196).
Same inputs as s194_ufvs_events.
    python -m scripts.s196_southwest_raise DIR"""
import sys

import numpy as np
from scipy import ndimage as ndi

from scripts.s193_slight_line import COOL, csi, load
from scripts.s194_ufvs_events import ST, ufvs_this_season

KS = (1, 1.25, 1.5, 1.75)


def nc(x, y, Y):
    miss = (y & ~ndi.binary_dilation(x, ST, 2)).sum()
    return (x & Y).sum() / max(x.sum() + miss, 1)


def main(D):
    F, P, F2, P2, REG = load(D)
    W = REG["Pacific rest"] | REG["WEST other"]
    i, j = np.indices(W.shape)
    lat, lon = 50 - .5 * i, -125 + .5 * j
    B = {"SCA": W & (lon <= -114.5) & (lat < 37.5), "AZNM": W & (lon > -114.5) & (lat < 37)}
    U_ = B["SCA"] | B["AZNM"]
    B["(N CA)"] = W & (lon <= -119) & (lat >= 37.5)
    B["(interior)"] = W & ~U_ & ~B["(N CA)"]
    q = np.load("data/processed/s188_preds.npz")
    U = {}
    for v in np.unique(q["v"]):
        s = q["v"] == v
        g = np.full(W.size, np.nan)
        g[q["cell"][s]] = q["yo"][s]
        U[int(v)] = g.reshape(W.shape)
    ok = {n: [] for n in range(1, 6)}
    for lab, f, p, u in (("last season", {k: v for k, v in F.items() if k[0] // 100 % 100 in COOL}, P, U), ("this season", F2, P2, ufvs_this_season(D))):
        ks = sorted(k for k in f if k[1] in (4, 5))
        day = np.array([k[0] for k in ks])
        A, add, ne = np.zeros((len(ks), len(KS), 4, 3)), [], np.full((len(ks), 2), np.nan)
        for n, k in enumerate(ks):
            g, y = f[k], (p[k[0]] >= 2) & (p[k[0]] <= 4)
            m = (g >= .05) & (g < .40)
            X = [np.where(m, np.clip(g * c, .05, .39), g) >= .15 for c in KS]
            for a, x in enumerate(X):
                for b, R in enumerate(B.values()):
                    A[n, a, b] = (x & y & R).sum(), (x & R).sum(), (y & R).sum()
            nw = X[2] & ~X[0]
            add.append([(nw & y & R).sum() for R in B.values()] + [u[k[0]][nw & R] if k[0] in u else np.zeros(0) for R in B.values()])
            a, b, y = X[0] & U_, X[2] & U_, y & U_
            if max(a.sum(), b.sum(), y.sum()) >= 8:
                Y = ndi.binary_dilation(y, ST, 2)
                ne[n] = nc(a, y, Y), nc(b, y, Y)
        hit = np.array([x[0] + x[1] for x in add])
        ud = np.unique(day)
        big = sorted(ud, key=lambda v: -hit[day == v].sum())[:3]
        keep = ~np.isin(day, big)
        print(f"\n{lab}: {len(ks)} grids; left out {[int(x) for x in big]} ({hit[~keep].sum()} of {hit.sum()} added hits)")
        for nm, sel in (("all days", np.ones(len(ks), bool)), ("without them", keep)):
            t = A[sel].sum(0)
            for b, r in enumerate(B):
                x = np.concatenate([a[4 + b] for a, s in zip(add, sel) if s])
                na = t[2, b, 1] - t[0, b, 1]
                print(f"  {nm:12s} {r:10s} SLGT+ CSI " + " ".join(f"x{c} {csi(t[a, b]):.3f} (bias {t[a, b, 1] / max(t[a, b, 2], 1):.2f})" for a, c in enumerate(KS))
                      + f" | x1.5 added {na:.0f}, PP SLGT+ {(t[2, b, 0] - t[0, b, 0]) / max(na, 1):.0%}, UFVS {np.nanmean(x) if x.size else np.nan:.0%} (n{x.size})")
                if b < 2:
                    if nm == "all days":
                        ok[5].append(bool(t[2, b, 1] <= 1.25 * t[2, b, 2]))
                    else:
                        ok[1].append(bool(csi(t[2, b]) > csi(t[0, b])))
                        ok[3].append(bool(np.nanmean(x) >= .15))
            dv = [np.nanmean((ne[:, 1] - ne[:, 0])[sel & (day == v)]) for v in np.unique(day[sel & np.isfinite(ne[:, 0])])]
            print(f"  {nm:12s} both boxes: {len(dv)} days, better {(np.array(dv) > 1e-9).sum()}, worse {(np.array(dv) < -1e-9).sum()}")
        ok[4].append(bool((np.array(dv) > 1e-9).sum() > (np.array(dv) < -1e-9).sum()))
        kd = np.unique(day[keep])
        T = np.stack([A[day == v][:, [0, 2], :2].sum((0, 2)) for v in kd])
        lo = []
        for sd in (0, 1):
            g = np.random.default_rng(sd)
            Wt = np.stack([np.bincount(g.integers(0, len(kd), len(kd)), minlength=len(kd)) for _ in range(4000)])
            s = csi(np.einsum("wd,dkm->wkm", Wt, T))
            lo.append(np.percentile(s[:, 1] - s[:, 0], 2.5))
        c = csi(T.sum(0))
        print(f"  without them, both boxes CSI {c[0]:.3f} -> {c[1]:.3f}, bounds {lo[0]:+.3f} / {lo[1]:+.3f}")
        ok[2].append(bool(min(lo) > 0))
    print("\ncriteria:", ok, "->", "PASS" if all(all(x) for x in ok.values()) else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1])
