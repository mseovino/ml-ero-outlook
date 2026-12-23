"""Section 202: keep a small MDT area when the previous run had a MDT there (VALIDATION.md 202).
    V2A_TAG=2run python -m scripts.s202_keep_prev_mdt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

L, lines = grid.land_mask(), []
near = lambda m: grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=60) & L if m.any() else np.zeros_like(L)


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def areas(m):
    lab, n = ndi.label(near(m), structure=np.ones((3, 3)))
    return [(lab == k) & m for k in range(1, n + 1) if ((lab == k) & m).any()]


def main():
    from scripts import impact_overlay as IO
    from scripts.s115_overlay import to_grids
    from scripts.s124_pp import PPV, pp_backtest
    from scripts.s198_flash_refit import D, ml_grids
    model = json.loads(IO.MODEL.read_text())
    z, ML = np.load(D / "maps.npz"), ml_grids(0)
    F = {(int(n.split("_")[1]), int(n.split("_")[2])): z[n] for n in z.files if n.startswith("LIVE_") and n[-1] in "123"}
    P = pp_backtest({k[0] for k in F})
    N = {m: np.zeros(3) for m in ("live", 1, 5, 10)}          # hits, drawn, false
    obs, drop, prev, kept = 0, dict.fromkeys(N, 0), 0, {m: [] for m in (1, 5, 10)}
    for d in (1, 2):
        q = np.load(D / f"cal{d}_a0_old.npz")
        G0 = to_grids({c: q[c] for c in ("v", "d", "cell")}, q["C0"], {k: g for k, g in ML.items() if k[1] == d})
        t, dn = IO.day_rules(model, d)
        for k in sorted(k for k in F if k[1] == d and (k[0], d + 1) in F and k in G0 and k[0] in P):
            f, p = F[k], F[k[0], d + 1]
            pp = np.where(P[k[0]] > 4, 0, P[k[0]])
            cal = np.nan_to_num(IO.mdt_remap(G0[k], t))
            live, pm = (f >= .40) & L, (p >= .40) & L
            o = (pp >= 3) & L
            obs += o.sum()
            M = {m: live.copy() for m in N}
            for g in areas((cal >= .40) & L):
                n = g.sum()
                if n < dn and cal[g].max() < .70 and not live[g].any() and (near(g) & pm).any():
                    for m in (1, 5, 10):
                        if n >= m:
                            M[m] |= g
                            kept[m].append((k[0], d, int(n), int((g & o).sum()), int((g & (pp >= 2)).sum())))
            A = areas(pm)
            prev += len(A)
            for m, x in M.items():
                N[m] += [(x & o).sum(), x.sum(), (x & (pp < 2)).sum()]
                b = near(x)
                drop[m] += sum(not (a & b).any() for a in A)
    csi = {m: x[0] / (x[1] + obs - x[0]) for m, x in N.items()}
    sh = N["live"][0] / N["live"][1]
    log(f"PP {PPV}; live rule minimum Day 1 {IO.day_rules(model, 1)[1]}, Day 2 {IO.day_rules(model, 2)[1]} cells; previous-run MDT areas {prev}; live: MDT+ CSI {csi['live']:.4f}, drawn {N['live'][1]:.0f}, "
        f"share right {sh:.2f}, false {N['live'][2]:.0f}, dropped areas {drop['live']} ({drop['live'] / prev:.0%})")
    for m in (1, 5, 10):
        K = np.array([x[2:] for x in kept[m]]).reshape(-1, 3)
        s = K[:, 1].sum() / max(K[:, 0].sum(), 1)
        R = {"a": csi[m] - csi["live"] >= -.001, "b": N[m][2] <= 1.05 * N["live"][2], "c": s >= .9 * sh, "d": drop[m] <= .8 * drop["live"], "e": len(K) >= 10}
        log(f"H({m}): kept {len(K)} areas / {K[:, 0].sum()} cells, {s:.2f} PP Moderate or higher, {K[:, 2].sum() / max(K[:, 0].sum(), 1):.2f} Slight or higher, {(K[:, 1] > 0).sum()} areas with any; CSI {csi[m]:.4f} ({csi[m] - csi['live']:+.4f}); "
            f"false {N[m][2]:.0f}; dropped {drop[m]} ({drop[m] / max(drop['live'], 1) - 1:+.0%}) | { {a: bool(b) for a, b in R.items()} } -> {'PASS' if all(R.values()) else 'FAIL'}")
    log("kept areas, H(1): (valid, day, cells, PP MDT+ cells, PP SLGT+ cells) " + str(kept[1]))
    (C.OUTPUT / "s202.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
