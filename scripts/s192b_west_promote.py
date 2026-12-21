"""Section 192b: West outside the Pacific Northwest box, Oct-May, Days 4-5: raise only cells that are already MRGL+ (VALIDATION.md 192b).
    python -m scripts.s192b_west_promote LIVE_GRIDS_NPZ"""
import json
import sys

import numpy as np

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s191_pnw_scale import COOL
from scripts.s192_west_up import boxes

KS = (1, 1.5, 2)


def main(live):
    from scripts.s115_overlay import to_grids
    from scripts.s124_pp import pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    model["rules"].pop("guard_R", None)
    B, ML = boxes(model), S.ml_grids()
    U = B["A"] | B["B"] | B["C"]
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    ks = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] in (4, 5) and k in GC and k[0] // 100 % 100 in COOL)
    P = pp_backtest({k[0] for k in ks})
    data = {"last season": [(k, GC[k], ML[k], np.asarray(P[k[0]])) for k in ks if k[0] in P]}
    z = np.load(live)
    data["this season"] = [((int(f.split("_")[3]), int(f[-1])), z[f].astype(float), z["fg_" + f[11:]].astype(float), z["pp_" + f.split("_")[3]])
                           for f in z.files if f.startswith("fg_imp_pre_") and f[-1] in "45" and "pp_" + f.split("_")[3] in z.files]
    ok = {1: True, 2: True, 3: True, 4: True}
    for lab, G in data.items():
        A, add, ev = np.zeros((len(G), len(KS), 3, 3)), np.zeros((len(KS), 3)), []
        for n, (key, c, raw, pp) in enumerate(G):
            f0 = np.nan_to_num(shadow(c, raw, None, None, key[1], model))
            for i, k in enumerate(KS):
                f = f0
                if k > 1:
                    f = np.nan_to_num(shadow(np.minimum(c * k, np.fmax(c, .95)), np.minimum(raw * k, np.fmax(raw, .95)), None, None, key[1], model))
                    f = np.where(U & (f0 >= .05), np.maximum(f, f0), f0)
                    f = np.where((f >= .40) & (f0 < .40), .39, f)
                x, y = f >= .15, (pp >= 2) & (pp <= 4)
                for b, R in enumerate(B.values()):
                    A[n, i, b] = (x & y & R).sum(), (x & R).sum(), (y & R).sum()
                nw = x & (f0 < .15) & U
                add[i] += nw.sum(), (nw & y).sum(), (nw & (pp >= 1) & (pp <= 4)).sum()
                if i == 1 and nw.sum() >= 8:
                    ev.append(f"{key[0]}D{key[1]}:+{nw.sum()}({(nw & y).sum()})")
        t, days = A.sum(0), np.array([g[0][0] for g in G])
        csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)
        print(f"\n{lab}: {len(G)} grids, {len(set(days))} days")
        for i, k in enumerate(KS):
            print(f"  x{k:<4}" + " | ".join(f"{b} SLGT+ CSI {csi(t[i, n]):.3f} bias {t[i, n, 1] / max(t[i, n, 2], 1):.2f} hits {t[i, n, 0]:.0f}/{t[i, n, 2]:.0f}" for n, b in enumerate(B))
                  + f" | pooled {csi(t[i].sum(0)):.3f}" + (f" | added {add[i, 0]:.0f}, on PP SLGT+ {add[i, 1] / max(add[i, 0], 1):.0%}, MRGL+ {add[i, 2] / max(add[i, 0], 1):.0%}" if i else ""))
        ud = np.unique(days)
        T, lo = np.stack([A[days == u].sum((0, 2)) for u in ud]), []
        for sd in (0, 1):
            g = np.random.default_rng(sd)
            q = np.array([csi(T[g.integers(0, len(ud), len(ud))].sum(0)) for _ in range(2000)])
            lo.append(np.percentile(q[:, 1] - q[:, 0], 2.5))
        print(f"  x1.5 lower bounds {lo[0]:+.4f} / {lo[1]:+.4f}; days with 8+ added cells (hits): {' '.join(ev)}")
        ok[1] &= bool((csi(t[1]) > csi(t[0])).all())
        ok[2] &= bool(min(lo) > 0)
        ok[3] &= bool((t[1, :, 1] <= 1.25 * t[1, :, 2]).all())
        ok[4] &= bool(add[1, 1] >= add[1, 0] / 3)
    print("\ncriteria", ok, "->", "PASS" if all(ok.values()) else "FAIL")


if __name__ == "__main__":
    main(*sys.argv[1:2])
