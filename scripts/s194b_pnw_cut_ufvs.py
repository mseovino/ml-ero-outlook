"""Section 194 (reported only): UFVS and PP frequency of the Pacific Northwest cells that section 191a would lower, Days 4-5, Oct-May.
    python -m scripts.s194b_pnw_cut_ufvs DIR"""
import json
import sys

import numpy as np

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s191_pnw_scale import COOL, soils
from scripts.s194_ufvs_events import ufvs_this_season


def main(D):
    from scripts.s115_overlay import to_grids
    from scripts.s124_pp import pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    model["rules"].pop("guard_R", None)
    R, q70, soil = soils()
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    ks = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] in (4, 5) and k in GC and k[0] // 100 % 100 in COOL)
    P = pp_backtest({k[0] for k in ks})
    q = np.load(C.PROCESSED / "s188_preds.npz")
    U = {}
    for v in {k[0] for k in ks}:
        s = q["v"] == v
        g = np.full(R.size, np.nan)
        g[q["cell"][s]] = q["yo"][s]
        U[v] = g.reshape(R.shape)
    z = np.load(f"{D}/live2.npz")
    sets = {"last season": ([(k, GC[k], ML[k], np.asarray(P[k[0]])) for k in ks if k[0] in P], U),
            "this season": ([((int(f.split("_")[3]), int(f[-1])), z[f].astype(float), z["fg_" + f[11:]].astype(float), z["pp_" + f.split("_")[3]])
                             for f in z.files if f.startswith("fg_imp_pre_") and f[-1] in "45" and "pp_" + f.split("_")[3] in z.files], ufvs_this_season(D))}
    for lab, (G, u) in sets.items():
        for nm, kd, kw in (("dry .35 / wet .85", .35, .85), ("dry .35 only", .35, 1)):
            o, nosoil, dd = {}, 0, {}
            for (v, d), c, raw, pp in G:
                if v not in u:
                    continue
                if (v, d) not in soil:
                    nosoil += 1
                    continue
                wet = soil[v, d] >= q70
                k = np.where(R, np.where(wet, kw, kd), 1.)
                a, b = (np.nan_to_num(shadow(x, y, None, None, d, model)) for x, y in ((c, raw), (c * k, raw * k)))
                for t, l in ((.05, "MRGL"), (.15, "SLGT")):
                    p = (pp >= (1 if t == .05 else 2)) & (pp <= 4)
                    for n, m in (("removed", (a >= t) & (b < t) & R), ("kept", (b >= t) & R)):
                        o.setdefault((l, n), []).append(np.stack([u[v][m], p[m]]))
                        if l == "SLGT" and m.any():
                            dd.setdefault(n, {}).setdefault(v, []).append(np.nanmean(u[v][m]))
            print(f"{lab}, {nm} (no soil: {nosoil} grids): " + "; ".join(
                f"{l}+ {n} n{x.shape[1]} UFVS {np.nanmean(x[0]) if x.size else np.nan:.0%} PP {x[1].mean() if x.size else np.nan:.0%}" for (l, n), x in ((k, np.concatenate(v, 1)) for k, v in o.items())))
            if kw < 1:
                print("   SLGT removed, UFVS by valid day: " + " ".join(f"{v}:{np.mean(x):.0%}" for v, x in sorted(dd.get("removed", {}).items())))


if __name__ == "__main__":
    main(sys.argv[1])
