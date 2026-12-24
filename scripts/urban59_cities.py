import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
from ero import config as C, grid


def main():
    from scripts import hfa
    from scripts.early_detect import CACHE
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(z["p_v20"])); imp[fr.k.values] = lab
    P = {k: np.load(C.PROCESSED / f"early_detect_preds_s59_{k}.npz")["p_v20"] for k in ("current", "U2L", "U3", "U3x")}
    for city, (la, lo) in {"Phoenix": (33.45, -112.07), "Las Vegas": (36.17, -115.14), "Tucson": (32.22, -110.97)}.items():
        iy, ix = int(np.abs(grid.LATS - la).argmin()), int(np.abs(grid.LONS - lo).argmin())
        m = (z["iy"] == iy) & (z["ix"] == ix) & (z["day"] <= 3) & np.isfinite(P["current"])
        print(f"{city} cell ({grid.LATS[iy]:.2f}, {grid.LONS[ix]:.2f}), Days 1-3 rows {int(m.sum())}, impact days {int(imp[m].sum())}, v2w days {int(yw[m].sum())}")
        for k, p in P.items():
            s = m & (p >= 0.15)
            print(f"  {k:8s}: SLGT+ {int(s.sum())} (impact hit {imp[s].mean() if s.any() else np.nan:.2f}, v2w hit {yw[s].mean() if s.any() else np.nan:.2f}), "
                  f"MDT+ {int((m & (p >= 0.40)).sum())}, mean p {p[m].mean():.3f}")


if __name__ == "__main__":
    main()
