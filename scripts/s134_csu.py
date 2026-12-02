"""Section 134 (descriptive): CSU-MLP alongside WPC, the coverage first guess and the impact-scale map, vs PP v5
(VALIDATION.md 134). Context only: the products target different things (see the caveat in 134).
    python -m scripts.s134_csu   -> output/s134_csu.txt"""
import json

import numpy as np

from ero import config as C
from scripts import csu_mlp
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows as srows, to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s124_pp import L, catgrid, pp_backtest
from scripts.s133_d45 import LV, cnt, csi, shadow

OUTF = C.OUTPUT / "s134_csu.txt"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, W, REG = S.ml_grids(), S.wpc_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids(R, zc["p"], ML)
    AI, SV = aifs_grids([k for k in GC if k[1] <= 3]), sev_grids()
    PP = pp_backtest({k[0] for k in GC})
    CA, CU = csu_mlp.grids("ari"), csu_mlp.grids("ufvs")
    log("Section 134: CSU-MLP alongside, vs PP v5 (descriptive, context only). PP v5 is an impact truth built from the data "
        "our model trains on; CSU targets FFG/ARI exceedance (ari) or UFVS (ufvs); WPC issues for impacts.")
    names = ("WPC", "CSU ari", "CSU ufvs", "first_guess", "shadow")
    for d in (1, 2, 3, 4, 5):
        K = sorted(k for k in GC if k[1] == d and k[0] in PP and k in W and k in CA and k in CU and k[0] <= 20260930)
        if not K:
            log(f"\n=== Day {d}: no common rows ===")
            continue
        A = {n: [] for n in names}
        for k in K:
            pp = PP[k[0]]
            A["WPC"].append(cnt(LV[np.clip(catgrid(W[k]), 0, 4)], pp))
            A["CSU ari"].append(cnt(np.where(L, CA[k], np.nan), pp))
            A["CSU ufvs"].append(cnt(np.where(L, CU[k], np.nan), pp))
            A["first_guess"].append(cnt(ML[k], pp))
            A["shadow"].append(cnt(shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model), pp))
        A = {n: np.array(a, float) for n, a in A.items()}
        vday = np.array([k[0] for k in K])
        log(f"\n=== Day {d}: {len(K)} common days ({K[0][0]}..{K[-1][0]}) ===")
        for sname, sel in (("all", np.ones(len(K), bool)), ("warm", np.isin(vday // 100 % 100, (6, 7, 8, 9))),
                           ("cool", ~np.isin(vday // 100 % 100, (6, 7, 8, 9)))):
            if not sel.any():
                continue
            for n in names:
                s = A[n][sel].sum(0)
                log(f"  {sname:4s} {n:12s} CSI MRGL+ {csi(s, 0):.3f} SLGT+ {csi(s, 1):.3f} MDT+ {csi(s, 2):.3f} | bias SLGT+ "
                    f"{s[4] / max(s[5], 1):.2f} MDT+ {s[7] / max(s[8], 1):.2f} | days with MDT {float((A[n][sel][:, 7] > 0).mean()):.0%}")
        days = np.unique(vday)
        idx = [np.where(vday == v)[0] for v in days]
        for a, b in (("CSU ari", "WPC"), ("CSU ufvs", "WPC"), ("shadow", "CSU ari"), ("shadow", "CSU ufvs")):
            for k_, lab in ((1, "SLGT+"), (2, "MDT+")):
                X, Y = A[a], A[b]
                cis = []
                for seed in (134, 2):
                    rng, bs = np.random.default_rng(seed), []
                    for _ in range(1000):
                        j = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                        bs.append(csi(X[j].sum(0), k_) - csi(Y[j].sum(0), k_))
                    cis.append(np.percentile(bs, [2.5, 97.5]))
                log(f"  {a:9s} minus {b:9s} {lab} CSI {csi(X.sum(0), k_) - csi(Y.sum(0), k_):+.3f}  CI [{cis[0][0]:+.3f}, {cis[0][1]:+.3f}] / [{cis[1][0]:+.3f}, {cis[1][1]:+.3f}]")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
