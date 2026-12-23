"""Section 200f: summer Day 2 step with the impact calibration refitted on it (VALIDATION.md 200f).
    V2A_TAG=2run python -m scripts.s200f_summer_refit fit L|H|U     then     ... score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys

import numpy as np

from ero import config as C, grid
from scripts.s200_score import IX, IY, L

O = C.PROCESSED / "s200"


def grids(arm):
    from scripts.early_detect_smallarea import small_rule
    from scripts.s198_flash_refit import ml_grids
    ML = {k: g for k, g in ml_grids(0).items() if k[1] == 2}
    if arm == "L":
        return ML
    from scripts import s200c_summer_pp as Z
    N = {v: Z.M[v // 100].predict_proba(x)[:, 1] for v, x in zip(Z.D["H"], Z.X["H"])}
    if arm == "U":
        N.update({v: Z.M[v // 100].predict_proba(x)[:, 1] for v, x in zip(Z.D["U"], Z.X["U"])})
    for v, q in N.items():
        if (v, 2) in ML:
            g = np.zeros(L.shape, np.float32)
            g[IY, IX] = q
            ML[v, 2] = np.where(np.isfinite(ML[v, 2]), small_rule(g), np.nan)
    return ML


def fit(arm):
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import office_counts, rows as srows
    from scripts.s157_imp_intensity import fit_arm
    dates, T, _ = S.load_truth()
    ML, CWA = grids(arm), S.offices()
    R = srows(ML, dates, T, S.regions())
    OC, cw = office_counts(dates, T, CWA)
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    wo = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > .5 if ((cwf == i) & land).any() else False for i in range(len(set(CWA[S.LAND].tolist()) - {""}))])
    np.savez(O / f"f_{arm}.npz", v=R["v"], d=R["d"], cell=R["cell"], C0=fit_arm(R, OC, cw, wo, None, False)[0])
    print("fit", arm, len(R["v"]), flush=True)


def score():
    from ero.categories import cat_of
    from scripts import impact_overlay as IO, s200c_summer_pp as Z
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s164_two_tier import init_of
    from scripts.s178_refit_below_mdt import chain, regime
    base = json.loads(IO.MODEL.read_text())
    base["rules"].pop("guard_R", None)
    t0, G, ML, MO = IO.day_rules(base, 2)[0], {}, {}, {}
    vs = [v for v in Z.D["H"]]
    for a in "LHU":
        z, ML[a] = np.load(O / f"f_{a}.npz"), grids(a)
        G[a], MO[a] = to_grids({c: z[c] for c in ("v", "d", "cell")}, z["C0"], ML[a]), json.loads(json.dumps(base))
        x = np.sort(np.concatenate([np.nan_to_num(G[a][v, 2][L]) for v in vs if (v, 2) in G["L"]]))[::-1]
        if a == "L":
            n0 = int((x >= t0).sum())
        else:
            MO[a]["rules"].setdefault("mdt_t", {})["2"] = round(float((x[n0 - 1] + x[n0]) / 2), 4)
    AI, SV, out, ok = aifs_grids([(v, 2) for v in vs]), sev_grids(), [f"Moderate line {t0} -> H {MO['H']['rules']['mdt_t']['2']}, U {MO['U']['rules']['mdt_t']['2']}"], []
    csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
    for nm, a, days, need, blk in (("HRRR step, 212 days", "H", vs, .9, 7), ("RRFS step, its days", "U", Z.D["U"], .8, 3)):
        A, V = [], []
        for v in days:
            k = (v, 2)
            if k not in G["L"] or v not in Z.P:
                continue
            t, R = np.zeros(L.shape, int), regime(init_of(*k), 2, L)
            t[IY, IX] = Z.P[v]
            K = [np.where(L, cat_of(np.nan_to_num(chain(G[m][k], ML[m][k], AI.get(k), SV.get(k), 2, MO[m], R))), 0) for m in ("L", a)]
            A.append([[[((x >= c) & (t >= c) & L).sum(), ((x >= c) & L).sum(), ((t >= c) & L).sum(), ((x >= c) & (t < 2) & L).sum()] for c in (1, 2, 3)] for x in K])
            V.append(dt.datetime.strptime(str(v), "%Y%m%d").toordinal())
        A, b = np.array(A, float), np.unique(np.array(V) // blk, return_inverse=True)[1]
        y = csi(np.stack([A[b == j].sum(0) for j in range(b.max() + 1)])[np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))].sum(1))
        pb, q = (y[:, 1] > y[:, 0]).mean(0), A.sum(0)
        R = {"SLGT": csi(q)[1, 1] > csi(q)[0, 1] and pb[1] >= need, "MRGL": csi(q)[1, 0] >= csi(q)[0, 0] - .002, "false MDT": q[1, 2, 3] <= 1.1 * q[0, 2, 3]}
        ok.append(all(R.values()))
        out.append(f"{nm} ({len(A)}): " + " | ".join(f"{n} {csi(q)[0, j]:.3f} -> {csi(q)[1, j]:.3f}, drawn {q[0, j, 1]:.0f} -> {q[1, j, 1]:.0f}, P(better) {pb[j]:.0%}" for j, n in enumerate(("MRGL+", "SLGT+", "MDT+"))) + f" | false MDT+ {q[0, 2, 3]:.0f} -> {q[1, 2, 3]:.0f} | { {k: bool(x) for k, x in R.items()} }")
    out.append("PASS" if all(ok) else "FAIL")
    print("\n".join(out))
    (C.OUTPUT / "s200f.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fit(sys.argv[2]) if sys.argv[1] == "fit" else score()
