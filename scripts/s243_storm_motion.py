"""Section 243: storm motion, instability and rain timing as a last step on Marginals and Slights (VALIDATION.md 243, pre-registered).
    V2A_TAG=2run python -m scripts.s243_storm_motion steps R|A|X u|i | score Ru|Ri|Au|Ai|Xu|Xi
Fields: GEFS mean, scripts/ne_fix.py (data/processed/ingr_inputs/<init>.npz). Base maps: section 238, arm T. X = arm A with the fields of 14 days earlier (placebo)."""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import sys

import numpy as np

from ero import config as C, grid
from scripts.s239_sofar import apply, table

PR = C.PROCESSED
D = PR / "s243"
D.mkdir(exist_ok=True)
L = grid.land_mask()
sea = lambda v: "w" if v // 100 % 100 in (6, 7, 8, 9) else "c"
FIELDS = {"R": ("corfidi", "cl_speed"), "A": ("corfidi", "cl_speed", "cape_max", "peak_frac", "llj_speed", "pwat_mean")}
SCALE = dict(corfidi=lambda x: x / 10, cl_speed=lambda x: x / 10, cape_max=lambda x: np.log1p(np.maximum(x, 0)) / 3, peak_frac=lambda x: x * 3, llj_speed=lambda x: x / 5, pwat_mean=lambda x: x / 10)


def day(v, k=0):
    return (dt.datetime.strptime(str(v), "%Y%m%d") + dt.timedelta(days=k)).strftime("%Y%m%d")


def fields(v, d, arm):
    f = PR / "ingr_inputs" / f"{day(v, 1 - d - (14 if arm == 'X' else 0))}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return np.stack([SCALE[k](z[f"{d}_{k}"][L].astype(float)) for k in FIELDS["A" if arm == "X" else arm]])


def impacts():
    """Warnings or flash flood reports per ERO day: what the live map is calibrated to."""
    from scripts.s200_score import truth
    _, UR, W = truth()
    F = {int(k): g for k, g in np.load(PR / "s200" / "flash.npz").items()}
    return {v: W[v].astype(bool) | F.get(v, np.zeros_like(L)) for v in UR if v in W}


def steps(arm, fit):
    from scripts.s200_score import truth
    z, I, out, st = np.load(PR / "s238" / "maps_T_s0.npz"), impacts() if fit == "i" else {v: g.astype(bool) for v, g in truth()[1].items()}, {}, {}
    for d in (1, 2, 3):
        X = {v: fields(v, d, arm) for v in sorted(int(k[:-2]) for k in z.files if k.endswith(f"_{d}")) if v in I}
        V = [v for v in X if X[v] is not None]
        p, y, x = np.stack([z[f"{v}_{d}"][L] for v in V]).astype(float), np.stack([I[v][L] for v in V]).astype(float), np.stack([X[v] for v in V], 1)
        mo, se = np.array([v // 100 for v in V]), np.array([sea(v) for v in V])
        for m in np.unique(mo):
            own = mo == m
            tr = (mo != m) & (se == se[own][0])
            t = table(p[tr], x[:, tr], y[tr])
            st.setdefault(f"D{d}{se[own][0]}", []).append(t[1])
            for v, q in zip(np.array(V)[own], apply(p[own], x[:, own], t)):
                g = np.zeros(L.shape, np.float32)
                g[L] = q
                out[f"{v}_{d}"] = g
    np.savez_compressed(D / f"maps_{arm}{fit}.npz", **out)
    print(arm, fit, len(out), "maps; strengths (mean, lowest, highest month left out):", flush=True)
    for k, b in st.items():
        b = np.array(b)
        print("  ", k, " ".join(f"{n} {a:+.2f} ({lo:+.2f}, {hi:+.2f})" for n, a, lo, hi in zip(FIELDS["A" if arm == "X" else arm], b.mean(0), b.min(0), b.max(0))), flush=True)


def score(arm):
    from scripts.s124_pp import pp_backtest
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    a, b, (_, UR, W), I = np.load(PR / "s238" / "maps_T_s0.npz"), np.load(D / f"maps_{arm}.npz"), truth(), impacts()
    ks = sorted(tuple(map(int, k.split("_"))) for k in b.files)
    P, out = {int(v): np.where(x > 4, 0, x) for v, x in pp_backtest(sorted({k[0] for k in ks})).items()}, []
    ks = [k for k in ks if k[0] in P and k[0] in I]
    A, B = ({k: z[f"{k[0]}_{k[1]}"] for k in ks} for z in (a, b))
    for h in ("c", "w"):
        for nm, days in (("Days 1-3", (1, 2, 3)), ("Day 1", (1,)), ("Day 2", (2,)), ("Day 3", (3,))):
            K = [k for k in ks if k[1] in days and sea(k[0]) == h]
            card(f"{arm} {dict(w='warm', c='cool')[h]}, {nm}", {k: A[k] for k in K}, B, P, UR, W, out)
            r = [sum((((np.nan_to_num(G[k]) - I[k[0]]) ** 2)[L & (A[k] < .40)]).sum() for k in K) for G in (A, B)]
            out.append(f"   warnings or reports: Brier change {r[1] / r[0] - 1:+.2%}")
    print("\n".join(out), flush=True)
    (C.OUTPUT / f"s243_{arm}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"steps": steps, "score": score}[sys.argv[1]](*sys.argv[2:])
