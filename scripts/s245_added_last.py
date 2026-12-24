"""Sections 245 / 246: the CSU flood model and recent flooding nearby, each as a last step under .40 (VALIDATION.md 245, pre-registered).
    V2A_TAG=2run python -m scripts.s245_added_last steps C|CP|F|FP u|i | score Cu|Ci|CPu|..
C = CSU, F = recent flooding, CP / FP their placebos. Base maps: section 238, arm T."""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import sys
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s239_sofar import apply, table

PR = C.PROCESSED
D = PR / "s245"
D.mkdir(exist_ok=True)
L = grid.land_mask()
sea = lambda v: "w" if v // 100 % 100 in (6, 7, 8, 9) else "c"
plus = lambda v, k: int((dt.datetime.strptime(str(v), "%Y%m%d") + dt.timedelta(days=k)).strftime("%Y%m%d"))


@lru_cache(1)
def _csu():
    z = np.load(PR / "csu_mlp.npz")
    return {(int(i), int(d), str(a)): k for k, (i, d, a) in enumerate(zip(z["init"], z["day"], z["version"]))}, z["prob"]


@lru_cache(1)
def _floods():
    w, r = np.load(PR / "ffw_truth.npz"), np.load(PR / "iem_lsr_cells.npz")
    a, b = ({int(v): g > 0 for v, g in zip(q["dates"], q[k])} for q, k in ((w, "obs"), (r, "rain_driven")))
    return {v: a[v] | b[v] for v in a if v in b}


def signal(v, d, arm):
    if arm[0] == "C":
        ix, p = _csu()
        i = plus(v, 1 - d - (14 if arm == "CP" else 0))
        if any((i, d, a) not in ix for a in ("ari", "ufvs")):
            return None
        x = np.stack([p[ix[i, d, a]][L].astype(float) for a in ("ari", "ufvs")])
        x = np.where(x > 1.5, x / 100, x)
        x = np.clip(np.where(np.isfinite(x), x, .002), .002, .9)
        return np.log(x / (1 - x))
    T = _floods()
    q = [plus(v, 1 - d - k - (364 if arm == "FP" else 0)) for k in (2, 3, 4)]
    if any(k not in T for k in q):
        return None
    g = np.mean([T[k] & L for k in q], 0)
    return (ndi.uniform_filter(g, 3, mode="constant") / np.maximum(ndi.uniform_filter(L.astype(float), 3, mode="constant"), 1e-6))[L][None]


def truths():
    from scripts.s200_score import truth
    _, UR, W = truth()
    return UR, W, {int(k): g.astype(bool) for k, g in np.load(PR / "s200" / "flash.npz").items()}


def steps(arm, fit):
    z, (UR, W, F), out, st = np.load(PR / "s238" / "maps_T_s0.npz"), truths(), {}, {}
    Y = {v: UR[v].astype(bool) if fit == "u" else W[v].astype(bool) | F.get(v, np.zeros_like(L)) for v in UR if v in W}
    for d in range(1, 6):
        X = {v: signal(v, d, arm) for v in sorted(int(k[:-2]) for k in z.files if k.endswith(f"_{d}")) if v in Y}
        V = [v for v in X if X[v] is not None]
        if not V:
            continue
        p, y, x = np.stack([z[f"{v}_{d}"][L] for v in V]).astype(float), np.stack([Y[v][L] for v in V]).astype(float), np.stack([X[v] for v in V], 1)
        mo, se = np.array([v // 100 for v in V]), np.array([sea(v) for v in V])
        for m in np.unique(mo):
            own = mo == m
            tr = (mo != m) & (se == se[own][0])
            if not tr.any():
                continue
            t = table(p[tr], x[:, tr], y[tr])
            st.setdefault(f"D{d}{se[own][0]}", []).append(t[1])
            for v, q in zip(np.array(V)[own], apply(p[own], x[:, own], t)):
                g = np.zeros(L.shape, np.float32)
                g[L] = q
                out[f"{v}_{d}"] = g
    np.savez_compressed(D / f"maps_{arm}{fit}.npz", **out)
    print(arm, fit, len(out), "maps; strengths", " | ".join(k + " " + " ".join(f"{a:+.2f} ({lo:+.2f}, {hi:+.2f})" for a, lo, hi in zip(np.mean(b, 0), np.min(b, 0), np.max(b, 0))) for k, b in st.items()), flush=True)


def score(arm):
    from scripts.s124_pp import pp_backtest
    from scripts.s225_scorecard import card
    a, b, (UR, W, F), out = np.load(PR / "s238" / "maps_T_s0.npz"), np.load(D / f"maps_{arm}.npz"), truths(), []
    ks = sorted(tuple(map(int, k.split("_"))) for k in b.files)
    P = {int(v): np.where(x > 4, 0, x) for v, x in pp_backtest(sorted({k[0] for k in ks})).items()}
    ks = [k for k in ks if k[0] in P and k[0] in W]
    A, B = ({k: z[f"{k[0]}_{k[1]}"] for k in ks} for z in (a, b))
    for nm, days in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        for h in ("all", "w", "c"):
            K = [k for k in ks if k[1] in days and h in ("all", sea(k[0]))]
            if not K:
                continue
            card(f"{arm} {nm}, {dict(all='all', w='warm', c='cool')[h]}", {k: A[k] for k in K}, B, P, UR, W, out)
            r = [[sum(((np.nan_to_num(G[k]) - T(k[0]))[L & (A[k] < .40)] ** 2).sum() for k in K) for G in (A, B)] for T in (lambda v: F.get(v, np.zeros_like(L)), lambda v: F.get(v, np.zeros_like(L)) | W[v].astype(bool))]
            out.append(f"   Brier change: reports alone {r[0][1] / r[0][0] - 1:+.2%}, warnings or reports {r[1][1] / r[1][0] - 1:+.2%}")
    print("\n".join(out), flush=True)
    (C.OUTPUT / f"s245_{arm}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"steps": steps, "score": score}[sys.argv[1]](*sys.argv[2:])
