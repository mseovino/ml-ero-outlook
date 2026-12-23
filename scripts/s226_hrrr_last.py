"""Section 226: the step applied last, with HRRR and with observed rain on 2025-07..2026-08, then frozen on the REFS days (VALIDATION.md 226, pre-registered).
    V2A_TAG=2run python -m scripts.s226_hrrr_last sig | base | score 1 | score 2"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize

from ero import config as C
from scripts import s212_seats as S

IY, IX, L, PR = S.IY, S.IX, S.L, C.PROCESSED
D = PR / "s226"
D.mkdir(exist_ok=True)
END, sea = 20260812, lambda v: "c" if v // 100 % 100 >= 10 or v // 100 % 100 <= 5 else "w"
vd = lambda v, k: int((dt.datetime.strptime(str(v), "%Y%m%d") + dt.timedelta(days=k)).strftime("%Y%m%d"))


def ratio(p1, p3, f1, f3):
    with np.errstate(all="ignore"):
        r = np.fmax(np.where(f1 > 0, p1 / f1, np.nan), np.where(f3 > 0, p3 / f3, np.nan))
    return ndi.uniform_filter(np.clip(np.nan_to_num(r), 0, 2), 3, mode="nearest")


def sig():
    """Raw signals: H1_<valid> (18Z + 00Z HRRR), H2_<valid> (12Z HRRR f25-48), O_<valid> (observed)."""
    from scripts.s200_rrfs_d2 import rain
    A, o = np.load(PR / "s200" / "stepa_pred.npz"), {}
    for v in sorted({int(k.split("_")[-1]) for k in A.files if k.startswith("H_pk3")}):
        q = PR / "ffg" / f"ffg_{vd(v, -1)}.npz"
        if v >= 20250702 and q.exists():
            with np.load(q) as f:
                o[f"H2_{v}"] = ratio(A[f"H_pk1_{v}"], A[f"H_pk3_{v}"], f["ffg1"], f["ffg3"])[IY, IX]
    fall = np.load(PR / "s205" / "fall.npz")
    for d in ("hrrr", "hrrr_live", "hrrr_s212"):
        for p in sorted((PR / d).glob("hrrr_d1_*.npz")):
            v, q = int(p.stem[-8:]), PR / "v20_inputs_2run" / f"{p.stem[-8:]}.npz"
            if v < 20250702 or f"H1_{v}" in o:
                continue
            if q.exists():
                with np.load(q) as f:
                    f1, f3 = f["1_ffg1"], f["1_ffg3"]
            elif f"in_{v}_1_ffg1" in fall.files:
                f1, f3 = fall[f"in_{v}_1_ffg1"], fall[f"in_{v}_1_ffg3"]
            else:
                continue
            with np.load(p) as z:
                R = [rain(z[f"{r}_mean"], z[f"{r}_max"]) for r in (f"{vd(v, -1)}18", f"{v}00") if f"{r}_mean" in z.files]
            R = [ratio(r["pk1"], r["pk3"], f1, f3) for r in R if r is not None]
            if R:
                o[f"H1_{v}"] = np.mean(R, 0)[IY, IX]
    for p in sorted((PR / "s220").glob("ffg_*.npz")):
        with np.load(p) as z:
            if int(z["n"]) >= 6:
                o[f"O_{p.stem[-8:]}"] = ndi.uniform_filter(np.clip(np.nan_to_num(z["p99"]) / 100, 0, 2), 3, mode="nearest")[IY, IX]
    np.savez_compressed(D / "sig.npz", **{k: x.astype(np.float32) for k, x in o.items()})
    for n in ("H1", "H2", "O"):
        k = sorted(int(x.split("_")[1]) for x in o if x.startswith(n + "_"))
        print(n, len(k), k[0], k[-1], "before 08-13:", sum(v <= END for v in k), "mean", round(float(np.mean([o[f"{n}_{v}"].mean() for v in k])), 4))


def base():
    """Finished midday Day 2 maps from the archived backtest updates, today's chain."""
    from scripts import impact_overlay as IO
    from scripts.build_dryness import OUT, Dryness
    from scripts.early_detect_smallarea import small_rule
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s178_refit_below_mdt import chain, regime
    z = np.load(PR / "early_detect_preds_u20_T1.npz")
    m = (z["day"] == 2) & np.isfinite(z["p_v20"]) & (z["valid"] <= 20260930)
    vv, pv, iy, ix = z["valid"][m], z["p_v20"][m], z["iy"][m], z["ix"][m]
    V, o, dry, SV = np.unique(vv), {}, Dryness(), sev_grids()
    AI, model = aifs_grids([(int(v), 2) for v in V]), json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    for v in V:
        i, g, si = vv == v, np.zeros(L.shape, np.float32), vd(int(v), -1)
        g[iy[i], ix[i]] = pv[i]
        g, f, v = small_rule(g), OUT / f"{si}.npz", int(v)
        d30 = np.load(f)["d30"] if f.exists() else dry.grids(dt.datetime.strptime(str(si), "%Y%m%d"))["d30"]
        o[str(v)] = np.nan_to_num(chain(IO.calibrate(g, 2, v, d30, model), g, AI.get((v, 2)), SV.get((v, 2)), 2, model, regime(si, 2, L)))[IY, IX].astype(np.float32)
    np.savez_compressed(D / "mid2.npz", **o)
    print(len(o), "midday Day 2 maps", V[0], V[-1])


def step(p, F, V, b, fitY=None):
    """222 Z2 with season by calendar month. b {season: strength}, or None: fitted per season on the other months against fitY."""
    mo, se = np.array([f"{v // 100}{sea(v)}" for v in V]), np.array([sea(v) for v in V])
    z0 = S.lgt(np.maximum(p, .002))
    lev, out, used, q = np.searchsorted(S.lgt(np.array([.005, .01, .02, .05, .10, .15, .25, .40])), z0), z0.copy(), {}, np.zeros_like(p)

    def centre(tr, k):
        c = np.zeros_like(z0[k])
        for l in range(9):
            t = lev[tr] == l
            c[lev[k] == l] = F[k][lev[k] == l] - (F[tr][t].mean() if t.sum() > 30 else 0)
        return c
    for m in np.unique(mo):
        tr, own, s = (mo != m) & (se == m[-1]), mo == m, m[-1]
        if b is None:
            c, o, t = centre(tr, tr).ravel(), z0[tr].ravel(), fitY[tr].ravel()
            f = lambda x: (np.logaddexp(0, o + x[0] * c).sum() - (t * (o + x[0] * c)).sum() + .5 * x[0] ** 2, np.array([(c * (1 / (1 + np.exp(-(o + x[0] * c))) - t)).sum() + x[0]]))
            bb = float(minimize(f, [0.], jac=True, method="BFGS").x[0])
        else:
            bb = b[s]
        used.setdefault(s, []).append(round(bb, 2))
        out[own] = z0[own] + bb * centre(tr, own) + 1e-6 * p[own]
    e = np.where(p < .40, out, 50 + p)
    for m in np.unique(mo):
        tr, own = (mo != m) & (se == m[-1]), mo == m
        r, g = np.sort(e[tr].ravel()), np.sort(p[tr].ravel())
        q[own] = np.interp(np.searchsorted(r, e[own]) / len(r), np.linspace(0, 1, len(g)), g)
    return np.where(p < .40, np.minimum(q, .399), p), used


def load(d):
    """Finished live maps, truths, REFS signal, and signal(name) mapped onto the REFS distribution, for Day 1 overnight or the midday Day 2."""
    from scripts.s124_pp import pp_backtest
    from scripts.s200_score import truth
    sg, (_, UR, W) = np.load(D / "sig.npz"), truth()
    if d == 1:
        z, R = np.load(PR / "s198" / "maps.npz"), np.load(PR / "s215" / "refs.npz")
        B = {int(k.split("_")[1]): z[k][IY, IX] for k in z.files if k.startswith("LIVE_") and k.endswith("_1")}
        f = np.load(PR / "s216x" / "fall.npz")
        B.update({int(k.split("_")[1]): np.nan_to_num(f[k])[IY, IX] for k in f.files if k.startswith("null_") and k.endswith("_1") and int(k.split("_")[1]) >= 20261014})
    else:
        z, R, f = np.load(D / "mid2.npz"), np.load(PR / "s217" / "fields.npz"), np.load(PR / "s217" / "finished.npz")
        B = {int(k): z[k] for k in z.files}
        B.update({vd(int(k.split("_")[1]), 1): f[k][IY, IX] for k in f.files if k.startswith("u20_") and k.endswith("_2")})
    B = {v: np.nan_to_num(x).astype(float) for v, x in B.items() if v in UR and v in W and v <= 20261219}
    P = {int(k): np.where(x > 4, 0, x) for k, x in pp_backtest(sorted(v for v in B if v <= 20260930)).items()}
    P.update(S.pp(sorted(v for v in B if v > END)))
    B = {v: x for v, x in B.items() if v in P}
    RF = {v: R[f"F{d}_{v}"] for v in B if f"F{d}_{v}" in R.files}
    ref = {s: np.sort(np.concatenate([x for v, x in RF.items() if sea(v) == s])) for s in "wc"}

    def signal(n):
        x = {v: sg[f"{n}_{v}"] for v in B if f"{n}_{v}" in sg.files}
        o = {}
        for s in "wc":
            k = [v for v in x if sea(v) == s]
            sh = [v for v in k if v in RF]
            q = np.sort(np.concatenate([x[v] for v in (sh if len(sh) >= 20 else k)]))
            for v in k:
                o[v] = np.interp(np.searchsorted(q, x[v]) / len(q), np.linspace(0, 1, len(ref[s])), ref[s])
        return o
    return B, P, UR, W, RF, signal


def score(d):
    from scripts.s225_scorecard import card
    d = int(d)
    B, P, UR, W, RF, signal = load(d)
    out = [f"=== {'Day 1 overnight' if d == 1 else 'Day 2 midday'}, finished map"]
    def grid_(x):
        g = np.zeros(L.shape)
        g[IY, IX] = x
        return g

    def report(nm, V, p, q):
        a, b = ({v: grid_(x) for v, x in zip(V, y)} for y in (p, q))
        for h, k in (("all", "wc"), ("warm", "w"), ("cool", "c")):
            c = [v for v in V if sea(v) in k]
            if len(c) > 9:
                card(f"{nm}, {h}", {v: a[v] for v in c}, b, P, UR, W, out)
    H, O, fro = signal(f"H{d}"), signal("O"), None
    for nm, X, hi in (("HRRR", H, END), ("OBSERVED (ceiling)", O, 20261219)):
        V = sorted(v for v in X if v in B and v <= hi)
        p, F, y = np.stack([B[v] for v in V]), np.stack([X[v] for v in V]).astype(float), np.stack([UR[v][IY, IX] for v in V]).astype(float)
        for arm, b in (("F 2.3", {"w": 2.3, "c": 2.3}), ("S fitted", None)):
            q, used = step(p, F, V, b, y)
            out.append(f"--- {nm} {arm}, {V[0]}..{V[-1]}; strength " + ", ".join(f"{s} {min(u)}..{max(u)}" for s, u in used.items()))
            report(f"{nm} {arm}", V, p, q)
            if nm == "HRRR" and b is None:
                fro = {s: float(np.median(u)) for s, u in used.items()}
    V = sorted(v for v in RF if v in H)
    p, FR, FH = np.stack([B[v] for v in V]), np.stack([RF[v] for v in V]).astype(float), np.stack([H[v] for v in V]).astype(float)
    out.append(f"--- REFS days, {len(V)}, {V[0]}..{V[-1]}; frozen strengths {fro}")
    for nm, F in (("REFS", FR), ("HRRR", FH), ("mean of both", (FR + FH) / 2)):
        for arm, b in (("2.3", {"w": 2.3, "c": 2.3}), ("frozen", fro)):
            report(f"{nm} {arm}", V, p, step(p, F, V, b)[0])
    print("\n".join(out))
    (C.OUTPUT / f"s226_day{d}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
