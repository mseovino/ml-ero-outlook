"""Section 270: rain converted to flood areas (converter of 268 trained on PP), mixed with the live map (VALIDATION.md 270, plan committed first).
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s270_mix fit 1 | fit 2 | test d1 | m2 | o2 | o3 | summary"""
import json
import sys

import numpy as np

from scripts import refs_last as R
from scripts import s226_hrrr_last as H6
from scripts.s268_ceiling import D, IX, IY, L, PR, C, LAG, chance, csi, day, hrrr, reports, shuffled, sm, vd, warm

Q = np.linspace(0, 1, 20001)
put = lambda x: (lambda g: (g.__setitem__((IY, IX), x), g)[1])(np.zeros(L.shape))
lg = lambda q: np.log(np.clip(q, .001, .99) / (1 - np.clip(q, .001, .99)))
SEAS = {"warm": True, "cool": False}
FEAT = ["e1", "e2", "f1", "f2", "q24", "q24_1", "q24_2", "q6", "q6_1", "q6_2"]


def feats(ffg, tot, pk):
    """ffg: signal against guidance, tot / pk: log rain, all days x land cells -> smoothed features."""
    o = {"q24": tot, "q6": pk}
    for s in (1, 2):
        o[f"e{s}"] = o[f"f{s}"] = np.stack([sm(put(x), s)[L] for x in ffg])
        for c, y in (("q24", tot), ("q6", pk)):
            o[f"{c}_{s}"] = np.stack([sm(put(x), s)[L] for x in y])
    return o


def onto(V, X, tab):
    """Forecast features by rank in the forecast's own distribution (tab) onto the observed distribution of the season."""
    o, w = {c: np.zeros_like(X[c]) for c in FEAT}, np.array([warm(v) for v in V])
    for s, t in SEAS.items():
        k = w == t
        if k.any():
            ob = np.load(D / f"conv_{s}_q.npz")
            for c in FEAT:
                q = tab[f"{s}_{c}"]
                r = (np.searchsorted(q, X[c][k], "left") + np.searchsorted(q, X[c][k], "right")) / 2 / len(q)
                o[c][k] = np.interp(r, Q, ob[c])
    return o


def own(V, X):
    w = np.array([warm(v) for v in V])
    return {f"{s}_{c}": np.quantile(X[c][w == t], Q) for s, t in SEAS.items() if (w == t).any() for c in FEAT}


def hrain(d, V):
    sg, h = np.load(H6.D / "sig.npz"), hrrr(d, V)
    V = [v for v in V if v in h and f"H{d}_{v}" in sg.files]
    return V, feats(np.stack([sg[f"H{d}_{v}"] for v in V]).astype(float), *(np.stack([np.log1p(np.nan_to_num(h[v][i]))[L] for v in V]).astype(float) for i in (0, 1)))


def fit(d):
    from sklearn.linear_model import LogisticRegression
    d = int(d)
    B, P, *_ = H6.load(d)
    V, X = hrain(d, sorted(v for v in B if 20250702 <= v <= H6.END))
    tab = own(V, X)
    Z, p, y, w, out = onto(V, X, tab), np.stack([B[v] for v in V]), np.stack([P[v][L] >= 2 for v in V]), np.array([warm(v) for v in V]), {}
    for a, sh in (("mix", None), ("control", shuffled())):
        x = chance(V, Z, sh, "_pp")
        for s, t in SEAS.items():
            k = w == t
            m = (p[k] > .01) | (x[k] > .01)
            c = LogisticRegression(C=1.).fit(np.stack([lg(p[k][m]), lg(x[k][m])], -1), y[k][m]).coef_[0]
            out[f"{a}_{s}"] = [round(float(i), 3) for i in c]
    np.savez_compressed(D / f"s270_tab_{d}.npz", **{k: q.astype(np.float32) for k, q in tab.items()})
    (D / f"s270_w_{d}.json").write_text(json.dumps(out))
    print("lead", d, len(V), "days", V[0], V[-1], "weights (our map, converted rain)", out)


def test(run):
    from scripts.s200_rrfs_d2 import rain
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    P, (_, UR, W), d = full_truth(), truth(), int(run[1])
    z = np.load(PR / "s264" / ("maps_midday_w.npz" if run[0] == "m" else "maps_w.npz"))
    V = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("A_") and k.endswith(f"_{d}"))
    V = [v for v in V if 20260814 <= v <= 20261217 and v != 20261015 and v in P and v in W and v in UR]
    n0, lead = len(V), 1 if run == "d1" else 2
    if run in ("d1", "m2"):
        V, X = hrain(lead, V)
        tab = np.load(D / f"s270_tab_{lead}.npz")
    else:
        q, r = np.load(R.PART / f"part_{run}.npz"), {}
        F = {int(v): f.astype(float) for v, f in zip(q["V"], q["F"])}
        for v in V:
            f = PR / "rrfs_hourly" / f"rrfs_{vd(v, 1 - d)}.npz"
            if v in F and f.exists():
                with np.load(f) as y:
                    x = rain(y[f"d{d}_mean"], y[f"d{d}_max"])
                if x is not None:
                    r[v] = x
        V = [v for v in V if v in r]
        X = feats(np.stack([F[v] for v in V]), *(np.stack([np.log1p(r[v][c].astype(float))[L] for v in V]) for c in ("tot", "pk3")))
        tab = own(V, X)
    G, wt, w = onto(V, X, tab), json.loads((D / f"s270_w_{lead}.json").read_text()), np.array([warm(v) for v in V])
    A = np.stack([np.nan_to_num(z[f"A_{v}_{d}"])[L] for v in V]).astype(float)
    wk, M = np.array([day(v).toordinal() // 7 for v in V]), {"none": np.stack([np.nan_to_num(z[f"0_{v}_{d}"])[L] for v in V]), "live": A}
    lo = A < .40 - 1e-6
    for a, sh in (("mix", None), ("control", shuffled())):
        x, s, o = chance(V, G, sh, "_pp", LAG.get(run, 2)), np.zeros_like(A), A.copy()
        for n, t in SEAS.items():
            c = wt[f"{a}_{n}"]
            s[w == t] = c[0] * lg(np.clip(A[w == t], .002, .995)) + c[1] * lg(x[w == t]) + 1e-6 * A[w == t]
        for j in np.unique(wk):
            for t in np.unique(w[wk == j]):
                te, tr = (wk == j) & (w == t), (np.abs(wk - j) > 1) & (w == t)
                a0, b0 = np.sort(s[tr][lo[tr]]), np.sort(A[tr][lo[tr]])
                m = np.zeros_like(lo)
                m[te] = lo[te]
                o[m] = np.minimum(np.interp(np.searchsorted(a0, s[m]) / len(a0), np.linspace(0, 1, len(b0)), b0), .399)
        M[a] = o
    np.savez_compressed(D / f"s270_{run}.npz", V=np.array(V), **{k: x.astype(np.float32) for k, x in M.items()})
    print(run, len(V), "of", n0, "days", V[0], V[-1])


def summary():
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    from scripts.s253_ne_moderates import full_truth
    P, (_, UR, W), F, out, cards = full_truth(), truth(), reports(), [], []
    E = 1e-6
    for run in ("d1", "m2", "o2", "o3"):
        f = np.load(D / f"s270_{run}.npz")
        V, M = [int(v) for v in f["V"]], {k: f[k].astype(float) for k in ("none", "live", "mix", "control")}
        wk, w = np.unique([day(v).toordinal() // 7 for v in V], return_inverse=True)[1], np.array([warm(v) for v in V])
        r = np.random.default_rng(0).integers(0, wk.max() + 1, (2000, wk.max() + 1))
        out.append(f"{run}: {len(V)} days ({w.sum()} Aug-Sep, {(~w).sum()} Oct-Dec); Slight+ boxes live {(M['live'] >= .15 - E).sum()}, mix {(M['mix'] >= .15 - E).sum()}")
        for t, T, lo in (("PP Slight+", [P[v][L] >= 2 for v in V], .15), ("PP Marginal+", [P[v][L] >= 1 for v in V], .05), ("warnings, Slight+", [W[v][L] > 0 for v in V], .15), ("flood reports alone, Slight+", [F[v][L] > 0 if v in F else np.zeros(L.sum(), bool) for v in V], .15)):
            T = np.stack(T)
            H = {a: np.stack([np.bincount(wk, c.sum(1), wk.max() + 1) for c in ((x >= lo - E) & T, (x >= lo - E) | T)], 1) for a, x in M.items()}
            b = {a: h[r].sum(1)[:, 0] / np.maximum(h[r].sum(1)[:, 1], 1) for a, h in H.items()}
            out.append(f"  {t}: before REFS {csi(M['none'] >= lo - E, T):.4f}, live {csi(M['live'] >= lo - E, T):.4f}, mix {csi(M['mix'] >= lo - E, T):.4f} (P {np.mean(b['mix'] > b['live']):.0%}), control {csi(M['control'] >= lo - E, T):.4f}"
                       + " | live, mix: " + ", ".join(f"{n} {csi(M['live'][k] >= lo - E, T[k]):.3f} {csi(M['mix'][k] >= lo - E, T[k]):.3f}" for n, k in (("Aug-Sep", w), ("Oct-Dec", ~w))))
        a, b = ({v: put(x) for v, x in zip(V, M[k])} for k in ("live", "mix"))
        for n, k in (("all", w | True), ("Aug-Sep", w), ("Oct-Dec", ~w)):
            card(f"{run} mix, {n}", {v: a[v] for v, i in zip(V, k) if i}, b, P, UR, W, cards)
    (C.OUTPUT / "s270_cards.txt").write_text("\n".join(cards) + "\n", encoding="utf-8")
    (C.OUTPUT / "s270.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
