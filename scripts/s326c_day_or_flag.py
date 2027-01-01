"""Section 326c: pick the day of a Day 4-5 High better, or flag the storm (VALIDATION.md 326c, plan committed first).
    V2A_TAG=2run python -m scripts.s326c_day_or_flag     -> output/s326c.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C
from scripts import s326_high_d45 as H
from scripts.s326_high_d45 import AR, W, day, num, winter

B_IDX = np.flatnonzero(AR == 1)
WEEK = (dt.date(2026, 12, 30), dt.date(2027, 1, 2))          # valid days of the look at the runs of 12/27 to 12/29
fourth = lambda P: np.sort(P, 1)[:, -H.BOXES]
plus = lambda x, n: num(day(int(x)) + dt.timedelta(n))


def near_rain(v, i, d):
    """Log of the 3x3 mean GEFS rain one day before (and, Day 4, one day after) from the same run, and the difference to the day itself."""
    from scipy import ndimage as ndi
    from scripts.s142_highmodel import SEV5, SEV5Q
    leads = (d - 1, d + 1) if d < 5 else (d - 1,)
    out = np.full((len(v), 2 * len(leads)), np.nan)
    for x in np.unique(v):
        s = plus(x, 1 - d)
        f = (SEV5Q if s < 20200101 else SEV5) / f"{s}.npz"
        f = f if f.exists() else W.D / "sev5" / f"{s}.npz"
        m = v == x
        with np.load(f) as z:
            g = {k: np.log(.05 + ndi.uniform_filter(np.nan_to_num(z[f"{k}_g5_mean24_in"].astype(float)), 3)).ravel()[i[m]] for k in (d, *leads) if f"{k}_g5_mean24_in" in z.files}
        for j, k in enumerate(leads):
            if k in g:
                out[m, 2 * j], out[m, 2 * j + 1] = g[k], g[k] - g[d]
    return out


def chances(d):
    """Lead d: days, {model: days x boxes, left-out winters}, and {model: {valid: boxes}} for this week (fit on all days)."""
    from scipy import ndimage as ndi
    from scripts.s253_ne_moderates import full_truth
    T = full_truth()
    v, i, ar, X = W.loadx(d)
    m = (ar == 1) & np.isin(v, list(T))
    v, i, ar, X = v[m], i[m], ar[m], X[m]
    u = np.unique(v)
    M = {int(x): ndi.maximum_filter(T[int(x)] >= 3, 3).ravel() for x in u}
    big = {int(x): (T[int(x)].ravel()[B_IDX] >= 3).sum() >= H.BIG for x in u}
    y = np.array([M[int(x)][j] for x, j in zip(v, i)])
    yb = y & np.array([big[int(x)] for x in v])
    vv, ii, XX = W._year(2026, WEEK, W.D / "sev5")[d]
    k = np.isin(ii, B_IDX) & np.array([num(day(int(x)) - dt.timedelta(d - 1)) in (20261227, 20261228, 20261229) for x in vv])
    vv, ii, XX = vv[k], ii[k], XX[k]
    N, NN, w = near_rain(v, i, d), near_rain(vv, ii, d), winter(v)
    days, c = u, np.searchsorted(B_IDX, i)
    P, wk = {}, {}
    for n, t, more in (("A", y, False), ("T", y, True), ("B", yb, False), ("TB", yb, True)):
        p, q = np.zeros(len(v)), np.zeros(len(vv))
        for cols in H.VERS:
            Z, ZZ = W.design(X, ar, cols, False), W.design(XX, np.ones(len(vv)), cols, False)
            if more:
                Z, ZZ = np.column_stack([Z, N]), np.column_stack([ZZ, NN])
            for s in np.unique(w):
                p[w == s] += W.Logit().fit(Z[w != s], t[w != s]).lin(Z[w == s]) / 2
            q += W.Logit().fit(Z, t).lin(ZZ) / 2
        P[n] = np.zeros((len(days), len(B_IDX)))
        P[n][np.searchsorted(days, v), c] = 1 / (1 + np.exp(-p))
        wk[n] = {int(x): np.bincount(np.searchsorted(B_IDX, ii[vv == x]), 1 / (1 + np.exp(-q[vv == x])), len(B_IDX)) for x in np.unique(vv)}
    return d, days, P, wk


def pick(c, good, mod, use, low):
    for x in np.round(np.arange(low, .901, .01), 2):
        h = (c >= x) & use
        if h.any() and not (h & ~mod).any() and (h & ~good).sum() <= h.sum() / 4:
            return x
    return 9.


def main():
    from scripts.s253_ne_moderates import full_truth
    out = []
    def say(s=""):
        out.append(s); print(s, flush=True)
        (C.OUTPUT / "s326c.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    f = C.PROCESSED / "s326c.pkl"
    if not f.exists():
        with ProcessPoolExecutor(3) as ex:
            f1, r = ex.submit(H.chance, (1, 1)), list(ex.map(chances, (4, 5)))
            pickle.dump((f1.result(), r), open(f, "wb"))
    (_, v1, P1, _, _), r = pickle.load(open(f, "rb"))
    T, z = full_truth(), dict(np.load(C.PROCESSED / "s326.npz"))
    v = np.array(sorted(set(z["v_4_1"].tolist()) & set(z["v_5_1"].tolist()) & set(v1.tolist())))
    t = np.stack([T[int(x)].ravel()[B_IDX] for x in v])
    wz = dict(np.load(C.PROCESSED / "wpc_ero_d15.npz"))
    wp = {int(a) for a, d, c in zip(wz["valid"], wz["day"], wz["cat"]) if d == 1 and (c.ravel()[B_IDX] >= 4).any()}
    pp, mod = (t >= 4).any(1), (t >= 3).any(1)
    good, w = pp | np.isin(v, list(wp)) | (fourth(P1[np.isin(v1, v)]) >= .80), winter(v)
    S, week = {}, {}
    for d, days, P, wk in r:
        for n in P:
            a = np.zeros(len(v)); j = np.searchsorted(v, days); ok = (j < len(v)) & (v[np.minimum(j, len(v) - 1)] == days)
            a[j[ok]] = fourth(P[n])[ok]
            S[n, d], week[n, d] = a, {x: float(np.sort(q)[-H.BOXES]) for x, q in wk[n].items()}
    chk = max(np.abs(S["A", d] - fourth(z[f"P_{d}_1"][np.isin(z[f"v_{d}_1"], v)])).max() for d in (4, 5))
    say(f"{len(v)} days, {len(np.unique(w))} winters, {good.sum()} good days, {pp.sum()} PP High days; arm A against 326b: largest difference {chk:.4f}")
    pos, uw = {int(x): j for j, x in enumerate(v)}, np.unique(w)
    HI, LN, LA = {}, {}, {}
    for (n, d), s in S.items():
        low = .30 if "B" in n else .60
        L = np.array([pick(s, good, mod, w != x, low) for x in uw])[np.searchsorted(uw, w)]
        HI[n, d], LN[n, d], LA[n, d] = s >= L, L, pick(s, good, mod, np.ones(len(v), bool), low)
    late = lambda n, d: np.array([S[n, 5][pos[plus(x, 1)]] > S[n, 4][j] if plus(x, 1) in pos else False for j, x in enumerate(v)]) if d == 4 else np.zeros(len(v), bool)
    for n in ("A", "T", "B", "TB"):
        for p in ("", "P"):
            h = {d: HI[n, d] & ~late(n, d) if p else HI[n, d] for d in (4, 5)}
            q = np.stack([h[4], h[5]])
            nh, g, f, bad, hi = q.sum(), (q & good).sum(), (q & ~good).sum(), (q & ~mod).sum(), (q.any(0) & pp).sum()
            say(f"Arm {n}{p}: {nh} Highs, {g} good, {f} false ({bad} bad), PP High days {hi} of {pp.sum()}; marks 1 {'met' if nh and f <= nh / 4 and bad <= 1 else 'NOT met'}, 2 {'met' if g >= 8 else 'NOT met'}, 3 {'met' if hi >= 4 else 'NOT met'}")
            for d in (4, 5):
                say(f"   Day {d} line {LA[n, d]:.2f} ({LN[n, d].min():.2f}-{LN[n, d].max():.2f}): " + " ".join(f"{a}{'H' if x else ''}{'' if gg else 'false' if m else 'BAD'}({e:.2f})" for a, x, gg, m, e in zip(v[h[d]], pp[h[d]], good[h[d]], mod[h[d]], S[n, d][h[d]])))
            k = []
            for d in (4, 5):
                for x, c in sorted(week[n, d].items()):
                    on = c >= LA[n, d] and not (p and d == 4 and week[n, 5].get(plus(x, 1), 0) > c)
                    k.append(f"Day {d} {x} {c:.2f}{' HIGH' if on else ''}")
            say("   this week: " + "; ".join(k))
    # the storm flag
    G, on = set(v[good].tolist()), set()
    for d in (4, 5):
        on |= {plus(x, 1 - d) for x in v[HI["A", d]]}
    fl = []
    for s in sorted(on):
        if fl and plus(fl[-1][-1], 1) == s and len(fl[-1]) < 3:
            fl[-1].append(s)
        else:
            fl.append([s])
    cov = lambda f: {plus(s, n) for s in f for n in range(2, 6)}
    ok = [bool(cov(f) & G) for f in fl]
    seen = set().union(*[cov(f) for f in fl]) if fl else set()
    hp = [int(x) for x in v[pp]]
    nf = len(fl) - sum(ok)
    say(f"Flag W: {len(fl)} flags, {sum(ok)} right ({sum(ok) / max(len(fl), 1):.0%}); PP High days covered {sum(x in seen for x in hp)} of {len(hp)}; good days covered {sum(x in seen for x in G)} of {len(G)}; false flags per winter {nf / len(uw):.2f}; marks "
        f"{'met' if sum(ok) >= .8 * len(fl) else 'NOT met'}, {'met' if sum(x in seen for x in hp) >= 4 else 'NOT met'}, {'met' if nf <= len(uw) / 4 else 'NOT met'}")
    for f, o in zip(fl, ok):
        c = sorted(cov(f))
        say(f"   runs {f}, window {c[0]}-{c[-1]}: {'right ' + str(sorted(cov(f) & G)) if o else 'FALSE'}; PP Moderate days in it {[x for x in c if x in pos and mod[pos[x]]]}")


if __name__ == "__main__":
    main()
