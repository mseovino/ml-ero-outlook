"""Section 291: the Marginal boxes that the area rules lift to .05, trimmed a share at a time from the outer edge (VALIDATION.md 291).
    V2A_TAG=2run python -m scripts.s291_marginal_edges     -> output/s291.txt
    V2A_TAG=2run python -m scripts.s291_marginal_edges card  -> data/processed/s291_bars.json, output/s291_card.txt (291b)"""
import os

os.environ.setdefault("V2A_TAG", "2run")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C
from scripts.s283_five_years import AREAS, E, areas, day, judge, load, season, th, truths, warm
from scripts.s289_places import LEADS, places

KEEP = (1., .75, .5, .25, 0.)


def one(ln):
    Q, A, out = load(truths(), LEADS[ln]), areas(), []
    hot, PL = np.array([warm(int(v)) for v in Q["v"]]), places()
    for sea in ("Oct-May", "Jun-Sep"):
        days = hot if sea == "Jun-Sep" else ~hot
        for an, a in {**{x: A == i for i, x in enumerate(AREAS)}, **{f"place {k}": x for k, x in PL[sea].items()}}.items():
            g, s, p, u, w = (Q[k][days][:, a] for k in ("m", "sm", "p", "u", "w"))
            v, st, y = Q["v"][days], Q["set"][days], p >= 1
            se, wk = season(v), np.array([day(int(x)).toordinal() // 7 for x in v])
            live, lift = g >= .05 - E, (g >= .05 - E) & (g < .0502)
            name = f"{ln} {sea} {an}"
            f = lift & (st == 0)[:, None]
            if y[st == 0].sum() < 40 or f.sum() < 40 or live[st == 1].sum() < 10:
                out.append(f"few  {name}: lifted {f.sum()}")
                continue
            bar = [-1., *np.quantile(s[f], (.25, .5, .75)), 9.]
            pick = lambda j: live & ~(lift & (s < bar[j]))
            H = np.stack([np.stack([(pick(j) & y).sum(1), pick(j).sum(1), y.sum(1)], 1) for j in range(5)], 1).astype(float)

            def choose(m):
                q = th(H[m].sum(0))
                return min(j for j in range(5) if q[j] >= q.max() - .001)
            j, new = choose(st == 0), live.copy()
            for x in np.unique(se[st == 0]):
                k = (st == 0) & (se == x)
                new[k] = pick(choose((st == 0) & (se != x)))[k]
            new[st == 1] = pick(j)[st == 1]
            m, txt, _ = judge((live, new), y, u, w, st, se, wk, False, f"{name} keep {KEEP[j]:.0%}")
            r = [[(lift & y & (st == q)[:, None] & (s >= lo) & (s < hi)).sum() / max((lift & (st == q)[:, None] & (s >= lo) & (s < hi)).sum(), 1) for lo, hi in zip(bar[:-1], bar[1:])] for q in (0, 1)]
            out.append(f"{'PASS' if all(m) and j else 'no'} {''.join('Yn'[not q] for q in m)} {txt} | right among the lifted, outer to inner quarter: " + " ; ".join("/".join(f"{x:.2f}" for x in q) for q in r) + f" | best on ours {KEEP[choose(st == 1)]:.0%}")
    return out


# (season, area or place): share kept on Days 1-2, on Day 3
PASSED = {("Oct-May", "MDWST"): (.5, 1.), ("Jun-Sep", "WEST other"): (.75, .75), ("Jun-Sep", "PLAINS"): (.5, 1.), ("Jun-Sep", "MDWST"): (.5, .75), ("Jun-Sep", "SE"): (.75, 1.), ("Jun-Sep", "Arizona west of 110W"): (.5, .25)}


def group(sea, an):
    return areas() == AREAS.index(an) if an in AREAS else places()[sea][an]


def bars():
    """The bars of the nine groups, from the stand-ins."""
    import json
    T, B = truths(), {}
    for i, ld in enumerate(LEADS.values()):
        Q = load(T, ld)
        hot = np.array([warm(int(v)) for v in Q["v"]])
        for (sea, an), k in PASSED.items():
            if k[i] < 1:
                m = (Q["set"] == 0) & (hot == (sea == "Jun-Sep"))
                g, s = Q["m"][m][:, group(sea, an)], Q["sm"][m][:, group(sea, an)]
                B[f"{sea}|{an}|{i}"] = float(np.quantile(s[(g >= .05 - E) & (g < .0502)], 1 - k[i]))
    (C.PROCESSED / "s291_bars.json").write_text(json.dumps(B, indent=1))
    return B


def trim(g, d, v, B, only=None, skip=()):
    """Rule T on one land-box map."""
    from scripts.s200_score import L
    from scripts.s283_five_years import put, sm
    sea, i = "Jun-Sep" if warm(int(v)) else "Oct-May", int(d == 3)
    if d > 3:
        return g
    s, bar = sm(put(g), 1)[L], np.full(g.shape, -1.)
    for (se, an) in PASSED:                                                                # Arizona comes last and replaces the West there
        k = f"{se}|{an}|{i}"
        if se == sea and k in B and k not in skip and (only is None or only == an):
            bar[group(se, an)] = B[k]
    x = g.copy()
    x[(g >= .05 - E) & (g < .0502) & (s < bar)] = .04
    return x


def card():
    from scripts.s200_score import L, truth
    from scripts.s225_scorecard import REG
    from scripts.s253_ne_moderates import full_truth
    from scripts.s283_five_years import boot, own
    from scripts.s289_places import june
    B, P, (_, UR, W), out = bars(), full_truth(), truth(), []
    out.append("bars: " + ", ".join(f"{k} {x:.4f}" for k, x in B.items()))
    R = [g[L] for g in REG.values()]
    t3 = lambda x, y: np.array([(x & y).sum(), x.sum(), y.sum()], float)

    def judge_m(name, G, N, inside=None):
        ks = sorted(k for k in G if k[0] in P and k[0] in UR and k[0] in W)
        a = np.ones(L.sum(), bool) if inside is None else inside
        o = np.array([day(k[0]).toordinal() for k in ks])
        T, E2, S = np.zeros((len(ks), 2, 3, 3)), np.zeros((len(ks), 2)), np.zeros((len(ks), len(R), 2, 2, 3))
        same = True
        for i, k in enumerate(ks):
            p, u, w = P[k[0]][L] >= 1, UR[k[0]][L].astype(bool), W[k[0]][L].astype(bool)
            f = np.asarray(G[k], float), np.asarray(N[k], float)
            same &= bool(((f[0] >= .15 - E) == (f[1] >= .15 - E)).all())
            for j, x in enumerate(f):
                m = x >= .05 - E
                T[i, j] = t3(m & a, p & a), t3(m & a, u & a), t3(m & a, w & a)
                E2[i, j] = ((x - u)[(x < .40) & a] ** 2).sum()
                for r, q in enumerate(R):
                    S[i, r, j] = t3(m & q & a, p & q & a), t3(m & q & a, u & q & a)
        wk = o // 7
        b, e = th(boot(T[:, :, 0], wk)), boot(np.repeat(E2[:, :, None], 3, 2), wk)[..., 0]
        w = th(boot(T[:, :, 2], wk))
        ev = [[0, 0], [0, 0]]
        for r in range(len(R)):
            act = np.unique(o[(S[:, r, :, 0, 1].sum(1) > 0) | (S[:, r, 0, 0, 2] > 0)])
            for x in np.split(act, np.flatnonzero(np.diff(act) > 1) + 1) if len(act) else []:
                q = th(S[np.isin(o, x), r].sum(0))
                for h in (0, 1):
                    z = round(q[1, h] - q[0, h], 4)
                    ev[h][0] += z > 0
                    ev[h][1] += z < 0
        t, pb, pe, pw = th(T.sum(0)), (b[:, 1] > b[:, 0]).mean(), (e[:, 1] > e[:, 0]).mean(), (w[:, 1] < w[:, 0]).mean()
        ok = [pe < .5, t[1, 0] > t[0, 0] and pb >= .9, pw < .5, same, all(x > y for x, y in ev)]
        n = T.sum(0)[:, 0]
        out.append(f"{name} ({len(ks)} maps): {'BETTER' if all(ok) else 'not better'} {[bool(x) for x in ok]} | Brier {E2.sum(0)[1] / E2.sum(0)[0] - 1:+.2%} (P(worse) {pe:.0%}) | PP {t[0, 0]:.3f}->{t[1, 0]:.3f} (P {pb:.0%}) | flood {t[0, 1]:.3f}->{t[1, 1]:.3f}"
                   f" | warned {t[0, 2]:.3f}->{t[1, 2]:.3f} (P(worse) {pw:.0%}) | boxes {n[0, 1]:.0f} ({n[0, 0]:.0f} right) -> {n[1, 1]:.0f} ({n[1, 0]:.0f}) of {n[0, 2]:.0f} | storms better/worse PP {ev[0][0]}/{ev[0][1]}, UFVS+reports {ev[1][0]}/{ev[1][1]}")
        return all(ok), t, pb
    cool = {(v, d): g for d in (1, 2, 3) for v, g in own(d).items() if not warm(v)}
    new = {k: trim(g, k[1], k[0], B) for k, g in cool.items()}
    mid = group("Oct-May", "MDWST")
    judge_m("Oct-May, Midwest", cool, new, mid)
    judge_m("Oct-May, whole country", cool, new)
    for n, f in (("to 5/2026", lambda v: v < 20261001), ("this fall", lambda v: v > 20261001)):
        judge_m(f"  Midwest, {n}", {k: g for k, g in cool.items() if f(k[0])}, new, mid)
    hot = june((1, 2, 3))
    bad = []
    for (sea, an), k in PASSED.items():
        for i, ld in enumerate(((1, 2), (3,))):
            if sea == "Jun-Sep" and k[i] < 1:
                G = {q: g for q, g in hot.items() if q[1] in ld}
                _, t, pb = judge_m(f"  June version, {an}, {'Day 3' if i else 'Days 1-2'} alone", G, {q: trim(g, q[1], q[0], B, only=an) for q, g in G.items()}, group(sea, an))
                if not (t[1, 0] > t[0, 0] and pb >= .8 and (t[1, 1:] >= t[0, 1:] - .002).all()):
                    bad.append(f"{sea}|{an}|{i}")
    out.append(f"summer groups that do not hold on the June version: {bad or 'none'}")
    judge_m("Jun-Sep, June 2027 version, whole country", hot, {k: trim(g, k[1], k[0], B, skip=bad) for k, g in hot.items()})
    for y in (2025, 2026):
        judge_m(f"  {y}", {k: g for k, g in hot.items() if k[0] // 10000 == y}, {k: trim(g, k[1], k[0], B, skip=bad) for k, g in hot.items()})
    print("\n".join(out))
    (C.OUTPUT / "s291_card.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import sys
    if "card" in sys.argv:
        card()
        sys.exit()
    with ProcessPoolExecutor(2) as ex:
        res = [x for o in ex.map(one, LEADS) for x in o]
    print("\n".join(res))
    (C.OUTPUT / "s291.txt").write_text("\n".join(res) + "\n", encoding="utf-8")
