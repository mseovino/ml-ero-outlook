"""Section 313: more Moderates on Days 4-5, halfway between WPC and PP (VALIDATION.md 313, plan committed first).
WPC sets the number only; it is no input.
    V2A_TAG=2run python -m scripts.s313_days45          -> output/s313.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, grid
from scripts import s303_score as S
from scripts.s301_trust import areas, groups, near
from scripts.s302_moderate_model import small
from scripts.s303_score import E6, HALF, L, count, least, lgt, mon, put, thr, txt, warm, weeks

with np.load(C.ROOT / "scripts" / "west_area.npz") as _z:
    COAST = (np.asarray(_z["area"]).reshape(L.shape) > 0)[L]
SEAS = ((False, "Oct-May"), (True, "Jun-Sep"))


def rate(M, P):
    """(drawn areas, PP areas, share right) over the maps."""
    r, t = areas(M, P)
    return len(r), len(t), r[:, 4].sum() if len(r) else 0


def draw(own, e, cut, v):
    """Our map with the Moderates redrawn where e >= cut, outside the West Coast areas."""
    hi = own >= .70 - E6
    g = np.where(hi, own, np.where((e >= cut) & (own >= .15), np.clip(own, .40, .69), np.minimum(own, .399)))
    return np.where(COAST, own, np.nan_to_num(small(put(np.where(COAST, 0, g)), least(v)))[L])


def one(a):
    """All maps of one arm and season at the goal numbers: lines from the other months, read from a table of 60 cuts."""
    name, w, goals, K, M, E, pp = a
    C_ = np.unique(np.quantile(np.concatenate([E[k][(M[k] >= .15) & ~COAST] for k in K]), 1 - np.geomspace(.7, .0001, 60)))[::-1]
    T = np.array([[len(groups(put(draw(M[k], E[k], c, k[0])))) for c in C_] for k in K])
    mo, pp = np.array([mon(k[0]) for k in K]), np.array(pp)
    o = {g: {} for g in goals}
    for m in np.unique(mo):
        q = np.abs(mo - m) > 1
        n = T[q].sum(0)
        for g in goals:
            c = C_[np.abs(n - goals[g] * pp[q].sum()).argmin()]
            for k in (x for x, y in zip(K, mo) if y == m):
                o[g][k] = draw(M[k], E[k], c, k[0]).astype(np.float32)
    return name, w, o


def main():
    from scripts.s253_ne_moderates import full_truth
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s313.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P = dict(full_truth())
    z = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): np.where(c >= 4, .7, np.where(c >= 3, .4, 0.)) * L for v, d, c in zip(z["valid"], z["day"], z["cat"]) if d > 3 and int(v) in P}
    goal = {}
    for w, n in SEAS:
        k = [q for q in W if warm(q[0]) == w]
        a, p, r = rate({q: W[q] for q in k}, P)
        goal[w] = (1 + a / p) / 2
        say(f"{n}: {len(k)} maps {min(k)[0]}-{max(k)[0]}: WPC {a} areas ({r / max(a, 1):.0%} right), PP {p}; halfway = {goal[w]:.0%} of PP")
    M, _ = pickle.load(open(S.D / "base.pkl", "rb"))
    X = pickle.load(open(S.D / "other_rain.pkl", "rb"))
    X = {k[:2]: x for k, x in X.items() if k[2] == "AIFS-ENS" and k[1] > 3}
    K = sorted(k for k in M if k[1] > 3 and k in X and k[0] in P and k[0] <= S.LAST)
    say(f"\nour maps: {len(K)}, valid {K[0][0]}-{K[-1][0]}")
    M = {k: M[k].astype(float) for k in K}
    now = {k: put(M[k]) for k in K}
    jobs = []
    for w, n in SEAS:
        k = [q for q in K if warm(q[0]) == w]
        a, p, _ = rate({q: now[q] for q in k}, P)
        goals = {"present number": a / p, "twice": 2 * a / p, "halfway": goal[w]} | {f"{x:.0%} of PP": x for x in (.1, .2, .3)}
        own, tp = {q: lgt(M[q]) for q in k}, areas({q: now[q] for q in k}, P)[1]
        pp = [int(((tp[:, 0] == q[0]) & (tp[:, 1] == q[1])).sum()) for q in k]
        jobs.append(("A own map", w, goals, k, {q: M[q] for q in k}, own, pp))
        for name, col in (("B half AIFS-ENS 2 in", 2), ("C half AIFS-ENS odds sum", 0)):
            s = {q: lgt(np.clip(X[q][col], 0, 1)) if col else np.log(X[q][col] + .02) for q in k}
            e = {}
            for m in {mon(q[0]) for q in k}:
                h = [q for q in k if abs(mon(q[0]) - m) > 1]
                a_, b_ = (np.concatenate([Y[q][M[q] >= .10] for q in h]) for Y in (own, s))
                e.update({q: (own[q] - a_.mean()) / a_.std() / 2 + (s[q] - b_.mean()) / b_.std() / 2 for q in k if mon(q[0]) == m})
            jobs.append((name, w, goals, k, {q: M[q] for q in k}, e, pp))
    R = {}
    with ProcessPoolExecutor(3) as ex:
        for name, w, o in ex.map(one, jobs):
            for g, x in o.items():
                R.setdefault((name, g), {}).update({k: put(q) for k, q in x.items()})
    pickle.dump({n: {k: g[L] for k, g in x.items()} for n, x in R.items()}, open(S.D / "s313_maps.pkl", "wb"))
    say("now      " + txt(np.sum(list(count(now, P).values()), 0)))
    CC = {n: count(x, P) for n, x in R.items()}
    split = (("all", lambda k: True), ("Oct-May", lambda k: not warm(k[0])), ("Jun-Sep", lambda k: warm(k[0])), ("to 3/2026", lambda k: k[0] <= HALF), ("after", lambda k: k[0] > HALF), ("Day 4", lambda k: k[1] == 4), ("Day 5", lambda k: k[1] == 5))
    for g in ("present number", "twice", "halfway", "10% of PP", "20% of PP", "30% of PP"):
        say(f"\n{g}")
        for name in sorted({n for n, _ in CC}):
            c = CC[name, g]
            for s, f in split:
                q = [k for k in K if f(k)]
                if s == "all" or g == "halfway" or (name[0] == "A" and s in ("Oct-May", "Jun-Sep", "to 3/2026", "after")):
                    a = CC["A own map", g]
                    say(f"  {name:25s} {s:10s} " + txt(np.sum([c[k] for k in q], 0)) + ("" if name[0] == "A" else f"  | better than A in {weeks(c, a, q):.0%}"))
    k = [q for q in K if q in W]
    say(f"\ncontext, the {len(k)} maps with a WPC outlook: WPC " + txt(np.sum(list(count({q: W[q] for q in k}, P).values()), 0)))
    say("    A at halfway there " + txt(np.sum([CC['A own map', 'halfway'][q] for q in k], 0)) + "\n    now there " + txt(np.sum(list(count({q: now[q] for q in k}, P).values()), 0)))
    say("\nby region (A at halfway): drawn areas, right")
    from scripts.fit_v12r import group_of
    G, t = group_of(grid.LAT2D, grid.LON2D), {}
    for (v, d), g in R["A own map", "halfway"].items():
        n3 = near((P[v] >= 3) & L, 2)
        for a in groups(g):
            u, h = np.unique(np.where(put(COAST.astype(float))[a] > 0, "COAST", G[a]), return_counts=True)
            x = t.setdefault(str(u[h.argmax()]), [0, 0])
            x[0] += 1
            x[1] += int((a & n3).any())
    say("    " + "; ".join(f"{n} {a} ({b} right)" for n, (a, b) in sorted(t.items())))


if __name__ == "__main__":
    main()
