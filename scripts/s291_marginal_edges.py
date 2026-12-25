"""Section 291: the Marginal boxes that the area rules lift to .05, trimmed a share at a time from the outer edge (VALIDATION.md 291).
    V2A_TAG=2run python -m scripts.s291_marginal_edges     -> output/s291.txt"""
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


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        res = [x for o in ex.map(one, LEADS) for x in o]
    print("\n".join(res))
    (C.OUTPUT / "s291.txt").write_text("\n".join(res) + "\n", encoding="utf-8")
