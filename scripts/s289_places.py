"""Section 289: size of Marginals and Slights in places noted as too hot or too cold, on more years (test K of 283 by place; VALIDATION.md 289).
    V2A_TAG=2run python -m scripts.s289_places     -> output/s289.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, grid
from scripts.s200_score import L
from scripts.s283_five_years import E, LINES, boot, day, judge, load, season, th, truths, warm

KS = (.3, .4, .5, .6, .7, .85, 1., 1.2, 1.4, 1.7, 2., 2.5)
LEADS = {"Days 1-2": (1, 2), "Day 3": (3,)}


def places():
    z = np.load(C.PROCESSED / "state_grid.npz")
    st = np.where(z["idx"] < 0, "", z["codes"][z["idx"]])[L]
    la, lo, s = grid.LAT2D[L], grid.LON2D[L], lambda *x: np.isin(st, x)
    return {"Jun-Sep": {"Florida peninsula": s("FL") & (la < 30), "Arizona west of 110W": s("AZ") & (lo < -110), "Dakotas": s("ND", "SD"), "New Mexico": s("NM"), "Kentucky / West Virginia": s("KY", "WV")},
            "Oct-May": {"Gulf Coast": s("LA", "MS", "AL", "GA", "FL") & (la < 32) & (lo < -84), "Arkansas / Missouri / W Kentucky": s("AR", "MO") | (s("KY") & (lo < -87)), "Midwest": s("IA", "IL", "IN", "OH", "WI", "MN", "MI"),
                        "N California": s("CA") & (la >= 38), "S California": s("CA") & (la < 35.5), "Arizona / New Mexico": s("AZ", "NM"), "Florida peninsula": s("FL") & (la < 30),
                        "NJ / NYC / S Connecticut": s("NJ", "NY", "CT") & (la < 41.7) & (lo > -75.6)}}


def june(ld):
    """{(valid, lead): finished map of the June 2027 version on land}."""
    o = {}
    for d in ld:
        z = np.load(C.PROCESSED / "s259" / f"maps{d}.npz")
        o.update({(int(k[2:]), d): z[k][L] for k in z.files if k.startswith("N_")})
    return o


def one(ln):
    T, out = truths(), []
    Q, J = load(T, LEADS[ln]), june(LEADS[ln])
    J = {k: g for k, g in J.items() if all(k[0] in t for t in T)}
    jv = np.array([k[0] for k in J])
    jg, (jp, ju, jw) = np.stack(list(J.values())), (np.stack([t[int(v)] for v in jv]) for t in T)
    jk = np.array([day(int(v)).toordinal() // 7 for v in jv])
    hot = np.array([warm(int(v)) for v in Q["v"]])
    for sea, PL in places().items():
        days = hot if sea == "Jun-Sep" else ~hot
        for an, a in PL.items():
            g, p, u, w = (Q[k][days][:, a] for k in ("m", "p", "u", "w"))
            v, st = Q["v"][days], Q["set"][days]
            se, wk = season(v), np.array([day(int(x)).toordinal() // 7 for x in v])
            for li, (t, nx, _, c) in LINES.items():
                if c == 3:
                    continue
                y, live, name = p >= c, g >= t - E, f"{ln} {sea} {an} ({a.sum()} boxes) {li}"
                if y[st == 0].sum() < 40 or live[st == 0].sum() < 40 or live[st == 1].sum() < 10:
                    out.append(f"few  {name}: PP {y[st == 0].sum()}, drawn {live[st == 0].sum()} / {live[st == 1].sum()}")
                    continue
                pick = lambda k, x=g: (x >= t / k - E) | (x >= nx - E)
                H = np.stack([np.stack([(pick(k) & y).sum(1), pick(k).sum(1), y.sum(1)], 1) for k in KS], 1).astype(float)

                def choose(m):
                    q = th(H[m].sum(0))
                    return min((j for j in range(len(KS)) if q[j] >= q.max() - .003), key=lambda j: abs(np.log(KS[j])))
                j, new = choose(st == 0), live.copy()
                for x in np.unique(se[st == 0]):
                    k = (st == 0) & (se == x)
                    new[k] = pick(KS[choose((st == 0) & (se != x))])[k]
                new[st == 1] = pick(KS[j])[st == 1]
                m, txt, _ = judge((live, new), y, u, w, st, se, wk, False, f"{name} k {KS[j]}")
                txt += f" | best k on ours {KS[choose(st == 1)]}"
                if sea == "Jun-Sep":
                    x = jg[:, a]
                    A, B = x >= t - E, pick(KS[j], x)
                    h = lambda y_: np.stack([np.stack([(s & y_).sum(1), s.sum(1), y_.sum(1)], 1) for s in (A, B)], 1).astype(float)
                    r = [h(jp[:, a] >= c), h(ju[:, a]), h(jw[:, a])]
                    b = th(boot(r[0], jk))
                    r = [th(q.sum(0)) for q in r]
                    pb = float((b[:, 1] > b[:, 0]).mean())
                    m.append(r[0][1] > r[0][0] and pb >= .8 and all(q[1] >= q[0] - .002 for q in r[1:]))
                    txt += f" | June version PP {r[0][0]:.3f}->{r[0][1]:.3f} (P {pb:.0%}) boxes {A.sum()}->{B.sum()} of {(jp[:, a] >= c).sum()}, flood {r[1][0]:.3f}->{r[1][1]:.3f}, warned {r[2][0]:.3f}->{r[2][1]:.3f}"
                out.append(f"{'PASS' if all(m) and KS[j] != 1 else 'no'} {''.join('Yn'[not q] for q in m)} {txt}")
    return out


def main():
    with ProcessPoolExecutor(2) as ex:
        out = [x for o in ex.map(one, LEADS) for x in o]
    print("\n".join(out))
    (C.OUTPUT / "s289.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
