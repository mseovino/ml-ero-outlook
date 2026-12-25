"""Section 282: the long record of 281 for East Moderates on Days 1-2 (part A) and for the Northeast on Day 3 (part B) (VALIDATION.md 282, plan committed first).
    V2A_TAG=2run python -m scripts.s279_east_options copy 1 | copy 2 ; python -m scripts.s282_east_more table 1|2|3 ; score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from scripts import s281_east_long as S
from scripts.s268_ceiling import L, PR, C, day
from scripts.s279_east_options import E, lgt, samples, setup

D = PR / "s282"
val, yr = S.val, S.yr


def _season(a):
    S.DAY = a[2]
    return S._season(a[:2])


def table(d):
    from concurrent.futures import ProcessPoolExecutor
    idx = np.flatnonzero(setup()[3].ravel())
    with ProcessPoolExecutor(5) as ex:
        P = [p for p in ex.map(_season, [(y, idx, int(d)) for y in [*range(2006, 2020), *range(2020, 2027)]]) if p]
    v, i, X = (np.concatenate([p[j] for p in P]) for j in range(3))
    np.savez(D / f"table_{d}.npz", v=v, i=i, X=X)
    print("Day", d, X.shape, "days", len(np.unique(v)))


def long_record(d, P):
    """{valid: grid of log-odds} for valid days from 2021 on, fitted on 2007-2019."""
    from scripts.s251_west_coast import Logit, auc
    z = np.load(D / f"table_{d}.npz")
    v, i = z["v"], z["i"]
    Z, old = S.columns(v, i, z["X"], True), (v < 20200101) & np.isin(v, list(P))
    u, inv = np.unique(v[old], return_inverse=True)
    y = np.stack([P[int(x)].ravel() for x in u])[inv, i[old]] >= 3
    m = Logit().fit(Z[old], y)
    s, k = m.lin(Z), v > 20200101
    out, vk, ik, sk = {}, v[k], i[k], s[k]
    e = np.flatnonzero(np.diff(vk, prepend=-1, append=-1))
    for a, b in zip(e[:-1], e[1:]):
        g = np.full(L.size, -9.)
        g[ik[a:b]] = np.maximum(sk[a:b], -9)
        out[int(vk[a])] = g.reshape(L.shape)
    return out, f"Day {d}: {len(u)} training days, Moderate+ {y.mean():.2%}, AUC on them {auc(s[old], y):.3f}"


def score():
    from scripts.s251_west_coast import auc
    P, model, rest, east, *_ = setup()
    ne, out, T = east & ~rest, [], []
    show = lambda h: f"boxes {h[1]:.0f} right {h[0]:.0f} ({h[0] / max(h[1], 1):.0%}) score {val(h):.1f} threat {h[0] / max(h[1] + h[2] - h[0], 1):.3f}"
    LR = {}
    for d in (1, 2, 3):
        LR[d], t = long_record(d, P)
        out.append(t)
        for s, days in samples(d).items():
            if s != "copy2":
                T += [dict(d=d, s=s, v=v, g=np.nan_to_num(g.astype(float)), lr=LR[d].get(v), y=P[v] >= 3) for v, g in days]
    no = [(r["d"], r["v"]) for r in T if r["lr"] is None and ((r["g"] >= .40 - E) & east).any()]
    T = [r for r in T if r["lr"] is not None or not ((r["g"] >= .25 - E) & east).any()]
    out.append(f"left out, no long record: {no}")
    for r in T:
        r["season"], r["wk"] = yr(r["v"]), day(r["v"]).toordinal() // 7
        r["mod"] = east & (r["g"] >= .40 - E)
        r["c"] = east & (r["g"] >= .25 - E) & (r["g"] < .70 - E)
        r["new"] = r["mod"].copy()
    for d in (1, 2):                                                                         # part A
        Q = [r for r in T if r["d"] == d and r["c"].any()]
        a, b, y, m, t = (np.concatenate(x) for x in zip(*[(lgt(r["g"][r["c"]]), r["lr"][r["c"]], r["y"][r["c"]], r["mod"][r["c"]], np.full(r["c"].sum(), r["season"])) for r in Q]))
        x = (a - a.mean()) / a.std() / 2 + (b - b.mean()) / b.std() / 2
        out.append(f"Day {d}: AUC among our boxes .25 to .70: our value {auc(a, y):.3f}, long record {auc(b, y):.3f}, both {auc(x, y):.3f}")
        keep, n = np.zeros(len(x), bool), 0
        for k in np.unique(t):
            o = t != k
            keep[~o] = x[~o] >= np.sort(x[o])[-int(m[o].sum())]
        for r in Q:
            j = int(r["c"].sum())
            r["new"][r["c"]] = keep[n:n + j]
            n += j

    def report(R, old, new, area, name):
        H = {k: np.array([[(r[k] & r["y"] & area).sum(), (r[k] & area).sum(), (r["y"] & area).sum()] for r in R], float) for k in (old, new)}
        st, se, wk, v = (np.array([r[k] for r in R]) for k in ("s", "season", "wk", "v"))
        for q in ("fresh", "copy", "ours", "all"):
            k = st == q if q != "all" else st != ""
            out.append(f"{name} {q:5s}: old {show(H[old][k].sum(0))} | new {show(H[new][k].sum(0))}")
        out.append(f"{name} by season, old / new boxes (right): " + ", ".join(f"{t} {H[old][se == t][:, 1].sum():.0f} ({H[old][se == t][:, 0].sum():.0f}) / {H[new][se == t][:, 1].sum():.0f} ({H[new][se == t][:, 0].sum():.0f})" for t in np.unique(se)))
        w = np.unique(wk, return_inverse=True)[1]
        K = np.random.default_rng(0).integers(0, w.max() + 1, (4000, w.max() + 1))
        b = {k: val(np.stack([np.bincount(w, h[:, j]) for j in range(3)], 1)[K].sum(1)) for k, h in H.items()}
        sc = lambda k, m: float(val(H[k][m].sum(0)))
        return sc, st, se, v, float(np.mean(b[new] > b[old]))
    R = [r for r in T if r["d"] < 3]
    sc, st, se, v, p = report(R, "mod", "new", east, "A, Days 1-2, East")
    for d in (1, 2):
        report([r for r in R if r["d"] == d], "mod", "new", east, f"  Day {d}")
    sn, *_ = report(R, "mod", "new", ne, "  Northeast")
    apr, a = (v < 20250402) | (v > 20250406), st != ""
    one = {int(t): (sc("mod", se != t), sc("new", se != t)) for t in np.unique(se)}
    m = [sc("new", a) > sc("mod", a) and p >= .8, sc("new", st == "fresh") > sc("mod", st == "fresh"), sc("new", st == "ours") >= sc("mod", st == "ours"), all(x < y for x, y in one.values()), sc("new", apr) > sc("mod", apr), sn("new", a) >= sn("mod", a)]
    out.append(f"A: above our map in {p:.0%}; without one season (old, new) {one}; without April 2-6, 2025 {sc('mod', apr):.1f}, {sc('new', apr):.1f}; marks {m} => {'PASS' if all(m) else 'FAIL'}")
    R = [r for r in T if r["d"] == 3]                                                        # part B
    for r in R:
        c = ne & (r["g"] >= .40 - E) & (r["g"] < .70 - E)
        r["zero"], r["all3"] = np.zeros(L.shape, bool), c
        r["back"] = c & (r["lr"] >= np.log(.5)) if r["lr"] is not None else c & False
    sc, st, se, v, p = report(R, "all3", "back", ne, "B, Day 3, Northeast (old = no rule)")
    one = {int(t): sc("back", se != t) for t in np.unique(se)}
    m = [sc("back", st != "") > 0, all(x > 0 for x in one.values()), sc("back", st == "ours") >= -5]
    out.append(f"B: score {sc('back', st != ''):.1f} against 0; without one season {one}; marks {m} => {'PASS' if all(m) else 'FAIL'}")
    out += [f"   {r['s']} {r['v']}: our boxes {r['all3'].sum()} ({(r['all3'] & r['y']).sum()}), back {r['back'].sum()} ({(r['back'] & r['y']).sum()}), PP {(r['y'] & ne).sum()}, highest chance {1 / (1 + np.exp(-r['lr'][ne].max())):.2f}" for r in R if r["all3"].sum() >= 4]
    print("\n".join(out))
    (C.OUTPUT / "s282.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    D.mkdir(exist_ok=True)
    globals()[sys.argv[1]](*sys.argv[2:])
