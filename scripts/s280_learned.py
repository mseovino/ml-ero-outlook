"""Section 280: stress test of the learned score for East Day 3 Moderates outside the Northeast (VALIDATION.md 280, plan committed first; needs s279 copy and fields).
    V2A_TAG=2run python -m scripts.s280_learned"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from scripts import east_cool as EC
from scripts.s268_ceiling import L, C, day
from scripts.s279_east_options import D, E, logistic, lgt, put, samples, setup

yr = lambda v: v // 10000 - (v // 100 % 100 < 9)
val = lambda h, w=.5: h[..., 0] - w * (h[..., 1] - h[..., 0])


def design(n, cape, soil, rain, q80):
    w, q = soil >= q80, np.nan_to_num(np.log1p(cape)) / 3
    return np.stack([np.ones(n.size), lgt(n), q, np.nan_to_num(soil / q80, nan=1.), np.nan_to_num(rain), w * q], 1)


def main():
    P, model, rest, east, edge, q80 = setup()
    A, fo, fn = samples(), np.load(D / "fields_old.npz"), np.load(D / "fields_new.npz")
    F, at, R = {k: fo[k] for k in ("cape", "soil", "rain")}, {int(v): i for i, v in enumerate(fo["v"])}, []
    for s in ("fresh", "copy", "ours"):
        for v, n in A[s]:
            if not (rest & (n >= .40 - E)).any():
                R.append(dict(s=s, v=v, n=None, base=0, y=P[v] >= 3))
                continue
            if s == "fresh":
                f = np.full((3, *L.shape), np.nan)
                for g, k, u in zip(f, F, (1, 1, 25.4)):
                    g[L] = F[k][at[v]] / u
            elif str(v) in fn.files:
                f = fn[str(v)].astype(float)
            else:
                continue
            R.append(dict(s=s, v=v, n=n, f=f, y=P[v] >= 3))
    T = [r for r in R if r["n"] is not None]
    for r in T:
        for a, hi in (("S", edge - E), ("SA", .70)):
            k = rest & (r["n"] >= .40 - E) & (r["n"] < hi)
            r[a] = (k, design(r["n"][k], *(g[k] for g in r["f"]), q80[k]), r["y"][k].astype(float))
    season, st, wk = (np.array(x) for x in zip(*[(yr(r["v"]), r["s"], day(r["v"]).toordinal() // 7) for r in R]))

    def fit(a, keep):
        q = [r[a] for r in T if keep(r)]
        return logistic(np.concatenate([x[1] for x in q]), np.concatenate([x[2] for x in q]))

    def run(a, W, line=1 / 3):
        """[right, boxes, PP] per day; W: season -> weights."""
        o = np.zeros((len(R), 3))
        for i, r in enumerate(R):
            o[i, 2] = (r["y"] & rest).sum()
            if r["n"] is None:
                continue
            n, (cape, soil, rain) = r["n"], r["f"]
            low = np.where(east & (n >= .40 - E) & (n < edge - E), .39, n)
            if a != "L":
                k, x, _ = r[a]
                p = 1 / (1 + np.exp(-x @ W[yr(r["v"])])) >= line
                low[k] = np.where(p, n[k], .39 if a == "SA" else low[k])
            live = np.nan_to_num(EC.gate(low, cape, soil, rain, q80, r["v"], model, before=n)[0]) >= .40 - E
            o[i, :2] = (live & rest & r["y"]).sum(), (live & rest).sum()
        return o
    Y = np.unique(season)
    W = {a: {t: fit(a, lambda r: yr(r["v"]) != t) for t in Y} for a in ("S", "SA")}
    H = {"L": run("L", None), **{f"{a}{t}": run(a, W[a], ln) for a in ("S", "SA") for t, ln in (("", 1 / 3), (" 1/4", .25), (" 2/5", .4))}}
    show = lambda h: f"boxes {h[1]:.0f} right {h[0]:.0f} ({h[0] / max(h[1], 1):.0%}) score {val(h):.1f} threat {h[0] / (h[1] + h[2] - h[0]):.3f}"
    out, allw = ["weights (value, CAPE, soil, rain, wet x CAPE) by season left out:"], np.ones(len(R), bool)
    out += [f"   {a} {t}: {np.round(w, 2).tolist()}" for a in W for t, w in W[a].items()]
    sets = {"fresh": st == "fresh", "copy": st == "copy", "ours": st == "ours", "all": allw}
    for a, h in H.items():
        out += [f"{a:6s} {n:6s} {show(h[k].sum(0))}" for n, k in sets.items()]
    i = np.unique(wk, return_inverse=True)[1]
    J = np.random.default_rng(0).integers(0, i.max() + 1, (4000, i.max() + 1))
    bs = {a: val(np.stack([np.bincount(i, h[:, j]) for j in range(3)], 1)[J].sum(1)) for a, h in H.items()}
    out.append("above live in: " + ", ".join(f"{a} {np.mean(bs[a] > bs['L']):.0%}" for a in H if a != "L") + f"; SA above S {np.mean(bs['SA'] > bs['S']):.0%}")
    sc = lambda a, k: val(H[a][k].sum(0))
    swap = sc("SA", sets["fresh"]) > sc("S", sets["fresh"]) and sc("SA", allw) > sc("S", allw) and sc("SA", sets["ours"]) >= sc("S", sets["ours"]) and np.mean(bs["SA"] > bs["S"]) >= .8
    apr = np.array([not 20250402 <= r["v"] <= 20250406 for r in R])
    late, early = st != "fresh", st == "fresh"
    for a in ("S", "SA"):
        one = {int(t): (sc(a, season != t), sc("L", season != t)) for t in Y}
        w1, w2 = fit(a, lambda r: r["s"] == "fresh"), fit(a, lambda r: r["s"] != "fresh")
        h1, h2 = run(a, dict.fromkeys(Y, w1)), run(a, dict.fromkeys(Y, w2))
        m = [sc(a, apr) > sc("L", apr), all(sc(a + t, allw) > sc("L", allw) for t in (" 1/4", " 2/5")), all(x > y for x, y in one.values()), val(h1[late].sum(0)) > sc("L", late)]
        out += [f"{a}: without April 2-6, 2025 {show(H[a][apr].sum(0))} against live {show(H['L'][apr].sum(0))}", f"   without one season (score, live): {one}",
                f"   fitted on the fresh winters, scored on the later ones: {show(h1[late].sum(0))} against live {show(H['L'][late].sum(0))}", f"   fitted on the later ones, scored on the fresh ones: {show(h2[early].sum(0))} against live {show(H['L'][early].sum(0))}", f"   marks {[bool(x) for x in m]}"]
    out.append(f"SA takes the place of S: {bool(swap)}")
    print("\n".join(out))
    (C.OUTPUT / "s280.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
