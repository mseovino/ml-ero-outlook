"""Section 296: does the Day 1 map weigh yesterday's rain right when some rain is coming? (VALIDATION.md 296, plan committed first)
    V2A_TAG=2run python -m scripts.s296_yesterday          -> output/s296.txt
    V2A_TAG=2run python -m scripts.s296_yesterday more     -> output/s296b.txt (296b: more weight on yesterday where real rain is coming)"""
import datetime as dt
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C, mrms
from scripts.s268_ceiling import L
from scripts.s295_dry_day import table

TODAY, YEST = (0, .30, .60, 1, 2, 99), (0, .25, 1, 2, 3, 99)


def yesterday(v):
    a = mrms.load_antecedent(dt.date(v // 10000, v // 100 % 100, v % 100))
    return np.full(L.sum(), np.nan) if a is None else a["q24_mean"][L] / 25.4


def main():
    out = []
    say = lambda s="": (print(s), out.append(str(s)))
    V, g, on, wet, hit, rep, wk, yr, cool, east, mine = table()
    Y = np.stack([yesterday(int(v)) for v in V])
    ok = np.isfinite(Y) & np.isfinite(g)
    say(f"Day 1 maps {len(V)} ({V[0]}-{V[-1]}), our own {mine}; boxes without yesterday's rain {100 * (~np.isfinite(Y)).mean():.1f}%")
    T, D = np.digitize(wet, TODAY[1:-1]), np.digitize(np.nan_to_num(Y), YEST[1:-1])
    p, u = np.nan_to_num(g), np.unique(wk)
    I = np.random.default_rng(296).integers(0, len(u), (2000, len(u)))
    lab = lambda e, i: f"<{e[1]}" if i == 0 else f"{e[i]}+" if i == len(e) - 2 else f"{e[i]}-{e[i + 1]}"
    for name, tm, sp in (("East, October-April", cool, east), ("East, May-September", ~cool, east), ("West, October-April", cool, ~east), ("West, May-September", ~cool, ~east)):
        G = tm[:, None] & sp & ok
        say(f"\n{name}\n  today (in)  " + "".join(f"{'yesterday ' + lab(YEST, j):>34s}" for j in range(5)))
        for i in range(5):
            c = []
            for j in range(5):
                b = G & (T == i) & (D == j)
                n, h, f = b.sum(), (b & hit).sum(), p[b].sum()
                c.append(f"{h}/{n} {100 * h / max(n, 1):.1f}% map {100 * f / max(n, 1):.1f}% x{h / max(f, 1e-9):.2f}")
            say(f"  {lab(TODAY, i):10s}  " + "".join(f"{x:>34s}" for x in c))
        for i in range(5):
            q = []
            for m in (D >= 2, D == 0):
                b = G & (T == i) & m
                day = lambda x: np.array([x[wk == w].sum() for w in u])
                q.append((day((b & hit).sum(1)), day((b * p).sum(1))))
            (h1, f1), (h0, f0) = q
            if min(h1.sum(), h0.sum()) < 20:
                say(f"  {lab(TODAY, i):10s} 1 in or more yesterday against less than .25: {h1.sum()} and {h0.sum()} verified boxes, too few to say")
                continue
            r = (h1.sum() / f1.sum()) / (h0.sum() / f0.sum())
            with np.errstate(all="ignore"):
                s = (h1[I].sum(1) / f1[I].sum(1)) / (h0[I].sum(1) / f0[I].sum(1))
            lo, hi = np.nanpercentile(s, [5, 95])
            say(f"  {lab(TODAY, i):10s} 1 in or more yesterday against less than .25: {r:.2f} ({lo:.2f} to {hi:.2f}) -> " + ("TOO MUCH weight on yesterday" if r < .75 and hi < 1 else "TOO LITTLE" if r > 1.33 and lo > 1 else "about right"))
    (C.OUTPUT / "s296.txt").write_text("\n".join(out), encoding="utf-8")


lgt = lambda p: np.log(np.clip(p, .001, .97) / (1 - np.clip(p, .001, .97)))
sig = lambda z: 1 / (1 + np.exp(-z))


def fit(z, w, t, y):
    """b of hit ~ our logit (fixed) + level per row of today's rain + b x w (Newton)."""
    X = np.column_stack([t == 2, t == 3, t == 4, w]).astype(float)
    c = np.zeros(4)
    for _ in range(25):
        q = sig(z + X @ c)
        c += np.linalg.solve((X * (q * (1 - q))[:, None]).T @ X + 1e-6 * np.eye(4), X.T @ (y - q))
    return float(c[3])


def candidates():
    """(days, maps now, {arm: maps}, b per season) for the East from October to April."""
    V, g, on, wet, hit, rep, wk, yr, cool, east, mine = table()
    V, g, wet, hit, yr = V[cool], np.nan_to_num(g[cool]), wet[cool], hit[cool], yr[cool]
    Y = np.stack([yesterday(int(v)) for v in V])
    M = (wet >= .60) & east & np.isfinite(Y)
    T, w, z = np.digitize(wet, TODAY[1:-1]), np.clip((np.nan_to_num(Y) - .25) / 1.75, 0, 1), lgt(g)
    N, B = {"Y": g.copy(), "Z": g.copy()}, {}
    free = M & (g < .40 - 1e-6)
    for s in np.unique(yr):
        o, k = M & (yr != s)[:, None], free & (yr == s)[:, None]
        B[int(s)] = b = fit(z[o], w[o], T[o], hit[o].astype(float))
        mean = np.array([0, 0] + [w[o & (T == i)].mean() for i in (2, 3, 4)])
        N["Y"][k] = np.minimum(sig(z[k] + b * w[k]), .399)
        N["Z"][k] = np.minimum(sig(z[k] + b * (w[k] - mean[T[k]])), .399)
    for a in ("Y", "Z"):                                     # a value under the logit floor stays what it was
        N[a] = np.where(free & (g < .001), g, N[a])
    goal, lo, hi = ((N["Y"] >= .05 - 1e-6) & M).sum(), 0., 3.
    for _ in range(40):
        c = (lo + hi) / 2
        u = np.where(free, np.minimum(sig(z + c), .399), g)
        lo, hi = (c, hi) if ((u >= .05 - 1e-6) & M).sum() < goal else (lo, c)
    N["U"] = u
    return V, g, N, B, c, (M, T, Y, hit)


def one(a):
    """Card 225 of one arm on one set of days."""
    from scripts.s225_scorecard import card
    from scripts.s283_five_years import truths
    arm, sel = a
    V, g, N, B, c, _ = candidates()
    d, UR, out = np.load(C.PROCESSED / "s293" / "days.npz"), truths()[1], []
    at = {int(v): i for i, v in enumerate(d["v"])}
    pp, fw = d["new"], np.load(C.PROCESSED / "s292" / "days.npz")
    fw, ft = fw["ffw"], {int(v): i for i, v in enumerate(fw["v"])}
    put = lambda x: (lambda q: (q.__setitem__(L, x), q)[1])(np.zeros(L.shape, np.float32))
    ks = [i for i, v in enumerate(V) if int(v) in UR and int(v) in at and int(v) in ft and (sel == "all days" or v >= 20250701)]
    f = lambda G: {int(V[i]): put(np.round(G[i], 5)) for i in ks}
    card(f"arm {arm}, {sel}", f(g), f(N[arm]), {int(V[i]): pp[at[int(V[i])]] for i in ks}, {int(V[i]): put(UR[int(V[i])]) for i in ks}, {int(V[i]): fw[ft[int(V[i])]] for i in ks}, out)
    return out


def more():
    from concurrent.futures import ProcessPoolExecutor
    V, g, N, B, c, (M, T, Y, hit) = candidates()
    out = [f"{len(V)} days October-April; b per season left out: " + ", ".join(f"{s}: {b:.2f}" for s, b in B.items()) + f"; arm U raises every box by {c:.2f}"]
    for a, x in N.items():
        ch = lambda t: (int(((x >= t - 1e-6) & (g < t - 1e-6)).sum()), int(((x < t - 1e-6) & (g >= t - 1e-6)).sum()))
        out.append(f"arm {a}: Marginal+ boxes added / removed {ch(.05)}, Slight+ {ch(.15)}")
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, [(a, s) for a in ("Y", "Z", "U") for s in ("all days", "our own maps")]):
            out += r
    print("\n".join(out))
    (C.OUTPUT / "s296b.txt").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    more() if "more" in sys.argv else main()
