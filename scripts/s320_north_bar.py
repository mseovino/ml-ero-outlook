"""Section 320: a higher Moderate bar in northern California (areas 2 and 3 of 251), Days 2-3, October-May (VALIDATION.md 320, plan first).
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s320_north_bar own | copy DAY | score | trim | build | parity        -> data/processed/s320, output/s320.txt, output/s320b.txt"""
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s294_west_check as W4, west_area as WA

D, E, DEL = C.PROCESSED / "s320", 1e-6, np.round(np.arange(0, 1.51, .05), 2)
L, NORTH = W4.L, (2, 3)
real = WA.moderates


def record(store):
    """Stand-in for west_area.moderates: the live map goes on, the maps for every delta are kept (Days 2-3)."""
    def f(g, S, area, d, model, aifs):
        if d in (2, 3):
            n, o = np.isin(area, NORTH), []
            for x in DEL:
                T = S.copy()
                T[2][n] -= x
                o.append(np.nan_to_num(WA.small_north(real(g, T, area, d, model, aifs), area, d)[0])[n])
            store.append((d, np.stack(o).astype(np.float32)))
        return real(g, S, area, d, model, aifs)
    return f


def own():
    D.mkdir(exist_ok=True)
    out, step = {}, WA.step

    def wrap(s, sh, cal, raw, val, *a, **k):
        st = []
        WA.moderates = record(st)
        r = step(s, sh, cal, raw, val, *a, **k)
        out.update({f"{val[d]}_{d}": x for d, x in st})
        return r
    WA.step, W4.WA.step, save = wrap, wrap, np.savez_compressed
    np.savez_compressed = lambda *a, **k: None                       # the file of 294 is not written again
    try:
        W4.maps()
    finally:
        np.savez_compressed = save
    np.savez_compressed(D / "own.npz", **out)
    print("saved", len(out))


def copy(d):
    D.mkdir(exist_ok=True)
    st, save, keep = [], np.savez_compressed, {}
    WA.moderates = record(st)
    np.savez_compressed = lambda p, **k: keep.update(k)
    try:
        W4.copy(d)
    finally:
        np.savez_compressed = save
    assert len(st) == len(keep)
    np.savez_compressed(D / f"copy_{d}.npz", **{k: x for k, (_, x) in zip(keep, st)})
    print("saved", len(st))


def score():
    from scripts.s253_ne_moderates import full_truth
    ar, P = W4.area(), full_truth()
    n = np.isin(ar, NORTH)
    w = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    wi = {(int(v), int(d)): i for i, (v, d) in enumerate(zip(w["valid"], w["day"]))}
    wc, out = w["cat"], []
    say = lambda *x: (print(*x), out.append(" ".join(str(q) for q in x)))
    z, ref = {"own": np.load(D / "own.npz"), 2: np.load(D / "copy_2.npz"), 3: np.load(D / "copy_3.npz")}, np.load(W4.D / "own.npz")
    X = []                                                           # set, valid, day, (deltas, boxes) Moderate, PP Moderate, PP near, WPC Moderate
    for k in z["own"].files:
        v, d = map(int, k.split("_"))
        X.append(("F" if v > 20260601 else "W", v, d, z["own"][k]))
        a = np.nan_to_num(WA.small_north(np.nan_to_num(ref[k]), ar, d)[0])[n] >= .4 - E
        assert (a == (z["own"][k][0] >= .4 - E)).all(), k            # delta 0 is the live rule
    for d in (2, 3):
        X += [("C", int(k), d, z[d][k]) for k in z[d].files]
    R = []
    for s, v, d, m in X:
        if v not in P:
            continue
        g = np.zeros(L.shape, int)
        g[L] = P[v] if P[v].ndim == 1 else P[v][L]
        y = g >= 3
        R.append((s, v, d, m >= .4 - E, y[n], ndi.maximum_filter(y, 3)[n], (wc[wi[v, d]] >= 3)[n] if (v, d) in wi else None, y & n))
    full = lambda b: (lambda q: (q.__setitem__(n, b), q)[1])(np.zeros(L.shape, bool))

    def tally(q, pick):
        t = dict(n=0, right=0, pp=0, wpc=0, caught=0, days=0, drawn=0)
        miss = []
        for s, v, d, m, y, near, wp, yf in q:
            b = m[pick[d]]
            t["n"] += b.sum(); t["right"] += (b & near).sum(); t["pp"] += y.sum(); t["wpc"] += 0 if wp is None else wp.sum(); t["drawn"] += b.any()
            if y.sum() >= 4:
                t["days"] += 1
                hit = bool((ndi.maximum_filter(full(b), 3) & yf).any())
                t["caught"] += hit
                miss += [] if hit else [f"{v}:{d}"]
        return t, miss

    def choose(q):
        r = {}
        for d in (2, 3):
            e = [x for x in q if x[2] == d]
            goal = (sum(x[4].sum() for x in e) + sum(x[6].sum() for x in e if x[6] is not None)) / 2
            c = [sum(x[3][i].sum() for x in e) for i in range(len(DEL))]
            r[d] = next((i for i, a in enumerate(c) if a <= goal), len(DEL) - 1)
            say(f"   Day {d}: WPC {sum(x[6].sum() for x in e if x[6] is not None)}, PP {sum(x[4].sum() for x in e)}, middle {goal:.0f}, live {c[0]} -> delta {DEL[r[d]]} with {c[r[d]]} boxes")
        return r
    live, lost, ok = {2: 0, 3: 0}, 0, []
    for name, tr, te in (("trained on C, scored on W + F", "C", "WF"), ("trained on W + F, scored on C", "WF", "C")):
        say(name)
        p = choose([x for x in R if x[0] in tr])
        for g in [te] + (list(te) if len(te) > 1 else []):
            q = [x for x in R if x[0] in g]
            a, b = tally(q, live), tally(q, p)
            f = lambda t: f"{t['n']} boxes on {t['drawn']} maps, {t['n'] / max(t['pp'], 1):.2f}x PP, right {t['right'] / max(t['n'], 1):.0%}, right minus wrong {2 * t['right'] - t['n']:+d}, PP Moderate map-days caught {t['caught']} of {t['days']}"
            say(f"   {g:3s} live: {f(a[0])}\n       new : {f(b[0])}; newly missed {sorted(set(b[1]) - set(a[1]))}")
            if g == te:
                A, B = a[0], b[0]
                lost += A["caught"] - B["caught"]
                ok.append((B["right"] / max(B["n"], 1) > A["right"] / max(A["n"], 1), 2 * B["right"] - B["n"] > 2 * A["right"] - A["n"], B["n"] <= 1.25 * B["pp"]))
    say(f"marks: (1) {[o[0] for o in ok]} (2) {[o[1] for o in ok]} (3) {lost} map-days lost, {lost <= 1} (4) {[o[2] for o in ok]}")
    say("all three sets together:")
    p = choose(R)
    for nm, q in (("live", live), ("new", p)):
        t, miss = tally(R, q)
        say(f"   {nm}: {t}; missed {miss}")
    say("days with a Moderate, live -> new boxes (right or next to right):")
    for s, v, d, m, y, near, wp, _ in R:
        if m[0].any():
            say(f"   {s} {v} Day {d}: {m[0].sum()} ({(m[0] & near).sum()}) -> {m[p[d]].sum()} ({(m[p[d]] & near).sum()}); PP {y.sum()}, WPC {0 if wp is None else wp.sum()}")
    (C.OUTPUT / "s320.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def trim():
    """320b: at most K Moderate boxes in the region, ranked by the live score, by place or by both."""
    from scripts.s253_ne_moderates import full_truth
    ar, P = W4.area(), full_truth()
    n = np.isin(ar, NORTH) & L
    pos = np.isin(ar, NORTH)[np.isin(ar, NORTH)] & L[np.isin(ar, NORTH)]

    def grid_(v):
        g = np.zeros(L.shape, int)
        g[L] = P[v] if P[v].ndim == 1 else P[v][L]
        return g >= 3
    old = [grid_(v) for v in sorted(P) if v < 20241001 and not W4.warm(v)]
    old = [y for y in old if (y & n).sum() >= 4]
    size = np.array([(y & n).sum() for y in old])
    K = int(round(np.percentile(size, 75)))
    f, m = np.mean(old, 0) * n, n.astype(float)
    place = (ndi.uniform_filter(f, 3) / np.maximum(ndi.uniform_filter(m, 3), 1e-9))[np.isin(ar, NORTH)]
    out = []
    say = lambda *x: (print(*x), out.append(" ".join(str(q) for q in x)))
    say(f"{len(old)} older days with 4 or more PP Moderate boxes in the region; boxes per day {sorted(size.tolist())}; K = {K} of {int(n.sum())}")
    nm = {"Redding": (40.6, -122.4), "Chico": (39.7, -121.8), "Sacramento": (38.6, -121.5), "Stockton": (37.95, -121.3), "Santa Rosa": (38.45, -122.7), "San Francisco": (37.8, -122.3), "San Jose": (37.3, -121.9), "Santa Cruz": (37., -122.), "Salinas": (36.7, -121.65), "Eureka": (40.8, -124.1)}
    G = np.full(L.shape, np.nan)
    G[np.isin(ar, NORTH)] = place
    say("place value: " + ", ".join(f"{k} {G[round((50 - y) * 2), round((x + 125) * 2)]:.2f}" for k, (y, x) in nm.items()))
    F = {"own": np.load(D / "own.npz"), 2: np.load(D / "copy_2.npz"), 3: np.load(D / "copy_3.npz")}
    X = [("F" if int(k[:8]) > 20260601 else "W", int(k[:8]), int(k[9:]), F["own"][k]) for k in F["own"].files] + [("C", int(k), d, F[d][k]) for d in (2, 3) for k in F[d].files]
    rk = lambda a: np.argsort(np.argsort(a)).astype(float)
    T, lines = {}, []
    for s, v, d, m in X:
        if v not in P:
            continue
        b = m >= .4 - E
        y = grid_(v)
        near, yn, live = ndi.maximum_filter(y, 3)[np.isin(ar, NORTH)], y[np.isin(ar, NORTH)] & pos, b[0]
        sc = b.sum(0) + np.clip(m[0], 0, .69)                        # number of steps of the bar a box survives, then its value
        i = np.flatnonzero(live)
        arms = {"live": live}
        for a, val in (("A score", rk(sc[i])), ("B place", rk(place[i] + 1e-6 * sc[i])), ("C both", rk(sc[i]) + rk(place[i] + 1e-6 * sc[i]))):
            k = np.zeros_like(live)
            k[i[np.argsort(-val, kind="stable")[:K]]] = True
            arms[a] = k
        big = np.zeros(L.shape, bool)
        for a, k in arms.items():
            t = T.setdefault((s, a), np.zeros(6))
            big[np.isin(ar, NORTH)] = k
            c = y[n].sum() >= 4
            t += (k.sum(), (k & near).sum(), (k & yn).sum(), yn.sum(), c, c and bool((ndi.maximum_filter(big, 3) & y & n).any()))
        e = T.setdefault((s, "random"), np.zeros(6))
        h = min(1, K / max(live.sum(), 1))
        e += (live.sum() * h, (live & near).sum() * h, (live & yn).sum() * h, yn.sum(), 0, 0)
        if live.any():
            lines.append(f"   {s} {v} Day {d}: PP {yn.sum()} | " + " | ".join(f"{a} {k.sum()} ({(k & near).sum()})" for a, k in arms.items()))
    names = ("live", "random", "A score", "B place", "C both")
    tot = {(g, a): sum(T[s, a] for s in g) for g in ("WF", "C", "WFC") for a in names}
    for g in ("WF", "C", "WFC"):
        for a in names:
            t = tot[g, a]
            say(f"{g:4s} {a:8s} {t[0]:5.0f} boxes {t[0] / t[3]:.2f}x PP | right or next to it {t[1] / t[0]:.0%} | right in the box {t[2] / t[0]:.0%} | right minus wrong {2 * t[1] - t[0]:+.0f} | threat {t[2] / (t[0] + t[3] - t[2]):.3f}" + ("" if a == "random" else f" | PP Moderate map-days caught {t[5]:.0f} of {t[4]:.0f}"))
    for a in names[2:]:
        r = lambda g, b: tot[g, b][1] / tot[g, b][0]
        q = lambda g, b: 2 * tot[g, b][1] - tot[g, b][0]
        k = [r(g, a) > r(g, "live") for g in ("WF", "C")], [q(g, a) > q(g, "live") for g in ("WF", "C")], tot["WFC", "live"][5] - tot["WFC", a][5] <= 1, [r(g, a) > r(g, "random") for g in ("WF", "C")]
        say(f"marks {a}: (1) {[bool(x) for x in k[0]]} (2) {[bool(x) for x in k[1]]} (3) {bool(k[2])} (4) {[bool(x) for x in k[3]]}")
    say("\n".join(["boxes (right or next to right) by map:"] + lines))
    (C.OUTPUT / "s320b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def build():
    """The place table of 320b (arm B) for the live step -> scripts/north_place.npz."""
    from scripts.s253_ne_moderates import full_truth
    P, n, old = full_truth(), np.isin(W4.area(), NORTH) & L, []
    for v in sorted(P):
        if v < 20241001 and not W4.warm(v):
            g = np.zeros(L.shape, int)
            g[L] = P[v] if P[v].ndim == 1 else P[v][L]
            if ((g >= 3) & n).sum() >= 4:
                old.append(g >= 3)
    f = np.mean(old, 0) * n
    place = np.where(n, ndi.uniform_filter(f, 3) / np.maximum(ndi.uniform_filter(n.astype(float), 3), 1e-9), 0)
    np.savez_compressed(C.ROOT / "scripts" / "north_place.npz", place=place, days=len(old))
    print(len(old), "days,", int(n.sum()), "boxes, highest", round(float(place.max()), 2))


def parity():
    """The live function against arm B of the test, on every map of the test: the same number of boxes, the same place values kept."""
    from scripts import final_checks as FC
    n, F, k, cut, bad, parts = np.isin(W4.area(), NORTH), [np.load(D / "own.npz"), np.load(D / "copy_2.npz"), np.load(D / "copy_3.npz")], 0, 0, 0, []
    for z in F:
        for q in z.files:
            g = np.zeros(L.shape, np.float32)
            g[n] = z[q][0]
            m, c = g >= .4 - E, FC.north_cut(g)
            kept = m & ~c
            want = np.sort(FC.PLACE[m & FC.NORTH])[::-1][:18]
            k, cut = k + 1, cut + int(c.sum())
            bad += kept[FC.NORTH].sum() != min(int(m[FC.NORTH].sum()), 18) or not np.allclose(np.sort(FC.PLACE[kept & FC.NORTH])[::-1], want) or (c & ~m).any()
            if c.any():
                lab, a = ndi.label(kept, np.ones((3, 3)))
                parts.append(np.bincount(lab.ravel())[1:].tolist())
    print(k, "maps,", cut, "boxes cut on", len(parts), "maps, wrong:", int(bad), "| sizes of the areas left:", parts)


if __name__ == "__main__":
    {"own": own, "copy": copy, "score": score, "trim": trim, "build": build, "parity": parity}[sys.argv[1]](*sys.argv[2:])
