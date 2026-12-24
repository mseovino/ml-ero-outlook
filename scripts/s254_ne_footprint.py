"""Section 254: Northeast cool-season footprint of Marginals and Slights, Days 1-5 (VALIDATION.md 254). Research only.
Inputs data/processed/s254/{area,table,table_fall}.npz (S251_DIR=s254, s251_west_coast table / falltable); maps through S251_DIR=s251d.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s254_ne_footprint   -> output/s254.txt, data/processed/s254/maps.npz"""
import json

import numpy as np

from ero import config as C, grid

D4 = C.PROCESSED / "s254"
PART = {1: "Mid-Atlantic to New York", 2: "New England"}
STORMS = (20260316, 20261126, 20261214, 20260331, 20260524)
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


def live_maps():
    """{(v, d): (calibrated, finished)}: the live chain with the East step (187 / 189b) on Days 3-5. The 189b CAPE test is taken as failed everywhere
    in the Northeast (no Moderate there on Day 3); this does not touch the Slight or Marginal areas."""
    from scripts import east_cool as EC, impact_overlay as IO, s251_west_coast as W
    model = json.loads(IO.MODEL.read_text())
    ne = np.array(model["cell_region"], object).reshape(53, 119).astype(str) == "NE"
    M = {}
    for (v, d), g in {**W._bases(), **W._falls()[0]}.items():
        c, f = np.nan_to_num(g[1]).astype(float), np.nan_to_num(g[2]).astype(float)
        if d >= 3:
            r = EC.apply(f, c, d, v, model)
            f = f if r is None else np.nan_to_num(r[0])
            if d == 3 and v // 100 % 100 in EC.COOL:
                f = np.where(ne & (f >= .40) & (f < .70), .39, f)
        M[int(v), d] = (c, f)
    return M


def fit(d, P):
    """Rows of lead d and the long-record log-odds of PP Marginal+ (1) and Slight+ (2), per part, with and without recent rain averaged."""
    from scripts import s251_west_coast as W
    z, f, a = np.load(D4 / "table.npz"), np.load(D4 / "table_fall.npz"), np.load(D4 / "area.npy").ravel()
    k, m = z[f"{d}_v"] <= 20260531, f[f"{d}_v"] >= 20261001
    v, i, X = (np.concatenate([z[f"{d}_{n}"][k], f[f"{d}_{n}"][m]]) for n in ("v", "i", "X"))
    ok = np.isin(v, list(P))
    v, i, X = v[ok], i[ok], X[ok]
    u, j = np.unique(v, return_inverse=True)
    c = np.stack([P[int(x)] for x in u]).reshape(len(u), -1)[j, i]
    ar, tr, La = a[i], v < 20250601, {}
    dry = [n for n in W.INGR if not n.startswith("wet")]
    for l in (1, 2):
        La[l] = np.zeros(len(v))
        for cols in (W.RAIN + W.INGR, W.RAIN + dry):
            Z = W.design(X, ar, cols, False)
            for p in PART:
                q = ar == p
                La[l][q] += W.Logit().fit(Z[q & tr], c[q & tr] >= l).lin(Z[q]) / 2
    te = (v >= 20211001) & tr
    return dict(v=v, i=i, a=ar, c=c, La=La, X=X), te


def redraw(p, sl, mg):
    """Slight where sl, Marginal where mg; Moderates stay and stay inside a Slight."""
    mod = p >= .40 - 1e-6
    sl = sl | mod
    w = np.where(sl, np.where(mod, p, np.clip(p, .15, .39)), np.minimum(p, .149))
    return np.where(mg | sl, np.maximum(w, .05), np.minimum(w, .049))


def candidates(T, maps, d):
    """{name: {(v, d): map}} for E (half ours, half long record, bar from last winter's PP area) and R (long record alone, bar from its own PP area)."""
    from scripts.s251_west_coast import lgt
    v, i, a, c = T["v"], T["i"], T["a"], T["c"]
    cal = np.full(len(v), np.nan)
    for x in np.unique(v[v >= 20251001]):
        if (int(x), d) in maps:
            r = np.flatnonzero(v == x)
            cal[r] = lgt(maps[int(x), d][0].ravel()[i[r]])
    win, mon, tr, par = (v >= 20251001) & (v <= 20260531) & np.isfinite(cal), v // 100, v < 20250601, {}
    top = lambda s, n: np.sort(s)[::-1][min(n, len(s)) - 1] if n else np.inf
    M = {"E": {}, "R": {}}
    for (x, dd), (_, f) in maps.items():
        if dd != d or x // 100 % 100 in (6, 7, 8, 9):
            continue
        mm, r = (x // 100 if x <= 20260531 else 0), np.flatnonzero(v == x)
        for n in M:
            q = f.copy().ravel()
            for p in PART:
                z = r[a[r] == p]
                if not len(z):
                    continue
                hit = {}
                for l in (1, 2):
                    if n == "R":
                        if ("R", p, l) not in par:
                            b = tr & (a == p)
                            par["R", p, l] = top(T["La"][l][b], int((c[b] >= l).sum()))
                        hit[l] = T["La"][l][z] >= par["R", p, l]
                        continue
                    if (mm, p, l) not in par:
                        b = win & (a == p) & (mon != mm)
                        st = [(np.mean(w[b]), np.std(w[b]) + 1e-6) for w in (cal, T["La"][l])]
                        g = lambda j, st=st, l=l: ((cal[j] - st[0][0]) / st[0][1] + (T["La"][l][j] - st[1][0]) / st[1][1]) / 2
                        par[mm, p, l] = (g, top(g(np.flatnonzero(b)), int((c[b] >= l).sum())))
                    g, bar = par[mm, p, l]
                    hit[l] = g(z) >= bar
                q[i[z]] = redraw(q[i[z]], hit[2], hit[1])
            M[n][x, d] = q.reshape(f.shape)
    return M


def main():
    from scripts import s225_scorecard as S
    from scripts.s200_score import truth
    from scripts.s251_west_coast import auc
    from scripts.s253_ne_moderates import full_truth
    P, maps = full_truth(), live_maps()
    a = np.load(D4 / "area.npy")
    NE, cand = a > 0, {"live": {k: g[1] for k, g in maps.items() if k[0] // 100 % 100 not in (6, 7, 8, 9)}, "E": {}, "R": {}}
    say("Long record: skill on 2021-10 to 2025-05 is in sample; shown only as area under the curve of the value used")
    for d in range(1, 6):
        T, te = fit(d, P)
        say(f"  Day {d}: rows {len(T['v'])}, training PP Slight boxes {int((T['c'][T['v'] < 20250601] >= 2).sum())} | since 10/2025: " + ", ".join(
            f"{nm} {auc(T['La'][l][T['v'] >= 20251001], T['c'][T['v'] >= 20251001] >= l):.3f}" for l, nm in ((1, "Marginal+"), (2, "Slight+"))))
        for n, m in candidates(T, maps, d).items():
            cand[n].update(m)
    ks0 = sorted(k for k in cand["live"] if k in cand["E"] and k in cand["R"] and k[0] in P)
    np.savez_compressed(D4 / "maps.npz", **{f"{n}_{v}_{d}": cand[n][v, d].astype(np.float32) for n in cand for v, d in ks0})
    _, UR, FW = truth()
    sz = lambda x: np.log2(x + 10)
    for lab, lo, hi in (("Oct 2025 - May 2026", 20251001, 20260531), ("fall 2026 (partly provisional PP)", 20261001, 20261220)):
        for grp in ((1, 2, 3), (4, 5)):
            ks = [k for k in ks0 if lo <= k[0] <= hi and k[1] in grp]
            say(f"\n{lab}, Days {grp[0]}-{grp[-1]}: {len(ks)} maps, days with a PP Slight in the Northeast {len({k[0] for k in ks if ((P[k[0]] >= 2) & NE).any()})}")
            for l, th, nm in ((1, .05, "Marginal+"), (2, .15, "Slight+  ")):
                o = []
                for n in cand:
                    t = np.sum([S.tri((cand[n][k] >= th - 1e-6) & NE, (P[k[0]] >= l) & NE) for k in ks], 0)
                    e = [abs(sz(x) - sz(y)) for k in ks for x, y in [(((cand[n][k] >= th - 1e-6) & NE).sum(), ((P[k[0]] >= l) & NE).sum())]
                         if max([((cand["live"][k] >= th - 1e-6) & NE).sum(), y]) >= 20]
                    o.append(f"{n}: drawn {t[1]} (PP {t[2]}, ratio {t[1] / max(t[2], 1):.2f}), right {t[0]}, CSI {S.csi(t.astype(float)):.3f}, size error {np.mean(e) if e else 0:.2f}")
                say(f"  {nm} " + " | ".join(o))
    say("\nStorm days: Slight boxes drawn / right (in or next to a PP Slight), Days 5 4 3 2 1")
    from scipy import ndimage as ndi
    for v in STORMS:
        q = ndi.maximum_filter(P[v] >= 2, 3)
        say(f"  {v} PP Marginal {int(((P[v] >= 1) & NE).sum())} Slight {int(((P[v] >= 2) & NE).sum())} | " + " | ".join(
            f"{n}: " + " ".join(f"{int(((g >= .15 - 1e-6) & NE).sum())}/{int(((g >= .15 - 1e-6) & NE & q).sum())}" if g is not None else "-" for g in (cand[n].get((v, d)) for d in (5, 4, 3, 2, 1))) for n in cand))
    say("\nFixed scorecard, whole country")
    for lab, lo, hi in (("winter", 20251001, 20260531), ("fall", 20261001, 20261220)):
        for grp in ((1, 2, 3), (4, 5)):
            for n in ("E", "R"):
                ks = [k for k in ks0 if lo <= k[0] <= hi and k[1] in grp]
                r = []
                S.card(f"{n} {lab} Days {grp[0]}-{grp[-1]}", {k: cand["live"][k] for k in ks}, {k: cand[n][k] for k in ks}, P, UR, FW, r)
                for x in r:
                    say("  " + x)
    (C.OUTPUT / "s254.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
