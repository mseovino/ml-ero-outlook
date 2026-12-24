"""Section 258: inside one finished Moderate area, can the boxes that verify be told from those that do not? (VALIDATION.md 258). Research only.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s258_stretch inputs   -> data/processed/s258/inputs/<init>.npz (fall runs without stored rain inputs)
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s258_stretch          -> output/s258.txt, data/processed/s258/boxes.npz"""
import datetime as dt
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata

from ero import config as C, grid

D = C.PROCESSED / "s258"
L = grid.land_mask()
OUT = (20261015, *range(20261218, 20261232))                     # provisional truth
cool = lambda v: v // 100 % 100 not in (6, 7, 8, 9)
lgt = lambda p: np.log(np.clip(p, .005, .99) / (1 - np.clip(p, .005, .99)))
day = lambda v, k=0: dt.datetime.strptime(str(v), "%Y%m%d") + dt.timedelta(k)
BASE, POS, AGR = ["fin", "raw"], ["edge", "size", "centre"], ["mrank", "lrank", "mratio"]
ARMS = {"P": BASE + POS, "A": BASE + AGR, "PA": BASE + POS + AGR}
MODELS = ("aifs", "aigefs", "gefs", "hrrr")
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


def inputs():
    """Rain inputs (as build_v20_inputs) for fall runs that have none stored: AIFS and HRRR from disk, no AIGEFS."""
    from concurrent.futures import ThreadPoolExecutor
    from scripts import build_v20_inputs as B
    t, J = day(20261011), []
    while t <= day(20261217):
        if not any((C.PROCESSED / p / f"{t:%Y%m%d}.npz").exists() for p in ("v20_inputs_live_2run", "v20_inputs_2run")):
            J.append(t)
        t += dt.timedelta(1)

    def go(t):
        B.one(t, out_dir=D / "inputs", hrrr_dir=C.PROCESSED / "hrrr_s212", v14_dir=D / "none", v2a_dir=D / "none")
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(go, J))
    print(len(J), "runs built")


def ratios(v, d):
    """{model: peak rain / flash flood guidance} of the run behind this map; missing models are absent."""
    s, o = f"{day(v, 1 - d):%Y%m%d}", {}
    f = next((p for q in ("v20_inputs_2run", "v20_inputs_live_2run", "s258/inputs") if (p := C.PROCESSED / q / f"{s}.npz").exists()), None)
    if f is None:
        return o
    with np.load(f) as z:
        g = lambda n: z[f"{d}_{n}"].astype(float) if f"{d}_{n}" in z.files else None
        o = {"aifs": g("r_aifs_pk6"), "aigefs": g("r_ag_pk6"), "hrrr": g("r_hrrr_pk3") if d == 1 else None}
        ffg = g("ffg6")
    e = next((p for q in ("sev5_inputs", "s251d/sev5") if (p := C.PROCESSED / q / f"{s}.npz").exists()), None)
    if e is not None and ffg is not None:
        with np.load(e) as z:
            if f"{d}_g5_mean24_in" in z.files:
                o["gefs"] = z[f"{d}_g5_mean24_in"].astype(float) * 25.4 / ffg
    return {k: x for k, x in o.items() if x is not None and np.isfinite(x[L]).any()}


def refs(v, d):
    """REFS odds of rain above guidance from the 00Z run (Days 1-2), or None."""
    from scripts import refs_last as R
    k = {1: "d1", 2: "o2"}.get(d)
    f = C.PROCESSED / "refs" / f"refs_{day(v, 1 - d):%Y%m%d}00.npz"
    return R.refs_signal(f, *R.HOURS[k]) if k and f.exists() else None


def maps():
    from scripts.s254_ne_footprint import live_maps
    M, S = {}, np.load(C.PROCESSED / "s251" / "stages.npz")
    from scripts import s251_west_coast as W
    G = {**W._bases(), **W._falls()[0]}
    for (v, d), (_, f) in live_maps().items():
        if d <= 3 and cool(v):
            M[v, d] = (np.nan_to_num(G[v, d][0]).astype(float), f)
    for k in S.files:
        n, v, d = k.split("_")
        if n == "fin" and int(d) <= 3 and not cool(int(v)):
            M[int(v), int(d)] = (np.nan_to_num(S[f"raw_{v}_{d}"]).astype(float), np.nan_to_num(S[k]).astype(float))
    return {k: M[k] for k in sorted(M)}


def build():
    from scripts.s225_scorecard import REG
    from scripts.s253_ne_moderates import full_truth
    M, P, west = maps(), full_truth(), np.load(C.PROCESSED / "s251d" / "area.npy") > 0
    say(f"{len(M)} maps Days 1-3, valid {min(M)[0]} - {max(M)[0]}")
    R, aid, rows, nomod = list(REG), 0, [], {m: 0 for m in MODELS}
    for (v, d), (raw, f) in M.items():
        if v not in P or v in OUT:
            continue
        ok = L & ~(west & cool(v))
        lab, n = ndi.label((f >= .40 - 1e-6) & ok, np.ones((3, 3)))
        big = [j for j in range(1, n + 1) if (lab == j).sum() >= 10]
        if not big:
            continue
        right, rt, rf = ndi.maximum_filter(P[v] >= 3, 3), ratios(v, d), refs(v, d)
        for j in big:
            m = lab == j
            y, x = np.nonzero(m)
            N = len(y)
            ed = ndi.distance_transform_edt(~(L & ~m))[m]        # to the nearest land box outside the area
            Q = np.full((len(MODELS), N), np.nan)
            for q, k in enumerate(MODELS):
                if k in rt and np.isfinite(rt[k][m]).mean() >= .5:
                    w = rt[k][m]
                    Q[q] = np.where(np.isfinite(w), w, np.nanmedian(w))
                else:
                    nomod[k] += 1
            hv = np.isfinite(Q).all(1)
            if not hv.any():
                continue
            rk = np.stack([(rankdata(w) - .5) / N for w in Q[hv]])
            lr = np.log(np.clip(Q[hv], .02, 5)).mean(0)
            w = np.exp(lr)
            cy, cx = (w * y).sum() / w.sum(), (w * x).sum() / w.sum()
            ce = np.hypot(y - cy, (x - cx) * np.cos(np.radians(50 - .5 * cy))) / np.sqrt(N / np.pi)
            reg = max(range(len(R)), key=lambda r: (REG[R[r]] & m).sum())
            one = {k: ((rankdata(Q[q]) - .5) / N if hv[q] else np.full(N, np.nan)) for q, k in enumerate(MODELS)}
            rr = rf[m] if rf is not None else np.full(N, np.nan)
            rows.append(np.column_stack([np.full(N, v), np.full(N, d), np.full(N, aid), np.full(N, reg), y * 119 + x, right[m], P[v][m] >= 3,
                                         lgt(f[m]), lgt(raw[m]), ed, np.full(N, np.log(N)), ce, rk.mean(0), rk.min(0), lr, *one.values(), rr]))
            aid += 1
    X = np.concatenate(rows)
    c = ["v", "d", "area", "reg", "i", "right", "inbox", *BASE, *POS, *AGR, *(f"r_{k}" for k in MODELS), "refs"]
    T = {k: X[:, j] for j, k in enumerate(c)}
    od = np.array([day(int(v)).toordinal() for v in T["v"]])
    st, s = np.zeros(len(od), int), 0
    for r in np.unique(T["reg"]):
        u = np.unique(od[T["reg"] == r])
        for e in np.split(u, np.flatnonzero(np.diff(u) > 1) + 1):
            st[(T["reg"] == r) & np.isin(od, e)] = s
            s += 1
    T["storm"], T["od"] = st, od
    np.savez_compressed(D / "boxes.npz", **T)
    say(f"{aid} areas, {len(od)} boxes, {s} storms; right boxes {T['right'].mean():.0%}; areas without a model: {nomod}")
    return T, R


def within(s, T, mixed):
    """{area: share of right / wrong pairs in the right order}."""
    o = {}
    for a, k in mixed.items():
        y, w = T["right"][k] > 0, s[k]
        g = np.isfinite(w)
        if g.all():
            r = rankdata(w)
            n = y.sum()
            o[a] = (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    return o


def storms(o, T, mixed):
    """{storm: mean over its areas}."""
    q = {}
    for a, x in o.items():
        q.setdefault(int(T["storm"][mixed[a][0]]), []).append(x)
    return {s: float(np.mean(x)) for s, x in q.items()}


def oof(T, cols):
    from sklearn.linear_model import LogisticRegression
    X, y, st, od = np.column_stack([T[c] for c in cols]), T["right"] > 0, T["storm"], T["od"]
    n = np.bincount(st)
    w, p = 1 / n[st], np.full(len(y), np.nan)
    w = w / w.mean()
    for s in np.unique(st):
        k = st == s
        tr = (st != s) & ((od < od[k].min() - 3) | (od > od[k].max() + 3))
        m, sd = np.average(X[tr], 0, w[tr]), X[tr].std(0) + 1e-9
        p[k] = LogisticRegression(C=1.0, max_iter=500).fit((X[tr] - m) / sd, y[tr], w[tr]).predict_proba((X[k] - m) / sd)[:, 1]
    return p


def main():
    from scripts.s225_scorecard import REG
    T, R = build()
    mixed = {}
    for a in np.unique(T["area"]):
        k = np.flatnonzero(T["area"] == a)
        n = T["right"][k].sum()
        if n >= 3 and len(k) - n >= 3:
            mixed[int(a)] = k
    kind = [T["right"][T["area"] == a] for a in np.unique(T["area"])]
    say(f"areas: all right {sum(x.all() for x in kind)}, none right {sum(not x.any() for x in kind)}, mixed (3 and 3) {len(mixed)}, other {sum(x.any() and not x.all() for x in kind) - len(mixed)}")
    S0 = storms(within(oof(T, BASE), T, mixed), T, mixed)
    ks = sorted(S0)
    fst = {s: T["v"][T["storm"] == s].min() for s in ks}
    c = np.array([cool(int(fst[s])) for s in ks])
    say(f"storms with a mixed area: {len(ks)} (June-September {(~c).sum()}, October-May {c.sum()}); by region { {R[r]: sum(1 for s in ks if T['reg'][T['storm'] == s][0] == r) for r in range(len(R))} }")
    b = np.array([S0[s] for s in ks])
    say(f"\nStep 1. Right box above wrong box in the same area, mean over storms: baseline {b.mean():.3f}")
    j = np.random.default_rng(0).integers(0, len(ks), (10000, len(ks)))
    res, sc = {}, {"base": b}
    for n, cols in ARMS.items():
        S = storms(within(oof(T, cols), T, mixed), T, mixed)
        x = np.array([S[s] for s in ks])
        g = x - b
        B = g[j].mean(1)
        ok = [g.mean() >= .05 and (B > 0).mean() >= .95, (g > 1e-9).sum() * 2 >= 3 * (g < -1e-9).sum(), g[~c].mean() > 0 and g[c].mean() > 0]
        res[n], sc[n] = (g.mean(), all(ok)), x
        say(f"  {n:2s} {x.mean():.3f}, gain {g.mean():+.3f} (95% {np.quantile(B, .025):+.3f} to {np.quantile(B, .975):+.3f}, P(higher) {(B > 0).mean():.0%}); storms better / worse {(g > 1e-9).sum()} / {(g < -1e-9).sum()}; "
            f"June-September {g[~c].mean():+.3f}, October-May {g[c].mean():+.3f} -> {['fail', 'ok'][int(ok[0])]}, {['fail', 'ok'][int(ok[1])]}, {['fail', 'ok'][int(ok[2])]}")
    dec = len(ks) >= 20 and min(c.sum(), (~c).sum()) >= 8
    say(f"  decidable: {dec}; passing: {[n for n in res if res[n][1]] or 'none'}")
    say("\nBy storm (first day, region, right boxes / boxes in all its areas): baseline, " + ", ".join(ARMS))
    for q, s in enumerate(ks):
        k = T["storm"] == s
        say(f"  {int(fst[s])} {R[int(T['reg'][k][0])]:6s} {int(T['right'][k].sum()):4d} / {k.sum():4d}: " + " ".join(f"{sc[n][q]:.2f}" for n in sc))
    say("\nShown only: each signal alone, mean over storms (its own sign)")
    for n in BASE + POS + AGR + [f"r_{k}" for k in MODELS] + ["refs"]:
        if n == "size":
            continue
        S = storms(within(T[n], T, mixed), T, mixed)
        x = np.array(list(S.values()))
        w = [cool(int(fst[s])) for s in S]
        ne = [S[s] for s in S if R[int(T["reg"][T["storm"] == s][0])] == "NE"]
        z = lambda a: f"{np.mean(a):.2f}" if len(a) else "-"
        say(f"  {n:7s} {z(x)} ({len(x)} storms) June-September {z(x[~np.array(w, bool)])} October-May {z(x[np.array(w, bool)])} Northeast {z(ne)} ({len(ne)})")
    (C.OUTPUT / "s258.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    inputs() if sys.argv[1:] == ["inputs"] else main()
