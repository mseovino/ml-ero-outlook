"""Section 310b: the HRRR score of 310 on finished Day 1 maps, same number of areas (VALIDATION.md 310b, plan committed first).
    V2A_TAG=2run python -m scripts.s310_maps          -> output/s310b.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s307_coverage as S
from scripts.s306_storms import L, N8, REG, yr
from scripts.s309_between import big
from scripts.s309_levels import cut, ix, lgt
from scripts.s310_hrrr import fold, hrrr


def scores(P):
    """(days, H score per day and East box), each winter from the others; -99 where neither the GEFS nor the HRRR has rain."""
    r, b = np.load(S.D / "rows_1.npz"), np.load(S.D / "boxes_1.npz")
    T, ri, Z, bp = cut(r["v"]), r["i"], r["Z"], b["p"]
    days = [t for t in P if 20211001 <= t <= 20261217 and t % 10000 // 100 not in (6, 7, 8, 9)]
    with ProcessPoolExecutor(5) as ex:
        HR = {t: f for t, f in ex.map(hrrr, days, chunksize=20) if f is not None}
    days = [t for t in days if t in HR]
    pos = np.full(L.size, -1)
    pos[ix] = np.arange(len(ix))
    st, la, lo = S.static().reshape(4, -1)[:, ix].T, grid.LAT2D.ravel()[ix], grid.LON2D.ravel()[ix]
    X, y, day, box = [], [], [], []
    for n, t in enumerate(days):
        base, zz = np.full((len(ix), 2), -7.), np.full((len(ix), Z.shape[1]), np.nan, np.float32)
        if t in T:
            a, c = T[t]
            q = pos[ri[a:c]]
            base[q], zz[q] = lgt(bp[:, a:c].T.astype(float)), Z[a:c]
        k = np.flatnonzero((base[:, 0] > -7) | (np.maximum(HR[t][1], HR[t][13]) >= 1))
        mo = 2 * np.pi * (t // 100 % 100) / 12
        X.append(np.column_stack([base[k], zz[k], st[k], la[k], lo[k], np.full(len(k), np.sin(mo)), np.full(len(k), np.cos(mo)), HR[t][:, k].T]).astype(np.float32))
        y.append(P[t][k]); day.append(np.full(len(k), n)); box.append(k)
    X, y, day, box = (np.concatenate(a) for a in (X, y, day, box))
    s, M = np.array([yr(t) for t in days])[day], np.full((len(days), len(ix)), -99.)
    with ProcessPoolExecutor(4) as ex:
        for k, v in ex.map(fold, [(X, y, s, t) for t in np.unique(s)]):
            M[day[k], box[k]] = v
    return days, M


def main():
    from scripts.s253_ne_moderates import full_truth
    from scripts.s279_east_options import samples
    from scripts.s303_score import load, put as put3
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s310b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P = {t: ((g >= 3) & REG).ravel()[ix] for t, g in full_truth().items()}
    if (S.D / "s310b.npz").exists():                          # delete the file to rebuild the scores
        z = np.load(S.D / "s310b.npz")
        days, M = z["days"].tolist(), z["M"].astype(float)
    else:
        days, M = scores(P)
    at = {t: j for j, t in enumerate(days)}
    if not (S.D / "s310b.npz").exists():
        np.savez_compressed(S.D / "s310b.npz", days=np.array(days), M=M.astype(np.float32))
    def put(m):
        g = np.zeros(L.size, bool)
        g[ix] = m
        return g.reshape(L.shape)
    K, own = [], []
    for n, f in samples(1).items():
        if n != "copy2":
            for v, g in f:
                if v in at:
                    K.append((n, v)); own.append(np.nan_to_num(np.asarray(g, float)).ravel()[ix])
    own, H = np.stack(own), np.stack([M[at[v]] for _, v in K])
    sm, vd, tr = np.array([n for n, _ in K]), np.array([v for _, v in K]), np.stack([P[v] for _, v in K])
    a = H > -90
    lo = lgt(own)
    u = a & (own >= .05)
    B = np.where(a, (H - H[u].mean()) / H[u].std() + (lo - lo[u].mean()) / lo[u].std(), -99)
    PA, PD = [big(put(t)) for t in tr], [ndi.binary_dilation(put(t), N8) for t in tr]
    def grade(m, js):
        R = []
        for j in js:
            g = put(m[j])
            q = big(g)
            w = np.any(q, 0) if q else np.zeros_like(g)
            d = ndi.binary_dilation(w, N8) if q else w
            R.append([len(q), sum((z & PD[j]).any() for z in q), w.sum(), (w & put(tr[j])).sum(), len(PA[j]), sum((z & d).any() for z in PA[j])])
        return np.array(R, float)
    def same(x, js, goal):
        e = x[js]
        lo_, hi = np.quantile(e[e > -90], .80), e.max() + 1
        for _ in range(14):
            l = (lo_ + hi) / 2
            n = sum(len(big(put(x[j] >= l))) for j in js)
            lo_, hi = (l, hi) if n > goal else (lo_, l)
        return l
    N = own >= .40 - 1e-6
    D = {"N finished map": N, "H HRRR score": np.zeros_like(N), "B both": np.zeros_like(N)}
    for n in ("fresh", "copy", "ours"):
        js = np.flatnonzero(sm == n)
        goal = grade(N, js)[:, 0].sum()
        for k, x in (("H HRRR score", H), ("B both", B)):
            D[k][js] = x[js] >= same(x, js, goal)
    txt = lambda r: f"{r[0]:.0f} areas, {r[1]:.0f} right ({r[1] / max(r[0], 1):.0%}); boxes {r[2]:.0f}, {r[3] / max(r[2], 1):.0%} right; caught {r[5]:.0f} of {r[4]:.0f} ({r[5] / max(r[4], 1):.0%})"
    for nm, js in (("fresh 2021-24", np.flatnonzero(sm == "fresh")), ("copy 2024-25", np.flatnonzero(sm == "copy")), ("OLDER MAPS TOGETHER", np.flatnonzero(sm != "ours")), ("OUR OWN MAPS", np.flatnonzero(sm == "ours")), ("  2025-26", np.flatnonzero((sm == "ours") & (vd < 20260901))), ("  fall 2026", np.flatnonzero((sm == "ours") & (vd > 20260901)))):
        say(f"\n{nm}: {len(js)} days")
        for k, m in D.items():
            say(f"    {k:15s} {txt(grade(m, js).sum(0))}")
    js = np.flatnonzero(sm != "ours")
    wk = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() // 7 for v in vd[js]])
    w, inv = np.unique(wk, return_inverse=True)
    W = np.random.default_rng(0).integers(0, len(w), (4000, len(w)))
    G = {k: grade(m, js) for k, m in D.items()}
    c = lambda k: np.bincount(inv, G[k][:, 5])[W].sum(1)
    say("\nolder maps, more PP areas caught than the finished map in resampled weeks: " + ", ".join(f"{k} {np.mean(c(k) > c('N finished map')):.0%}" for k in list(D)[1:]))
    # looked at afterwards (exploratory): the number the forecaster wants, halfway between WPC and PP (75% of PP) and WPC's (50%)
    for f in (.5, .75):
        for nm, z in (("older maps", ("fresh", "copy")), ("our own maps", ("ours",))):
            say(f"\nafterwards, {f:.0%} of PP's number, {nm}")
            for k, x in (("N finished map", own), ("H HRRR score", H), ("B both", B)):
                m, l_ = np.zeros_like(N), []
                for n in z:
                    q = np.flatnonzero(sm == n)
                    l_.append(same(x, q, f * sum(len(PA[j]) for j in q)))
                    m[q] = x[q] >= l_[-1]
                q = np.flatnonzero(np.isin(sm, z))
                say(f"    {k:15s} {txt(grade(m, q).sum(0))}" + (f"; lines {', '.join(f'{v:.0%}' for v in l_)}" if x is own else ""))
    R3 = load()[1]
    js = [j for j in np.flatnonzero((sm == "ours") & (vd > 20260930)) if (int(vd[j]), 1) in R3]
    D["301b"] = np.zeros_like(N)
    for j in js:
        D["301b"][j] = (np.nan_to_num(put3(R3[int(vd[j]), 1])) >= .40 - 1e-6).ravel()[ix]
    say(f"\nfall 2026, the {len(js)} days with 301b")
    for k, m in D.items():
        say(f"    {k:15s} {txt(grade(m, js).sum(0))}")
    say("\nour own maps by day, boxes (right), any with 10 or more or a PP area")
    for j in np.flatnonzero(sm == "ours"):
        if PA[j] or max(m[j].sum() for m in D.values()) >= 10:
            say(f"    {vd[j]} PP {tr[j].sum():3d}: " + "  ".join(f"{k.split()[0]} {m[j].sum()} ({(m[j] & tr[j]).sum()})" for k, m in D.items()))


if __name__ == "__main__":
    main()
