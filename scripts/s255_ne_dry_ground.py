"""Section 255: Northeast cool season, dry ground and the rain it takes to flood (VALIDATION.md 255). Research only.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s255_ne_dry_ground   -> output/s255.txt, data/processed/s254/dry_<lead>.npz"""
import datetime as dt
import os
import sys

import numpy as np

from ero import config as C

D4 = C.PROCESSED / "s254"
PAST = ("wet30", "wet3", "wet90", "rel30")


def past(v, i, d):
    """Rain of the 90 days before the run (inches) and the 30-day rain over the box's normal for the date (2007-2020 days within 15 days)."""
    from scripts.s251_west_coast import _wet
    d0, cum, okc = _wet()
    u, j = np.unique(v, return_inverse=True)
    n = np.array([(dt.datetime.strptime(str(x), "%Y%m%d").date() - d0).days - d + 1 - 2 for x in u])
    w90, w30 = np.full((len(u), cum.shape[1]), np.nan), np.full((len(u), cum.shape[1]), np.nan)
    for r, k in enumerate(n):
        if 91 < k < len(cum):
            if okc[k] - okc[k - 90] >= 75:
                w90[r] = cum[k] - cum[k - 90]
            if okc[k] - okc[k - 30] >= 25:
                w30[r] = cum[k] - cum[k - 30]
    doy = np.array([dt.datetime.strptime(str(x), "%Y%m%d").timetuple().tm_yday for x in u])
    old, nor = u < 20210101, np.full(w30.shape, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for q in np.unique(doy):
            g = np.abs(doy - q)
            nor[doy == q] = np.nanmean(w30[old & (np.minimum(g, 365 - g) <= 15)], 0)
    return w90[j, i].astype(np.float32), (w30 / np.maximum(nor, .5))[j, i].astype(np.float32)


def rows(d, P):
    from scripts import s251_west_coast as W
    z, f, a = np.load(D4 / "table.npz"), np.load(D4 / "table_fall.npz"), np.load(D4 / "area.npy").ravel()
    k, m = z[f"{d}_v"] <= 20260531, f[f"{d}_v"] >= 20261001
    v, i, X = (np.concatenate([z[f"{d}_{n}"][k], f[f"{d}_{n}"][m]]) for n in ("v", "i", "X"))
    ok = np.isin(v, list(P))
    v, i, X = v[ok], i[ok], X[ok]
    u, j = np.unique(v, return_inverse=True)
    c = np.stack([P[int(x)] for x in u]).reshape(len(u), -1)[j, i]
    w90, rel = past(v, i, d)
    return v, i, a[i], X, c, w90, rel


def designs(X, a, v, w90, rel):
    """{name: matrix}: ref, A (logit) and T, T0 (trees), with the part of the region as a column."""
    from scripts import s251_west_coast as W
    Z = np.column_stack([W.design(X, a, W.RAIN + W.INGR, False), (a == 2).astype(float)])
    col = lambda n: X[:, W.ALL.index(n)].astype(float)
    lr = np.log(np.maximum(col("nb_mean"), .02))
    lr = (lr - lr.mean()) / lr.std()
    q = [np.log1p(np.maximum(x, 0)) for x in (col("wet3"), col("wet30"), w90, rel)]
    q = [np.nan_to_num((x - np.nanmean(x)) / np.nanstd(x)) for x in q]
    mon = np.array([(x // 100 % 100 + 2) % 12 for x in v], float)
    raw = np.column_stack([X, a, mon])
    wet = [W.ALL.index(n) for n in ("wet30", "wet3")]
    return {"ref": Z, "A": np.column_stack([Z, q[2], q[3]] + [lr * x for x in q]), "T": np.column_stack([raw, w90, rel]), "T0": np.delete(raw, wet, 1)}


def fitpred(n, Z, y, tr):
    from scripts import s251_west_coast as W
    if n in ("ref", "A"):
        return 1 / (1 + np.exp(-W.Logit().fit(Z[tr], y[tr]).lin(Z)))
    import lightgbm as lgb
    mono = [1 if j < len(W.RAIN) else 0 for j in range(Z.shape[1])]
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=.03, num_leaves=15, min_child_samples=400, subsample=.7, subsample_freq=1, colsample_bytree=.6, reg_lambda=20,
                              monotone_constraints=mono, n_jobs=3, random_state=0, verbose=-1).fit(Z[tr], y[tr]).predict_proba(Z)[:, 1]


def lead(d):
    from scripts.s253_ne_moderates import full_truth
    P = full_truth()
    v, i, a, X, c, w90, rel = rows(d, P)
    Z = designs(X, a, v, w90, rel)
    sea = np.where(v // 100 % 100 >= 10, v // 10000, v // 10000 - 1)
    o = dict(v=v, i=i, a=a, c=c, w90=w90, rel=rel, rain=X[:, 0], w30=X[:, 18], w3=X[:, 19])
    tr = v < 20200101
    for l in (1, 2):
        y = c >= l
        for n in Z:
            o[f"{n}_{l}"] = fitpred(n, Z[n], y, tr).astype(np.float32)                              # 2007-2019 fit, for the confirmation years
            o[f"{n}_{l}_all"] = fitpred(n, Z[n], y, v < 20250601).astype(np.float32)                # all years to 5/2025, for our own maps
            if l == 2 and n != "T0":
                q = np.full(len(v), np.nan, np.float32)
                for b in range(4):
                    te = tr & (sea % 4 == b)
                    q[te] = fitpred(n, Z[n], y, tr & ~te)[te]
                o[f"{n}_cv"] = q
    np.savez(D4 / f"dry_{d}.npz", **o)
    return d


def score():
    from scripts.s251_west_coast import auc
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    O = {d: dict(np.load(D4 / f"dry_{d}.npz")) for d in range(1, 6)}
    for d in O:
        O[d]["d"] = np.full(len(O[d]["v"]), d)
    cat = lambda n, g: np.concatenate([O[d][n] for d in g])
    say("Choice, 2007-2019, seasons left out in 4 blocks, Slight or higher in the box, Days 1-5: Brier error x 1e4")
    g = (1, 2, 3, 4, 5)
    v, y = cat("v", g), cat("c", g) >= 2
    k = v < 20200101
    cv = {n: np.mean((cat(f"{n}_cv", g)[k] - y[k]) ** 2) * 1e4 for n in ("ref", "A", "T")}
    pick = min(("A", "T"), key=cv.get)
    say("  " + ", ".join(f"{n} {x:.2f} (AUC {auc(cat(f'{n}_cv', g)[k], y[k]):.3f})" for n, x in cv.items()) + f" -> {pick}")
    ok = []
    for grp in ((1, 2, 3), (4, 5)):
        v = cat("v", grp)
        k = (v >= 20211001) & (v < 20250601)
        v = v[k]
        days, j = np.unique(v, return_inverse=True)
        R = np.random.default_rng(0).integers(0, len(days), (3000, len(days)))
        sea = np.where(v // 100 % 100 >= 10, v // 10000, v // 10000 - 1)
        for l, nm in ((2, "Slight+"), (1, "Marginal+")):
            y = cat("c", grp)[k] >= l
            say(f"\nConfirmation 2021-10 to 2025-05, Days {grp[0]}-{grp[-1]}, {nm}: {y.sum()} boxes on {len(np.unique(v[y]))} days, {len(y)} rows")
            p0 = cat(f"ref_{l}", grp)[k]
            say(f"  ref  AUC {auc(p0, y):.3f}, Brier {np.mean((p0 - y) ** 2) * 1e4:.2f}, forecast {p0.mean():.4f} observed {y.mean():.4f}")
            for n in ("A", "T", "T0"):
                p = cat(f"{n}_{l}", grp)[k]
                e = np.bincount(j, (p0 - y) ** 2 - (p - y) ** 2, len(days))
                b0 = np.bincount(j, (p0 - y) ** 2, len(days))
                lo, hi = np.quantile(e[R].sum(1) / b0[R].sum(1), [.025, .975])
                w = [e[np.isin(days, v[sea == s])].sum() > 0 for s in np.unique(sea)]
                say(f"  {n:4s} AUC {auc(p, y):.3f}, Brier {np.mean((p - y) ** 2) * 1e4:.2f}, gain {e.sum() / b0.sum():+.1%} ({lo:+.1%} to {hi:+.1%}), better in {sum(w)} of {len(w)} winters")
                if n == pick and l == 2:
                    ok.append(auc(p, y) > auc(p0, y) and e.sum() > 0 and sum(w) >= 3 and (lo > 0 or grp[0] == 4))
    say(f"\nSTEP 1: {pick} {'PASS' if all(ok) else 'FAIL'} {ok}")
    v, r, w, y = (cat(n, (1, 2, 3)) for n in ("v", "rain", "rel", "c"))
    k = (v < 20250601) & np.isfinite(w)
    say("\nDays 1-3, 2007-2025: share of boxes with a PP Slight, by forecast rain and by the past 30 days against normal")
    for a_, b_ in ((.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 99)):
        say(f"  {a_}-{b_} in: " + ", ".join(f"{nm} {(y[q] >= 2).mean():.0%} (n {q.sum()}, {len(np.unique(v[q]))} days)" for nm, lo, hi in (("under half", 0, .5), ("half to normal", .5, 1), ("normal to 1.5x", 1, 1.5), ("over 1.5x", 1.5, 99))
                                            for q in [k & (r >= a_) & (r < b_) & (w >= lo) & (w < hi)] if q.any()))
    say("\nStorms, Day 1: mean chance of a Slight in the boxes with 1 inch or more (fit to 5/2025), ref / A / T; past 30 days against normal")
    o = O[1]
    for x in (20260316, 20261126, 20261214, 20260331, 20260524):
        q = (o["v"] == x) & (o["rain"] >= (1 if x != 20260331 else .5))
        say(f"  {x}: boxes {q.sum()}, " + " / ".join(f"{o[f'{n}_2_all'][q].mean():.0%}" for n in ("ref", "A", "T")) + f", past 30 days {np.nanmedian(o['rel'][q]):.2f} x normal, 90 days {np.nanmedian(o['w90'][q]):.1f} in")
    (C.OUTPUT / "s255.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("lead", lead(int(sys.argv[1])))
    else:
        score()
