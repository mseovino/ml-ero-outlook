"""Section 257: Days 4-5, trust the blend less where the models disagree (VALIDATION.md 257).
    V2A_TAG=2run python -m scripts.s257_d45_disagree base        -> data/processed/s257/base.npz (GEFS-only value per 188 row)
    V2A_TAG=2run python -m scripts.s257_d45_disagree fit 4 | 5   -> data/processed/s257/fit{day}.npz (leave-one-month-out values)
    V2A_TAG=2run python -m scripts.s257_d45_disagree score       -> output/s257.txt"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import warnings

import numpy as np

from ero import config as C, grid
from ero.stack import logit

warnings.filterwarnings("ignore")
D = C.PROCESSED / "s257"
SRC = C.PROCESSED / "s188_preds.npz"
ARMS = ("LIVE", "GAP", "CUT")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def base():
    """GEFS-only value on the same rows as s188_preds.npz (same table, same order; checked by valid / cell / label)."""
    from scripts import fit_v12
    from scripts.early_detect import CACHE
    D.mkdir(exist_ok=True)
    df, _ = fit_v12.load("v10")
    z, s = np.load(CACHE), np.load(SRC)
    assert len(df) == len(z["valid"]) and (df.valid.to_numpy() == z["valid"]).all() and (df.iy.to_numpy() == z["iy"]).all()
    m = np.isin(df.day, (4, 5)).nonzero()[0]
    key = lambda v, d, c: (np.asarray(v, np.int64) * 10 + np.asarray(d)) * 10000 + np.asarray(c)
    a = key(df.valid.to_numpy()[m], df.day.to_numpy()[m], df.iy.to_numpy()[m].astype(int) * grid.NX + df.ix.to_numpy()[m])
    b = key(s["v"], s["d"], s["cell"])
    o = np.argsort(a)
    i = np.searchsorted(a[o], b)
    assert (a[o][i] == b).all() and len(np.unique(a)) == len(a)
    m = m[o][i]
    np.savez_compressed(D / "base.npz", gefs=df.p_base.to_numpy()[m].astype(np.float32), gefs_raw=df.prob.to_numpy()[m].astype(np.float32))
    print("rows", len(b), "GEFS-only finite", np.isfinite(df.p_base.to_numpy()[m]).mean())


def rows(day=None):
    from scripts import s114_scorecard as S
    z, g = np.load(SRC), np.load(D / "base.npz")
    dates, T, _ = S.load_truth()
    di = {int(v): i for i, v in enumerate(dates)}
    v, d, cell = z["v"], z["d"], z["cell"]
    m = np.isin(v, [x for x in np.unique(v) if int(x) in di])
    if day:
        m &= d == day
    v, d, cell = v[m], d[m], cell[m]
    I = T["I"].reshape(len(dates), -1)
    u, inv = np.unique(v, return_inverse=True)
    y = I[np.array([di[int(x)] for x in u])[inv], cell].astype(float)
    reg = S.regions().ravel()[cell].astype(str)
    return dict(v=v, d=d, cell=cell, y=y, reg=reg, E2=logit(z["E2"][m].astype(float)), NB=logit(z["NB"][m].astype(float)),
                G=logit(g["gefs"][m].astype(float)), east=~np.isin(reg, ("Pacific", "WEST other", "")), cool=np.isin(v // 100 % 100, COOL))


def terms(r):
    e = r["east"].astype(float)
    nb, g = np.maximum(0, r["E2"] - r["NB"]), np.maximum(0, r["E2"] - r["G"])
    return {"LIVE": r["E2"][:, None], "GAP": np.column_stack([r["E2"], nb * e, nb * (1 - e), g * e, g * (1 - e)]),
            "CUT": np.where(r["east"], np.minimum(r["E2"], r["NB"] + 1), r["E2"])[:, None]}


def fit(day):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    r = rows(day)
    st = np.char.add(np.char.add(r["reg"], "|"), np.where(r["cool"], "c", "w"))
    oh = (st[:, None] == np.unique(st)[None]).astype(float)
    mon, out = r["v"] // 100, {}
    for a, x in terms(r).items():
        X, o, co = np.hstack([x, oh]), np.full(len(mon), np.nan), []
        for q in np.unique(mon):
            tr = mon != q
            f = LogisticRegression(C=1.0, max_iter=100, solver="newton-cholesky").fit(X[tr], r["y"][tr])
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(f.predict_proba(X[tr])[:, 1], r["y"][tr])
            o[~tr] = iso.predict(f.predict_proba(X[~tr])[:, 1])
            co.append(f.coef_[0, :x.shape[1]])
        out[a] = o.astype(np.float32)
        print("Day", day, a, "slopes (mean over months, min, max):", [tuple(np.round((c.mean(), c.min(), c.max()), 3)) for c in np.array(co).T], flush=True)
    np.savez_compressed(D / f"fit{day}.npz", **out)


def score():
    from scripts.s253_ne_moderates import full_truth
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)
    R = {d: rows(d) for d in (4, 5)}
    F = {d: np.load(D / f"fit{d}.npz") for d in (4, 5)}
    c = {k: np.concatenate([R[d][k] for d in (4, 5)]) for k in R[4]}
    f = {a: np.concatenate([F[d][a] for d in (4, 5)]).astype(float) for a in ARMS}
    v, y, east, cool, land = c["v"], c["y"], c["east"], c["cool"], c["reg"] != ""
    days = np.unique(v)
    ix = np.searchsorted(days, v)
    blk = [np.arange(i, min(i + 7, len(days))) for i in range(0, len(days), 7)]
    strata = {"ALL": land, "East cool": land & east & cool, "East warm": land & east & ~cool,
              "West cool": land & ~east & cool, "West warm": land & ~east & ~cool}
    log(f"valid days {len(days)} ({days[0]}..{days[-1]}), rows {len(v):,}\nBrier skill vs the impact truth, and P(better than LIVE) at seeds 0-2:")
    res, loo = {}, {}
    for n, k in strata.items():
        ref = np.bincount(ix[k], (y[k].mean() - y[k]) ** 2, len(days))
        se = {a: np.bincount(ix[k], (f[a][k] - y[k]) ** 2, len(days)) for a in ARMS}
        row = []
        for a in ARMS:
            pb = []
            for seed in range(3):
                rng = np.random.default_rng(seed)
                w = [np.concatenate([blk[i] for i in rng.integers(0, len(blk), len(blk))]) for _ in range(1000)]
                pb.append(np.mean([se[a][x].sum() < se["LIVE"][x].sum() for x in w]))
            res[n, a] = 1 - se[a].sum() / ref.sum(), pb
            g = se["LIVE"] - se[a]
            loo[n, a] = g.sum(), g.sum() - g.max(), int(days[g.argmax()])
            row.append(f"{a} {res[n, a][0]:.4f}" + ("" if a == "LIVE" else f" ({min(pb):.0%}-{max(pb):.0%})"))
        log(f"  {n:10s} " + " | ".join(row))
    P = full_truth()
    have = np.array([int(x) in P for x in days])
    pp = np.full(len(v), 255)
    for i in np.nonzero(have)[0]:
        k = ix == i
        pp[k] = P[int(days[i])].ravel()[c["cell"][k]]
    ok = pp < 255
    log(f"\nAreas against PP v5.4, East, Days 4-5 ({have.sum()} days with PP): threat score, boxes drawn / boxes in PP")
    csi = {}
    for nm, s in (("Oct-May", cool), ("Jun-Sep", ~cool)):
        for t, l in ((.05, 1), (.15, 2)):
            k = ok & land & east & s
            row = []
            for a in ARMS:
                x, o = f[a][k] >= t, pp[k] >= l
                csi[nm, t, a] = (x & o).sum() / max((x | o).sum(), 1)
                row.append(f"{a} {csi[nm, t, a]:.3f} ({x.sum()}/{o.sum()})")
            log(f"  {nm} {t:.2f}: " + " | ".join(row))
    log("\nMarks:")
    for a in ARMS[1:]:
        m1 = res["East cool", a][0] > res["East cool", "LIVE"][0] and min(res["East cool", a][1]) >= .8
        m2 = res["ALL", a][0] >= res["ALL", "LIVE"][0]
        m3 = all(max(res[n, a][1]) >= .10 for n in ("East warm", "West cool", "West warm"))
        dl = {k[:2]: csi[k[0], k[1], a] - csi[k[0], k[1], "LIVE"] for k in csi if k[2] == a}
        m4 = np.mean(list(dl.values())) >= 0 and all(x >= -.005 for k, x in dl.items() if k[1] == .15)
        g = loo["East cool", a]
        m5 = g[1] > 0
        log(f"  {a}: 1 {m1} | 2 {m2} | 3 {m3} | 4 {m4} (mean {np.mean(list(dl.values())):+.4f}) | 5 {m5} (gain {g[0]:.2f}, without {g[2]} {g[1]:.2f}) => "
            + ("PASS" if m1 and m2 and m3 and m4 and m5 else "FAIL"))
    for lab, gap in (("the blend without the GEFS", c["E2"] - c["NB"]), ("the GEFS-only model", c["E2"] - c["G"])):
        log(f"\nReported: East boxes at LIVE >= .15, by how far E2 is above {lab} (logits)")
        for nm, s in (("Oct-May", cool), ("Jun-Sep", ~cool)):
            for lo, hi in ((-9, 0), (0, .5), (.5, 1), (1, 1.5), (1.5, 9)):
                k = land & east & s & ok & (f["LIVE"] >= .15) & (gap >= lo) & (gap < hi)
                if k.any():
                    log(f"  {nm} {lo:+.1f}..{hi:+.1f}: {k.sum():5d} boxes, {len(np.unique(v[k])):3d} days | LIVE {f['LIVE'][k].mean():.2f} GAP {f['GAP'][k].mean():.2f}"
                        f" CUT {f['CUT'][k].mean():.2f} | observed impact {y[k].mean():.2f}, PP Slight+ {np.mean(pp[k] >= 2):.2f}")
    (C.OUTPUT / "s257.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv[1]
    fit(int(sys.argv[2])) if a == "fit" else {"base": base, "score": score}[a]()
