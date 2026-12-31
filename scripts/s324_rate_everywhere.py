"""Section 324: a rain rate forecast from the ingredients for Marginals and Slights, Days 1-5 (VALIDATION.md 324, plan committed first).
    V2A_TAG=2run python -m scripts.s324_rate_everywhere pull <1-5>   -> data/processed/s324/rows_<d>.npz
    V2A_TAG=2run python -m scripts.s324_rate_everywhere fit <1-5>    -> data/processed/s324/rate_<d>.npz (map days only)
    V2A_TAG=2run python -m scripts.s324_rate_everywhere              -> output/s324.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, gefs, grid
from scripts.s268_ceiling import IX, IY, L, PR

D = PR / "s324"
day = lambda t: dt.date(t // 10000, t // 100 % 100, t % 100)
num = lambda d: int(f"{d:%Y%m%d}")
FIRST, LAST, MAPS = dt.date(2021, 9, 1), dt.date(2026, 12, 17), 20250701
quarter = lambda v: v // 10000 * 4 + (v // 100 % 100 - 1) // 3


def one(a):
    """(valid, box numbers with 0.10 in or more, rain inputs, ingredients) of one valid day and lead."""
    from scripts.build_sev_inputs import window
    t, d = a
    i = day(t) - dt.timedelta(d - 1)
    try:
        c = gefs.load_cycle(dt.datetime(i.year, i.month, i.day), ext=True)
        w = window(c["mem_apcp"][:5], [int(f) for f in c["fhrs"]], d)
        with np.load(PR / "gefs_refcst_ingr" / f"opi_{i:%Y%m%d}.npz") as z:
            F, fh = z["fields"].astype(np.float32), z["fhrs"].astype(int)
    except (FileNotFoundError, OSError, KeyError):
        return t, None
    k = (fh > 24 * d - 12) & (fh <= 24 * d + 12)
    if w is None or not k.any():
        return t, None
    w = np.asarray(w, np.float32) / 25.4
    m24, m6 = w.sum(1), w.max(1)
    R = np.stack([m24.mean(0), m24.max(0), m6.mean(0), m6.max(0), ndi.uniform_filter(m24.mean(0), 5, mode="nearest"), ndi.uniform_filter(m6.mean(0), 5, mode="nearest")])[:, IY, IX].T
    G = np.concatenate([F[:, k].mean(1), F[:, k].max(1)])[:, IY, IX].T
    q = np.flatnonzero(R[:, 0] >= .10)
    return t, (q.astype(np.int16), R[q].astype(np.float32), G[q].astype(np.float32))


def pull(d):
    D.mkdir(exist_ok=True)
    days = [num(FIRST + dt.timedelta(k)) for k in range((LAST - FIRST).days + 1)]
    v, i, R, G = [], [], [], []
    with ProcessPoolExecutor(5) as ex:
        for t, o in ex.map(one, [(t, d) for t in days], chunksize=16):
            if o is not None:
                v.append(np.full(len(o[0]), t)); i.append(o[0]); R.append(o[1]); G.append(o[2])
    np.savez(D / f"rows_{d}.npz", v=np.concatenate(v), i=np.concatenate(i), R=np.concatenate(R), G=np.concatenate(G))
    print(f"Day {d}: {len(v)} of {len(days)} days, {sum(map(len, v))} rows")


def _fit(a):
    import lightgbm as lgb
    A, y, B = a
    return lgb.train(dict(objective="regression", learning_rate=.05, num_leaves=31, min_data_in_leaf=500, lambda_l2=50, feature_fraction=.5, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=2, verbose=-1, seed=1),
                     lgb.Dataset(A, y), 200).predict(B)


def fit(d):
    z = dict(np.load(D / f"rows_{d}.npz"))
    v, i, R, G = z["v"], z["i"].astype(int), z["R"], z["G"]
    o = np.load(D / "obs6.npz")                       # s324_obs6: table 268 plus the missing days of 2026
    ov, q6 = {int(t): n for n, t in enumerate(o["v"])}, o["q6"]
    n = np.array([ov.get(int(t), -1) for t in v])
    y = np.where(n >= 0, q6[np.maximum(n, 0), i], np.nan).astype(np.float32)
    u, inv = np.unique(v, return_inverse=True)
    at = np.full((len(u), len(IY)), -1)
    at[inv, i] = np.arange(len(v))
    pos = {int(t): m for m, t in enumerate(u)}
    wk = np.array([pos.get(num(day(int(t)) - dt.timedelta(7)), -1) for t in u])[inv]
    old = np.where(wk >= 0, at[np.maximum(wk, 0), i], -1)
    S = np.where((old >= 0)[:, None], G[np.maximum(old, 0)], np.nan)
    mo = 2 * np.pi * (v // 100 % 100) / 12
    pl = np.column_stack([grid.LAT2D[IY, IX][i], grid.LON2D[IY, IX][i], np.sin(mo), np.cos(mo)]).astype(np.float32)
    X = {"G": R, "M": np.column_stack([R, G, pl]), "X": np.column_stack([R, S, pl])}
    o_ = np.array([day(int(t)).toordinal() for t in u])[inv]
    rng, te0 = np.random.default_rng(d), v >= MAPS
    jobs, keys, p = [], [], {k: np.full(len(v), np.nan, np.float32) for k in X}
    for f in np.unique(quarter(v[te0])):
        te = te0 & (quarter(v) == f)
        tr = np.flatnonzero(np.isfinite(y) & ((o_ < o_[te].min() - 10) | (o_ > o_[te].max() + 10)))
        tr = np.sort(rng.choice(tr, min(500000, len(tr)), replace=False))
        for k, A in X.items():
            jobs.append((A[tr], y[tr], A[te])); keys.append((k, te))
    with ProcessPoolExecutor(5) as ex:
        for (k, te), q in zip(keys, ex.map(_fit, jobs)):
            p[k][te] = q
    np.savez_compressed(D / f"rate_{d}.npz", v=v[te0], i=i[te0], y=y[te0], own=np.log1p(R[te0, 2] * 25.4), **{k: a[te0] for k, a in p.items()})
    k = te0 & np.isfinite(y) & (R[:, 0] >= .5)
    c = lambda a: np.corrcoef(a[k], y[k])[0, 1]
    print(f"Day {d}: map days, boxes with 0.5 in or more in the GEFS mean: correlation with the observed rate: GEFS own {c(np.log1p(R[:, 2] * 25.4)):.2f}, G {c(p['G']):.2f}, M {c(p['M']):.2f}, X {c(p['X']):.2f}", flush=True)


def main():
    import pickle
    from sklearn.linear_model import LogisticRegression
    from scripts import s303_score as S3
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s324.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P, U = full_truth(), truth()[0]
    U = {int(k): a for k, a in U.items()}
    B = pickle.load(open(S3.D / "base.pkl", "rb"))[0]
    lgt = lambda p: np.log(np.clip(p, 1e-3, .999) / (1 - np.clip(p, 1e-3, .999)))
    warm = lambda v: v // 100 % 100 in (6, 7, 8, 9)
    ARMS = ("N", "G", "M", "X", "K")
    rec = []                                          # (lead, valid, arm, line, truth, hits, drawn, observed)
    OB = np.load(D / "obs6.npz")["v"]
    for d in (1, 2, 3, 4, 5):
        z = dict(np.load(D / f"rate_{d}.npz"))
        days = sorted(v for v, e in B if e == d and v in P and v in U and v <= 20261217)
        pos, n = {v: j for j, v in enumerate(days)}, len(IY)
        own = np.stack([np.nan_to_num(B[v, d]) for v in days]).astype(float)
        T = {"UFVS": np.stack([U[v][IY, IX] > 0 for v in days]), "PP": np.stack([P[v][IY, IX] for v in days])}
        j = np.array([pos.get(int(t), -1) for t in z["v"]])
        k = j >= 0
        F = {}
        for a, c in (("G", "G"), ("M", "M"), ("X", "X"), ("K", "y")):
            f = np.zeros(own.shape)                   # dry boxes: rate 0
            f[j[k], z["i"][k]] = np.nan_to_num(z[c][k])
            F[a] = f
        q, seen = quarter(np.array(days)), np.isin(days, OB)
        use = own >= .02
        val = {"N": own}
        for a, f in F.items():
            p = np.zeros_like(own)
            for w in np.unique(q):
                tr, te = use & (q != w)[:, None], use & (q == w)[:, None]
                if a == "K":
                    tr &= seen[:, None]
                m = LogisticRegression(C=1e3).fit(np.column_stack([lgt(own[tr]), f[tr], lgt(own[tr]) * f[tr]]), T["UFVS"][tr])
                p[te] = m.predict_proba(np.column_stack([lgt(own[te]), f[te], lgt(own[te]) * f[te]]))[:, 1]
            val[a] = np.where(use, p, 0)
        for w, only in ((False, False), (True, False), (False, True), (True, True)):
            s = np.array([warm(v) == w for v in days]) & (seen | (not only))
            for line in (.05, .15, .40):
                N = (own[s] >= line - 1e-6).sum()
                for a in ARMS:
                    x = val[a][s]
                    cut = np.partition(x.ravel(), -N)[-N] if N else 9
                    g = x >= max(cut, 1e-9)
                    for t in ("UFVS", "PP"):
                        o = T["UFVS"][s] if t == "UFVS" else T["PP"][s] >= {.05: 1, .15: 2, .40: 3}[line]
                        for v, h, dr, ob in zip(np.array(days)[s], (g & o).sum(1), g.sum(1), o.sum(1)):
                            rec.append((d, v, ARMS.index(a), line, t == "PP", h, dr, ob, only))
    ALL = np.array(rec, float)
    R = ALL[ALL[:, 8] == 0]
    np.save(D / "rec.npy", ALL)
    ts = lambda r: r[:, 5].sum() / max((r[:, 6] + r[:, 7] - r[:, 5]).sum(), 1)
    def index(leads, sel=None, arm=0, R=R):
        k = np.isin(R[:, 0], leads) & (R[:, 2] == arm) & (R[:, 3] < .3)
        if sel is not None:
            k &= sel
        return np.mean([np.mean([ts(R[k & (R[:, 0] == d) & (np.isclose(R[:, 3], l)) & (R[:, 4] == t)]) for l in (.05, .15) for t in (0, 1)]) for d in leads])
    W = np.array([warm(int(v)) for v in R[:, 1]])
    KN = ALL[ALL[:, 8] == 1]
    wk = np.array([day(int(v)).toordinal() // 7 for v in R[:, 1]])
    u, inv = np.unique(wk, return_inverse=True)
    Q = np.random.default_rng(0).integers(0, len(u), (1000, len(u)))
    def boot(leads):
        I = np.zeros((len(ARMS), len(Q)))
        for a in range(4):
            for d in leads:
                for l in (.05, .15):
                    for t in (0, 1):
                        k = (R[:, 0] == d) & (R[:, 2] == a) & np.isclose(R[:, 3], l) & (R[:, 4] == t)
                        h, e = np.bincount(inv[k], R[k, 5], len(u)), np.bincount(inv[k], R[k, 6] + R[k, 7] - R[k, 5], len(u))
                        I[a] += h[Q].sum(1) / np.maximum(e[Q].sum(1), 1) / (4 * len(leads))
        return I
    for leads, nm in (((4, 5), "DAYS 4-5"), ((1, 2, 3), "DAYS 1-3")):
        n = len(np.unique(R[np.isin(R[:, 0], leads)][:, :2], axis=0))
        I, c = boot(leads), [index(leads, arm=a) for a in range(4)]
        say(f"\n{nm}: {n} maps; index " + ", ".join(f"{ARMS[a]} {c[a]:.4f}" for a in range(4)) + f"; days with observed rate N {index(leads, None, 0, KN):.4f}, G {index(leads, None, 1, KN):.4f}, M {index(leads, None, 2, KN):.4f}, K known rate {index(leads, None, 4, KN):.4f}")
        say(f"  M above N in {(I[2] > I[0]).mean():.0%}, G above N in {(I[1] > I[0]).mean():.0%}, M above G in {(I[2] > I[1]).mean():.0%} of resampled weeks")
        for w, s in ((False, "Oct-May"), (True, "Jun-Sep")):
            say(f"  {s}: " + ", ".join(f"{ARMS[a]} {index(leads, W == w, a):.4f}" for a in range(4)))
        for l, t in ((.05, 0), (.05, 1), (.15, 0), (.15, 1), (.40, 1)):
            say(f"    {'MRGL+' if l == .05 else 'SLGT+' if l == .15 else 'MDT+'} against {'PP' if t else 'UFVS'}: " + ", ".join(f"{ARMS[a]} {np.mean([ts(R[(R[:, 0] == d) & (R[:, 2] == a) & np.isclose(R[:, 3], l) & (R[:, 4] == t)]) for d in leads]):.4f}" for a in range(4)))
        g = c[2] - c[0]
        se = [index(leads, W == w, 2) - index(leads, W == w, 0) for w in (False, True)]
        say(f"  mark 1 {'met' if g >= .005 and (I[2] > I[0]).mean() >= .9 else 'NOT met'} ({g:+.4f}); mark 2 {'met' if c[2] > c[1] else 'NOT met'} ({c[2] - c[1]:+.4f}); mark 3 {'met' if min(se) >= 0 else 'NOT met'} ({se[0]:+.4f}, {se[1]:+.4f}); mark 4 {'met' if c[3] - c[0] < max(g, 0) / 3 else 'NOT met'} ({c[3] - c[0]:+.4f})")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"pull": pull, "fit": fit}[a[0]](int(a[1])) if a else main()
