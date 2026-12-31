"""Section 325: chance of a high 6-hour rain rate from the 31-member GEFS with lift and storm motion (VALIDATION.md 325, plan committed first).
    V2A_TAG=2run python -m scripts.s325_rate_chance fit <1-5>    -> data/processed/s325/chance_<d>.npz (map days only)
    V2A_TAG=2run python -m scripts.s325_rate_chance              -> output/s325.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ero import config as C, features, gefs, grid
from scripts.s268_ceiling import IX, IY, L, PR
from scripts.s324_rate_everywhere import FIRST, LAST, MAPS, day, num, quarter

D, OBS = PR / "s325", PR / "s324" / "obs6.npz"
THR = (1, 2, 3)
STATIC = ("elev", "elev_std5", "slope", "lat", "lon", "doy_sin", "doy_cos")
SKIP = ("soilw", "region_id", "lead_day")


def lift(c, d):
    """850 hPa frontogenesis (K / 100 km / 3 h) and wind convergence (1e-5 / s), largest of the day, from the ensemble mean."""
    ii = [list(c["fhrs"]).index(f) for f in C.day_fhrs(d)]
    dy = 55600.0
    dx = dy * np.cos(np.radians(grid.LAT2D))
    ddx, ddy = (lambda a: np.gradient(a, axis=-1) / dx), (lambda a: -np.gradient(a, axis=-2) / dy)       # rows run north to south
    u, v, t = (np.asarray(c[k], np.float32)[ii] for k in ("mean_u850", "mean_v850", "mean_t850"))
    tx, ty, ux, uy, vx, vy = ddx(t), ddy(t), ddx(u), ddy(u), ddx(v), ddy(v)
    f = -(tx * tx * ux + ty * ty * vy + tx * ty * (vx + uy)) / np.maximum(np.hypot(tx, ty), 1e-7)
    return {"fgen850_max": f.max(0) * 1e5 * 10800, "conv850_max": -(ux + vy).min(0) * 1e5}


def note(c, d):
    """The training note's rules of thumb (298, 325) as numbers, from the ensemble mean."""
    ii, xi = [list(c["fhrs"]).index(f) for f in C.day_fhrs(d)], [n for n, f in enumerate(c["xfhrs"]) if 24 * d - 12 < f <= 24 * d + 12]
    six = [list(c["fhrs"]).index(int(c["xfhrs"][n])) for n in xi]                   # the same hours in the 6-hourly fields
    g, x = (lambda k: np.asarray(c[k], np.float32)[six]), (lambda k: np.asarray(c[k], np.float32)[xi])
    kt = 1.944
    u8, v8, cape, pw = g("mean_u850") * kt, g("mean_v850") * kt, np.nan_to_num(g("mean_cape")), g("mean_pwat") / 25.4
    U = {p: (x(f"x_u{p}") * kt, x(f"x_v{p}") * kt) for p in (700, 500, 300)}
    s8, um, vm = np.hypot(u8, v8), np.mean([u8] + [U[p][0] for p in U], 0), np.mean([v8] + [U[p][1] for p in U], 0)
    more = s8 - np.hypot(um, vm)
    cos = (u8 * U[500][0] + v8 * U[500][1]) / np.maximum(s8 * np.hypot(*U[500]), 1)
    z = np.nan_to_num(np.asarray(ELEV, float))
    rate = pw * (1 + np.clip(z / 1500, 0, 1)) * np.minimum(.20 + .175 * cape / 100, 1) * np.where((more > 0) | (cos < 0), 2, 1)
    td = lambda t, rh: (lambda a: 243.5 * a / (17.67 - a))(np.log(np.clip(rh, 1, 100) / 100) + 17.67 * t / (t + 243.5))
    t8, t7, t5 = g("mean_t850"), x("x_t700"), x("x_t500")
    t8, t7, t5 = (t - 273.15 if np.nanmean(t) > 150 else t for t in (t8, t7, t5))
    k = t8 - t5 + td(t8, g("mean_rh850")) - (t7 - td(t7, g("mean_rh700")))
    turn = np.degrees(np.arctan2(U[700][0] * v8 - U[700][1] * u8, U[700][0] * u8 + U[700][1] * v8))      # positive = wind veers with height
    P = np.asarray(c["mean_pwat"], np.float32)[ii] / 25.4
    return {"n_rate": rate.max(0), "n_ar": (s8 / np.interp(cape, [0, 100, 500], [70, 50, 35])).max(0), "n_llj_more": more.max(0), "n_cos": cos.min(0), "n_shear": np.hypot(U[500][0] - u8, U[500][1] - v8).mean(0),
            "n_k": k.max(0), "n_turn": turn.mean(0), "n_pw_fall": P.max(0) - P[-1]}


def one(a):
    t, d = a
    i = day(t) - dt.timedelta(d - 1)
    try:
        c = gefs.load_cycle(dt.datetime(i.year, i.month, i.day), ext=True)
        F = features.day_features(c, d, day(t), one.clim, None)
    except (FileNotFoundError, OSError, KeyError, ValueError):
        return t, None, None, None
    F.update(lift(c, d))
    global ELEV
    ELEV = F["elev"]
    F.update(note(c, d))
    k = sorted(n for n in F if n not in SKIP and not n.startswith("ante"))
    q = np.flatnonzero(F["qpf_mean24"][IY, IX] >= THRESH)
    return t, k, q.astype(np.int16), np.stack([np.asarray(F[n], np.float32)[IY, IX][q] for n in k], 1)


def _init():
    with np.load(C.MODELS / "pwat_clim_d15.npz") as z:
        one.clim = {"mean": z["mean"], "std": z["std"]}


THRESH = ELEV = None


def _set(th):
    global THRESH
    THRESH = th
    _init()


def _fit(a):
    import lightgbm as lgb
    A, Y, B = a
    p = []
    for j in range(Y.shape[1]):
        m = lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=300, lambda_l2=50, feature_fraction=.4, bagging_fraction=.5, bagging_freq=1, max_bin=63, num_threads=2, verbose=-1, seed=1), lgb.Dataset(A, Y[:, j]), 200)
        p.append(m.predict(B))
    return np.stack(p, 1).astype(np.float32), m.feature_importance("gain")


def fit(d):
    D.mkdir(exist_ok=True)
    days = [num(FIRST + dt.timedelta(k)) for k in range((LAST - FIRST).days + 1)]
    unit = 25.4 if units_mm() else 1.
    with ProcessPoolExecutor(5, initializer=_set, initargs=(.10 * unit,)) as ex:
        got = [r for r in ex.map(one, [(t, d) for t in days], chunksize=16) if r[1] is not None]
    names = got[0][1]
    v, i, X = np.concatenate([np.full(len(q), t) for t, _, q, _ in got]), np.concatenate([q for _, _, q, _ in got]).astype(int), np.concatenate([x for *_, x in got])
    n_days = len(got)
    del got
    rain = [n for n, k in enumerate(names) if k.startswith(("qpf", "p24", "p6", "pnb"))]
    stat = [n for n, k in enumerate(names) if k in STATIC]
    wx = [n for n in range(len(names)) if n not in rain + stat]
    rules = [n for n, k in enumerate(names) if k.startswith("n_")]
    with np.load(OBS) as o:
        ov, q6 = {int(t): n for n, t in enumerate(o["v"])}, o["q6"]
    n = np.array([ov.get(int(t), -1) for t in v])
    y = np.where(n >= 0, np.expm1(q6[np.maximum(n, 0), i]) / 25.4, np.nan)
    Y = np.stack([y >= s for s in THR], 1).astype(np.float32)
    u, inv = np.unique(v, return_inverse=True)
    at = np.full((len(u), len(IY)), -1)
    at[inv, i] = np.arange(len(v))
    pos = {int(t): m for m, t in enumerate(u)}
    wk = np.array([pos.get(num(day(int(t)) - dt.timedelta(7)), -1) for t in u])[inv]
    old = np.where(wk >= 0, at[np.maximum(wk, 0), i], -1)
    o_, te0, rng = np.array([day(int(t)).toordinal() for t in u])[inv], v >= MAPS, np.random.default_rng(d)
    P, imp = {k: np.full((len(v), 3), np.nan, np.float32) for k in "GMXD"}, 0
    def build(k, r):
        if k == "G":
            return X[r][:, rain]
        if k == "D":
            return X[r][:, rain + rules + stat]
        W = X[r][:, wx] if k == "M" else np.where((old[r] >= 0)[:, None], X[np.maximum(old[r], 0)][:, wx], np.nan)
        return np.column_stack([X[r][:, rain], W, X[r][:, stat]])
    jobs, keys = [], []
    for f in np.unique(quarter(v[te0])):
        te = np.flatnonzero(te0 & (quarter(v) == f))
        tr = np.flatnonzero((n >= 0) & ((o_ < o_[te].min() - 10) | (o_ > o_[te].max() + 10)))
        tr = np.sort(rng.choice(tr, min(300000, len(tr)), replace=False))
        for k in P:
            jobs.append((build(k, tr), Y[tr], build(k, te))); keys.append((k, te))
    with ProcessPoolExecutor(5) as ex:
        for (k, te), (p, g) in zip(keys, ex.map(_fit, jobs)):
            P[k][te] = p
            imp = imp + g if k == "M" else imp
    np.savez_compressed(D / f"chance_{d}.npz", v=v[te0], i=i[te0].astype(np.int16), y=y[te0].astype(np.float32), **{k: a[te0] for k, a in P.items()})
    nm = [names[j] for j in rain + wx + stat]
    top = [k for k in np.array(nm)[np.argsort(-imp)] if k in {names[j] for j in wx}][:8]
    print(f"Day {d}: {n_days} days, {len(v)} rows, {len(rain)} rain, {len(wx)} weather, {len(stat)} place inputs; weather inputs used most for 3 in: {', '.join(top)}", flush=True)


def units_mm():
    """True when the ensemble rain features are in mm."""
    _init()
    c = gefs.load_cycle(dt.datetime(2024, 1, 7), ext=True)
    F = features.day_features(c, 3, dt.date(2024, 1, 9), one.clim, None)
    return F["qpf_mean24"].max() > 15


def main():
    import pickle
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score as ap
    from scripts import s303_score as S3
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    from scripts.s306_storms import REG
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s325.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    lgt = lambda p: np.log(np.clip(p, 1e-4, .9999) / (1 - np.clip(p, 1e-4, .9999)))
    Z = {d: dict(np.load(D / f"chance_{d}.npz")) for d in (1, 2, 3, 4, 5)}
    # A: the chance of 2 in
    say("A. average precision for 2 in or more in 6 hours, map days with observed rain")
    rng = np.random.default_rng(0)
    for leads, nm in (((1, 2, 3), "Days 1-3"), ((4, 5), "Days 4-5")):
        T = []
        for d in leads:
            z, o = Z[d], np.load(PR / "s324" / f"rate_{d}.npz")
            key, ko = z["v"].astype(np.int64) * 10000 + z["i"], o["v"].astype(np.int64) * 10000 + o["i"]
            s = np.argsort(ko)
            j = np.clip(np.searchsorted(ko[s], key), 0, len(s) - 1)
            hit = ko[s][j] == key
            k = hit & np.isfinite(z["y"])
            T.append((np.array([day(int(t)).toordinal() // 7 for t in np.unique(z["v"][k])])[np.unique(z["v"][k], return_inverse=True)[1]], z["y"][k] >= 2, z["G"][k, 1], z["M"][k, 1], z["X"][k, 1], o["M"][s][j][k], z["D"][k, 1]))
        def grade(w=None):
            r = np.zeros(5)
            for t in T:
                g = None if w is None else w[t[0] - t0]
                r += [ap(t[1], t[c], sample_weight=g) / len(T) for c in (2, 3, 4, 5, 6)]
            return r
        t0, t1 = min(t[0].min() for t in T), max(t[0].max() for t in T)
        c = grade()
        B = np.array([grade(np.bincount(rng.integers(0, t1 - t0 + 1, t1 - t0 + 1), minlength=t1 - t0 + 1).astype(float)) for _ in range(40)])
        say(f"  {nm}: {sum(len(t[1]) for t in T)} boxes, {np.mean([t[1].mean() for t in T]):.1%} with 2 in: G rain {c[0]:.3f}, M {c[1]:.3f}, X week off {c[2]:.3f}, O one member (324) {c[3]:.3f}, D the note's rules {c[4]:.3f}; M above G in {(B[:, 1] > B[:, 0]).mean():.0%}, above O in {(B[:, 1] > B[:, 3]).mean():.0%} of resamples; "
            f"mark {'met' if c[1] >= 1.05 * max(c[0], c[3]) and min((B[:, 1] > B[:, 0]).mean(), (B[:, 1] > B[:, 3]).mean()) >= .9 and c[2] < 1.05 * c[0] else 'NOT met'}")
    # B: the maps
    PP, U = full_truth(), {int(k): a for k, a in truth()[0].items()}
    Q, OB = pickle.load(open(S3.D / "base.pkl", "rb"))[0], np.load(OBS)["v"]
    warm = lambda v: v // 100 % 100 in (6, 7, 8, 9)
    east = REG[IY, IX]
    ARMS, rec = ("N", "G", "M", "X", "K", "D"), []
    for d, z in Z.items():
        days = np.array(sorted(v for v, e in Q if e == d and v in PP and v in U and v <= 20261217))
        pos, seen, q = {int(v): j for j, v in enumerate(days)}, np.isin(days, OB), quarter(days)
        own = np.stack([np.nan_to_num(Q[int(v), d]) for v in days]).astype(float)
        uf, pp = np.stack([U[int(v)][IY, IX] > 0 for v in days]), np.stack([PP[int(v)][IY, IX] for v in days])
        j = np.array([pos.get(int(t), -1) for t in z["v"]])
        k, ii = j >= 0, z["i"].astype(int)
        F = {}
        for a in "GMXD":
            f = np.full((*own.shape, 3), lgt(0.))
            f[j[k], ii[k]] = lgt(z[a][k].astype(float))
            F[a] = f
        f = np.zeros((*own.shape, 1))
        f[j[k], ii[k], 0] = np.log1p(np.nan_to_num(z["y"][k]))
        F["K"], use = f, own >= .02
        for line, cat in ((.05, 1), (.15, 2), (.40, 3)):
            val, truths = {"N": own}, ([uf, pp >= cat] if cat < 3 else [pp >= cat])
            for a, f in F.items():
                p = np.zeros_like(own)
                X = np.concatenate([lgt(own)[..., None], f], -1)
                for w in np.unique(q):
                    tr, te = use & (q != w)[:, None], use & (q == w)[:, None]
                    if a == "K":
                        tr = tr & seen[:, None]
                    m = LogisticRegression(C=10, max_iter=300).fit(np.concatenate([X[tr]] * len(truths)), np.concatenate([t[tr] for t in truths]))
                    p[te] = m.decision_function(X[te])
                val[a] = np.where(use, p, -99) if a != "N" else own
            for w in (False, True):
                s0 = np.array([warm(int(v)) == w for v in days])
                for only in (0, 1, 2):                    # all days; days with observed rain; the East in October-April (Moderates)
                    if only == 2 and (w or cat < 3):
                        continue
                    s = s0 & (seen if only == 1 else True) & (np.isin(days // 100 % 100, (10, 11, 12, 1, 2, 3, 4)) if only == 2 else True)
                    area = east if only == 2 else np.ones(len(IY), bool)
                    N = (own[s][:, area] >= line - 1e-6).sum()
                    for a in ARMS:
                        x = val[a][s][:, area]
                        g = x >= (np.partition(x.ravel(), -N)[-N] if N else 1e9)
                        for tn, o in (("UFVS", uf), ("PP", pp >= cat)):
                            o = o[s][:, area]
                            rec += [(d, v, ARMS.index(a), cat, tn == "PP", h, dr, ob, only) for v, h, dr, ob in zip(days[s], (g & o).sum(1), g.sum(1), o.sum(1))]
    R = np.array(rec, float)
    np.save(D / "rec.npy", R)
    W, wk = np.array([warm(int(v)) for v in R[:, 1]]), np.array([day(int(v)).toordinal() // 7 for v in R[:, 1]])
    u, inv = np.unique(wk, return_inverse=True)
    S = np.random.default_rng(0).integers(0, len(u), (1000, len(u)))
    def ts(leads, a, cat, t, sel, boot=False):
        r = 0
        for d in leads:
            k = sel & (R[:, 0] == d) & (R[:, 2] == a) & (R[:, 3] == cat) & (R[:, 4] == t)
            h, e = np.bincount(inv[k], R[k, 5], len(u)), np.bincount(inv[k], R[k, 6] + R[k, 7] - R[k, 5], len(u))
            r = r + (h[S].sum(1) / np.maximum(e[S].sum(1), 1) if boot else h.sum() / max(e.sum(), 1)) / len(leads)
        return r
    ix = lambda leads, a, sel, boot=False: sum(ts(leads, a, c, t, sel, boot) for c in (1, 2) for t in (0, 1)) / 4
    al, ob = R[:, 8] == 0, R[:, 8] == 1
    for leads, nm in (((4, 5), "DAYS 4-5"), ((1, 2, 3), "DAYS 1-3")):
        c, I = [ix(leads, a, al) for a in range(6)], [ix(leads, a, al, True) for a in range(4)]
        say(f"\nB. {nm}: index " + ", ".join(f"{ARMS[a]} {c[a]:.4f}" for a in (0, 1, 2, 3, 5)) + "; days with observed rain " + ", ".join(f"{ARMS[a]} {ix(leads, a, ob):.4f}" for a in (0, 1, 2, 4)))
        say(f"  M above N in {(I[2] > I[0]).mean():.0%}, above G in {(I[2] > I[1]).mean():.0%}; G above N in {(I[1] > I[0]).mean():.0%}; X above N in {(I[3] > I[0]).mean():.0%} of resampled weeks")
        se = []
        for w, n in ((False, "Oct-May"), (True, "Jun-Sep")):
            r = [ix(leads, a, al & (W == w)) for a in range(6)]
            se.append(r[2] - r[0])
            say(f"  {n}: " + ", ".join(f"{ARMS[a]} {r[a]:.4f}" for a in (0, 1, 2, 3, 5)))
        for cat, t in ((1, 0), (1, 1), (2, 0), (2, 1), (3, 1)):
            say(f"    {('MRGL+', 'SLGT+', 'MDT+')[cat - 1]} against {'PP' if t else 'UFVS'}: " + ", ".join(f"{ARMS[a]} {ts(leads, a, cat, t, al):.4f}" for a in (0, 1, 2, 3, 5)))
        k = R[:, 8] == 2
        say("    MDT+ against PP, East, October-April: " + ", ".join(f"{ARMS[a]} {ts(leads, a, 3, 1, k):.4f}" for a in (0, 1, 2, 3, 5)))
        g = c[2] - c[0]
        say(f"  mark 1 {'met' if g >= .005 and (I[2] > I[0]).mean() >= .9 else 'NOT met'} ({g:+.4f}); mark 2 {'met' if c[2] > c[1] else 'NOT met'} ({c[2] - c[1]:+.4f}); mark 3 {'met' if min(se) >= 0 else 'NOT met'} ({se[0]:+.4f}, {se[1]:+.4f}); mark 4 {'met' if c[3] - c[0] < max(g, 0) / 3 else 'NOT met'} ({c[3] - c[0]:+.4f})")


if __name__ == "__main__":
    a = sys.argv[1:]
    fit(int(a[1])) if a else main()
