"""Section 315, reading only: do offices warn and report differently at the same rain? (VALIDATION.md 315)
    V2A_TAG=2run python -m scripts.s315_offices        -> output/s315.txt  (the table by office stays local)
Boxes with real rain, 2021-09..2026-09. For each kind of evidence the expected rate comes from a model of the observed rain, wetness, instability, season, terrain and population that has
never seen the office (six groups of offices). Observed / expected by office; the spread between offices is what remains after the noise from few storms (days resampled) is taken out."""
import os

os.environ.setdefault("V2A_TAG", "2run")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapefile

from ero import config as C, grid
from scripts.s268_ceiling import D as D268, IX, IY, L, place

WX = ["f0", "e1", "e2", "f1", "f2", "a1", "a2", "q24", "q24_1", "q24_2", "q6", "q6_1", "q6_2", "frz", "g3", "d30", "n30"]
WEST = ("SEW", "PQR", "MFR", "PDT", "OTX", "EKA", "STO", "MTR", "HNX", "LOX", "SGX", "REV", "VEF", "PSR", "TWC", "FGZ")
T = {}


def offices():
    """Office of each land cell (cell center; a coastal cell takes the nearest office)."""
    f = C.PROCESSED / "s307" / "s315_office.npy"
    if f.exists():
        return np.load(f)
    from shapely import points
    from shapely.geometry import shape
    r = shapefile.Reader(str(C.RAW / "nws_cwa" / "w_16ap26.zip"))
    n = [x[0] for x in r.fields[1:]]
    G = [(str(dict(zip(n, s.record)).get("WFO") or dict(zip(n, s.record)).get("CWA")).strip()[-3:], shape(s.shape.__geo_interface__).buffer(0)) for s in r.iterShapeRecords()]
    out = []
    for i, j in zip(IY, IX):
        p = points(grid.LON2D[i, j], grid.LAT2D[i, j])
        out.append(min(G, key=lambda g: g[1].distance(p))[0])
    np.save(f, np.array(out))
    return np.array(out)


def fit(a):
    import lightgbm as lgb
    n, t = a
    z = np.load(C.PROCESSED / "s307" / "s315_rows.npz")
    X, y, g = z["X"], z[f"y_{n}"], z["g"]
    r = lgb.train(dict(objective="binary", learning_rate=.08, num_leaves=15, min_data_in_leaf=1500, lambda_l2=50, feature_fraction=.6, bagging_fraction=.6, bagging_freq=1, max_bin=63, num_threads=2, verbose=-1, seed=1),
                  lgb.Dataset(X[g != t], y[g != t].astype(float)), 150)
    return n, t, r.predict(X[g == t])


def rows():
    import pandas as pd
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    z = np.load(D268 / "table.npz")
    V, q = z["v"], np.expm1(z["q24"]) / 25.4
    pl = place()
    q2 = pl["q2"] / (25.4 if np.nanmedian(pl["q2"]) > 20 else 1)
    ok = (q >= .75) & (q >= .3 * q2) & (z["frz"] < .3)
    d, c = np.nonzero(ok)
    cape = np.full(ok.shape, np.nan, np.float32)
    t = pq.read_table(C.PROCESSED / "dataset_d15m.parquet", columns=["day", "valid", "iy", "ix", "cape_max"], filters=[("day", "==", 1), ("valid", ">=", 20210901)])
    pos = np.full(L.shape, -1)
    pos[L] = np.arange(L.sum())
    v, k = t["valid"].to_numpy(), pos[t["iy"].to_numpy(), t["ix"].to_numpy()]
    m = np.isin(v, V) & (k >= 0)
    cape[np.searchsorted(V, v[m]), k[m]] = t["cape_max"].to_numpy()[m]
    mon = V // 100 % 100
    X = np.column_stack([*(z[n][ok] for n in WX), cape[ok], np.cos(2 * np.pi * mon[d] / 12), np.sin(2 * np.pi * mon[d] / 12), *(pl[n][c] for n in ("pop", "urb", "relief")), np.log(np.maximum(q2[c], .5))]).astype(np.float32)
    at = {int(x): i for i, x in enumerate(V)}
    def warn(n):
        w = np.load(C.PROCESSED / f"{n}.npz")
        o, u = np.zeros(ok.shape, bool), dict(zip(w["dates"].tolist(), w["obs"]))
        for x, i in at.items():
            o[i] = u[x][L] > 0
        return o
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet", columns=["eroday", "lat", "lon", "cause", "typetext", "sev"])
    def rep(q):
        o, x = np.zeros(ok.shape, bool), r[q & r.eroday.isin(at)]
        i, j = np.rint((50 - x.lat.to_numpy()) * 2).astype(int), np.rint((x.lon.to_numpy() + 125) * 2).astype(int)
        g = (i >= 0) & (i < L.shape[0]) & (j >= 0) & (j < L.shape[1])
        k = np.where(g, pos[np.clip(i, 0, L.shape[0] - 1), np.clip(j, 0, L.shape[1] - 1)], -1)
        o[np.array([at[e] for e in x.eroday[k >= 0]]), k[k >= 0]] = True
        return o
    rain = r.cause.isin(["flash_rain", "flood_rain", "flood_lowrain"])
    Y = {"ffw": warn("ffw_truth"), "areal": warn("fa_truth"), "flash": rep(rain & (r.typetext == "FLASH FLOOD")), "flood": rep(rain & (r.typetext == "FLOOD")), "serious": rep(rain & (r.sev >= 1))}
    Y |= {"warned": Y["ffw"] | Y["areal"], "reported": Y["flash"] | Y["flood"]}
    Y |= {"any": Y["warned"] | Y["reported"], "pp2": z["pp"] >= 2, "pp3": z["pp"] >= 3}
    w = offices()
    names = np.unique(w)
    grp = dict(zip(np.random.default_rng(5).permutation(names).tolist(), (np.arange(len(names)) % 6).tolist()))
    np.savez(C.PROCESSED / "s307" / "s315_rows.npz", X=X, d=d, c=c, w=w[c], v=V[d], g=np.array([grp[x] for x in w[c]]), **{f"y_{n}": y[ok] for n, y in Y.items()})
    return list(Y)


NAMES = {"ffw": "flash flood warning", "areal": "areal flood warning", "warned": "either warning", "flash": "flash flood report", "flood": "flood report", "reported": "either report", "serious": "serious report",
         "any": "any of the four", "pp2": "PP Slight or higher", "pp3": "PP Moderate or higher"}


def main():
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
    rows()
    z = np.load(C.PROCESSED / "s307" / "s315_rows.npz")
    w, d, v, g = z["w"], z["d"], z["v"], z["g"]
    E = {n: np.zeros(len(w)) for n in NAMES}
    with ProcessPoolExecutor(4) as ex:
        for n, t, p in ex.map(fit, [(n, t) for n in NAMES for t in range(6)]):
            E[n][g == t] = p
    np.savez(C.PROCESSED / "s307" / "s315_expected.npz", **E)
    of, wi = np.unique(w, return_inverse=True)
    dd, di = np.unique(d, return_inverse=True)
    say(f"{len(w)} boxes with real rain, {len(dd)} days, {v.min()}-{v.max()}, {len(of)} offices")
    rng = np.random.default_rng(1)
    B = rng.multinomial(len(dd), np.ones(len(dd)) / len(dd), 400)
    cool = ~np.isin(v // 100 % 100, (6, 7, 8, 9))
    from scipy.stats import spearmanr
    R = {}
    for sn, m in (("all year", np.ones(len(w), bool)), ("October-May", cool), ("June-September", ~cool)):
        say(f"\n{sn}: kind of evidence | share of rain boxes | offices | spread between offices (x or / this factor, noise removed) | middle 80% of offices, observed / expected")
        for n in NAMES:
            y, e = z[f"y_{n}"][m].astype(float), E[n][m]
            o = np.zeros((len(dd), len(of))); x = np.zeros_like(o)
            np.add.at(o, (di[m], wi[m]), y); np.add.at(x, (di[m], wi[m]), e)
            O, X = o.sum(0), x.sum(0)
            f = np.log((O + .5) / (X + .5))
            se = np.log((B @ o + .5) / (B @ x + .5)).std(0)
            k = X >= 10
            tau = np.sqrt(max(np.var(f[k]) - np.mean(se[k] ** 2), 0))
            R[sn, n] = (f, k, O, X, se)
            say(f"  {NAMES[n]:22s} {y.mean():6.1%} {k.sum():4d}   x{np.exp(tau):.2f}   {np.exp(np.percentile(f[k], 10)):.2f} - {np.exp(np.percentile(f[k], 90)):.2f}")
    say("\nDo offices swap one for the other? rank correlation of observed / expected between kinds, all year")
    for a, b in (("ffw", "areal"), ("flash", "flood"), ("ffw", "flash"), ("areal", "flood"), ("warned", "reported"), ("ffw", "pp2"), ("reported", "pp2"), ("warned", "pp3")):
        fa, ka, fb, kb = R["all year", a][0], R["all year", a][1], R["all year", b][0], R["all year", b][1]
        k = ka & kb
        say(f"  {NAMES[a]} and {NAMES[b]}: {spearmanr(fa[k], fb[k])[0]:+.2f} ({k.sum()} offices)")
    say("\nBy office, all year: observed / expected (expected number of boxes); - = fewer than 5 expected\n  office  " + " ".join(f"{n:>13s}" for n in NAMES))
    order = [*(o for o in WEST if o in of), *(o for o in of if o not in WEST)]
    for q in order:
        i = int(np.flatnonzero(of == q)[0])
        say(f"  {q}     " + " ".join(f"{np.exp(R['all year', n][0][i]):6.2f} ({R['all year', n][3][i]:4.0f})" if R["all year", n][3][i] >= 5 else f"{'-':>13s}" for n in NAMES))
    (C.OUTPUT / "s315.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
