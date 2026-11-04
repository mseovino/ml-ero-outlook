"""Section 89 Step 2 on Sample B (VALIDATION.md section 89 Step 2, frozen 9704fac). Staged so that the FFW column of
refcst68_rows is never loaded before the `test` stage.
    python -m scripts.s89b target        B2: Stage IV > 5-yr ARI cell target per (valid day, cell)   [no warnings]
    python -m scripts.s89b fit SEED TAG  B4: leave-one-season-out LightGBM on the target -> score       [no warnings]
    python -m scripts.s89b checks        B4 reproducibility + calibration, B5-B8, B9(i)                  [no warnings]
    python -m scripts.s89b test          B9(ii) support gate, then B10-B12 (reads FFW)  - only on the forecaster's go
Outputs under data/processed/s89/, report output/s89b.txt (appended per stage).
"""
import datetime as dt
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from ero import config as C, grid

ROWS = C.PROCESSED / "refcst68_rows.parquet"
OUT = C.PROCESSED / "s89"
REPORT = C.OUTPUT / "s89b.txt"
FEATS = ["apcp_mean24", "apcp_max24", "apcp_peak6", "apcp_f1in", "ivt", "cl_speed", "upslope", "cape", "pwat",
         "lat", "lon", "elev", "doy_sin", "doy_cos", "day"]  # section 68 FEATS (scripts/refcst68.py)
BANDS = ((0.15, 0.25), (0.25, 0.40), (0.40, 1.01))
FIRST = dt.date(2007, 10, 1)
R_EARTH = 6371.0


def log(s=""):
    print(s, flush=True)
    with open(REPORT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_rows(cols):
    assert "ffw" not in cols or sys.argv[1] in ("test", "regions"), "FFW must not be read before the test stage"
    t = pq.read_table(ROWS, columns=cols).to_pandas()
    return t


def base_mask(t):
    """B1: Days 1-3, not Pacific (WEST west of 117W)."""
    reg = grid.region_of(t.lat.values, t.lon.values)
    west = np.isin(reg, ["PCST", "SW", "ROCK"])
    return (t.day.values <= 3) & ~(west & (t.lon.values < -117))


def target():
    """B2: per (valid day, cell): any Stage IV pixel within 40 km exceeding max(ARI5, 25.4 mm) at 24 h or 6 h."""
    from ero import stage4
    geo = np.load(stage4.GEO_PATH)
    hl, ho = geo["lat"].astype(float).ravel(), geo["lon"].astype(float).ravel()
    ho = np.where(ho > 180, ho - 360, ho)
    xyz = lambda la, lo: np.column_stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)),
                                          np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))])
    tree = cKDTree(xyz(hl, ho))
    cl, co = grid.LAT2D.ravel(), grid.LON2D.ravel()
    nb = tree.query_ball_point(xyz(cl, co), 2 * np.sin(40 / (2 * R_EARTH)))
    lens = np.array([len(x) for x in nb])
    flat = np.concatenate([np.asarray(x, int) for x in nb if len(x)])
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    has = lens > 0
    a = np.load(stage4.ARI_PATH)
    t24 = np.where(np.isfinite(a["q24"]), np.maximum(a["q24"], 25.4), np.nan).ravel()
    t6 = np.where(np.isfinite(a["q6"]), np.maximum(a["q6"], 25.4), np.nan).ravel()
    v = pq.read_table(ROWS, columns=["valid"]).to_pandas().valid
    days = sorted(pd.to_datetime(pd.Series(v.unique()).astype(str), format="%Y%m%d").dt.date)
    Y = np.full((len(days), grid.NY * grid.NX), -1, np.int8)  # -1 = missing
    nmiss = 0
    for i, d in enumerate(days):
        x = stage4.load_day(d)
        if x is None:
            nmiss += 1
            continue
        q24, q6 = x[0].ravel(), x[1].ravel()
        ok = np.isfinite(q24) & np.isfinite(t24)
        hit = (np.nan_to_num(q24) > np.nan_to_num(t24, nan=np.inf)) | (np.nan_to_num(q6) > np.nan_to_num(t6, nan=np.inf))
        hc = np.zeros(len(cl), bool)
        cov = np.zeros(len(cl))
        hc[has] = np.maximum.reduceat(hit[flat], starts[has])
        cov[has] = np.add.reduceat(ok[flat], starts[has]) / lens[has]
        Y[i] = np.where(has & (cov >= 0.80), hc.astype(np.int8), -1)
        if (i + 1) % 500 == 0:
            print(f"[{i + 1}/{len(days)}]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "target_b2.npz", Y=Y, days=np.array([int(f"{d:%Y%m%d}") for d in days]))
    log(f"B2 target: {len(days)} valid days, {nmiss} without a Stage IV file; cell-days valid {int((Y >= 0).sum())}, "
        f"positive {int((Y == 1).sum())} ({(Y == 1).sum() / max((Y >= 0).sum(), 1):.4f}); sha256 {sha(Y)[:16]}")


def frame(with_ffw=False):
    t = load_rows(FEATS + ["valid", "iy", "ix"] + (["ffw"] if with_ffw else []))
    m = base_mask(t)
    t = t[m].reset_index(drop=True)
    z = np.load(OUT / "target_b2.npz")
    di = {int(d): i for i, d in enumerate(z["days"])}
    vi = pd.Series(t.valid.values).map(di).to_numpy()
    y = z["Y"][vi, t.iy.values * grid.NX + t.ix.values]
    t["y"] = y
    t = t[t.y >= 0].reset_index(drop=True)
    vd = pd.to_datetime(t.valid.astype(str), format="%Y%m%d").dt
    t["season"] = np.where(vd.month >= 7, vd.year, vd.year - 1)  # Oct-Jun season labelled by its starting year
    return t


def fit(seed, tag):
    import lightgbm as lgb
    from scripts.refcst68 import PARAMS
    t = frame()
    X, y, s = t[FEATS].to_numpy(np.float32), t.y.values.astype(int), t.season.values
    q = np.full(len(t), np.nan)
    man = []
    for ss in np.unique(s):
        tr, te = s != ss, s == ss
        mdl = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(X[tr], y[tr]), num_boost_round=300)
        q[te] = mdl.predict(X[te])
        ms = mdl.model_to_string()
        man.append({"season": int(ss), "train_rows": int(tr.sum()), "train_pos": int(y[tr].sum()), "test_rows": int(te.sum()),
                    "model_sha256": hashlib.sha256(ms.encode()).hexdigest()})
        print(f"season {ss}: test {te.sum()} rows", flush=True)
    np.save(OUT / f"score_{tag}.npy", q.astype(np.float32))
    json.dump(man, open(OUT / f"manifest_{tag}.json", "w"), indent=1)
    log(f"B4 fit {tag} (seed {seed}): rows {len(t)}, seasons {len(man)}, score sha256 {sha(q.astype(np.float32))[:16]}, "
        f"positives {int(y.sum())}")


def blocks(valid):
    d = pd.to_datetime(pd.Series(valid).astype(str), format="%Y%m%d")
    return ((d - pd.Timestamp(FIRST)).dt.days // 7).to_numpy()


def checks():
    t = frame()
    a, b = np.load(OUT / "score_s0a.npy"), np.load(OUT / "score_s0b.npy")
    rep = float(np.nanmax(np.abs(a.astype(float) - b.astype(float))))
    log(f"B4 reproducibility: seed-0 refit max |diff| {rep} -> {'OK' if rep == 0 else 'FAIL'}")
    if (OUT / "score_s1.npy").exists():
        c = np.load(OUT / "score_s1.npy")
        band = lambda q: np.digitize(q, [0.15, 0.25, 0.40])
        log(f"    seed 1 (reported): correlation {np.corrcoef(a, c)[0, 1]:.4f}, band agreement {np.mean(band(a) == band(c)):.4f}")
    if rep != 0:
        log("STOP: INCONCLUSIVE (reproducibility)")
        return
    q, y = a.astype(float), t.y.values.astype(float)
    ok_cal = True
    for lo, hi in BANDS:
        m = (q >= lo) & (q < hi)
        oe = y[m].sum() / q[m].sum()
        per = [y[m & (t.season.values == s)].sum() / q[m & (t.season.values == s)].sum()
               for s in np.unique(t.season) if (m & (t.season.values == s)).sum() > 0]
        ok_cal &= 0.80 <= oe <= 1.25
        log(f"B4 calibration band {lo:.2f}-{min(hi, 1):.2f}: rows {int(m.sum())}, pooled target O/E {oe:.3f}; per season median "
            f"{np.median(per):.3f} IQR {np.percentile(per, 25):.3f}-{np.percentile(per, 75):.3f}")
    if not ok_cal:
        log("STOP: INCONCLUSIVE (calibration outside [0.80, 1.25])")
        return
    G = (q >= 0.15) & (t.cape.values < 50) & (t.apcp_peak6.values < 25.4)
    N = (q >= 0.15) & ~G
    blk = blocks(t.valid)
    log(f"B5 groups: G rows {int(G.sum())}, N rows {int(N.sum())}; B6 blocks: eligible {len(np.unique(blk[G | N]))}, "
        f"with G rows {len(np.unique(blk[G]))}, with N rows {len(np.unique(blk[N]))}")
    ok_sup = True
    w = []
    for lo, hi in BANDS:
        mb = (q >= lo) & (q < hi)
        gb, nb = len(np.unique(blk[G & mb])), len(np.unique(blk[N & mb]))
        ok_sup &= gb >= 10 and nb >= 10
        w.append(0.5 * ((G & mb).sum() / G.sum() + (N & mb).sum() / N.sum()))
        log(f"B7 band {lo:.2f}-{min(hi, 1):.2f}: G rows {int((G & mb).sum())} in {gb} blocks; N rows {int((N & mb).sum())} in {nb} blocks")
    if not ok_sup:
        log("STOP: INCONCLUSIVE (common support)")
        return
    json.dump({"weights": w, "bands": BANDS}, open(OUT / "weights_b8.json", "w"))
    log(f"B8 weights (frozen): {', '.join(f'{x:.4f}' for x in w)}")
    ng = len(np.unique(blk[G]))
    log(f"B9(i) G blocks {ng} -> {'OK' if ng >= 40 else 'FAIL - STOP, INCONCLUSIVE'}")
    np.savez_compressed(OUT / "groups.npz", G=G, N=N, blk=blk, q=q.astype(np.float32))
    log("Checks complete. Warning outcomes not read. Next stage (test) only on the forecaster's go.")


def test():
    """B9(ii) support gate, then B10-B12 (frozen protocol). Reads FFW."""
    t = frame(with_ffw=True)
    z = np.load(OUT / "groups.npz")
    G, N, blk, q = z["G"], z["N"], z["blk"], z["q"].astype(float)
    assert len(G) == len(t), "row alignment with the checks stage failed"
    assert np.array_equal(q.astype(np.float32), np.load(OUT / "score_s0a.npy")), "score mismatch"
    w = np.array(json.load(open(OUT / "weights_b8.json"))["weights"])
    f = t.ffw.to_numpy(float)
    nanf = int(np.isnan(f).sum())
    f = np.nan_to_num(f)
    y = t.y.to_numpy(float)
    gw = len(np.unique(blk[G & (f > 0)]))
    log(f"B9(ii) G blocks with >= 1 FFW: {gw} -> {'OK' if gw >= 20 else 'FAIL - STOP, INCONCLUSIVE'} "
        f"(comparison: N blocks {len(np.unique(blk[N]))}, with >= 1 FFW {len(np.unique(blk[N & (f > 0)]))}; FFW NaN rows {nanf})")
    if gw < 20:
        return
    ub, bi = np.unique(blk, return_inverse=True)
    band = np.digitize(q, [0.25, 0.40])  # 0, 1, 2 for rows with q >= .15
    def mats(o):
        cols = []
        for b in range(3):
            for grp in (G, N):
                m = grp & (band == b)
                cols += [np.bincount(bi[m], weights=o[m], minlength=len(ub)), np.bincount(bi[m], weights=q[m], minlength=len(ub))]
        return np.column_stack(cols)  # per block: [O_G,b0 E_G,b0 O_N,b0 E_N,b0 | b1 | b2]
    def stats(s):
        s = s.reshape(3, 4)
        oeG, oeN = s[:, 0] / s[:, 1], s[:, 2] / s[:, 3]
        return (w @ oeG) / (w @ oeN), oeG / oeN, (s[:, 0].sum() / s[:, 1].sum()) / (s[:, 2].sum() / s[:, 3].sum())
    rng = np.random.default_rng(8902)
    res = {}
    for nm, o in (("FFW warning yield (primary)", f), ("Stage IV / ARI coverage (secondary)", y)):
        M = mats(o)
        prim, bands, unstd = stats(M.sum(0))
        boots = []
        for _ in range(5000):
            c = np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))
            boots.append(stats(c @ M))
        bp = np.array([b[0] for b in boots]); bb = np.array([b[1] for b in boots]); bu = np.array([b[2] for b in boots])
        lo, hi = np.nanpercentile(bp, [5, 95])
        res[nm] = (prim, lo, hi, bands)
        s = M.sum(0).reshape(3, 4)
        log(f"\n{nm}: standardized ratio S_G / S_N = {prim:.3f} (90% {lo:.3f} to {hi:.3f}); unstandardized aggregate ratio "
            f"{unstd:.3f} (90% {np.nanpercentile(bu, 5):.3f} to {np.nanpercentile(bu, 95):.3f})")
        for b, (lo_, hi_) in enumerate(BANDS):
            log(f"    band {lo_:.2f}-{min(hi_, 1):.2f}: G O/E {s[b, 0] / s[b, 1]:.3f} (events {int(s[b, 0])}), N O/E {s[b, 2] / s[b, 3]:.3f} "
                f"(events {int(s[b, 2])}); ratio {bands[b]:.3f} (90% {np.nanpercentile(bb[:, b], 5):.3f} to {np.nanpercentile(bb[:, b], 95):.3f})")
    prim, lo, hi, bands = res["FFW warning yield (primary)"]
    gb = [len(np.unique(blk[G & (band == b)])) for b in range(3)]
    cons = all(bands[b] < 1 for b in range(3) if gb[b] >= 10)
    verdict = "PASS" if hi < 0.70 and cons else "FAIL"
    log(f"\nB12 VERDICT: {verdict} - 90% upper bound {hi:.3f} {'<' if hi < 0.70 else '>='} 0.70; band ratios < 1 in every band "
        f"with >= 10 G blocks ({gb}): {cons}")
    reg = grid.region_of(t.lat.values, t.lon.values)
    grp5 = np.select([np.isin(reg, ["PCST", "SW", "ROCK"]), np.isin(reg, ["NGP", "SGP"])], ["WEST", "PLAINS"], reg)
    log("Breakdowns (point estimates, standardized FFW ratio with the frozen weights):")
    for nm, m in [(f"region {r}", grp5 == r) for r in ("NE", "SE", "MDWST", "PLAINS", "WEST")] + [(f"Day {d}", t.day.values == d) for d in (1, 2, 3)]:
        s = np.zeros((3, 4))
        for b in range(3):
            for j, grp in enumerate((G, N)):
                mm = m & grp & (band == b)
                s[b, 2 * j], s[b, 2 * j + 1] = f[mm].sum(), q[mm].sum()
        with np.errstate(all="ignore"):
            r_ = (w @ (s[:, 0] / s[:, 1])) / (w @ (s[:, 2] / s[:, 3]))
        log(f"    {nm:12s}: G rows {int((m & G).sum()):6d}, G events {int(s[:, 0].sum()):5d}; ratio {r_:.3f}")
    log("Limitations: cool season only; FFW issuance partly depends on radar QPE vs FFG (not independent of the meteorological "
        "inputs); B's coverage is Stage IV / ARI (not FFG / UFVS) and not independent of the score; the B regime covers ~37% of "
        "score >= .15 rows (cool-season low CAPE is common) - broader than the live gate's typical use; a pass shows a "
        "warning-yield difference only, not equal operational coverage or the correct operational category.")



def regions():
    """Reported-only addendum (forecaster, 2026-11-04): per-region standardized FFW ratio with support counts and
    7-day-block bootstrap intervals (same weights, 5,000 replicates, seed 8902 per region). Not part of the verdict."""
    t = frame(with_ffw=True)
    z = np.load(OUT / "groups.npz")
    G, N, blk, q = z["G"], z["N"], z["blk"], z["q"].astype(float)
    w = np.array(json.load(open(OUT / "weights_b8.json"))["weights"])
    f = np.nan_to_num(t.ffw.to_numpy(float))
    band = np.digitize(q, [0.25, 0.40])
    reg = grid.region_of(t.lat.values, t.lon.values)
    grp5 = np.select([np.isin(reg, ["PCST", "SW", "ROCK"]), np.isin(reg, ["NGP", "SGP"])], ["WEST", "PLAINS"], reg)
    log("\nRegional addendum (reported only, not part of the B12 verdict): standardized FFW ratio, frozen weights, 7-day blocks")
    for r in ("NE", "SE", "MDWST", "PLAINS", "WEST"):
        m = grp5 == r
        ub, bi = np.unique(blk[m & (G | N)], return_inverse=True)
        mm = m & (G | N)
        cols = []
        for b in range(3):
            for grp in (G, N):
                k = (grp & (band == b))[mm]
                cols += [np.bincount(bi[k], weights=f[mm][k], minlength=len(ub)), np.bincount(bi[k], weights=q[mm][k], minlength=len(ub))]
        M = np.column_stack(cols)

        def st(s):
            s = s.reshape(3, 4)
            with np.errstate(all="ignore"):
                return (w @ (s[:, 0] / s[:, 1])) / (w @ (s[:, 2] / s[:, 3]))
        rng = np.random.default_rng(8902)
        bs = [st(np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub)) @ M) for _ in range(5000)]
        gbl = [len(np.unique(blk[m & G & (band == b)])) for b in range(3)]
        gev = [len(np.unique(blk[m & G & (band == b) & (f > 0)])) for b in range(3)]
        log(f"  {r:6s}: ratio {st(M.sum(0)):.3f} (90% {np.nanpercentile(bs, 5):.3f} to {np.nanpercentile(bs, 95):.3f}); G rows "
            f"{int((m & G).sum())}, G blocks per band {gbl}, G blocks with FFW per band {gev}, G events {int(f[m & G].sum())}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "target":
        target()
    elif cmd == "fit":
        fit(int(sys.argv[2]), sys.argv[3])
    elif cmd == "checks":
        checks()
    elif cmd == "test":  # forecaster's go: 2026-11-04
        test()
    elif cmd == "regions":  # reported-only addendum, forecaster 2026-11-04
        regions()
