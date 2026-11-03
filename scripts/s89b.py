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
    assert "ffw" not in cols or sys.argv[1] == "test", "FFW must not be read before the test stage"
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


def frame():
    t = load_rows(FEATS + ["valid", "iy", "ix"])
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


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "target":
        target()
    elif cmd == "fit":
        fit(int(sys.argv[2]), sys.argv[3])
    elif cmd == "checks":
        checks()
    else:
        raise SystemExit("the test stage is not implemented until the forecaster's go")
