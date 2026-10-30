"""Section 68: long-history (2007-2019 GEFSv12 reforecast) test of a West forced-transport exemption from the cap
(rules: VALIDATION.md section 68).
    python -m scripts.refcst68 features   -> data/processed/refcst68_rows.parquet
    python -m scripts.refcst68 test       -> output/refcst68.txt
"""
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

from ero import config as C, grid

ROWS = C.PROCESSED / "refcst68_rows.parquet"
REPORT = C.OUTPUT / "refcst68.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
FEATS = ["apcp_mean24", "apcp_max24", "apcp_peak6", "apcp_f1in", "ivt", "cl_speed", "upslope", "cape", "pwat",
         "lat", "lon", "elev", "doy_sin", "doy_cos", "day"]
PARAMS = dict(objective="binary", num_leaves=31, min_data_in_leaf=2000, learning_rate=0.05, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, deterministic=True, num_threads=10, seed=0)
ROUNDS = 300
_S = {}
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def _static():
    if "elev" not in _S:
        from scripts.eps66 import static_elev
        from ero.features import _DX, _DY
        e = static_elev()
        e = np.where(np.isfinite(e), e, 0.0)
        _S.update(elev=e, dzdx=np.gradient(e, axis=1) / _DX, dzdy=-np.gradient(e, axis=0) / _DY, land=grid.land_mask())
        f = np.load(C.PROCESSED / "ffw_truth_hist.npz")
        _S["ffw"] = dict(zip(f["dates"].tolist(), f["obs"]))
    return _S


def one(d):
    S = _static()
    pi = C.PROCESSED / "gefs_refcst_ingr" / f"refi_{d:%Y%m%d}.npz"
    pa = C.PROCESSED / "gefs_refcst" / f"refc_{d:%Y%m%d}.npz"
    if not (pi.exists() and pa.exists()):
        return None
    zi, za = np.load(pi), np.load(pa)
    F = zi["fields"].astype(np.float32)
    names, ih = list(zi["names"]), list(zi["fhrs"])
    g = lambda n, h: F[names.index(n), ih.index(h)]
    ap = za["mem_apcp"].astype(np.float32)
    ah = list(za["fhrs"])
    L = S["land"]
    iy, ix = np.nonzero(L)
    out = []
    for day in (1, 2, 3, 4, 5):
        hs = [18 + 24 * (day - 1), 30 + 24 * (day - 1)]
        buckets = [12 + 24 * (day - 1) + 6 * k for k in (1, 2, 3, 4)]
        if not all(h in ih for h in hs) or not all(b in ah for b in buckets):
            continue
        valid = d + dt.timedelta(days=day - 1)
        vk = int(f"{valid:%Y%m%d}")
        if vk not in S["ffw"]:
            continue
        q6 = ap[:, [ah.index(b) for b in buckets]]
        tot = q6.sum(1)
        ivt, cl, ups = [], [], []
        for h in hs:
            iu = (g("q850", h) * g("u850", h) * 225 + g("q700", h) * g("u700", h) * 175 + g("q500", h) * g("u500", h) * 200) * 100 / 9.81
            iv = (g("q850", h) * g("v850", h) * 225 + g("q700", h) * g("v700", h) * 175 + g("q500", h) * g("v500", h) * 200) * 100 / 9.81
            ivt.append(np.hypot(iu, iv))
            cl.append(np.hypot((g("u700", h) + g("u500", h) + g("u300", h)) / 3, (g("v700", h) + g("v500", h) + g("v300", h)) / 3))
            ups.append(np.maximum(g("q850", h) * (g("u850", h) * S["dzdx"] + g("v850", h) * S["dzdy"]) * 1e6, 0))
        doy = valid.timetuple().tm_yday
        grids = {"apcp_mean24": tot.mean(0), "apcp_max24": tot.max(0), "apcp_peak6": q6.mean(0).max(0),
                 "apcp_f1in": (tot >= 25.4).mean(0), "ivt": np.max(ivt, 0), "cl_speed": np.mean(cl, 0), "upslope": np.max(ups, 0),
                 "cape": np.max([g("cape", h) for h in hs], 0), "pwat": np.mean([g("pwat", h) for h in hs], 0)}
        df = pd.DataFrame({k: v[iy, ix].astype(np.float32) for k, v in grids.items()})
        df["lat"], df["lon"], df["elev"] = grid.LATS[iy], grid.LONS[ix], S["elev"][iy, ix]
        df["doy_sin"], df["doy_cos"], df["day"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25), day
        df["init"], df["valid"], df["iy"], df["ix"] = int(f"{d:%Y%m%d}"), vk, iy.astype(np.int16), ix.astype(np.int16)
        df["ffw"] = S["ffw"][vk][iy, ix].astype(np.int8)
        out.append(df)
    return pd.concat(out) if out else None


def features():
    days = [dt.date(2007, 10, 1) + dt.timedelta(days=k) for k in range((dt.date(2019, 5, 31) - dt.date(2007, 10, 1)).days + 1)]
    days = [d for d in days if d.month in COOL]
    parts = []
    with ProcessPoolExecutor(6) as ex:
        for k, r in enumerate(ex.map(one, days, chunksize=8), 1):
            if r is not None:
                parts.append(r)
            if k % 250 == 0:
                print(f"  {k}/{len(days)}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    for c in FEATS:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    df.to_parquet(ROWS)
    print(f"{ROWS}: {len(df):,} rows, {df.init.nunique()} inits, FFW rate {df.ffw.mean():.4f}", flush=True)


def test():
    from sklearn.linear_model import LogisticRegression
    from scripts.fit_v12r import group_of
    log("Section 68: reforecast test of a West forced-transport cap exemption (VALIDATION.md section 68).")
    df = pd.read_parquet(ROWS)
    vd = pd.to_datetime(df.valid.astype(str))
    df["season"] = np.where(vd.dt.month >= 10, vd.dt.year, vd.dt.year - 1)
    df = df[np.isin(vd.dt.month, COOL)].reset_index(drop=True)
    df["region"] = group_of(df.lat.values, df.lon.values)
    log(f"rows {len(df):,}, inits {df.init.nunique()}, seasons {sorted(df.season.unique())}, FFW rate {df.ffw.mean():.4f}")
    p = np.full(len(df), np.nan)
    for rng_, days in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        mr = df.day.isin(days).to_numpy()
        X, y, s = df.loc[mr, FEATS].to_numpy(np.float32), df.ffw.to_numpy()[mr], df.season.to_numpy()[mr]
        pp = np.zeros(mr.sum())
        for ss in np.unique(s):
            tr, te = s != ss, s == ss
            g = np.random.default_rng(0)
            keep = tr & ((y == 1) | (g.random(len(y)) < 0.25))
            w = np.where(y[keep] == 1, 1.0, 4.0)
            b = lgb.train(PARAMS, lgb.Dataset(X[keep], y[keep], weight=w), ROUNDS)
            pp[te] = b.predict(X[te])
        p[mr] = pp
        bs = 1 - np.mean((pp - y) ** 2) / np.mean((y.mean() - y) ** 2)
        wc = (df.region.values[mr] == "WEST")
        bsw = 1 - np.mean((pp[wc] - y[wc]) ** 2) / np.mean((y[wc].mean() - y[wc]) ** 2)
        log(f"{rng_}: base LOSO BSS on FFW (raw probabilities) all {bs:.4f}, WEST {bsw:.4f}")
    df["p"] = p
    west = (df.region == "WEST").to_numpy()
    lw = west & (df.lon.to_numpy() >= -117)
    ctx = df[west]
    log(f"control-member ingredients in WEST Oct-May (context; live = 31-member mean): IVT q50/q90/q99 "
        f"{np.percentile(ctx.ivt, [50, 90, 99]).round(0)}, cloud-layer speed {np.percentile(ctx.cl_speed, [50, 90, 99]).round(1)}, "
        f"upslope {np.percentile(ctx.upslope, [50, 90, 99]).round(0)}, CAPE q90 {np.percentile(ctx.cape, 90):.0f}")
    verdicts = {}
    for rng_, days in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        dm = df.day.isin(days).to_numpy()
        for area, am in (("WEST east of 117W", lw), ("outside WEST (expected to fail)", ~west)):
            base_set = dm & am
            thr = np.percentile(df.p.values[base_set], 97)
            reg = base_set & (df.p.values >= thr) & (df.cape.values < 50) & (df.apcp_peak6.values < 25.4)
            r = df[reg].reset_index(drop=True)
            log(f"\n{rng_} {area}: regime {len(r):,} cell-days on {r.valid.nunique()} days (top-3% threshold p >= {thr:.4f}), "
                f"FFW rate {r.ffw.mean():.4f}")
            if len(r) < 200:
                log("   too few regime rows")
                continue
            x = np.log(np.clip(r.p.values, 1e-5, 1 - 1e-5) / (1 - np.clip(r.p.values, 1e-5, 1 - 1e-5)))[:, None]
            q = np.zeros(len(r))
            for ss in np.unique(r.season):
                tr, te = r.season.values != ss, r.season.values == ss
                if r.ffw.values[tr].sum() < 3:
                    q[te] = r.ffw.values[tr].mean()
                    continue
                q[te] = LogisticRegression(C=1e4).fit(x[tr], r.ffw.values[tr]).predict_proba(x[te])[:, 1]
            cands = {"F1": (r.cl_speed.values >= 20) & (r.ivt.values >= 250),
                     "F2": (r.cl_speed.values >= 20) & (r.ivt.values >= 250) & (r.upslope.values >= 200),
                     "IVT>=250 (reported)": r.ivt.values >= 250}
            blocks = ((pd.to_datetime(r.valid.astype(str)) - pd.Timestamp("2007-10-01")).dt.days // 7).to_numpy()
            for k, m in cands.items():
                if m.sum() == 0:
                    log(f"   {k}: no candidate cells")
                    continue
                oe = r.ffw.values[m].sum() / max(q[m].sum(), 1e-9)
                oe_n = r.ffw.values[~m].sum() / max(q[~m].sum(), 1e-9)
                ub, inv = np.unique(blocks, return_inverse=True)
                sy = np.bincount(inv, weights=r.ffw.values * m, minlength=len(ub))
                sq = np.bincount(inv, weights=q * m, minlength=len(ub))
                dr = np.random.default_rng(68).integers(0, len(ub), size=(2000, len(ub)))
                boot = sy[dr].sum(1) / np.maximum(sq[dr].sum(1), 1e-9)
                p05 = float(np.percentile(boot, 5))
                qual = above = 0
                per = []
                for ss in sorted(r.season.unique()):
                    ms = (r.season.values == ss) & m
                    nd = r.valid[ms].nunique()
                    v = r.ffw.values[ms].sum() / max(q[ms].sum(), 1e-9) if ms.any() else np.nan
                    if nd >= 5:
                        qual += 1
                        above += v > 1
                    per.append(f"{ss % 100:02d}-{(ss + 1) % 100:02d}: {v:.2f} ({nd}d)")
                top = ub[np.argmax(sy)]
                md = m & (blocks != top)
                oe_drop = r.ffw.values[md].sum() / max(q[md].sum(), 1e-9)
                rate_c, rate_n = r.ffw.values[m].mean(), r.ffw.values[~m].mean()
                P = [oe >= 1.25 and p05 > 1.0, qual >= 4 and above >= 0.75 * qual, rate_c >= 2 * max(rate_n, 1e-9), oe_drop >= 1.1]
                wk = pd.Timestamp("2007-10-01") + pd.Timedelta(days=7 * int(top))
                log(f"   {k}: cells {int(m.sum())} on {r.valid[m].nunique()} days, FFW hits {int(r.ffw.values[m].sum())}; "
                    f"O/E {oe:.2f} (5th pct {p05:.2f}) vs non-candidate {oe_n:.2f}; FFW rate {rate_c:.3f} vs {rate_n:.3f}; "
                    f"without week of {wk:%Y-%m-%d} O/E {oe_drop:.2f}; seasons {above}/{qual} > 1")
                log(f"      per season: " + "; ".join(per))
                log(f"      (P1) {P[0]} (P2) {P[1]} (P3) {P[2]} (P4) {P[3]} -> {'PASS' if all(P) else 'no pass'}")
                if area.startswith("WEST") and k in ("F1", "F2"):
                    verdicts[(rng_, k)] = all(P)
                    if m.any():
                        tops = r[m].groupby("valid").agg(cells=("ffw", "size"), hits=("ffw", "sum")).sort_values("hits", ascending=False).head(10)
                        log("      top candidate days (valid: cells / FFW hits): " + ", ".join(f"{v} {int(a.cells)}/{int(a.hits)}" for v, a in tops.iterrows()))
    log("")
    for (rng_, k), v in verdicts.items():
        log(f"VERDICT {rng_} {k}: {'PASS' if v else 'no pass'}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    features() if sys.argv[1] == "features" else test()
