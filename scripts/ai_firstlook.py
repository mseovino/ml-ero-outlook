"""First look: do AI / multi-model ensembles add information on top of the v1.0 blend?

Sample: Days 1-3, inits 2025-07-02 .. 2026-10-06 (AIFS ENS era), full UFVS truth. v1.0 predictions: 2025 forward test
+ 2026 (no longer a clean holdout, so this is an early read, not a validated result).
Inputs per point: smoothed v1.0 probability; AIFS ENS / IFS ENS P(24-h > 25, 50, 100 mm); AIGEFS P(> 25, 50 mm) and
member-mean QPF; each also as a 5x5 neighbourhood max (the ERO is a 40-km neighbourhood probability).
Stacking: logistic regression, leave-one-month-out CV (out-of-fold predictions only). A control model with the v1.0
probability alone (same CV) separates "recalibration" from "new information".
"""
import datetime as dt
import os

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid, verify
from ero.aiens import path as ai_path

K = ["init", "day", "iy", "ix"]
START, END = 20250702, 20261006
# sources to use (env AI_SOURCES); IFS ENS open data lands ~08:01Z, too late for an 08Z first guess
SOURCES = os.environ.get("AI_SOURCES", "aifsens_ep,ifsens_ep,aigefs").split(",")
OUT = C.OUTPUT / ("ai_firstlook" + os.environ.get("AI_TAG", ""))
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


DAYS = tuple(int(x) for x in os.environ.get("AI_DAYS", "1,2,3").split(","))
TRUTH = os.environ.get("AI_TRUTH", "ufvs_v2.npz")


def load_base():
    if os.environ.get("AI_BASE") == "d15":  # Days 1-5 model, 2025 forward test only
        df = pd.read_parquet(C.PROCESSED / "v3_d15" / "blend_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
        df = df[df.day.isin(DAYS)]
    else:
        a = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
        b = pd.read_parquet(C.OUTPUT / "sealed_2026" / "blend_pred_2026.parquet", columns=K + ["valid", "wpc_cat", "prob"])
        df = pd.concat([a, b], ignore_index=True)
    df = df[(df.init >= START) & (df.init <= END) & (df.wpc_cat >= 0)].copy()
    df["p_v1"] = verify.smooth_oof(df)
    return df


def ai_fields(init_int, day):
    """dict name -> (NY, NX) for one init/day; missing sources give NaN."""
    day = int(day)  # numpy int8 lead days overflow when converted to forecast hours
    init = dt.datetime.strptime(str(init_int), "%Y%m%d")
    out = {}
    for m in ("aifsens_ep", "ifsens_ep"):
        p = ai_path(m, init)
        if p.exists():
            with np.load(p) as z:
                thr = list(z["thresholds_mm"])
                for t in (25, 50, 100):
                    out[f"{m}_p{t}"] = z["prob"][thr.index(t), day - 1].astype(np.float32) / 100
        else:
            for t in (25, 50, 100):
                out[f"{m}_p{t}"] = np.full((grid.NY, grid.NX), np.nan, np.float32)
    p = ai_path("aigefs", init)
    if p.exists():
        with np.load(p) as z:
            fh = list(z["fhrs"])
            ii = [fh.index(f) for f in C.day_fhrs(day)]
            q = np.nan_to_num(z["mem_apcp"][:, ii].astype(np.float32)).sum(1)
        out["aigefs_p25"], out["aigefs_p50"], out["aigefs_mean"] = (q > 25).mean(0), (q > 50).mean(0), q.mean(0) / 25.4
    else:
        for k in ("aigefs_p25", "aigefs_p50", "aigefs_mean"):
            out[k] = np.full((grid.NY, grid.NX), np.nan, np.float32)
    if "gefs" in SOURCES:  # control: the same features from GEFS's own 31 members (already inside v1.0)
        from ero import gefs
        c = gefs.load_cycle(init, ext=False)
        fh = list(c["fhrs"])
        ii = [fh.index(f) for f in C.day_fhrs(day)]
        q = np.nan_to_num(c["mem_apcp"][:, ii].astype(np.float32)).sum(1)
        out["gefs_p25"], out["gefs_p50"], out["gefs_mean"] = (q > 25).mean(0), (q > 50).mean(0), q.mean(0) / 25.4
    for k in list(out):
        out[k + "_nmax"] = ndi.maximum_filter(np.nan_to_num(out[k], nan=-1), size=5, mode="nearest")
        out[k + "_nmax"] = np.where(np.isnan(out[k]), np.nan, out[k + "_nmax"])
    return out


def add_ai(df):
    cols = None
    parts = []
    for (init, day), idx in df.groupby(["init", "day"]).indices.items():
        f = ai_fields(init, day)
        cols = cols or sorted(f)
        iy, ix = df.iy.values[idx], df.ix.values[idx]
        parts.append(pd.DataFrame({c: f[c][iy, ix] for c in cols}, index=df.index[idx]))
    return df.join(pd.concat(parts)), cols


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cv_predict(df, feats):
    """Leave-one-month-out logistic stacking; returns out-of-fold probabilities."""
    X = np.column_stack([logit(df[f].fillna(0).to_numpy()) if not f.endswith("mean") and "mean_" not in f
                         else df[f].fillna(0).to_numpy() for f in feats])
    y = df.label.to_numpy()
    month = (df.valid // 100).to_numpy()
    oof = np.zeros(len(df))
    for m in np.unique(month):
        tr, te = month != m, month == m
        # downsample negatives for speed, reweight to keep calibration
        neg = np.where(tr & (y == 0))[0]
        keep = np.concatenate([np.where(tr & (y == 1))[0], rng.choice(neg, size=min(len(neg), 400_000), replace=False)])
        w = np.where(y[keep] == 1, 1.0, len(neg) / min(len(neg), 400_000))
        lr = LogisticRegression(C=1.0, max_iter=500).fit(X[keep], y[keep], sample_weight=w)
        oof[te] = lr.predict_proba(X[te])[:, 1]
    return oof


def bss(t, col):
    return 1 - t[col].sum() / t.e_c.sum()


def boot(per, a, b, n=1000):
    days = per.index.to_numpy()
    bl = [days[i:i + 14] for i in range(0, len(days), 14)]
    return np.mean([bss(s, a) > bss(s, b) for s in
                    (per.loc[np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])] for _ in range(n))])


def main():
    df = load_base()
    z = np.load(C.PROCESSED / TRUTH)
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    df = df[df.valid.isin(list(U))].copy()
    lab = np.empty(len(df), np.int8)
    for v, idx in df.groupby("valid").indices.items():
        lab[idx] = U[v][df.iy.values[idx], df.ix.values[idx]]
    df["label"] = lab
    df, ai_cols = add_ai(df)
    ai_cols = [c for c in ai_cols if c.split("_p")[0].split("_mean")[0] in SOURCES or
               any(c.startswith(src + "_") for src in SOURCES)]
    print("using", ai_cols, flush=True)
    print(f"rows {len(df):,}; days {df.valid.nunique()}; AI coverage: " + ", ".join(
        f"{c} {df[c].notna().mean():.0%}" for c in ai_cols if not c.endswith("_nmax") and c.endswith(("p25", "p50"))),
        flush=True)
    df["clim"] = verify._climatology(df)
    df["wpc"] = df.groupby(["day", "wpc_cat"]).label.transform("mean")
    lines = ["# AI / multi-model ensemble first look (full UFVS; leave-one-month-out stacking)\n",
             f"\nSample: inits {START}..{END}, {df.valid.nunique()} valid days, Days 1-3.\n"]
    for day in DAYS:
        d = df[df.day == day].copy()
        d["p_ctrl"] = cv_predict(d, ["p_v1"])
        d["p_stack"] = cv_predict(d, ["p_v1"] + ai_cols)
        d["p_aionly"] = cv_predict(d, ai_cols)
        y = d.label.astype(float)
        for c in ("p_v1", "p_ctrl", "p_stack", "p_aionly", "wpc"):
            d["e_" + c] = (d[c] - y) ** 2
        d["e_c"] = (d.clim - y) ** 2
        per = d.groupby("valid")[[c for c in d if c.startswith("e_")]].sum()
        p = boot(per, "e_p_stack", "e_p_ctrl")
        mon = per.groupby(per.index // 100).apply(lambda t: bss(t, "e_p_stack") > bss(t, "e_p_ctrl"))
        lines.append(f"\n**Day {day}** BSS: v1.0 {bss(per, 'e_p_v1'):.3f} | v1.0 recalibrated (control) "
                     f"{bss(per, 'e_p_ctrl'):.3f} | **v1.0 + AI {bss(per, 'e_p_stack'):.3f}** | AI alone "
                     f"{bss(per, 'e_p_aionly'):.3f} | WPC best-case {bss(per, 'e_wpc'):.3f}. "
                     f"P(v1.0+AI > control) {p:.0%}; months better {mon.sum()}/{len(mon)}\n")
        print(lines[-1], flush=True)
        d[K + ["valid", "label", "p_v1", "p_ctrl", "p_stack"]].to_parquet(OUT / f"oof_day{day}.parquet")
    (OUT / "ai_firstlook.md").write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
