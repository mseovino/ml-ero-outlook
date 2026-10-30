"""Section 64: long-history check of the cool-season West corrections vs PW anomaly (VALIDATION.md section 64).

    python -m scripts.longhist64            # Days 1-3 and, when data/processed/oof45_s64.parquet exists, Days 4-5

Output: output/longhist64.txt
"""
import datetime as dt

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts.fit_v12r import group_of

OUT = C.OUTPUT / "longhist64.txt"
COLS = ["pwat_anom", "cape_max", "qpf_mean6max", "ivt_max", "ante_q72_mean"]
KEY = ["init", "valid", "day", "iy", "ix"]
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
START, END = 20211001, 20250630          # four cool seasons, before the live rules' fit window
LATE = (20251001, 20251231)              # inside the fit window: reported separately
ABIN = [(-99, 1), (1, 2), (2, 3), (3, 99)]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load(rng_):
    if rng_ == "Days 1-3":
        o = pd.read_parquet(C.PROCESSED / "oof.parquet")
        d = pd.read_parquet(C.PROCESSED / "dataset.parquet", columns=KEY + COLS)
    else:
        o = pd.read_parquet(C.PROCESSED / "oof45_s64.parquet")
        d = ds.dataset(C.PROCESSED / "dataset_d15m.parquet").to_table(
            columns=KEY + COLS, filter=ds.field("day").isin([4, 5])).to_pandas()
    same = all((o[k].to_numpy() == d[k].to_numpy()).all() for k in KEY)
    log(f"{rng_}: OOF rows {len(o):,}, row-aligned with dataset: {same}")
    if not same:
        raise SystemExit("not row-aligned; stopping")
    for c in COLS:
        o[c] = d[c].to_numpy()
    del d
    lat, lon = grid.LATS[o.iy.values], grid.LONS[o.ix.values]
    month = (o.valid.values // 100) % 100
    land = grid.land_mask()[o.iy.values, o.ix.values]
    keep = (group_of(lat, lon) == "WEST") & land & np.isin(month, COOL)
    o = o[keep].reset_index(drop=True)
    o["lon"] = grid.LONS[o.ix.values]
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    y = np.full(len(o), np.nan)
    for v, idx in o.groupby("valid").indices.items():
        if int(v) in F:
            y[idx] = F[int(v)][o.iy.values[idx], o.ix.values[idx]]
    o["ffw"] = y
    vd = pd.to_datetime(o.valid.astype(str))
    o["season"] = np.where(vd.dt.month >= 10, vd.dt.year, vd.dt.year - 1)
    o["block"] = (vd - pd.Timestamp("2021-10-01")).dt.days // 7
    return o[np.isfinite(o.ffw)].reset_index(drop=True)


def regimes(o):
    with np.errstate(invalid="ignore"):
        rw = (o.prob >= 0.05) & (o.cape_max < 500)
        rg = (o.prob >= 0.15) & (o.cape_max < 50) & (o.qpf_mean6max < 25.4) & (o.lon >= -117)
    return {"R-W": rw.to_numpy(), "R-G": rg.to_numpy()}


def loso_q(r, truth, late=None):
    """Anomaly-blind recalibration q = sigmoid(a + b logit p), leave-one-season-out on the primary rows; late rows
    (if given) predicted by the fit on all primary rows."""
    q = np.full(len(r), np.nan)
    x = lg(r.prob.to_numpy())[:, None]
    yv = r[truth].to_numpy().astype(int)
    for s in np.unique(r.season):
        tr, te = r.season.to_numpy() != s, r.season.to_numpy() == s
        q[te] = LogisticRegression(C=1e4).fit(x[tr], yv[tr]).predict_proba(x[te])[:, 1]
    ql = None
    if late is not None and len(late):
        m = LogisticRegression(C=1e4).fit(x, yv)
        ql = m.predict_proba(lg(late.prob.to_numpy())[:, None])[:, 1]
    return q, ql


def oe(y, q):
    return y.sum() / max(q.sum(), 1e-9)


def analyse(o, rng_):
    prim = o[(o.valid >= START) & (o.valid <= END)].reset_index(drop=True)
    late = o[(o.valid >= LATE[0]) & (o.valid <= LATE[1])].reset_index(drop=True)
    log(f"{rng_}: WEST cool-season land rows {len(prim):,} ({prim.valid.nunique()} valid days, seasons "
        f"{sorted(prim.season.unique())}); late Oct-Dec 2025 rows {len(late):,}")
    log(f"   PW anomaly distribution (all rows): >=2 sd {np.mean(prim.pwat_anom >= 2):.4f}, >=3 sd "
        f"{np.mean(prim.pwat_anom >= 3):.4f}")
    rgP, rgL = regimes(prim), regimes(late)
    verdict = {}
    for name in ("R-W", "R-G"):
        r = prim[rgP[name]].reset_index(drop=True)
        rl = late[rgL[name]].reset_index(drop=True)
        log(f"\n{rng_} {name}: {len(r):,} cell-days on {r.valid.nunique()} valid days; FFW rate {r.ffw.mean():.4f}, "
            f"official rate {r.label.mean():.4f}, mean base {r.prob.mean():.3f}")
        if len(r) < 100:
            log("   too few rows; fail (insufficient)")
            verdict[name] = False
            continue
        res = {}
        for truth in ("ffw", "label"):
            q, ql = loso_q(r, truth, rl)
            r[f"q_{truth}"] = q
            if ql is not None:
                rl[f"q_{truth}"] = ql
        hi = (r.pwat_anom >= 2).to_numpy()
        log("   anomaly bin   cells   days  base   q_ffw  FFW obs  O/E ffw | q_off  off obs  O/E off")
        for lo, up in ABIN:
            m = ((r.pwat_anom >= lo) & (r.pwat_anom < up)).to_numpy()
            if not m.any():
                log(f"   [{lo:>3},{up:>3})   0")
                continue
            log(f"   [{lo:>3},{up:>3}) {m.sum():7d} {r.valid[m].nunique():6d} {r.prob[m].mean():.3f}  {r.q_ffw[m].mean():.4f} "
                f" {r.ffw[m].mean():.4f}   {oe(r.ffw[m], r.q_ffw[m]):5.2f}  | {r.q_label[m].mean():.4f} "
                f"{r.label[m].mean():.4f}   {oe(r.label[m], r.q_label[m]):5.2f}")
        oe_hi = oe(r.ffw[hi], r.q_ffw[hi])
        oe_lo = oe(r.ffw[~hi], r.q_ffw[~hi])
        # (P1) 7-day-block bootstrap of O/E(high)
        blocks = r.block.to_numpy()
        ub, inv = np.unique(blocks, return_inverse=True)
        sy = np.bincount(inv, weights=r.ffw.to_numpy() * hi, minlength=len(ub))
        sq = np.bincount(inv, weights=r.q_ffw.to_numpy() * hi, minlength=len(ub))
        g = np.random.default_rng(64)
        draws = g.integers(0, len(ub), size=(2000, len(ub)))
        boot = sy[draws].sum(1) / np.maximum(sq[draws].sum(1), 1e-9)
        p05 = float(np.percentile(boot, 5))
        P1 = oe_hi >= 1.25 and p05 > 1.0
        log(f"   FFW O/E high (>= 2 sd) {oe_hi:.2f} (bootstrap 5th pct {p05:.2f}, 95th {np.percentile(boot, 95):.2f}); "
            f"O/E < 2 sd {oe_lo:.2f}; high cells {hi.sum()}, high FFW hits {int(r.ffw[hi].sum())}")
        # (P2) per season
        qual, above = 0, 0
        for s in sorted(r.season.unique()):
            ms = (r.season == s).to_numpy()
            mh = ms & hi
            nd = r.valid[mh].nunique()
            ok = nd >= 5
            v = oe(r.ffw[mh], r.q_ffw[mh]) if mh.any() else np.nan
            qual += ok
            above += ok and v > 1
            log(f"   season {s}-{(s + 1) % 100:02d}: high cells {mh.sum():6d} on {nd:3d} days, FFW hits "
                f"{int(r.ffw[mh].sum()):4d}, O/E {v:.2f}{'' if ok else '  (not qualifying)'}; all-anomaly O/E "
                f"{oe(r.ffw[ms], r.q_ffw[ms]):.2f}")
        P2 = qual >= 3 and above >= 3 and above >= 0.75 * qual
        # (P3) official label
        oe_off = oe(r.label[hi], r.q_label[hi])
        P3 = oe_off >= 1.0
        # (P4) drop the block with most high-anomaly FFW hits
        top = ub[np.argmax(sy)]
        md = hi & (blocks != top)
        oe_drop = oe(r.ffw[md], r.q_ffw[md])
        P4 = oe_drop >= 1.1
        wk = pd.Timestamp("2021-10-01") + pd.Timedelta(days=7 * int(top))
        log(f"   (P1) {P1}; (P2) {P2} ({above}/{qual} qualifying seasons > 1); (P3) official O/E high {oe_off:.2f} -> "
            f"{P3}; (P4) without the week of {wk:%Y-%m-%d} ({int(sy.max())} hits) O/E {oe_drop:.2f} -> {P4}")
        verdict[name] = bool(P1 and P2 and P3 and P4)
        log(f"   VERDICT {rng_} {name}: {'PASS' if verdict[name] else 'no pass'}")
        if len(rl) and "q_ffw" in rl:
            hl = (rl.pwat_anom >= 2).to_numpy()
            log(f"   late Oct-Dec 2025 (fit window, descriptive): {len(rl)} cells, high {hl.sum()} on "
                f"{rl.valid[hl].nunique()} days, FFW hits {int(rl.ffw[hl].sum())}, O/E high "
                f"{oe(rl.ffw[hl], rl.q_ffw[hl]) if hl.any() else np.nan:.2f}, O/E other "
                f"{oe(rl.ffw[~hl], rl.q_ffw[~hl]) if (~hl).any() else np.nan:.2f}")
        # descriptive: IVT and antecedent bins
        for col, bins in (("ivt_max", [(0, 250), (250, 500), (500, 750), (750, 1e9)]),
                          ("ante_q72_mean", None)):
            v = r[col].to_numpy()
            if bins is None:
                qs = np.nanpercentile(v, [50, 75, 90])
                bins = [(-1e9, qs[0]), (qs[0], qs[1]), (qs[1], qs[2]), (qs[2], 1e9)]
            parts = []
            for lo, up in bins:
                m = (v >= lo) & (v < up)
                parts.append(f"[{lo:.4g},{up:.4g}) n={m.sum()} O/E {oe(r.ffw[m], r.q_ffw[m]) if m.any() else np.nan:.2f}")
            log(f"   by {col}: " + "; ".join(parts))
        # high-anomaly regime days
        dd = r[hi].groupby("valid").agg(cells=("ffw", "size"), hits=("ffw", "sum"), base=("prob", "max"),
                                        anom=("pwat_anom", "max"), q=("q_ffw", "sum")).sort_values("cells", ascending=False)
        log(f"   high-anomaly regime days ({len(dd)}), top 20 by cells: valid cells hits expected(q) max-base max-anom")
        for v, row in dd.head(20).iterrows():
            log(f"     {v} {int(row.cells):4d} {int(row.hits):4d} {row.q:6.1f} {row.base:.2f} {row.anom:.1f}")
    # WPC comparison (descriptive; never a model input)
    w = prim.wpc_cat.to_numpy() >= 2
    hiall = (prim.pwat_anom >= 2).to_numpy()
    for lab_, m in (("PW >= 2 sd", w & hiall), ("PW < 2 sd", w & ~hiall)):
        log(f"WPC SLGT+ (wpc_cat >= 2) WEST cool season, {lab_}: {m.sum()} cell-days on {prim.valid[m].nunique()} days, "
            f"FFW hit {prim.ffw[m].mean() if m.any() else np.nan:.3f}")
    return verdict


def main():
    log(f"Section 64 long-history check (VALIDATION.md), run {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%MZ}")
    out = {}
    for rng_ in ("Days 1-3", "Days 4-5"):
        if rng_ == "Days 4-5" and not (C.PROCESSED / "oof45_s64.parquet").exists():
            log("Days 4-5: OOF not built yet; skipped")
            continue
        log("")
        out[rng_] = analyse(load(rng_), rng_)
        OUT.write_text("\n".join(lines) + "\n")
    log("")
    for rng_, v in out.items():
        for name, ok in v.items():
            log(f"SUMMARY {rng_} {name}: {'PASS' if ok else 'no pass'}")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
