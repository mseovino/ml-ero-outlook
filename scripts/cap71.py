"""Section 71: doctrine D2b non-inferiority check, D2b + D3(a) reported (rules: VALIDATION.md section 71, DOCTRINE.md).
16-month live set, section 67 machinery; capped cells -> min(pre-cap, 0.39) (D2b; a categorical ceiling), WET capped
cells unlimited (D2b+a, reported only).
    V2A_TAG=2run python -m scripts.cap71   -> output/cap71.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "cap71.txt"
PCACHE = C.PROCESSED / "refcst70_base_p.npy"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
CANDS = ("D2b", "D2b+a")
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


class Wet:
    """WET / WET60 / WET3x grids per 00Z init from the section 40 Stage IV daily cell file; days past the end of that
    file are computed in memory (the file is not rewritten)."""

    def __init__(self):
        from scripts.build_dryness import Dryness, _cell_mean
        self.D, self._cm, self.extra, self.cache = Dryness(), _cell_mean, {}, {}

    def _sum(self, last, w):
        D = self.D
        k = (last - D.d0).days
        if k < len(D.q):
            return D.sum[w][k]
        rows = []
        for j in range(w):
            d = last - dt.timedelta(days=j)
            kk = (d - D.d0).days
            if kk < len(D.q):
                rows.append(D.q[kk])
                continue
            if d not in self.extra:
                self.extra[d] = self._cm(d)
            rows.append(self.extra[d] if self.extra[d] is not None else np.full(D.q.shape[1], np.nan, np.float32))
        q = np.array(rows)
        c = np.isfinite(q).sum(0)
        return np.where(c >= 0.8 * w, np.nansum(q, 0) * w / np.maximum(c, 1), np.nan)

    def raw(self, init):
        d = dt.date(init // 10000, init // 100 % 100, init % 100)
        last = d - dt.timedelta(days=2)
        out = {}
        for w in (30, 60):
            out[w] = (self._sum(last, w).reshape(grid.NY, grid.NX), self.D.normal[w][last.timetuple().tm_yday].reshape(grid.NY, grid.NX))
        return out

    def grids(self, init):
        init = int(init)
        if init not in self.cache:
            r = self.raw(init)
            (s30, n30), (s60, n60) = r[30], r[60]
            with np.errstate(invalid="ignore"):
                self.cache[init] = {"WET": (s30 >= 2 * n30) & (s30 >= 25.4), "WET60": (s60 >= 2 * n60) & (s60 >= 25.4),
                                    "WET3x": (s30 >= 3 * n30) & (s30 >= 25.4)}
        return self.cache[init]

    def rows(self, init, iy, ix):
        out = {k: np.zeros(len(init), bool) for k in ("WET", "WET60", "WET3x")}
        for i, idx in pd.Series(np.asarray(init).astype(np.int64)).groupby(np.asarray(init).astype(np.int64)).indices.items():
            g = self.grids(int(i))
            for k in out:
                out[k][idx] = g[k][iy[idx], ix[idx]]
        return out


_FA = {}


def fa_rows(valid, iy, ix):
    """Areal Flood Warning (FA.W) cells for each row (data/processed/fa_truth.npz; expanded-flooding view)."""
    if not _FA:
        f = np.load(C.PROCESSED / "fa_truth.npz")
        _FA.update(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    out = np.zeros(len(valid), bool)
    v_ = np.asarray(valid).astype(np.int64)
    for v, idx in pd.Series(v_).groupby(v_).indices.items():
        if int(v) in _FA:
            out[idx] = _FA[int(v)][np.asarray(iy)[idx], np.asarray(ix)[idx]]
    return out


def ni(T1, T0, m, seed=71):
    """Non-inferiority: delta = BSS(doctrine) - BSS(baseline) with a 14-day block bootstrap (as p_worse).
    Returns (delta, q05, q50, q95, P(delta < -m), n days, n blocks)."""
    j = T1.join(T0, lsuffix="_n", rsuffix="_o")
    days = np.sort(j.index.get_level_values("valid").unique().to_numpy())
    bl = [days[i:i + 14] for i in range(0, len(days), 14)]
    v = j.index.get_level_values("valid").to_numpy()
    pos = {d: k // 14 for k, d in enumerate(days)}
    b = np.array([pos[x] for x in v])
    sums = np.zeros((len(bl), 4))
    for c, col in enumerate(("e_n", "ec_n", "e_o", "ec_o")):
        sums[:, c] = np.bincount(b, weights=j[col].to_numpy(), minlength=len(bl))
    g = np.random.default_rng(seed)
    pick = g.integers(0, len(bl), size=(2000, len(bl)))
    S = sums[pick].sum(1)
    d = (1 - S[:, 0] / S[:, 1]) - (1 - S[:, 2] / S[:, 3])
    d0 = (1 - j.e_n.sum() / j.ec_n.sum()) - (1 - j.e_o.sum() / j.ec_o.sum())
    return d0, *np.percentile(d, [5, 50, 95]), float(np.mean(d < -m)), len(days), len(bl)


def oe_measures(r, q, m, tag, verdict=False):
    """Section 68 measures for candidate mask m in regime frame r (wetness-blind recalibrated q). Returns pass bool."""
    if m.sum() == 0:
        log(f"   {tag}: no candidate cells")
        return False
    blocks = ((pd.to_datetime(r.valid.astype(int).astype(str)) - pd.Timestamp("2007-10-01")).dt.days // 7).to_numpy()
    y = r.ffw.values
    oe = y[m].sum() / max(q[m].sum(), 1e-9)
    oe_n = y[~m].sum() / max(q[~m].sum(), 1e-9)
    ub, inv = np.unique(blocks, return_inverse=True)
    sy = np.bincount(inv, weights=y * m, minlength=len(ub))
    sq = np.bincount(inv, weights=q * m, minlength=len(ub))
    dr = np.random.default_rng(68).integers(0, len(ub), size=(2000, len(ub)))
    boot = sy[dr].sum(1) / np.maximum(sq[dr].sum(1), 1e-9)
    p05 = float(np.percentile(boot, 5))
    qual = above = 0
    per = []
    for ss in sorted(r.season.unique()):
        ms = (r.season.values == ss) & m
        nd = r.valid[ms].nunique()
        v = y[ms].sum() / max(q[ms].sum(), 1e-9) if ms.any() else np.nan
        if nd >= 5:
            qual += 1
            above += v > 1
        per.append(f"{ss % 100:02d}-{(ss + 1) % 100:02d}: {v:.2f} ({nd}d)")
    top = ub[np.argmax(sy)]
    md = m & (blocks != top)
    oe_drop = y[md].sum() / max(q[md].sum(), 1e-9)
    rate_c, rate_n = y[m].mean(), y[~m].mean()
    P = [oe >= 1.25 and p05 > 1.0, qual >= 4 and above >= 0.75 * qual, rate_c >= 2 * max(rate_n, 1e-9), oe_drop >= 1.1]
    wk = pd.Timestamp("2007-10-01") + pd.Timedelta(days=7 * int(top))
    log(f"   {tag}: cells {int(m.sum())} ({m.mean():.0%} of regime) on {r.valid[m].nunique()} days, FFW hits {int(y[m].sum())}; "
        f"O/E {oe:.2f} (5th pct {p05:.2f}) vs non-candidate {oe_n:.2f}; FFW rate {rate_c:.3f} vs {rate_n:.3f}; "
        f"without week of {wk:%Y-%m-%d} O/E {oe_drop:.2f}; seasons {above}/{qual} > 1")
    log("      per season: " + "; ".join(per))
    log(f"      (P1) {P[0]} (P2) {P[1]} (P3) {P[2]} (P4) {P[3]} -> {'PASS' if all(P) else 'no pass'}")
    if verdict:
        tops = r[m].groupby("valid").agg(cells=("ffw", "size"), hits=("ffw", "sum")).sort_values("hits", ascending=False).head(10)
        log("      top WET days (valid: cells / FFW hits): " + ", ".join(f"{int(v)} {int(a.cells)}/{int(a.hits)}" for v, a in tops.iterrows()))
    return all(P)


def part_a(wet):
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from scripts import refcst68 as R68
    from scripts.fit_v12r import group_of
    log("Part A: 2007-10 .. 2019-05 reforecast (section 68 base model, regimes, measures)")
    df = pd.read_parquet(R68.ROWS)
    vd = pd.to_datetime(df.valid.astype(int).astype(str))
    df["season"] = np.where(vd.dt.month >= 10, vd.dt.year, vd.dt.year - 1)
    df = df[np.isin(vd.dt.month, COOL)].reset_index(drop=True)
    df["region"] = group_of(df.lat.values, df.lon.values)
    if PCACHE.exists() and len(np.load(PCACHE)) == len(df):
        p = np.load(PCACHE).astype(float)
        log(f"base probabilities from cache {PCACHE.name}")
    else:
        p = np.full(len(df), np.nan)
        for rng_, days in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
            mr = df.day.isin(days).to_numpy()
            X, y, s = df.loc[mr, R68.FEATS].to_numpy(np.float32), df.ffw.to_numpy()[mr], df.season.to_numpy()[mr]
            pp = np.zeros(mr.sum())
            for ss in np.unique(s):
                tr, te = s != ss, s == ss
                g = np.random.default_rng(0)
                keep = tr & ((y == 1) | (g.random(len(y)) < 0.25))
                w = np.where(y[keep] == 1, 1.0, 4.0)
                b = lgb.train(R68.PARAMS, lgb.Dataset(X[keep], y[keep], weight=w), R68.ROUNDS)
                pp[te] = b.predict(X[te])
                print(f"  {rng_} season {ss} done", flush=True)
            p[mr] = pp
        np.save(PCACHE, p.astype(np.float32))
        p = p.astype(np.float32).astype(float)
    df["p"] = p
    west = (df.region == "WEST").to_numpy()
    lw = west & (df.lon.to_numpy() >= -117)
    W = wet.rows(df.init.values, df.iy.values.astype(int), df.ix.values.astype(int))
    verdicts = {}
    for rng_, days in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        dm = df.day.isin(days).to_numpy()
        for area, am in (("WEST", lw), ("outside", ~west)):
            base_set = dm & am
            thr = np.percentile(df.p.values[base_set], 97)
            reg = base_set & (df.p.values >= thr) & (df.cape.values < 50) & (df.apcp_peak6.values < 25.4)
            r = df[reg].reset_index(drop=True)
            log(f"\n{rng_} {'WEST east of 117W' if area == 'WEST' else 'outside WEST'}: regime {len(r):,} cell-days on "
                f"{r.valid.nunique()} days (top-3% p >= {thr:.4f}), FFW rate {r.ffw.mean():.4f}")
            if rng_ == "Days 1-3" and area == "WEST" and (len(r) != 80902 or r.valid.nunique() != 1199):
                log("REPRODUCTION FAILED (section 68: 80,902 cell-days on 1,199 days) - test stops")
                REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
                raise SystemExit(1)
            x = np.log(np.clip(r.p.values, 1e-5, 1 - 1e-5) / (1 - np.clip(r.p.values, 1e-5, 1 - 1e-5)))[:, None]
            q = np.zeros(len(r))
            for ss in np.unique(r.season):
                tr, te = r.season.values != ss, r.season.values == ss
                if r.ffw.values[tr].sum() < 3:
                    q[te] = r.ffw.values[tr].mean()
                    continue
                q[te] = LogisticRegression(C=1e4).fit(x[tr], r.ffw.values[tr]).predict_proba(x[te])[:, 1]
            for k in ("WET", "WET60", "WET3x"):
                m = W[k][reg]
                ok = oe_measures(r, q, m, k if k == "WET" else f"{k} (reported)", verdict=(k == "WET"))
                if k == "WET":
                    verdicts[(rng_, area)] = ok
    log("")
    for (rng_, area), v in verdicts.items():
        log(f"PART A {rng_} {area}: {'PASS' if v else 'no pass'}")
    return verdicts


def analogue_2125(wet):
    """Descriptive: 2021-09 .. 2025-06 GEFS-only OOF capped-regime analogue (as section 67), WET vs not."""
    import pyarrow.dataset as ds
    from sklearn.linear_model import LogisticRegression
    from scripts.fit_v12r import group_of
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    cols = ["init", "valid", "day", "iy", "ix", "cape_max", "qpf_mean6max"]
    for rng_, oof, src, days in (("Days 1-3", "oof.parquet", "dataset.parquet", None), ("Days 4-5", "oof45_s64.parquet", "dataset_d15m.parquet", [4, 5])):
        o = pd.read_parquet(C.PROCESSED / oof, columns=["init", "day", "iy", "ix", "prob"])
        flt = (ds.field("init") >= 20210901) & (ds.field("init") <= 20250630)
        if days:
            flt = flt & ds.field("day").isin(days)
        d = ds.dataset(C.PROCESSED / src).to_table(columns=cols, filter=flt).to_pandas().merge(o, on=["init", "day", "iy", "ix"], how="inner")
        lon = grid.LONS[d.ix.values]
        reg = group_of(grid.LATS[d.iy.values], lon)
        with np.errstate(invalid="ignore"):
            rg = (d.prob >= 0.15) & (d.cape_max < 50) & (d.qpf_mean6max < 25.4) & ~((reg == "WEST") & (lon < -117))
        r = d[rg.to_numpy()].reset_index(drop=True)
        y = np.full(len(r), np.nan)
        for v, idx in r.groupby("valid").indices.items():
            if int(v) in F:
                y[idx] = F[int(v)][r.iy.values[idx], r.ix.values[idx]]
        r["ffw"] = y
        r = r[np.isfinite(r.ffw)].reset_index(drop=True)
        vd = pd.to_datetime(r.valid.astype(str))
        season = np.where(vd.dt.month >= 10, vd.dt.year, vd.dt.year - 1)
        x = np.log(np.clip(r.prob.to_numpy(), 1e-4, 1 - 1e-4) / (1 - np.clip(r.prob.to_numpy(), 1e-4, 1 - 1e-4)))[:, None]
        q = np.zeros(len(r))
        for s in np.unique(season):
            tr, te = season != s, season == s
            q[te] = LogisticRegression(C=1e4).fit(x[tr], r.ffw.values[tr].astype(int)).predict_proba(x[te])[:, 1]
        cool = np.isin(vd.dt.month.to_numpy(), COOL)
        regr = group_of(grid.LATS[r.iy.values], grid.LONS[r.ix.values])
        ex = wet.rows(r.init.values, r.iy.values, r.ix.values)["WET"]
        parts = []
        for nm, m in (("all", np.ones(len(r), bool)), ("cool", cool), ("WEST cool", cool & (regr == "WEST")),
                      ("outside WEST", regr != "WEST")):
            a, b = m & ex, m & ~ex
            parts.append(f"{nm}: WET n={a.sum()} hits {int(r.ffw[a].sum())} O/E {r.ffw[a].sum() / max(q[a].sum(), 1e-9):.2f} "
                         f"| not WET O/E {r.ffw[b].sum() / max(q[b].sum(), 1e-9):.2f}")
        log(f"2021-25 analogue {rng_} (descriptive) capped-regime cells {len(r):,}: " + "; ".join(parts))


def views(fr, capm, pre, imp, ffw, rep, fa, v2w, slg, wetm, rng_):
    """Capped cells by pre-cap probability bin on the three verification views (+ warning-type breakdown), vs ordinary SLGT+."""
    from scripts.fit_v12r import group_of  # noqa: F401
    imp, ffw, rep, fa, v2w = (np.asarray(x).astype(bool) for x in (imp, ffw, rep, fa, v2w))
    reg = fr.region.to_numpy()
    cool = np.isin(fr.month.to_numpy(), COOL)
    def row(nm, m):
        n = int(m.sum())
        if n == 0:
            return f"   {nm:34s} n=0"
        return (f"   {nm:34s} n={n:5d} days {fr.valid[m].nunique():3d} | primary {imp[m].mean():.3f} | expanded {(imp | fa)[m].mean():.3f} | "
                f"FFW-only {(ffw & ~fa)[m].mean():.3f} FA-only {(fa & ~ffw)[m].mean():.3f} both {(ffw & fa)[m].mean():.3f} "
                f"report {rep[m].mean():.3f} report-no-warning {(rep & ~ffw & ~fa)[m].mean():.3f} | v2w {v2w[m].mean():.3f}")
    log(f"{rng_} verification views of capped cells by pre-cap probability (what the 0.39 ceiling acts on):")
    for lo, hi in ((0.15, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 1.01)):
        log(row(f"capped, pre-cap [{lo:.2f},{hi:.2f})", capm & (pre >= lo) & (pre < hi)))
    for nm, m in (("capped, all", capm), ("capped, WET", capm & wetm), ("capped, WEST cool", capm & (reg == "WEST") & cool),
                  ("capped, outside WEST", capm & (reg != "WEST")), ("ordinary SLGT+ (not capped)", slg & ~capm)):
        log(row(nm, m))
    log(f"   coverage of capped cells by region x season: " + ", ".join(
        f"{r} cool {int((capm & (reg == r) & cool).sum())}/warm {int((capm & (reg == r) & ~cool).sum())}" for r in REGS))


def main():
    from shapely import STRtree, points
    from sklearn.metrics import roc_auc_score
    from scripts import fit_v12, fit_v20, hfa
    from scripts.cap69 import regime_map
    from scripts.d45_fixes import COOL as COOL45, frame45, gap45, west_summer_pod45
    from scripts.doctrine_gate import gates, west_summer_pod
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.early_detect_smallarea import small_rule
    from scripts.ec_instability import deployed
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.report_data import PP_SIGMA
    from scripts.stack_alternatives import lr_fit
    from scripts.system_scorecard import cat_of, systems_for
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 71: doctrine D2b non-inferiority check; D2b + D3(a) reported (VALIDATION.md section 71).")
    wet = Wet()
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    month = (df.valid // 100 % 100).to_numpy()
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    grp = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])

    def describe(rng_, capm, wetm, region, mon, lab, v2w, slg):
        nw = capm & wetm
        log(f"{rng_}: WET {int(nw.sum())} of {int(capm.sum())} capped rows (" + ", ".join(
            f"{r} {int((nw & (region == r)).sum())}/{int((capm & (region == r)).sum())}" for r in REGS) +
            f"; cool {int((nw & np.isin(mon, COOL)).sum())}/{int((capm & np.isin(mon, COOL)).sum())})")
        for nm, m in (("all", np.ones(len(capm), bool)), ("WEST", region == "WEST"), ("WEST cool", (region == "WEST") & np.isin(mon, COOL))):
            a, b = capm & wetm & m, capm & ~wetm & m
            log(f"   {nm}: impact hit WET {lab[a].mean() if a.any() else np.nan:.3f} (n={int(a.sum())}) vs not WET "
                f"{lab[b].mean() if b.any() else np.nan:.3f} (n={int(b.sum())}) vs ordinary SLGT+ {lab[slg & ~capm & m].mean():.3f}; "
                f"v2w {v2w[a].mean() if a.any() else np.nan:.3f} / {v2w[b].mean() if b.any() else np.nan:.3f} / {v2w[slg & ~capm & m].mean():.3f}")

    # ---------------- Days 1-3
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    conv, _, _ = gates(fr, pre[fr.k.values], sev)
    cur = pre.copy(); cur[fr.k.values[conv]] = 0.14
    ref = np.load(C.PROCESSED / "early_detect_preds_s60_current.npz")["p_v20"]
    both = np.isfinite(cur) & np.isfinite(ref)
    log(f"reproduction Days 1-3 (current vs section 60 current): max |diff| {np.max(np.abs(cur[both] - ref[both])):.2e}")
    lab, ffw13, rep13 = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    pk = pre[fr.k.values]
    wet13 = wet.rows(fr.init.values, fr.iy.values, fr.ix.values)["WET"]
    west13 = (fr.region == "WEST").to_numpy()
    frm = fr.month.to_numpy()
    describe("Days 1-3", conv, wet13, fr.region.to_numpy(), frm, lab, yw[fr.k.values], cur[fr.k.values] >= 0.15)
    fa13 = fa_rows(fr.valid.values, fr.iy.values, fr.ix.values)
    views(fr, conv, pk, lab, ffw13, rep13, fa13, yw[fr.k.values], cur[fr.k.values] >= 0.15, wet13, "Days 1-3")
    cands13, nex13 = {}, {}
    for k in CANDS:
        q = np.minimum(pk, 0.39)
        if k == "D2b+a":
            q = np.where(wet13, pk, q)
        a = cur.copy(); a[fr.k.values[conv]] = q[conv]
        ch = conv & (q >= 0.15)
        cands13[k], nex13[k] = a, int(ch.sum())
        log(f"Days 1-3 {k}: cells raised from 14% {int(ch.sum())} ({ch.sum() / max((cur[fr.k.values] >= 0.05).sum(), 1):.1%} of rows >= 5%, "
            f"{ch.sum() / max(((cur[fr.k.values] >= 0.15) | ch).sum(), 1):.1%} of the resulting SLGT+ rows) on {fr.valid[ch].nunique()} valid days; "
            f">= 40% after the rule {int((conv & (q >= 0.40)).sum())}")
    m3 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    sc13 = {}
    impfa = imp.copy(); impfa[fr.k.values] = np.maximum(imp[fr.k.values], fa13)
    for tn, y in (("impact", imp), ("impact+FA.W", impfa), ("v2w", yw), ("official", z["label"].astype(float))):
        T0 = fit_v20.cat_table(cur, y, df, m3)
        for k, a in cands13.items():
            T1 = fit_v20.cat_table(a, y, df, m3)
            sc13[(tn, k)] = (bss(T0), bss(T1), p_worse(T1, T0))
            log(f"Days 1-3 fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {sc13[(tn, k)][2]:.0%})")
    ok67 = {k: True for k in cands13}
    for nm, mm, mg in (("all", m3, 0.001), ("cool", m3 & np.isin(month, COOL), 0.002),
                       ("WEST cool", m3 & np.isin(month, COOL) & (grp == "WEST"), 0.002), ("warm (reported)", m3 & ~np.isin(month, COOL), 0.002)):
        T0 = fit_v20.cat_table(cur, imp, df, mm)
        for k, a in cands13.items():
            T1 = fit_v20.cat_table(a, imp, df, mm)
            d0, q05, q50, q95, pm_, nd, nb = ni(T1, T0, mg)
            if not nm.startswith("warm") and pm_ >= 0.8:
                ok67[k] = False
            log(f"Days 1-3 impact {nm:15s} {k:6s}: {bss(T0):.4f} -> {bss(T1):.4f}; delta {d0:+.4f} (5/50/95% {q05:+.4f} / {q50:+.4f} / {q95:+.4f}); "
                f"P(delta < -{mg}) {pm_:.0%}; {nd} days, {nb} blocks")
    paths = {"current": C.PROCESSED / "early_detect_preds_s71_current.npz"}
    np.savez_compressed(paths["current"], **{**z, "p_v20": cur})
    for k, a in cands13.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s71_{k}.npz"
        np.savez_compressed(paths[k], **{**z, "p_v20": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")
    pod = lambda k: sum(res[k][1][("FG", 0.40, d)][0] for d in (1, 2, 3)) / max(sum(res[k][1][("FG", 0.40, d)][1] for d in (1, 2, 3)), 1)
    log("Days 1-3 (v2w): weighted CSI " + ", ".join(f"{k} {res[k][0]:.4f}" for k in res) + "; 40% POD " + ", ".join(f"{k} {pod(k):.3f}" for k in res))
    wsp = {k: west_summer_pod(a, z, U) for k, a in {"current": cur, **cands13}.items()}
    log("WEST Jun-Sep 15% POD Days 1-3: " + ", ".join(f"{k} {p:.3f} (n={n})" for k, (p, n) in wsp.items()))
    u = np.load(C.PROCESSED / "ufvs_v2w_masked.npz")
    Ub = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    recs = []
    for v, g0 in res["current"][2].items():
        if v not in Ub:
            continue
        pp = ndi.gaussian_filter(np.where(Lm, Ub[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        for foot in systems_for(v, pp, {1: ({"FG-v20": g0},) if g0 is not None else None}, W):
            rr = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=cat_of(float(pp[foot].max())))
            for k in res:
                g = res[k][2].get(v)
                if g is not None:
                    rr[k] = cat_of(float(small_rule(g)[foot].max()))
            recs.append(rr)
    sy = pd.DataFrame(recs).dropna()
    ok4 = {k: True for k in cands13}
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        pr = {k: np.mean(q[k] == q.obs) for k in res}
        for k in cands13:
            if pr["current"] - pr[k] > max(0.05, 2 / len(q)):
                ok4[k] = False
        log(f"   Day 1 systems {reg:7s} n={len(q):3d}: peak right " + " / ".join(f"{k} {pr[k]:.0%}" for k in res))
    pass13 = {}
    for k in cands13:
        s = sc13[("impact", k)]
        r = [ok67[k], res[k][0] >= 0.98 * res["current"][0], pod(k) >= 0.99 * pod("current"), ok4[k], wsp[k][0] >= 0.95 * wsp["current"][0]]
        pass13[k] = all(r)
        log(f"Days 1-3 {k}: impact margins (all / cool / WEST cool) {r[0]}; (2) CSI {r[1]}; (3) 40% POD {r[2]}; (4) systems {r[3]}; (5) WEST summer POD {r[4]} -> {'PASS' if all(r) else 'FAIL'}")
    # ---------------- Days 4-5 (deployed E2 chain)
    yo = z["label"].astype(float)
    Aon, _, _ = addon_matrix(df)
    XE = np.hstack([Xc, Aon, eps_rows(df, True)])
    fit_v20.fit = lr_fit(1.0)
    e2 = np.full(len(df), np.nan)
    for day in (4, 5):
        fit_v12.rng = np.random.default_rng(0)
        pp, _, _, _ = fit_v20.preds(XE, yo, df, day, False)
        e2[(df.day == day).to_numpy()] = pp[(df.day == day).to_numpy()]
    z45 = {k: z0[k] for k in z0.files}
    f45 = frame45(z45)
    f45["label"] = yw[f45.k.values]
    k45 = f45.k.values
    base = z45["p_v12"].astype(float).copy()
    p = np.where(np.isfinite(e2[k45]), e2[k45], f45.p_v12.to_numpy(float))
    Wq = p.copy()
    mo = (f45.valid // 100).to_numpy()
    for day in (4, 5):
        dm = (f45.day == day).to_numpy() & (f45.region == "WEST").to_numpy() & f45.month.isin(COOL45).to_numpy() & (p >= 0.05) & (f45.cape_max.to_numpy() < 500)
        idx = np.where(dm)[0]
        for mm in np.unique(mo[idx]):
            tr, te = idx[mo[idx] != mm], idx[mo[idx] == mm]
            a_, b_ = fit_map(p[tr], f45.label.values[tr], f45.valid.values[tr])
            Wq[te] = apply_map(p[te], a_, b_, True)
    rate = np.fmax(f45.ag_peak6.to_numpy(float), f45.gf_peak6.to_numpy(float))
    pac = (f45.region == "WEST").to_numpy() & (grid.LON2D[f45.iy, f45.ix] < -117)
    with np.errstate(invalid="ignore"):
        g45 = (Wq >= 0.15) & (f45.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac
    cur45 = base.copy(); q = Wq.copy(); q[g45] = 0.14; cur45[k45] = q
    ref = np.load(C.PROCESSED / "early_detect_preds_s66_E2.npz")["p_v12"]
    m45 = (df.day >= 4).to_numpy() & np.isfinite(base)
    log(f"reproduction Days 4-5 (current E2 chain vs section 66 E2): max |diff| {np.nanmax(np.abs(cur45[m45] - ref[m45])):.2e}")
    fimp = np.load(C.PROCESSED / "ffw_truth.npz"); Fd = dict(zip(fimp["dates"].tolist(), fimp["obs"].astype(bool)))
    rr_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr_["dates"].tolist(), rr_["obs"].astype(bool)))
    imp45 = np.zeros(len(base))
    for v, idx in f45.groupby("valid").indices.items():
        if v in Fd:
            imp45[k45[idx]] = Fd[v][f45.iy.values[idx], f45.ix.values[idx]] | (R[v][f45.iy.values[idx], f45.ix.values[idx]] if v in R else False)
    i45 = imp45[k45]
    wet45 = wet.rows(f45.init.values, f45.iy.values, f45.ix.values)["WET"]
    west45 = (f45.region == "WEST").to_numpy()
    describe("Days 4-5", g45, wet45, f45.region.to_numpy(), f45.month.to_numpy(), i45, f45.label.values, Wq >= 0.15)
    fa45 = fa_rows(f45.valid.values, f45.iy.values, f45.ix.values)
    ff45 = np.zeros(len(f45), bool); rp45 = np.zeros(len(f45), bool)
    for v, idx in f45.groupby("valid").indices.items():
        if v in Fd:
            ff45[idx] = Fd[v][f45.iy.values[idx], f45.ix.values[idx]]
        if v in R:
            rp45[idx] = R[v][f45.iy.values[idx], f45.ix.values[idx]]
    views(f45, g45, Wq, i45, ff45, rp45, fa45, f45.label.values, Wq >= 0.15, wet45, "Days 4-5")
    cands45, nex45 = {}, {}
    for k in CANDS:
        lim = np.minimum(Wq, 0.39)
        if k == "D2b+a":
            lim = np.where(wet45, Wq, lim)
        q = Wq.copy(); q[g45] = lim[g45]
        a = base.copy(); a[k45] = q
        ch = g45 & (lim >= 0.15)
        cands45[k], nex45[k] = a, int(ch.sum())
        log(f"Days 4-5 {k}: cells raised from 14% {int(ch.sum())} ({ch.sum() / max((Wq >= 0.05).sum(), 1):.1%} of rows >= 5%) on "
            f"{f45.valid[ch].nunique()} valid days; >= 40% after the rule {int((g45 & (lim >= 0.40)).sum())}")
    rb = {}
    imp45fa = imp45.copy(); imp45fa[k45] = np.maximum(imp45[k45], fa45)
    for tn, y in (("impact", imp45), ("impact+FA.W", imp45fa), ("v2w", yw), ("official", yo)):
        T0 = fit_v20.cat_table(cur45, y, df, m45)
        for k, a in cands45.items():
            T1 = fit_v20.cat_table(a, y, df, m45)
            rb[(tn, k)] = (bss(T0), bss(T1), p_worse(T1, T0))
            log(f"Days 4-5 fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {rb[(tn, k)][2]:.0%})")
    g67 = {k: True for k in cands45}
    for nm, mm, mg in (("all", m45, 0.001), ("cool", m45 & np.isin(month, COOL), 0.002),
                       ("held-back", m45 & (df.init >= fit_v12.HOLD_START).to_numpy(), 0.002),
                       ("WEST cool (rep.)", m45 & np.isin(month, COOL) & (grp == "WEST"), 0.002), ("warm (rep.)", m45 & ~np.isin(month, COOL), 0.002)):
        T0 = fit_v20.cat_table(cur45, imp45, df, mm)
        for k, a in cands45.items():
            T1 = fit_v20.cat_table(a, imp45, df, mm)
            d0, q05, q50, q95, pm_, nd, nb = ni(T1, T0, mg)
            if not nm.endswith("(rep.)") and pm_ >= 0.8:
                g67[k] = False
            log(f"Days 4-5 impact {nm:16s} {k:6s}: {bss(T0):.4f} -> {bss(T1):.4f}; delta {d0:+.4f} (5/50/95% {q05:+.4f} / {q50:+.4f} / {q95:+.4f}); "
                f"P(delta < -{mg}) {pm_:.0%}; {nd} days, {nb} blocks")
    gaps = {k: gap45(a, z45, W, cell_cwa, tree, ids)[0] for k, a in {"current": cur45, **cands45}.items()}
    log("Days 4-5 office gap: " + ", ".join(f"{k} {v:.3f}" for k, v in gaps.items()))
    paths = {"current": C.PROCESSED / "early_detect_preds_s71d45_current.npz"}
    np.savez_compressed(paths["current"], **{**z45, "p_v12": cur45})
    for k, a in cands45.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_s71d45_{k}.npz"
        np.savez_compressed(paths[k], **{**z45, "p_v12": a})
    res45 = builds(list(paths.items()), "ufvs_v2w_masked")

    def wcsi45(st):
        ws = wt = 0.0
        for lv in LEVELS:
            for d in (4, 5):
                h, n, fa, nf = st.get(("FG", lv, d), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod15 = lambda st: sum(st[("FG", 0.15, d)][0] for d in (4, 5)) / max(sum(st[("FG", 0.15, d)][1] for d in (4, 5)), 1)
    for k in res45:
        log(f"Days 4-5 (v2w): weighted CSI {k} {wcsi45(res45[k][1]):.4f}; 15% POD {pod15(res45[k][1]):.3f}")
    wsp45 = {k: west_summer_pod45(a, z45, U) for k, a in {"current": cur45, **cands45}.items()}
    pass45 = {}
    for k in cands45:
        prim = rb[("impact", k)][1] >= rb[("impact", k)][0] or gaps[k] < gaps["current"]
        g1 = pod15(res45[k][1]) >= 0.97 * pod15(res45["current"][1])
        g2 = wcsi45(res45[k][1]) >= 0.97 * wcsi45(res45["current"][1]) and rb[("official", k)][1] >= rb[("official", k)][0] - 0.005
        g3 = not (rb[("impact", k)][1] < rb[("impact", k)][0] - 0.001 and rb[("impact", k)][2] >= 0.8)
        g5 = wsp45[k][0] >= 0.95 * wsp45["current"][0]
        pass45[k] = g1 and g2 and g5 and g67[k]  # non-inferiority: no improvement requirement; impact margins in g67
        log(f"Days 4-5 {k}: (improvement {prim}, not required); impact margins (all / cool / held-back) {g67[k]}; G1 {g1}; G2 {g2}; G5 {g5} -> {'PASS' if pass45[k] else 'FAIL'}")
    log("")
    for rng_, ps in (("Days 1-3", pass13), ("Days 4-5", pass45)):
        log(f"VERDICT {rng_}: D2b " + ("passes non-inferiority - doctrine (not validated); double checks, then the user's OK" if ps["D2b"]
                                        else "fails non-inferiority; nothing changes") + f" (D2b+a, reported only: {'pass' if ps['D2b+a'] else 'fail'})")
    # ---------------- replays (outside the sample)
    import json
    from ero import wpc
    from scripts import live_modelb, live_v12
    from scripts.build_d45_inputs import OUT as D45_DIR
    cfg = json.loads((C.MODELS / "d45_fixes.json").read_text())
    L = grid.land_mask()
    G2 = group_of(grid.LAT2D, grid.LON2D)
    pacg = (G2 == "WEST") & (grid.LON2D < -117)
    boxes = {"Arizona": (grid.LAT2D > 31) & (grid.LAT2D < 37) & (grid.LON2D > -115) & (grid.LON2D < -109) & L,
             "New Mexico": (grid.LAT2D > 31) & (grid.LAT2D < 37) & (grid.LON2D >= -109) & (grid.LON2D < -103) & L,
             "SW": (grid.LAT2D > 31) & (grid.LAT2D < 38.5) & (grid.LON2D > -115) & (grid.LON2D < -106) & L}
    init = dt.datetime(2026, 10, 30)
    live = C.OUTPUT / "live" / "20261030"
    pa = np.load(live / "day3_v20.npz")["prob"].astype(float)
    pm, _ = live_modelb.lowrate(init, 3, pa)
    mb = np.load(live / "day3_modelb20.npz")
    sev_, tau = mb["severity"], float(mb["tau"])
    capped, _ = live_modelb.doctrine(init, 3, pm, sev_, None if np.isnan(tau) else tau, True)
    gm = (capped != pm) & L
    wg = wet.grids(20261030)
    raw = wet.raw(20261030)
    log(f"\nreplay 2026-10-30 Day 3 (valid 11/01): capped cells {int(gm.sum())}, WET {int((gm & wg['WET']).sum())}; "
        f"30-day Stage IV in capped cells median {np.nanmedian(raw[30][0][gm]):.0f} mm vs normal {np.nanmedian(raw[30][1][gm]):.0f}")
    try:
        w20 = wpc.issued_all(init.date()).get((20, 3))
    except Exception as e:
        w20 = None
        log(f"   WPC 20Z fetch failed: {e}")
    areas = dict(boxes)
    if w20 is not None:
        areas["WPC 20Z MDT"] = (w20 >= 3) & L
        areas["WPC 20Z SLGT+"] = (w20 >= 2) & L
    for k in ("current",) + CANDS:
        if k == "current":
            q = capped
        else:
            lim = np.minimum(pm, 0.39)
            if k == "D2b+a":
                lim = np.where(wg["WET"], pm, lim)
            q = np.where(gm, lim, capped)
        fin = small_rule(q.astype(np.float32))
        log(f"   {k}: " + "; ".join(f"{bn} >=15% {int((fin[bm] >= .15).sum())}/{int(bm.sum())}, >=40% {int((fin[bm] >= .40).sum())}"
                                    for bn, bm in areas.items() if bn != "SW"))
    for ii, day in ((20261028, 5), (20261029, 4)):
        out = Path(os.environ.get("TEMP", "/tmp")) / f"cap67_{ii}"
        out.mkdir(parents=True, exist_ok=True)
        if not (out / f"day{day}_v12e.npz").exists():
            live_v12.run(dt.datetime(ii // 10000, ii // 100 % 100, ii % 100), out)
        pa = np.load(out / f"day{day}_v12e.npz")["prob"].astype(float)
        d45 = np.load(D45_DIR / f"{ii}.npz")
        cape = d45[f"{day}_cape_max"].astype(float)
        rate = np.fmax(d45[f"{day}_ag_peak6"].astype(float), d45[f"{day}_gf_peak6"].astype(float))
        a, b = cfg["w_maps_e2"][str(day)]
        with np.errstate(invalid="ignore"):
            mw = (G2 == "WEST") & (pa >= 0.05) & np.isfinite(cape) & (cape < 500)
            pw_ = np.where(mw, apply_map(pa, a, b, True), pa)
            g = (pw_ >= 0.15) & np.isfinite(cape) & (cape < 50) & np.isfinite(rate) & (rate < 1.0) & ~pacg
        wg = wet.grids(ii)
        sw = boxes["SW"]
        msg = f"replay {ii} Day {day} SW box: capped cells {int((g & sw).sum())}, WET {int((g & sw & wg['WET']).sum())}; "
        for k in ("current",) + CANDS:
            if k == "current":
                q = np.where(g, 0.14, pw_)
            else:
                lim = np.minimum(pw_, 0.39)
                if k == "D2b+a":
                    lim = np.where(wg["WET"], pw_, lim)
                q = np.where(g, lim, pw_)
            fin = small_rule(q.astype(np.float32))
            msg += f"{k}: max {fin[sw].max():.2f}, >=15% {int((fin[sw] >= 0.15).sum())}; "
        log(msg)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
