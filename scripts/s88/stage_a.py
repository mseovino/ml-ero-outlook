"""Section 88 Stage A, part 2: the frozen test (VALIDATION.md section 88 step 3, frozen a8e6e60). Opens the NCEI damage,
injury and death fields for the first time. Everything below is fixed by the frozen text; nothing is chosen here.
    python -m scripts.s88.stage_a check    -> fitter self-test (no severity read)
    python -m scripts.s88.stage_a          -> output/s88_stage_a.txt, data/processed/s88/stage_a_results.json
"""
import glob
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import kendalltau, rankdata, spearmanr

from ero import config as C

S88 = C.PROCESSED / "s88"
DURS = (1, 3, 6)
SEED, SEED2, NBOOT = 20261102, 88, 5000
CPI = 321.943 / 313.689  # BLS CPI-U annual average 2025 / 2024
REGS = ("SE", "MDWST", "PLAINS", "WEST")  # dummies; NE is the reference
LINES = []


def log(s=""):
    print(s, flush=True)
    LINES.append(s)


# ---------------------------------------------------------------- proportional-odds fitter
def _unpack(w, p):
    a = w[p:]
    return w[:p], np.cumsum(np.r_[a[0], np.exp(a[1:])])


def _nll(w, X, yi, K):
    p = X.shape[1]
    beta, th = _unpack(w, p)
    eta = X @ beta
    thp = np.r_[-np.inf, th, np.inf]
    Fu, Fl = expit(thp[yi + 1] - eta), expit(thp[yi] - eta)
    pr = np.clip(Fu - Fl, 1e-300, None)
    fu, fl = Fu * (1 - Fu), Fl * (1 - Fl)
    g_beta = X.T @ ((fu - fl) / pr)
    g_th = -(np.bincount(yi, weights=fu / pr, minlength=K)[:K - 1] - np.bincount(yi, weights=fl / pr, minlength=K)[1:K])
    a = w[p:]
    g_a = np.cumsum(g_th[::-1])[::-1] * np.r_[1.0, np.exp(a[1:])]
    return -np.log(pr).sum(), np.r_[g_beta, g_a]


def ord_fit(X, y, start=None):
    """P(Y <= k) = logistic(theta_k - X beta); returns beta (positive = higher categories), thresholds, ok."""
    lev = np.unique(y)
    yi = np.searchsorted(lev, y)
    K, p = len(lev), X.shape[1]
    if K < 2:
        return np.full(p, np.nan), None, False
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    if start is None or len(start) != p + K - 1:
        cp = np.cumsum(np.bincount(yi, minlength=K))[:-1] / len(yi)
        th0 = np.log(cp / (1 - cp))
        start = np.r_[np.zeros(p), th0[0], np.log(np.maximum(np.diff(th0), 1e-3))]
    r = minimize(_nll, start, args=(Z, yi, K), jac=True, method="L-BFGS-B", options={"maxiter": 1000, "gtol": 1e-7})
    beta, th = _unpack(r.x, p)
    return beta / sd, r.x, bool(r.success or r.status == 0)


def _boot_chunk(args):
    X, y, blocks, choices, start, col = args
    out = []
    for ch in choices:
        idx = np.concatenate([blocks[c] for c in ch])
        b, _, ok = ord_fit(X[idx], y[idx], start)
        out.append(b[col] if ok else np.nan)
    return out


def boot(X, y, block_ids, col=0, seed=SEED, nboot=NBOOT, pool=None):
    """Event-cluster block bootstrap of the coefficient in column col; returns (point, lo95, hi95, draws)."""
    b0, w0, _ = ord_fit(X, y)
    ub, inv = np.unique(block_ids, return_inverse=True)
    blocks = [np.flatnonzero(inv == i) for i in range(len(ub))]
    rng = np.random.default_rng(seed)
    choices = [rng.integers(0, len(ub), len(ub)) for _ in range(nboot)]
    chunks = [(X, y, blocks, choices[i:i + 250], w0, col) for i in range(0, nboot, 250)]
    draws = np.array([v for part in pool.map(_boot_chunk, chunks) for v in part])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(b0[col]), float(lo), float(hi), draws


# ---------------------------------------------------------------- data
def parse_dmg(s):
    if not isinstance(s, str) or not s.strip():
        return np.nan
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([KMBkmb]?)\s*", s)
    if not m:
        return np.nan
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m.group(2).upper()]


def severity_table():
    cols = ["EVENT_ID", "DAMAGE_PROPERTY", "DAMAGE_CROPS", "INJURIES_DIRECT", "INJURIES_INDIRECT", "DEATHS_DIRECT", "DEATHS_INDIRECT"]
    s = pd.concat([pd.read_csv(sorted(glob.glob(str(C.ROOT / "data" / "raw" / f"StormEvents_details-ftp_v1.0_d{y}_*.csv.gz")))[-1],
                               usecols=cols, dtype=str, keep_default_na=False) for y in (2024, 2025)]).drop_duplicates("EVENT_ID")
    dp, dc = s.DAMAGE_PROPERTY.map(parse_dmg), s.DAMAGE_CROPS.map(parse_dmg)
    s["damage_raw_known"] = dp.notna() & dc.notna()
    s["damage_nominal"] = dp.fillna(0) + dc.fillna(0)
    s.loc[dp.isna() & dc.isna(), "damage_nominal"] = np.nan
    s["zeroK"] = s.DAMAGE_PROPERTY.str.strip().isin(["0.00K", "0K", "0"])
    for c in cols[3:]:
        s[c] = pd.to_numeric(s[c], errors="coerce").fillna(0)
    s["injuries"] = s.INJURIES_DIRECT + s.INJURIES_INDIRECT
    s["deaths"] = s.DEATHS_DIRECT + s.DEATHS_INDIRECT
    return s[["EVENT_ID", "damage_nominal", "damage_raw_known", "zeroK", "injuries", "deaths"]]


def sev_level(dmg, inj, dea, unknown_as_zero=False):
    if dea > 0:
        return 4
    if inj > 0:
        return 3
    if not np.isfinite(dmg):
        return 0 if unknown_as_zero else np.nan
    return 3 if dmg >= 1e6 else 2 if dmg >= 5e4 else 1 if dmg > 0 else 0


def design(df, d, v="fix40", expo=None, model="R", area_km=40, cl_key=None):
    """Rows with valid exposure >= 1 under variant v; X = [exposure, covariates]; returns X, y, blocks, frame."""
    e = df[f"{v}_{d}_rmax"] if expo is None else df[expo]
    m = df[f"{v}_{d}_valid"].astype(bool) & (e >= 1) & df.sev.notna()
    x = df[m].copy()
    ex = np.log(x[f"{v}_{d}_qmax"] if model == "Q" else e[m])
    area = x.get(f"{v}_{d}_area{area_km}", pd.Series(np.nan, index=x.index)).fillna(1)  # no lookup -> 1-pixel fallback
    cols = [ex.values]
    if model == "R":
        cols += [np.log(x[f"{v}_{d}_ffg_at"].values), np.log(x[f"{v}_{d}_ffg_med"].values)]
    cols += [np.log1p(area.values), np.log1p(x.population.values)] + [(x.region == r).values.astype(float) for r in REGS] + [x.warm.values.astype(float)]
    X = np.column_stack(cols).astype(float)
    ck = cl_key or f"{v}_{d}_cl{area_km}"
    cl = x.get(ck, pd.Series(np.nan, index=x.index))
    blocks = np.where(cl.notna(), cl.fillna(-1).astype(np.int64), -(np.arange(len(x)) + 10))  # singletons negative
    return X, x.sev.values.astype(int), blocks, x


def self_check():
    rng = np.random.default_rng(1)
    n = 3000
    X = rng.normal(size=(n, 3))
    eta = X @ np.array([0.8, -0.5, 0.0])
    th = np.array([-1.0, 0.0, 1.2, 2.5])
    u = rng.logistic(size=n)
    y = np.searchsorted(th, eta + u)
    b, w, ok = ord_fit(X, y)
    print("simulated beta (0.8, -0.5, 0.0) ->", np.round(b, 3), ok)
    Z = (X - X.mean(0)) / X.std(0)
    lev = np.unique(y); yi = np.searchsorted(lev, y)
    f0, g = _nll(w, Z, yi, len(lev))
    num = np.array([(_nll(w + 1e-6 * np.eye(len(w))[i], Z, yi, len(lev))[0] - f0) / 1e-6 for i in range(len(w))])
    print("analytic vs numeric gradient max |diff|:", float(np.abs(g - num).max()))
    from sklearn.linear_model import LogisticRegression
    yb = (y >= 2).astype(int)
    bb, _, _ = ord_fit(X, yb)
    lr = LogisticRegression(C=1e12, max_iter=5000).fit(X, yb)
    print("binary case vs sklearn:", np.round(bb, 4), np.round(lr.coef_[0], 4))
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    sm = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
    print("ordinal case vs statsmodels OrderedModel:", np.round(b, 4), np.round(np.asarray(sm.params[:3]), 4))


# ---------------------------------------------------------------- analysis
def within_tau(x, d, seed=SEED, nboot=NBOOT, ck=None):
    ck = ck or f"fix40_{d}_cl40"
    g = x[x[ck].notna()].groupby(ck)
    taus, recs, pairs = [], 0, 0
    for _, c in g:
        if len(c) >= 2 and c[f"fix40_{d}_rmax"].nunique() > 1 and c.sev.nunique() > 1:
            t = kendalltau(c[f"fix40_{d}_rmax"], c.sev, variant="b").statistic
            if np.isfinite(t):
                taus.append(t)
                recs += len(c)
                pairs += len(c) * (len(c) - 1) // 2
    taus = np.array(taus)
    if not len(taus):
        return dict(mean=np.nan, lo90=np.nan, hi90=np.nan, n_clusters=0, records=0, pairs=0)
    rng = np.random.default_rng(seed)
    bm = np.array([taus[rng.integers(0, len(taus), len(taus))].mean() for _ in range(nboot)])
    lo, hi = np.percentile(bm, [5, 95])
    return dict(mean=float(taus.mean()), lo90=float(lo), hi90=float(hi), n_clusters=len(taus), records=recs, pairs=pairs)


def dose_shape(X, y, blocks, seed=SEED, nboot=NBOOT):
    rk = rankdata(y)
    q = pd.qcut(X[:, 0], 4, labels=False, duplicates="drop")
    means = np.array([rk[q == i].mean() for i in range(4)])
    ub, inv = np.unique(blocks, return_inverse=True)
    bl = [np.flatnonzero(inv == i) for i in range(len(ub))]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(nboot):
        idx = np.concatenate([bl[c] for c in rng.integers(0, len(ub), len(ub))])
        mq = np.array([rk[idx][q[idx] == i].mean() if (q[idx] == i).any() else np.nan for i in range(4)])
        diffs.append(np.diff(mq))
    sd = np.nanstd(np.array(diffs), 0)
    dm = np.diff(means)
    worst = [float(-dm[i] / sd[i]) for i in range(3) if dm[i] < 0]
    ok = means[3] > means[0] and all(-dm[i] <= sd[i] for i in range(3) if dm[i] < 0)
    return dict(ok=bool(ok), means=[round(float(v), 1) for v in means], reversal_in_sd=max(worst) if worst else 0.0)


def po_check(X, y, beta_ord):
    slopes = {}
    for j in (1, 2, 3, 4):
        yb = (y >= j).astype(int)
        if yb.sum() >= 30 and (1 - yb).sum() >= 30:
            slopes[j] = float(ord_fit(X, yb)[0][0])
    est = list(slopes.values())
    fail = False
    if est:
        if any(np.sign(s) != np.sign(beta_ord) for s in est):
            fail = True
        a = np.abs(est)
        if len(a) >= 2 and a.min() > 0 and a.max() / a.min() > 3:
            fail = True
    return slopes, fail


def main():
    expo = pd.read_parquet(S88 / "stage_a_expo.parquet")
    sev = severity_table()
    df = expo.merge(sev, on="EVENT_ID", how="left")
    yr = pd.to_datetime(df.begin_utc).dt.year
    df["damage25"] = df.damage_nominal * np.where(yr == 2024, CPI, 1.0)
    df["sev"] = [sev_level(a, b, c) for a, b, c in zip(df.damage25, df.injuries, df.deaths)]
    df["sev_unk0"] = [sev_level(a, b, c, True) for a, b, c in zip(df.damage25, df.injuries, df.deaths)]
    log("Section 88 Stage A (frozen rules: VALIDATION.md section 88 step 3, a8e6e60). Truth: NCEI Storm Events Flash Flood "
        "severity (composite ordinal; S0 = no reported consequence), 2024-10-11 to 2025-12-31, among records with observed R_d >= 1.")
    log(f"Records {len(df)}; severity unknown (blank / unparseable damage, no casualties) {int(df.sev.isna().sum())}; "
        f"levels all records: " + ", ".join(f"S{k} {int((df.sev == k).sum())}" for k in range(5)) +
        f"; CPI factor 2024 -> 2025 {CPI:.5f}")
    nc = df[(df.injuries + df.deaths) == 0]
    w = nc.groupby("WFO").agg(n=("zeroK", "size"), share=("zeroK", "mean"))
    excl = w[(w.n >= 20) & (w.share >= 0.90)].index.tolist()
    log(f"WFO '0.00K' share among no-casualty records: median {w.share.median():.0%}; WFOs with >= 20 such records and >= 90%: "
        f"{len(excl)} ({', '.join(excl[:30])}{' ...' if len(excl) > 30 else ''})")
    res = {"wfo_excluded": excl}
    pool = ProcessPoolExecutor(10)
    verdicts = {}
    for d in DURS:
        log(f"\n================ d = {d} h ================")
        X, y, bl, x = design(df, d)
        frag = (x[f"fix40_{d}_src40"] == "fragment").sum()
        log(f"Primary sample: {len(y)} records (fragment-area {int(frag)}), {len(np.unique(bl[bl >= 0]))} event clusters + "
            f"{int((bl < 0).sum())} singleton blocks; levels " + ", ".join(f"S{k} {int((y == k).sum())}" for k in range(5)))
        b, lo, hi, _ = boot(X, y, bl, pool=pool)
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        smb = float(OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=5000).params[0])
        log(f"    cross-check: statsmodels OrderedModel point estimate {smb:+.4f} vs own fitter {b:+.4f}")
        slopes, po_fail = po_check(X, y, b)
        log(f"[1] ordinal log R_{d} coefficient {b:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); PO check cut slopes "
            + ", ".join(f"S>={j}: {s:+.3f}" for j, s in slopes.items()) + f" -> {'FAILS' if po_fail else 'holds'}")
        primary = dict(est="ordinal", b=b, lo=lo, hi=hi)
        inconclusive = False
        if po_fail:
            yb = (y >= 3).astype(int)
            if yb.sum() >= 30 and (1 - yb).sum() >= 30:
                b3, lo3, hi3, _ = boot(X, yb, bl, pool=pool)
                primary = dict(est="S>=3 logit", b=b3, lo=lo3, hi=hi3)
                log(f"    replacement S>=3 logit: {b3:+.3f} (95% CI {lo3:+.3f} to {hi3:+.3f})")
            else:
                inconclusive = True
                log("    S>=3 not estimable -> INCONCLUSIVE")
        c1 = primary["b"] > 0 and primary["lo"] > 0
        tau = within_tau(x, d)
        c2 = tau["mean"] > 0 and not (tau["hi90"] < 0)
        log(f"[2] within-storm equal-weight mean tau-b {tau['mean']:+.3f} (90% CI {tau['lo90']:+.3f} to {tau['hi90']:+.3f}); "
            f"{tau['n_clusters']} clusters, {tau['records']} records, {tau['pairs']} pairs"
            + (" - limited within-storm evidence (CI crosses 0)" if tau["lo90"] <= 0 <= tau["hi90"] else ""))
        ds = dose_shape(X, y, bl)
        log(f"[3] dose shape: mean severity rank by R quartile {ds['means']}; largest reversal {ds['reversal_in_sd']:.2f} bootstrap SD "
            f"-> {'ok' if ds['ok'] else 'FAILS'}")
        terc = pd.qcut(x[f"fix40_{d}_ffg_at"].values, 3, labels=False, duplicates="drop")
        tb = [float(ord_fit(X[terc == i], y[terc == i])[0][0]) for i in range(3)]
        c4 = all(v > 0 for v in tb)
        log(f"[4] FFG_{d} tertiles: " + ", ".join(f"T{i + 1} {v:+.3f}" for i, v in enumerate(tb)) + f" -> {'ok' if c4 else 'FAILS'}")
        sens = {"p90": dict(expo=f"fix40_{d}_p90"), "frac R>=1.5": dict(expo=f"fix40_{d}_frac15"), "20-km footprint": dict(v="fix20"),
                "[BEGIN-3h, END]": dict(v="end40"), "spike-dropped": dict(expo=f"fix40_{d}_rns"), "0.95 coverage": dict(v="cov95")}
        sres = {}
        for name, kw in sens.items():
            if name == "frac R>=1.5":
                # sample stays the primary sample; exposure = area fraction
                Xs = X.copy(); Xs[:, 0] = x[f"fix40_{d}_frac15"].values
                ys, bs = y, bl
            elif name == "p90":
                Xs = X.copy(); Xs[:, 0] = np.log(np.maximum(x[f"fix40_{d}_p90"].values, 1e-6))
                ys, bs = y, bl
            else:
                Xs, ys, bs, _ = design(df, d, **kw)
            sb, sl, sh, _ = boot(Xs, ys, bs, pool=pool)
            sres[name] = (sb, sl, sh, len(ys))
            log(f"    sensitivity {name:16s} n={len(ys):5d}: {sb:+.3f} (95% CI {sl:+.3f} to {sh:+.3f})")
        npos = sum(v[0] > 0 for v in sres.values())
        conf_neg = any(v[2] < 0 for v in sres.values())
        c5 = npos >= 4 and not conf_neg
        log(f"[5] robustness: positive in {npos} of 6; confidently negative: {conf_neg} -> {'ok' if c5 else 'FAILS'}")
        passed = (not inconclusive) and c1 and c2 and ds["ok"] and c4 and c5
        verdicts[d] = dict(passed=passed, inconclusive=inconclusive, primary=primary, c=[c1, c2, ds["ok"], c4, c5],
                           conf_negative=primary["hi"] < 0, tau=tau, dose=ds, tertiles=tb, sens=sres, po=slopes)
        log(f"PASS({d}) = {passed}" + (" (INCONCLUSIVE)" if inconclusive else "") + f"  [criteria 1-5: {[c1, c2, ds['ok'], c4, c5]}]")
        # regions
        for r in ("NE",) + REGS:
            rm = (x.region == r).values
            if rm.sum() >= 100:
                Xr = np.delete(X[rm], [X.shape[1] - 1 - k for k in range(1, 5)], axis=1)
                rb, rl, rh, _ = boot(Xr, y[rm], bl[rm], pool=pool)
                log(f"    region {r:6s} n={int(rm.sum()):5d}: {rb:+.3f} (95% CI {rl:+.3f} to {rh:+.3f})")
        if passed:
            for r in ("NE",) + REGS:
                keep = (x.region != r).values
                if (~keep).sum() < 100:
                    continue
                bb, ll, hh, _ = boot(X[keep], y[keep], bl[keep], pool=pool)
                tt = within_tau(x[keep], d)
                dd = dose_shape(X[keep], y[keep], bl[keep])
                tk = pd.qcut(x[keep][f"fix40_{d}_ffg_at"].values, 3, labels=False, duplicates="drop")
                t4 = all(float(ord_fit(X[keep][tk == i], y[keep][tk == i])[0][0]) > 0 for i in range(3))
                ok_r = bb > 0 and ll > 0 and tt["mean"] > 0 and not tt["hi90"] < 0 and dd["ok"] and t4
                log(f"    drop {r:6s}: criteria 1-4 {'still pass' if ok_r else 'FAIL -> driven by ' + r} "
                    f"(coef {bb:+.3f}, {ll:+.3f} to {hh:+.3f}; tau {tt['mean']:+.3f})")
                verdicts[d].setdefault("driven_by", []).extend([] if ok_r else [r])
        # reported, not scored
        log("  reported, not scored:")
        rep = {"FFG < 2.5 mm dropped": dict(expo=f"fix40_{d}_r25"), "end-of-window issuance": dict(expo=f"fix40_{d}_rx00"),
               "record END point": dict(v="endpt"), "20-km link (blocks, area)": dict(area_km=20, cl_key=f"fix40_{d}_cl20")}
        for name, kw in rep.items():
            Xs, ys, bs, _ = design(df, d, **kw)
            sb, sl, sh, _ = boot(Xs, ys, bs, pool=pool)
            log(f"    {name:28s} n={len(ys):5d}: {sb:+.3f} ({sl:+.3f} to {sh:+.3f})")
        ep = x.EPISODE_ID.astype("category").cat.codes.values
        sb, sl, sh, _ = boot(X, y, ep, pool=pool)
        log(f"    {'EPISODE_ID blocks':28s} n={len(y):5d}: {sb:+.3f} ({sl:+.3f} to {sh:+.3f})")
        d2 = df.copy(); d2["sev"] = d2.sev_unk0
        Xs, ys, bs, _ = design(d2, d)
        sb, sl, sh, _ = boot(Xs, ys, bs, pool=pool)
        log(f"    {'unknown damage as S0':28s} n={len(ys):5d}: {sb:+.3f} ({sl:+.3f} to {sh:+.3f})")
        kw_ = ~x.WFO.isin(excl).values
        sb, sl, sh, _ = boot(X[kw_], y[kw_], bl[kw_], pool=pool)
        log(f"    {'WFO 0.00K exclusion':28s} n={int(kw_.sum()):5d}: {sb:+.3f} ({sl:+.3f} to {sh:+.3f})")
        sb, sl, sh, _ = boot(X, np.maximum(y - 1, 0), bl, pool=pool)
        log(f"    {'S0 + S1 merged':28s} n={len(y):5d}: {sb:+.3f} ({sl:+.3f} to {sh:+.3f})")
        nf = (x[f"fix40_{d}_src40"] != "fragment").values
        sb, sl, sh, _ = boot(X[nf], y[nf], bl[nf], pool=pool)
        log(f"    {'fragment records excluded':28s} n={int(nf.sum()):5d}: {sb:+.3f} ({sl:+.3f} to {sh:+.3f})")
        sb, sl, sh, _ = boot(X, y, bl, seed=SEED2, pool=pool)
        log(f"    {'seed 88 (reproducibility)':28s} n={len(y):5d}: {sb:+.3f} ({sl:+.3f} to {sh:+.3f})")
        # all records (R_d < 1 included; area 0 when the max is below 1)
        va = df[df[f"fix40_{d}_valid"].astype(bool) & df.sev.notna() & (df[f"fix40_{d}_rmax"] > 0)].copy()
        va.loc[va[f"fix40_{d}_rmax"] < 1, f"fix40_{d}_area40"] = 0
        e_all = va[f"fix40_{d}_rmax"]
        cols = [np.log(e_all.values), np.log(va[f"fix40_{d}_ffg_at"].values), np.log(va[f"fix40_{d}_ffg_med"].values),
                np.log1p(va[f"fix40_{d}_area40"].fillna(1).values), np.log1p(va.population.values)] + \
               [(va.region == r).values.astype(float) for r in REGS] + [va.warm.values.astype(float)]
        Xa = np.column_stack(cols)
        cla = va[f"fix40_{d}_cl40"]
        ba = np.where(cla.notna(), cla.fillna(-1).astype(np.int64), -(np.arange(len(va)) + 10))
        sb, sl, sh, _ = boot(Xa, va.sev.values.astype(int), ba, pool=pool)
        log(f"    {'all records (R_d < 1 incl.)':28s} n={len(va):5d}: {sb:+.3f} ({sl:+.3f} to {sh:+.3f})")
        # secondary outcomes
        dmg = np.log1p(x.damage25.fillna(0).values)
        beta_ols = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), dmg, rcond=None)[0][1]
        cas = ((x.injuries + x.deaths) > 0).astype(int).values
        log(f"  secondary: log1p(damage 2025 $) OLS slope on log R {beta_ols:+.3f}; any injury / death: {int(cas.sum())} records"
            + (f", logit slope {ord_fit(X, cas)[0][0]:+.3f}" if cas.sum() >= 10 else " (too few for a slope)"))
        # Model Q vs Model R (out-of-cluster predictive log score)
        XQ, yQ, bQ, _ = design(df, d, model="Q")
        XR = np.delete(X, [1, 2], axis=1)  # R model with the same non-FFG covariates
        rng = np.random.default_rng(SEED)
        ub = np.unique(bl)
        fold = dict(zip(ub, rng.integers(0, 10, len(ub))))
        fk = np.array([fold[v] for v in bl])
        scores = {}
        for nm, XX in (("Q", XQ), ("R", XR)):
            ll = 0.0
            for k in range(10):
                tr, te = fk != k, fk == k
                _, wv, _ = ord_fit(XX[tr], y[tr])
                lev = np.unique(y[tr])
                Z = (XX[te] - XX[tr].mean(0)) / np.where(XX[tr].std(0) == 0, 1, XX[tr].std(0))
                yi = np.searchsorted(lev, y[te])
                ok = (yi < len(lev)) & (lev[np.minimum(yi, len(lev) - 1)] == y[te])
                ll += -_nll(wv, Z[ok], yi[ok], len(lev))[0]
            scores[nm] = ll / len(y)
        log(f"  Model Q vs Model R (same sample, same non-FFG covariates; mean held-out log score per record): "
            f"Q {scores['Q']:.4f}, R {scores['R']:.4f} ({'R' if scores['R'] > scores['Q'] else 'Q'} higher). "
            "Conditional on the shared R-defined geometry; not evidence that R adds information independent of Q.")
        # across-storm, descriptive
        g = x[x[f"fix40_{d}_cl40"].notna()].groupby(f"fix40_{d}_cl40")
        zc = np.load(S88 / f"objects_40km_d{d}.npz")
        cmax = pd.Series(zc["run_rmax"]).groupby(zc["run_cluster"]).max()
        cs = pd.DataFrame({"n": g.size(), "frac34": g.sev.apply(lambda s: (s >= 3).mean()), "med": g.sev.median()})
        cs["cmax"] = cmax.reindex(cs.index.astype(int)).values
        rho = spearmanr(cs.cmax, cs.frac34).statistic
        log(f"  across-storm (descriptive, not evidence of dose-response): {len(cs)} clusters, records per cluster median "
            f"{cs.n.median():.0f}; Spearman(cluster gridded max R, fraction S3/S4) {rho:+.3f}")
    pool.shutdown()
    pos = [d for d in DURS if verdicts[d]["passed"]]
    neg = [d for d in DURS if verdicts[d]["conf_negative"]]
    inc = [d for d in DURS if verdicts[d]["inconclusive"]]
    stage = "POSITIVE" if pos and not neg else "NEGATIVE"
    log(f"\nSTAGE A: {stage}. Passing durations: {pos or 'none'}; inconclusive: {inc or 'none'}; confidently negative: {neg or 'none'}."
        + (" The consequence line ends (no Stage B)." if stage == "NEGATIVE" else
           " Conclusion limited to the passing duration(s)" + "".join(f"; d={d} driven by {verdicts[d]['driven_by']}" for d in pos if verdicts[d].get("driven_by"))))
    log("Truth: NCEI Storm Events Flash Flood severity (composite ordinal; S0 = no reported consequence), 2024-10-11 to "
        "2025-12-31, among records with observed R_d >= 1. Not run here (secondary, outside the verdict): FFW outcome, recorded-"
        "yield curve, 2026 provisional sample.")
    (C.OUTPUT / "s88_stage_a.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    json.dump({str(k): {kk: vv for kk, vv in v.items() if kk not in ("sens",)} | {"sens": {n: list(t) for n, t in v["sens"].items()}}
               for k, v in verdicts.items()}, open(S88 / "stage_a_results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    self_check() if sys.argv[1:2] == ["check"] else main()
