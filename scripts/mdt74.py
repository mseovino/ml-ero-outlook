"""Section 74: Moderate requires impact and/or severity support (Layer 2 doctrine; rules: VALIDATION.md section 74).
Evaluation only.
    V2A_TAG=2run python -m scripts.mdt74   -> output/mdt74.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "mdt74.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
PRIMARY = (20260101, 20261031)
EARLY = (20250701, 20251231)
THRESH = {"primary": (0.40, 0.02), "sensitivity": (0.33, 0.01)}
CANDS = ("I", "S", "E", "B")
EMBARGO = 10  # days excluded from training on each side of the test month
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def ordinal(v):
    return np.array([dt.datetime.strptime(str(int(x)), "%Y%m%d").toordinal() for x in v])


def impact_oos(fr, base, lab):
    """Impact layer (impact_layer.fit model) refitted per test month with a +/- EMBARGO-day buffer excluded."""
    from sklearn.linear_model import LogisticRegression
    from scripts.impact_gate import GROUPS, design
    ng = len(GROUPS)
    out = np.full(len(fr), np.nan)
    month = (fr.valid // 100).to_numpy()
    od = ordinal(fr.valid.values)
    for day in (1, 2, 3):
        dm = (fr.day == day).to_numpy() & (base >= 0.15)
        X = design(day, fr, base, fr.region.values)
        for mo in np.unique(month[dm]):
            te = dm & (month == mo)
            lo, hi = od[te].min(), od[te].max()
            tr = dm & ((od < lo - EMBARGO) | (od > hi + EMBARGO))
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], lab[tr])
            Xb = X[te].copy()
            Xb[:, -ng:] = X[tr][:, -ng:].mean(0)  # culture-neutral, as the live layer
            out[te] = lr.predict_proba(Xb)[:, 1]
    return out


def main():
    from scripts.cap71 import fa_rows, ni
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE, components, near
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts import fit_v20, hfa
    from scripts.habit_layer import deployed_base
    from scripts.impact_gate import impact_labels
    from scripts.live_modelb import gate as hg
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.support72 import regime_of
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 74: Moderate requires impact and/or severity support (VALIDATION.md section 74). Evaluation only.")
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    df, _ = load("v10")
    assert (df.init.values == z["init"]).all()
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    k = fr.k.values
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    sev_full = z["sev"].astype(float)
    sev = sev_full[k]
    conv, _, _ = gates(fr, pre[k], sev)
    c0 = pre.copy()
    c0[k[conv]] = np.minimum(pre[k[conv]], 0.39)
    ref = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"]
    both = np.isfinite(c0) & np.isfinite(ref)
    log(f"reproduction C0 vs section 71 D2b array: max |diff| {np.max(np.abs(c0[both] - ref[both])):.2e}")

    # truths (frame rows)
    imp, ffw, rep = impact_labels(fr)
    imp = imp.astype(float)
    fa = fa_rows(fr.valid.values, fr.iy.values, fr.ix.values)
    yo = z["label"].astype(float)
    full = lambda a: (lambda o: (o.__setitem__(k, a), o)[1])(np.zeros(len(df)))
    T = {"impact": full(imp), "official": yo, "v2w": yw.astype(float), "expanded": full(np.maximum(imp, fa))}

    # signals
    base_imp = deployed_base(fr, z, yw)[k]
    pimp = impact_oos(fr, base_imp, imp)
    p0 = c0[k]
    mdt = np.isfinite(p0) & (p0 >= 0.40) & (fr.day.to_numpy() <= 3)
    log(f"C0 Moderate+ rows (Days 1-3, all periods): {int(mdt.sum())}; without an out-of-sample impact value {int((mdt & ~np.isfinite(pimp)).sum())}; "
        f"without severity {int((mdt & ~np.isfinite(sev)).sum())}")

    # HIGH exemption: Day 1 cells that pass the live Model B HIGH gate (tau is WPC-derived; eligibility only)
    exempt = np.zeros(len(fr), bool)
    tau1 = 0.4050632911392405
    for v, idx in fr[(fr.day == 1).to_numpy()].groupby("valid").indices.items():
        rows = np.flatnonzero((fr.day == 1).to_numpy())[idx]
        g = np.zeros((grid.NY, grid.NX)); s = np.zeros((grid.NY, grid.NX))
        g[fr.iy.values[rows], fr.ix.values[rows]] = np.nan_to_num(p0[rows])
        s[fr.iy.values[rows], fr.ix.values[rows]] = np.nan_to_num(sev[rows])
        _, _, high, _, _ = hg(g, s, tau1, True)
        exempt[rows] = high[fr.iy.values[rows], fr.ix.values[rows]]
    log(f"HIGH-gate exempt rows (Day 1): {int(exempt.sum())}")

    vd = fr.valid.to_numpy()
    per = {"primary": (vd >= PRIMARY[0]) & (vd <= PRIMARY[1]), "2025 (reported)": (vd >= EARLY[0]) & (vd <= EARLY[1])}

    # Gate 0: impact-layer reliability on C0 Moderate+ rows
    log("\nGate 0 (out-of-sample impact layer on C0 Moderate+ rows; bins need >= 200 cells and >= 10 days; |obs - fc| <= 0.10):")
    g0 = True
    for pn, pm in (("all periods (gate)", np.ones(len(fr), bool)), *per.items()):
        for lo, hi in ((0.25, 0.40), (0.40, 1.01)):
            m = mdt & pm & (pimp >= lo) & (pimp < hi)
            n, nd = int(m.sum()), int(fr.valid[m].nunique())
            if n == 0:
                log(f"   {pn:20s} [{lo:.2f},{min(hi, 1):.2f}) n=0")
                if pn.startswith("all"):
                    g0 = False
                continue
            fc, ob = pimp[m].mean(), imp[m].mean()
            ok = n >= 200 and nd >= 10 and abs(ob - fc) <= 0.10
            if pn.startswith("all"):
                g0 &= ok
            log(f"   {pn:20s} [{lo:.2f},{min(hi, 1):.2f}) n={n} days={nd} fc {fc:.3f} obs {ob:.3f} -> {'ok' if ok else 'FAIL'}")
    log(f"Gate 0: {'PASS' if g0 else 'FAIL (I / E / B reported, not eligible)'}")

    # candidate arrays
    def cand(c, ti, ts):
        si = np.nan_to_num(pimp, nan=-1) >= ti
        ss = np.nan_to_num(sev, nan=-1) >= ts
        sup = {"I": si, "S": ss, "E": si | ss, "B": si & ss}[c]
        dem = mdt & ~sup & ~exempt
        a = c0.copy()
        a[k[dem]] = 0.39
        return a, dem

    # events (40% level, within 100 km) per truth, cached per valid day
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    ev_cache = {}

    def events(tn, v):
        key = (tn, v)
        if key not in ev_cache:
            rows = np.flatnonzero(vd == v)
            obs = np.zeros((grid.NY, grid.NX))
            obs[fr.iy.values[rows], fr.ix.values[rows]] = T[tn][k[rows]]
            pp = ndi.gaussian_filter(np.where(Lm, obs, 0), PP_SIGMA) / np.maximum(norm, 1e-6)
            ev_cache[key] = [near(e) for e in components(pp >= 0.40)]
        return ev_cache[key]

    def pod(arr, pm, tn):
        hits = n = 0
        sub = fr[pm & (fr.day <= 3).to_numpy()]
        for (v, d), idx in sub.groupby(["valid", "day"]).indices.items():
            rows = np.flatnonzero(pm & (fr.day <= 3).to_numpy())[idx]
            g = np.zeros((grid.NY, grid.NX), bool)
            g[fr.iy.values[rows], fr.ix.values[rows]] = np.nan_to_num(arr[k[rows]]) >= 0.40
            for e in events(tn, v):
                n += 1
                hits += bool((g & e).any())
        return hits, n

    m3 = (df.day <= 3).to_numpy() & np.isfinite(c0)
    vfull = df.valid.to_numpy()
    for th_name, (ti, ts) in THRESH.items():
        log(f"\n================ thresholds: {th_name} (impact >= {ti:.2f}, severity >= {ts:.2f}) ================")
        arrs = {c: cand(c, ti, ts) for c in CANDS}
        for pn, pm in per.items():
            pfull = (vfull >= (PRIMARY if pn == "primary" else EARLY)[0]) & (vfull <= (PRIMARY if pn == "primary" else EARLY)[1])
            mm = m3 & pfull
            log(f"\n--- {pn}: valid {fr.valid[pm].min()}..{fr.valid[pm].max()}, C0 Moderate+ rows {int((mdt & pm).sum())} on {fr.valid[mdt & pm].nunique()} days")
            T0 = {tn: fit_v20.cat_table(c0, y, df, mm) for tn, y in T.items()}
            pods0 = {tn: pod(c0, pm, tn) for tn in ("official", "impact")}
            log(f"    C0: impact fair BSS {1 - T0['impact'].e.sum() / T0['impact'].ec.sum():.4f}; official {1 - T0['official'].e.sum() / T0['official'].ec.sum():.4f}; "
                f"40% event POD official {pods0['official'][0]}/{pods0['official'][1]}, impact {pods0['impact'][0]}/{pods0['impact'][1]}; "
                f"impact rate of Moderate+ cells {imp[mdt & pm].mean():.3f}")
            res = {}
            for c, (a, dem) in arrs.items():
                d_ = dem & pm
                keep = mdt & pm & ~dem
                T1 = {tn: fit_v20.cat_table(a, y, df, mm) for tn, y in T.items()}
                bi = ni(T1["impact"], T0["impact"], 0.0)
                bo = ni(T1["official"], T0["official"], 0.002)
                pods = {tn: pod(a, pm, tn) for tn in ("official", "impact")}
                pr = {tn: pods[tn][0] / max(pods0[tn][0], 1) for tn in pods}
                lead = {}
                for dy in (1, 2, 3):
                    md = mm & (df.day.to_numpy() == dy)
                    t0 = fit_v20.cat_table(c0, T["impact"], df, md); t1 = fit_v20.cat_table(a, T["impact"], df, md)
                    lead[dy] = (1 - t1.e.sum() / t1.ec.sum()) - (1 - t0.e.sum() / t0.ec.sum())
                r1 = bi[0] > 0 and (1 - bi[4]) >= 0.80
                r2 = bo[4] < 0.80
                r3 = pr["official"] >= 0.90 and pr["impact"] >= 0.90
                r4 = all(v_ >= -0.002 for v_ in lead.values())
                elig = g0 or c == "S"
                ok = r1 and r2 and r3 and r4 and elig
                res[c] = (ok, bi[0], int(d_.sum()))
                ndays = max(fr.valid[mdt & pm].nunique(), 1)
                log(f"  {c}: demoted {int(d_.sum())} of {int((mdt & pm).sum())} Moderate+ rows ({d_.sum() / max((mdt & pm).sum(), 1):.0%}; "
                    f"{d_.sum() / ndays:.1f}/Moderate day); impact rate kept {imp[keep].mean() if keep.any() else np.nan:.3f} vs demoted {imp[d_].mean() if d_.any() else np.nan:.3f}")
                log(f"      (1) impact fair BSS delta {bi[0]:+.4f} (5/50/95% {bi[1]:+.4f} / {bi[2]:+.4f} / {bi[3]:+.4f}); P(better) {1 - bi[4]:.0%} -> {r1}")
                log(f"      (2) official fair BSS delta {bo[0]:+.4f}; P(delta < -0.002) {bo[4]:.0%} -> {r2}")
                log(f"      (3) 40% event POD official {pods['official'][0]}/{pods['official'][1]} ({pr['official']:.2f} x C0), "
                    f"impact {pods['impact'][0]}/{pods['impact'][1]} ({pr['impact']:.2f} x C0) -> {r3}")
                log(f"      (4) impact fair BSS delta by lead " + ", ".join(f"D{d} {v_:+.4f}" for d, v_ in lead.items()) + f" -> {r4}")
                for tn in ("v2w", "expanded"):
                    t1 = T1[tn]; t0 = T0[tn]
                    log(f"      reported {tn}: fair BSS {1 - t0.e.sum() / t0.ec.sum():.4f} -> {1 - t1.e.sum() / t1.ec.sum():.4f}")
                if d_.any():
                    log(f"      demoted cells: FFW-only {(ffw & ~fa)[d_].mean():.3f}, FA-only {(fa & ~ffw)[d_].mean():.3f}, both {(ffw & fa)[d_].mean():.3f}, "
                        f"report {rep[d_].mean():.3f}, report-no-warning {(rep & ~ffw & ~fa)[d_].mean():.3f}; official {yo[k][d_].mean():.3f}")
                    for dy in (1, 2, 3):
                        q = d_ & (fr.day.to_numpy() == dy)
                        log(f"      Day {dy}: demoted {int(q.sum())} of {int((mdt & pm & (fr.day.to_numpy() == dy)).sum())}")
                    reg = fr.region.to_numpy()
                    log("      by region (demoted / Moderate+; impact rate demoted): " + ", ".join(
                        f"{r} {int((d_ & (reg == r)).sum())}/{int((mdt & pm & (reg == r)).sum())} {imp[d_ & (reg == r)].mean() if (d_ & (reg == r)).any() else np.nan:.2f}"
                        for r in ("NE", "SE", "MDWST", "PLAINS", "WEST")))
                    cape = fr.cape_max.to_numpy(float)
                    with np.errstate(invalid="ignore"):
                        ratio = np.fmax(fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float))
                    rg = regime_of(cape, ratio)
                    log("      by regime: " + ", ".join(f"{r} {int((d_ & (rg == r)).sum())}/{int((mdt & pm & (rg == r)).sum())}" for r in ("R", "F", "O")))
                    lat, lon = grid.LAT2D[fr.iy, fr.ix], grid.LON2D[fr.iy, fr.ix]
                    flm = (rg == "F") & (lat >= 24.5) & (lat <= 31) & (lon >= -88) & (lon <= -79.5)
                    log(f"      Florida-like stratum (regime F, FL/Gulf box): demoted {int((d_ & flm).sum())} of {int((mdt & pm & flm).sum())} "
                        f"on {fr.valid[mdt & pm & flm].nunique()} days; impact rate Moderate+ {imp[mdt & pm & flm].mean() if (mdt & pm & flm).any() else np.nan:.3f}")
            if pn == "primary" and th_name == "primary":
                passing = [c for c in CANDS if res[c][0]]
                if passing:
                    best = max(passing, key=lambda c: res[c][1])
                    tie = [c for c in passing if res[best][1] - res[c][1] < 0.0005]
                    sel = min(tie, key=lambda c: res[c][2])
                    log(f"\nVERDICT (primary thresholds, primary population): passing {passing}; selected {sel}")
                else:
                    log("\nVERDICT (primary thresholds, primary population): no candidate passes -> current doctrine stays")
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
