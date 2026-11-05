"""Section 98 parts B (regime anatomy), C (attribution), D (impact layer) on sample A. Discovery; nothing goes live.
    V2A_TAG=2run python -m scripts.s98b   -> output/s98b.txt (+ data/processed/s98_rows.npz for part E)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import json

import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts.s95 import d2b

REPORT = C.OUTPUT / "s98b.txt"
ROWS = C.PROCESSED / "s98_rows.npz"
CATS = [("MRGL", .05, .15), ("SLGT", .15, .40), ("MDT", .40, .70), ("HIGH", .70, 1.01), ("MDT+", .40, 1.01)]


class Boot:
    """Per-valid-day sums -> 14-day block bootstrap of ratios (rng 9898)."""

    def __init__(self, valid):
        self.u, self.inv = np.unique(valid, return_inverse=True)
        self.bl = [np.arange(i, min(i + 14, len(self.u))) for i in range(0, len(self.u), 14)]
        rng = np.random.default_rng(9898)
        self.picks = [np.concatenate([self.bl[i] for i in rng.integers(0, len(self.bl), len(self.bl))]) for _ in range(1000)]

    def daysum(self, m, a):
        return np.bincount(self.inv[m], weights=a[m], minlength=len(self.u))

    def ratio(self, m, num, den):
        """point, 5%, 95% of sum(num)/sum(den) over rows m, plus independent valid days."""
        a, b = self.daysum(m, num), self.daysum(m, den)
        bs = np.array([a[p].sum() / max(b[p].sum(), 1e-12) for p in self.picks])
        return a.sum() / max(b.sum(), 1e-12), np.quantile(bs, .05), np.quantile(bs, .95), int((self.daysum(m, np.ones(len(m))) > 0).sum())


def main():
    from scripts import fit_v12, fit_v20, hfa
    from ero import stack
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12_addons import addon_matrix
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import GROUPS, design as idesign, impact_labels
    from scripts.ne_analogs import frame
    from scripts.live_twotruth import res_skill
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w_maps import truth_labels
    from sklearn.linear_model import LogisticRegression
    assert C.TRUTH == "ufvs_v2w_masked"
    out = open(REPORT, "w", encoding="utf-8")

    def log(s=""):
        out.write(s + "\n"); out.flush(); print(s, flush=True)
    log("Section 98 B / C / D (VALIDATION.md section 98): sample A, deployed first-guess chain, Days 1-3.")
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    cur = d2b(fr, pre, sev)
    df, Xc = fit_v12.load("v10")
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    X = np.hstack([Xc, A, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    off = Xc.shape[1] + A.shape[1]
    X = np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                        X[:, off + fit_v20.NAMES.index("r_ag_pk6")])]).astype(np.float32)
    k = fr.k.values
    f = cur[k]
    tot_in = np.expm1(X[k, off + fit_v20.NAMES.index("l_aifs_tot")].astype(float))  # inches (log1p(mm / 25.4))
    r = np.fmax(fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float))
    yc = yw[k].astype(float)
    lab, ffw, rep = impact_labels(fr)
    yi = lab.astype(float)
    c79 = np.load(C.PROCESSED / "ufvs_layers79.npz")
    di = {d: i for i, d in enumerate(c79["dates"].tolist())}
    Z = c79["Z"]
    yf = np.full(len(fr), np.nan)
    vv = fr.valid.to_numpy()
    for v, idx in fr.groupby("valid").indices.items():
        if v in di:
            yf[idx] = Z[di[v], 0][fr.iy.values[idx], fr.ix.values[idx]]
    ok = np.isfinite(f) & (fr.day.to_numpy() <= 3) & np.isfinite(r) & np.isfinite(tot_in)
    grp = group_of(grid.LATS[fr.iy.values], grid.LONS[fr.ix.values])
    warm = np.isin(fr.month.to_numpy() % 100, (6, 7, 8, 9))
    B = Boot(vv)
    dayv = fr.day.to_numpy()
    rt, tt = np.zeros(len(fr), int), np.zeros(len(fr), int)  # tercile index 0 / 1 / 2 (amendment: among SLGT+ per day)
    for day in (1, 2, 3):
        dm = ok & (dayv == day)
        sm = dm & (f >= .15)
        qr, qt = np.quantile(r[sm], [1 / 3, 2 / 3]), np.quantile(tot_in[sm], [1 / 3, 2 / 3])
        rt[dm], tt[dm] = np.searchsorted(qr, r[dm], side="right"), np.searchsorted(qt, tot_in[dm], side="right")
        log(f"Day {day} terciles among SLGT+: r {qr.round(3)}, AI 24-h total (in) {qt.round(2)}")
    reg = {"LR": ok & (rt == 0), "MR": ok & (rt == 1), "HR": ok & (rt == 2)}
    totb = {"low-tot": tt == 0, "mid-tot": tt == 1, "high-tot": tt == 2}
    HT = reg["LR"] & (tt == 2)
    HRm = reg["HR"]
    log(f"rows {ok.sum():,}; HT share {HT.sum() / ok.sum():.2%}; HR share {HRm.sum() / ok.sum():.2%}; "
        f"FFG-coverage label available {np.isfinite(yf[ok]).mean():.0%}")
    np.savez_compressed(ROWS, k=k, f=f, r=r, tot=tot_in, ht=HT)

    def row(m, label):
        if m.sum() < 50:
            return None
        oe = B.ratio(m, yc, f)
        mf = np.isfinite(yf) & m
        fo = yf[mf].mean() if mf.any() else np.nan
        yld = yi[m & (yc > 0)].mean() if (m & (yc > 0)).any() else np.nan
        flag = " HOT" if oe[0] < .85 and oe[2] < 1.0 and oe[3] >= 15 else ""
        log(f"  {label:34s} n {m.sum():7d} days {oe[3]:3d} | fcst {f[m].mean():.3f} cov {yc[m].mean():.3f} "
            f"(O/E {oe[0]:.2f} [{oe[1]:.2f}, {oe[2]:.2f}]) ffgcov {fo:.3f} imp {yi[m].mean():.3f} yield {yld:.3f}{flag}")
        return oe, yi[m].mean()

    log("\nB. regime x total x category (O/E = coverage frequency / mean forecast; HOT = reading B1)")
    res = {}
    for rn, rm in reg.items():
        for tn, tm in totb.items():
            for cn, lo, hi in CATS:
                m = ok & rm & tm & (f >= lo) & (f < hi)
                x = row(m, f"{rn} {tn} {cn}")
                if x is not None:
                    res[(rn, tn, cn)] = x
    log("\nB. HT vs HR by category, pooled (reading B1 on HT, B2 HT impact frequency vs HR)")
    flags = []
    for cn, lo, hi in CATS:
        a = row(HT & (f >= lo) & (f < hi), f"HT {cn}")
        b = row(HRm & (f >= lo) & (f < hi), f"HR {cn}")
        if a is not None and b is not None:
            b2 = a[1] < 0.7 * b[1]
            log(f"    -> B2 HT impact frequency {a[1]:.3f} vs HR {b[1]:.3f}: {'impact-poor' if b2 else 'not impact-poor'}")
        if a is not None and cn in ("SLGT", "MDT") and a[0][0] < .85 and a[0][2] < 1.0 and a[0][3] >= 15:
            flags.append(cn)
    log("\nB. HT vs HR by region x season, SLGT+ (f >= .15)")
    for g in sorted(set(grp[ok])):
        for sn, sm in (("warm", warm), ("cool", ~warm)):
            for nm, rm in (("HT", HT), ("HR", HRm)):
                row(rm & (grp == g) & sm & (f >= .15), f"{g} {sn} {nm} SLGT+")
    log(f"\nReading B1 (pooled HT at SLGT / MDT): {'FLAGGED ' + str(flags) + ' -> part E runs' if flags else 'nothing flagged -> part E not run'}")

    log("\nC. attribution: mean logit contribution coef x (x - day mean) by feature group, MDT+ cells")
    feats = json.loads(hfa.MODEL_U.read_text())["feats"]
    mU = json.loads(hfa.MODEL_U.read_text())
    assert len(feats) == X.shape[1]

    def gname(nm):
        if nm in stack.V12_FEATS:
            return "v1.2 core"
        if nm.startswith("A_"):
            return "addon A"
        if nm in ("l_aifs_tot", "l_aifs_pk6"):
            return "AI totals/peaks"
        if nm in ("r_aifs_pk6", "r_ag_pk6"):
            return "AI ratios"
        if "ffg" in nm:
            return "FFG"
        if nm.startswith("u_"):
            return "urban"
        if nm.startswith("miss"):
            return "missing flags"
        if "hrrr" in nm and nm in fit_v20.NAMES:
            return "HRRR"
        return "HFA"
    G = np.array([gname(n) for n in feats])
    for day in (1, 2, 3):
        dd = (df.day == day).to_numpy()
        mu = X[dd].mean(0).astype(float)
        w = np.array(mU["days"][str(day)]["coef"])
        for nm, rm in (("HT", HT), ("HR", HRm)):
            m = rm & (f >= .40) & (fr.day.to_numpy() == day)
            if m.sum() < 30:
                log(f"  Day {day} {nm} MDT+: n {m.sum()} (too few)")
                continue
            ctb = (X[k[m]].astype(float) - mu) * w
            parts = {g: ctb[:, G == g].sum(1).mean() for g in dict.fromkeys(G)}
            log(f"  Day {day} {nm} MDT+ (n {m.sum()}): " + ", ".join(f"{g} {v:+.2f}" for g, v in sorted(parts.items(), key=lambda t: -abs(t[1]))))

    log("\nD. impact layer (section 37 model refit leave-one-month-out on this chain's pre-D2b base, base >= .15)")
    base = pre[k]
    month = (fr.valid // 100).to_numpy()
    ng = len(GROUPS)
    oof = np.full(len(fr), np.nan)
    for day in (1, 2, 3):
        dm = (fr.day == day).to_numpy() & (base >= 0.15) & np.isfinite(base)
        Xi = idesign(day, fr, base, fr.region.values)
        for mo in np.unique(month[dm]):
            tr, te = dm & (month != mo), dm & (month == mo)
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xi[tr], yi[tr])
            Xb = Xi[te].copy()
            Xb[:, -ng:] = Xi[tr][:, -ng:].mean(0)
            oof[te] = lr.predict_proba(Xb)[:, 1]
    have = np.isfinite(oof) & ok
    for nm, rm in (("HT", HT), ("HR", HRm), ("all", ok)):
        m = have & rm
        oe = B.ratio(m, yi, oof)
        fc = np.searchsorted([.05, .15, .40, .70], f[m], side="right")
        ib = np.digitize(oof[m], [.1, .2, .3, .45, .6])
        log(f"  {nm:3s} n {m.sum():7d}: impact layer mean {oof[m].mean():.3f} vs impact freq {yi[m].mean():.3f} (O/E {oe[0]:.2f} "
            f"[{oe[1]:.2f}, {oe[2]:.2f}]); impact-resolution skill: impact layer {res_skill(ib, yi[m]):.3f}, first-guess categories {res_skill(fc, yi[m]):.3f}")
    mH, mR = have & HT, have & HRm
    oeH = B.ratio(mH, yi, oof)
    fgH, fgR = yi[HT & (f >= .15)].mean(), yi[HRm & (f >= .15)].mean()
    rd = .85 <= oeH[0] <= 1.15 and fgH < fgR
    log(f"Reading D: impact layer HT O/E {oeH[0]:.2f}; first-guess SLGT+ impact freq HT {fgH:.3f} vs HR {fgR:.3f} -> "
        + ("the impact layer already carries the HT impact deficit" if rd else "not established"))
    out.close()


if __name__ == "__main__":
    main()
