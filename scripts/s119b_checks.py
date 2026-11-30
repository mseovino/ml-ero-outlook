"""Section 119.2 (b)(c): Q23 (U2 at Day 1, Q1 at Days 2-3) vs the deployed U2 on the LIVE Days 1-3 chain (low-rate maps +
gates + D2b), seeds 0/1/2: Days 2-3 pooled impact fair BSS and P(worse), Days 1-3 v2w; held-back Jul-Oct 2026; months.
Saves data/processed/early_detect_preds_s119_Q23_D2b.npz (seed 0) for the shadow refit.
    V2A_TAG=2run python -m scripts.s119b_checks   -> output/s119b_checks.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "s119b_checks.txt"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def rel_rows(df):
    Fz = np.load(C.PROCESSED / "s116_feats.npz")
    rel = np.full(len(df), np.nan)
    for (i0, d0), idx in df.groupby(["init", "day"]).indices.items():
        k = f"{i0}_{d0}_rel"
        if k in Fz.files:
            rel[idx] = Fz[k][df.iy.values[idx], df.ix.values[idx]]
    return rel


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w_maps import truth_labels
    z0 = np.load(CACHE)
    z = {k: z0[k] for k in z0.files}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    sev = z["sev"][fr.k.values]
    df, Xc = fit_v12.load("v10")
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    base = np.hstack([Xc, A, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    off = Xc.shape[1] + A.shape[1]
    U2 = np.hstack([base, hfa.urban_columns(df.iy.values, df.ix.values, base[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                            base[:, off + fit_v20.NAMES.index("r_ag_pk6")])])
    rel = rel_rows(df)
    Q1 = np.hstack([U2, np.log1p(np.nan_to_num(rel, nan=0.0))[:, None].astype(np.float32), (~np.isfinite(rel)).astype(np.float32)[:, None]])
    ref = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"]

    def raw(X, seed):
        out = z["p_v20"].astype(float).copy()
        for d in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(seed)
            m = (df.day == d).to_numpy() & np.isfinite(z["p_v20"])
            out[m] = fit_v20.preds(X, y, df, d, True)[0][m]
        return out

    def live_chain(r):
        f2 = fr.copy(); f2["p_v20"] = r[f2.k.values]
        pre = deployed(f2, r, yw)
        conv, _, _ = gates(f2, pre[f2.k.values], sev)
        a = pre.copy()
        a[f2.k.values[conv]] = np.minimum(pre[f2.k.values[conv]], 0.39)
        return a

    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    d13 = (df.day <= 3).to_numpy() & np.isfinite(ref)
    d23 = d13 & (df.day >= 2).to_numpy()
    day1 = (df.day == 1).to_numpy()
    res = {}
    for seed in (0, 1, 2):
        ru = raw(U2, seed)
        rq = np.where(day1, ru, raw(Q1, seed))
        cur, q1 = live_chain(ru), live_chain(rq)
        if seed == 0:
            dmax = float(np.nanmax(np.abs(cur[d13] - ref[d13])))
            log(f"reproduction: U2 seed 0 through the live chain vs early_detect_preds_s71_D2b: max |diff| {dmax:.2e}")
            log(f"Day 1 identical: max |diff| {float(np.nanmax(np.abs(cur[d13 & day1] - q1[d13 & day1]))):.2e}")
            cur0, q10 = cur, q1
        T0, T1 = fit_v20.cat_table(cur, imp, df, d23), fit_v20.cat_table(q1, imp, df, d23)
        W0, W1 = fit_v20.cat_table(cur, yw, df, d13), fit_v20.cat_table(q1, yw, df, d13)
        per = []
        for d in (2, 3):
            m = d13 & (df.day == d).to_numpy()
            A0, A1 = fit_v20.cat_table(cur, imp, df, m), fit_v20.cat_table(q1, imp, df, m)
            per.append(f"D{d} {bss(A0):.4f}->{bss(A1):.4f} ({p_worse(A1, A0):.0%})")
        res[seed] = (bss(T0), bss(T1), p_worse(T1, T0), p_worse(W1, W0))
        log(f"seed {seed}: impact Days 2-3 {bss(T0):.4f} -> {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%}) [{'; '.join(per)}]; "
            f"v2w Days 1-3 {bss(W0):.4f} -> {bss(W1):.4f} (P(worse) {p_worse(W1, W0):.0%})")
    cur, q1 = cur0, q10
    mon = (df.valid // 100).to_numpy()
    better = []
    for m in np.unique(mon[d23]):
        mm = d23 & (mon == m)
        a, b = bss(fit_v20.cat_table(cur, imp, df, mm)), bss(fit_v20.cat_table(q1, imp, df, mm))
        better.append((m, a, b))
    nb = sum(b > a + 1e-6 for _, a, b in better)
    log(f"months (Days 2-3 impact): Q23 better {nb} of {len(better)}: " + ", ".join(f"{m} {b - a:+.4f}" for m, a, b in better))
    hb = d23 & (df.init.values >= fit_v12.HOLD_START)
    hold = {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", y)):
        T0, T1 = fit_v20.cat_table(cur, yy, df, hb), fit_v20.cat_table(q1, yy, df, hb)
        hold[tn] = p_worse(T1, T0)
        log(f"held-back Jul-Oct 2026 Days 2-3 {tn:8s}: {bss(T0):.4f} -> {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
    log("reliability (v2w, Days 2-3): bin | current fc / obs (n) | Q23 fc / obs (n)")
    for lo, hi in ((0.05, 0.15), (0.15, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 0.70), (0.70, 1.01)):
        r = []
        for a in (cur, q1):
            k = d23 & (a >= lo) & (a < hi)
            r.append(f"{a[k].mean():.3f} / {yw[k].mean():.3f} ({int(k.sum())})")
        log(f"  {lo:.2f}-{hi:.2f}: " + " | ".join(r))
    out = {**{k: np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")[k] for k in np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz").files}}
    out["p_v20"] = np.where(d13, q1, out["p_v20"]).astype(out["p_v20"].dtype)
    np.savez_compressed(C.PROCESSED / "early_detect_preds_s119_Q23_D2b.npz", **out)
    okb = all(r[1] > r[0] and r[2] < 0.20 and r[3] < 0.50 for r in res.values())
    okc = hold["impact"] < 0.50
    log(f"VERDICT (119.2 b, c): seeds {'pass' if okb else 'FAIL'}; held-back {'pass' if okc else 'FAIL'}; months better {nb}/{len(better)}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
