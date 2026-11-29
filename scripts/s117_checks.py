"""Section 117 double checks for Q1 (as section 54/56): seeds 0/1/2, months, held-back Jul-Oct 2026, region x season (in
s117_relqpf), reliability, and the first-guess high-end view; all on the LIVE Days 1-3 chain (deployed low-rate maps +
gates + D2b ceiling, as scripts/cap71.py). Saves the Q1 live-chain backtest for the shadow refit.
    V2A_TAG=2run python -m scripts.s117_checks   -> output/s117_checks.txt,
        data/processed/early_detect_preds_s117_Q1_D2b.npz (format of early_detect_preds_s71_D2b.npz), hfa_u_rq_oof.npz
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "s117_checks.txt"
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
    res = {}
    for seed in (0, 1, 2):
        cur, q1 = live_chain(raw(U2, seed)), live_chain(raw(Q1, seed))
        if seed == 0:
            dmax = float(np.nanmax(np.abs(cur[d13] - ref[d13])))
            log(f"reproduction: U2 seed 0 through the live chain (maps + gates + D2b) vs early_detect_preds_s71_D2b: max |diff| {dmax:.2e}")
            cur0, q10 = cur, q1
            np.savez_compressed(C.PROCESSED / "hfa_u_rq_oof.npz", p_v20=raw(Q1, 0))
        T0, T1 = fit_v20.cat_table(cur, imp, df, d13), fit_v20.cat_table(q1, imp, df, d13)
        W0, W1 = fit_v20.cat_table(cur, yw, df, d13), fit_v20.cat_table(q1, yw, df, d13)
        res[seed] = (bss(T0), bss(T1), p_worse(T1, T0), bss(W0), bss(W1))
        log(f"seed {seed}: impact fair BSS (live chain, Days 1-3) {bss(T0):.4f} -> {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%}); "
            f"v2w {bss(W0):.4f} -> {bss(W1):.4f} (P(worse) {p_worse(W1, W0):.0%})")
    cur, q1 = cur0, q10
    mon = (df.valid // 100).to_numpy()
    better = []
    for m in np.unique(mon[d13]):
        mm = d13 & (mon == m)
        a, b = bss(fit_v20.cat_table(cur, imp, df, mm)), bss(fit_v20.cat_table(q1, imp, df, mm))
        better.append((m, a, b))
    nb = sum(b > a + 1e-6 for _, a, b in better); nf = sum(abs(b - a) <= 1e-6 for _, a, b in better)
    log(f"months: Q1 better {nb}, flat {nf}, worse {len(better) - nb - nf} of {len(better)}: " +
        ", ".join(f"{m} {b - a:+.4f}" for m, a, b in better))
    hb = d13 & (df.init.values >= fit_v12.HOLD_START)
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", y)):
        T0, T1 = fit_v20.cat_table(cur, yy, df, hb), fit_v20.cat_table(q1, yy, df, hb)
        log(f"held-back Jul-Oct 2026 {tn:8s}: {bss(T0):.4f} -> {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
    log("reliability (v2w, Days 1-3): bin | current fc / obs (n) | Q1 fc / obs (n)")
    for lo, hi in ((0.05, 0.15), (0.15, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 0.70), (0.70, 1.01)):
        r = []
        for a in (cur, q1):
            k = d13 & (a >= lo) & (a < hi)
            r.append(f"{a[k].mean():.3f} / {yw[k].mean():.3f} ({int(k.sum())})")
        log(f"  {lo:.2f}-{hi:.2f}: " + " | ".join(r))
    # first-guess level high-end view (116 classes on the 0.5-deg grid, Days 1-3 only)
    from scripts.s116_highend import sig_truth
    SIG = sig_truth()
    A14 = np.load(C.PROCESSED / "atlas14_100yr.npz")["ari100_24h"]
    grp = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    rows = np.flatnonzero(d13)
    t = pd.DataFrame({"v": df.valid.values[rows], "d": df.day.values[rows], "g": grp[rows], "y": imp[rows],
                      "s": [SIG.get(int(v), np.zeros((grid.NY, grid.NX), bool))[i, j] for v, i, j in zip(df.valid.values[rows], df.iy.values[rows], df.ix.values[rows])],
                      "c0": cur[rows] >= 0.15, "c1": q1[rows] >= 0.15, "m0": cur[rows] >= 0.40, "m1": q1[rows] >= 0.40})
    ev = t[t.y > 0].groupby(["v", "g", "d"]).agg(n=("y", "size"), sig=("s", "sum"), c0=("c0", "mean"), c1=("c1", "mean"), m0=("m0", "max"), m1=("m1", "max")).reset_index()
    ev = ev[ev.n >= 3]
    hi_ = ev[ev.sig >= 1]
    for d in (1, 2, 3):
        x = hi_[hi_.d == d]
        log(f"first guess, damage-tagged events Day {d} ({len(x)}): SLGT+ >= 25% of impacts {np.mean(x.c0 >= .25):.0%} -> {np.mean(x.c1 >= .25):.0%}; "
            f"MDT+ on impacts {x.m0.mean():.0%} -> {x.m1.mean():.0%}")
    out = {**{k: np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")[k] for k in np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz").files}}
    out["p_v20"] = np.where(d13, q1, out["p_v20"]).astype(out["p_v20"].dtype)
    np.savez_compressed(C.PROCESSED / "early_detect_preds_s117_Q1_D2b.npz", **out)
    ok = all(r[1] > r[0] and r[2] < 0.20 for r in res.values())
    log(f"VERDICT (double checks): seeds {'pass' if ok else 'FAIL'}; months better {nb}/{len(better)}; see held-back / reliability above")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
