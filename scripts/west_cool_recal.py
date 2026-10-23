"""Section 52: cool-season West instability / low-QPF recalibration (rules: VALIDATION.md section 52, written before
any result). Candidates W1-W3 replace the deployed Day 1-3 first-guess probability on cool-season (Oct-May) WEST rows.
    V2A_TAG=2run python -m scripts.west_cool_recal   -> output/west_cool_recal.txt
Section 52b (slope terms, candidates X1-X3): WEST_RECAL=b ... -> output/west_cool_recal_b.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd

from ero import config as C, grid

B = os.environ.get("WEST_RECAL", "") == "b"
REPORT = C.OUTPUT / ("west_cool_recal_b.txt" if B else "west_cool_recal.txt")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def main():
    from sklearn.linear_model import LogisticRegression
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    lines = [f"Section 52{'b' if B else ''}: cool-season West recalibration (VALIDATION.md section 52{'b' if B else ''})."]
    z = np.load(CACHE)
    cur = np.load(C.PROCESSED / "early_detect_preds_s49_current.npz")["p_v20"].astype(float)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    df, _ = fit_v12.load("v10")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    d13 = (z["day"] <= 3) & np.isfinite(cur)
    month = (z["valid"] // 100) % 100
    west = np.zeros(len(cur), bool)
    west[d13] = group_of(grid.LATS[z["iy"][d13]], grid.LONS[z["ix"][d13]]) == "WEST"
    rows = np.flatnonzero(d13 & west & np.isin(month, COOL))
    cape, qpf, pw = (np.full(len(rows), np.nan) for _ in range(3))
    for init, j in pd.Series(np.arange(len(rows))).groupby(z["init"][rows]).indices.items():
        r = rows[j]
        a = np.load(C.PROCESSED / "ingr_inputs" / f"{init}.npz")
        b = np.load(C.PROCESSED / "sev5_inputs" / f"{init}.npz")
        for d in (1, 2, 3):
            k = j[z["day"][r] == d]
            rr = rows[k]
            cape[k] = a[f"{d}_cape_max"][z["iy"][rr], z["ix"][rr]]
            pw[k] = a[f"{d}_pwat_mean"][z["iy"][rr], z["ix"][rr]]
            qpf[k] = b[f"{d}_g5_mean24_in"][z["iy"][rr], z["ix"][rr]]
    ok = np.isfinite(cape) & np.isfinite(qpf) & np.isfinite(pw)
    lines.append(f"cool-season West rows (Days 1-3): {len(rows):,}; inputs complete {ok.mean():.1%} (incomplete rows left unchanged)")
    rows, cape, qpf, pw = rows[ok], cape[ok], qpf[ok], pw[ok]
    pc = np.clip(cur[rows], 1e-4, 1 - 1e-4)
    lg = np.log(pc / (1 - pc))
    lc, lq = np.log1p(np.maximum(cape, 0)), np.log1p(np.maximum(qpf, 0))
    if B:
        X = {"X1": np.column_stack([lg, lc, lg * lc])}
        X["X2"] = np.column_stack([X["X1"], lq, lg * lq])
        X["X3"] = np.column_stack([X["X2"], pw, lg * pw])
    else:
        X = {"W1": np.column_stack([lg, lc])}
        X["W2"] = np.column_stack([X["W1"], lq])
        X["W3"] = np.column_stack([X["W2"], pw])
    y = yw[rows]
    mo = z["valid"][rows] // 100
    cands, coefs = {}, {}
    for k, Xk in X.items():
        p = np.zeros(len(rows))
        for m in np.unique(mo):
            te = mo == m
            clf = LogisticRegression(C=1e4, max_iter=1000).fit(Xk[~te], y[~te])
            p[te] = clf.predict_proba(Xk[te])[:, 1]
        full = cur.copy(); full[rows] = p
        cands[k] = full
        clf = LogisticRegression(C=1e4, max_iter=1000).fit(Xk, y)
        coefs[k] = clf.coef_[0]
        lines.append(f"{k} coefficients (all months): " + ", ".join(f"{c:+.3f}" for c in clf.coef_[0]) + f"; intercept {clf.intercept_[0]:+.3f}")
    cw = np.zeros(len(cur), bool); cw[rows] = True
    mm_cw = cw & np.isfinite(cur)
    res = {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", z["label"].astype(float))):
        T0 = fit_v20.cat_table(cur, yy, df, mm_cw)
        for k, a in cands.items():
            T1 = fit_v20.cat_table(a, yy, df, mm_cw)
            res[(tn, k)] = (bss(T1), bss(T0), p_worse(T1, T0))
            lines.append(f"cool-season West fair BSS {tn:8s}: current {bss(T0):.4f} -> {k} {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
    conus_ok = {k: True for k in cands}
    for d in (1, 2, 3):
        mm = (df.day == d).to_numpy() & np.isfinite(cur)
        T0 = fit_v20.cat_table(cur, imp, df, mm)
        row = [f"current {bss(T0):.4f}"]
        for k, a in cands.items():
            T1 = fit_v20.cat_table(a, imp, df, mm)
            conus_ok[k] &= bss(T1) >= bss(T0) - 0.0005
            row.append(f"{k} {bss(T1):.4f}")
        lines.append(f"CONUS impact fair BSS Day {d}: " + ", ".join(row))
    pod = {}
    for k, a in {"current": cur, **cands}.items():
        o = yw[rows] > 0
        pod[k] = ((a[rows] >= 0.15) & o).sum() / max(o.sum(), 1)
    lines.append("cool-season West cell POD at 15% (v2w): " + ", ".join(f"{k} {v:.3f}" for k, v in pod.items()))
    lines.append("\ncool-season West SLGT+ reliability (forecast mean / v2w rate, n) by GEFS CAPE and QPF bin:")
    cb = pd.cut(cape, [-1, 100, 300, 700, 1e6], labels=["CAPE<100", "100-300", "300-700", ">=700"])
    qb = pd.cut(qpf, [-1, 0.25, 0.5, 1.0, 1e6], labels=["QPF<0.25", "0.25-0.5", "0.5-1", ">=1"])
    for name, bins in (("CAPE", cb), ("QPF", qb)):
        for b in bins.categories:
            m = np.asarray(bins == b)
            row = []
            for k, a in {"current": cur, **cands}.items():
                h = m & (a[rows] >= 0.15)
                row.append(f"{k} {a[rows][h].mean() if h.any() else float('nan'):.3f}/{y[h].mean() if h.any() else float('nan'):.3f} ({int(h.sum())})")
            lines.append(f"  {b:10s}: " + "; ".join(row))
    paths = [("current", C.PROCESSED / "early_detect_preds_s49_current.npz")]
    for k, a in cands.items():
        p_ = C.PROCESSED / f"early_detect_preds_s52{'b' if B else ''}_{k}.npz"
        np.savez_compressed(p_, **{**{q: z[q] for q in z.files}, "p_v20": a})
        paths.append((k, p_))
    st = builds(paths, "ufvs_v2w_masked")

    def wcsi(s):
        ws = wt = 0.0
        for lv in LEVELS:
            for d in (1, 2, 3):
                h, n, fa, nf = s.get(("FG", lv, d), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    ev = {k: wcsi(st[k][1]) for k in st}
    lines.append("\nweighted event CSI (v2w, Days 1-3): " + ", ".join(f"{k} {v:.4f}" for k, v in ev.items()))
    verdict = {}
    for k in cands:
        b1, b0, pw_ = res[("impact", k)]
        r1 = b1 > b0 and pw_ < 0.20
        r2 = res[("v2w", k)][0] >= res[("v2w", k)][1]
        r3 = conus_ok[k]
        r4 = ev[k] >= 0.995 * ev["current"]
        r5 = pod[k] >= 0.90 * pod["current"]
        verdict[k] = r1 and r2 and r3 and r4 and r5
        lines.append(f"{k}: (1) {r1}; (2) {r2}; (3) {r3}; (4) {r4}; (5) {r5} -> {'PASS' if verdict[k] else 'FAIL'}")
    passing = [k for k in cands if verdict[k]]
    if passing:
        top = max(res[("impact", k)][0] for k in passing)
        best = min([k for k in passing if top - res[("impact", k)][0] < 0.0005], key=list(cands).index)
        sec = "52b; provisional - needs the 2026-27 cool season live" if B else "52"
        lines.append(f"\nVERDICT: {best} passes (section {sec}); live change only with the user's OK")
    else:
        lines.append(f"\nVERDICT: no candidate passes (section {'52b' if B else '52'})")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
