"""Section 54 double checks before deployment (2026-10-23; descriptive): seed stability (refit seeds 1 and 2, base vs
HFA with the same seed), month-by-month, held-back months, region and season splits of the impact fair BSS gain, all
through the deployed chain (ec_instability.deployed + with_gconv) as section 54.
    V2A_TAG=2run python -m scripts.hfa_checks   -> output/hfa_checks.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid

ENS = os.environ.get("CHECK_ENS") in ("1", "cal")  # section 55: HFA + F-ens vs HFA; "cal": section 55b S-cal
CAL = os.environ.get("CHECK_ENS") == "cal"  # F-ens only on Jun-Sep valid days, HFA otherwise
URB = os.environ.get("CHECK_URBAN") == "1"  # section 56: HFA + U2 (urban) vs HFA
REPORT = C.OUTPUT / ("urban_checks.txt" if URB else "scal_checks.txt" if CAL else "ens_checks.txt" if ENS else "hfa_checks.txt")


def main():
    from scripts import fit_v12, fit_v20
    from scripts.ec_instability import deployed, with_gconv
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.new_inputs54 import extra_columns
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w_maps import truth_labels
    lines = ["Section 54 double checks (HFA vs current, impact fair BSS unless noted)."]
    z = np.load(CACHE)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    sev = z["sev"][fr.k.values]
    df, Xc = fit_v12.load("v10")
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    base = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    E = extra_columns(df)
    hfa = np.hstack([base, E["H"], E["F"], E["A"]])
    if URB:  # compare HFA (now "base") with HFA + U2 urban columns (now "hfa"), section 56
        from scripts.urban_grid import load as load_urban
        uf, un = load_urban()
        u = uf[df.iy.values, df.ix.values][:, None].astype(np.float32)
        u3 = un[df.iy.values, df.ix.values][:, None].astype(np.float32)
        off = Xc.shape[1] + A.shape[1]
        ra = hfa[:, off + fit_v20.NAMES.index("r_aifs_pk6")][:, None]
        rg = hfa[:, off + fit_v20.NAMES.index("r_ag_pk6")][:, None]
        base, hfa = hfa, np.hstack([hfa, u, u3, u * ra, u * rg])
        lines[0] = "Section 56 double checks (HFA + U2 urban vs HFA, impact fair BSS unless noted)."
    if ENS:  # compare HFA (now "base") with HFA + ECMWF ENS instability (now "hfa")
        from scripts.ec_instability import ec_columns
        from scripts.fit_v20ec import extra
        gf = np.full(len(df), np.nan, np.float32)
        gf[fr.k.values] = fr.cape_max.to_numpy(np.float32)
        cols = ec_columns(df[["init", "day", "iy", "ix"]], "ens")
        base, hfa = hfa, np.hstack([hfa, extra("ens", cols.get, gf)])
        lines[0] = ("Section 55b double checks (S-cal: F-ens on Jun-Sep valid days vs HFA)." if CAL else "Section 55 double checks (HFA + F-ens vs HFA, impact fair BSS unless noted).")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    d13 = (df.day <= 3).to_numpy() & np.isfinite(z["p_v20"])

    def chain(X, seed):
        full = z["p_v20"].astype(float).copy()
        for d in (1, 2, 3):
            fit_v12.rng = np.random.default_rng(seed)
            p, *_ = fit_v20.preds(X, y, df, d, True)
            m = (df.day == d).to_numpy() & np.isfinite(z["p_v20"])
            full[m] = p[m]
        f2 = fr.copy()
        f2["p_v20"] = full[f2.k.values]
        return with_gconv(f2, deployed(f2, full, yw), sev)[0]

    P = {}
    for seed in (0, 1, 2):
        P[("base", seed)], P[("hfa", seed)] = chain(base, seed), chain(hfa, seed)
        if CAL:
            warm_v = np.isin((df.valid // 100 % 100).to_numpy(), (6, 7, 8, 9))
            P[("hfa", seed)] = np.where(warm_v, P[("hfa", seed)], P[("base", seed)])
        row = []
        for d in (1, 2, 3, "pooled"):
            mm = d13 if d == "pooled" else d13 & (df.day == d).to_numpy()
            T0, T1 = fit_v20.cat_table(P[("base", seed)], imp, df, mm), fit_v20.cat_table(P[("hfa", seed)], imp, df, mm)
            row.append(f"D{d} {bss(T0):.4f} -> {bss(T1):.4f} ({p_worse(T1, T0):.0%})")
        lines.append(f"seed {seed}: " + "; ".join(row))
    cur, new = P[("base", 0)], P[("hfa", 0)]
    month = (df.valid // 100).to_numpy()
    better, tot, rows = 0, 0, []
    for mo in np.unique(month[d13]):
        mm = d13 & (month == mo)
        if imp[mm].sum() < 20:
            continue
        b0, b1 = bss(fit_v20.cat_table(cur, imp, df, mm)), bss(fit_v20.cat_table(new, imp, df, mm))
        better += b1 > b0; tot += 1
        rows.append(f"{mo}: {b0:+.3f} -> {b1:+.3f}")
    lines.append(f"\nmonths with HFA better (impact, Days 1-3, months with >= 20 impact cells): {better}/{tot}")
    lines.append("  " + "; ".join(rows))
    held = d13 & (df.init >= fit_v12.HOLD_START).to_numpy()
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", y)):
        T0, T1 = fit_v20.cat_table(cur, yy, df, held), fit_v20.cat_table(new, yy, df, held)
        lines.append(f"held-back Jul-Oct 2026 {tn:8s}: {bss(T0):.4f} -> {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
    grp = np.full(len(df), "", object)
    grp[d13] = group_of(grid.LATS[df.iy.values[d13]], grid.LONS[df.ix.values[d13]])
    warm = np.isin((df.valid // 100 % 100).to_numpy(), (6, 7, 8, 9))
    lines.append("\nby region group x season (impact fair BSS, Days 1-3):")
    for g in sorted(set(grp[d13])):
        for sn, sm in (("warm", warm), ("cool", ~warm)):
            mm = d13 & (grp == g) & sm
            if imp[mm].sum() < 50:
                continue
            T0, T1 = fit_v20.cat_table(cur, imp, df, mm), fit_v20.cat_table(new, imp, df, mm)
            lines.append(f"  {g:8s} {sn}: {bss(T0):+.4f} -> {bss(T1):+.4f} (P(worse) {p_worse(T1, T0):.0%}, {int(imp[mm].sum())} impact cells)")
    lines.append("\nreliability (Days 1-3, impact / v2w observed rate by forecast bin):")
    for lo, hi in ((0.05, 0.15), (0.15, 0.40), (0.40, 0.70), (0.70, 1.01)):
        r = []
        for k, a in (("current", cur), ("HFA", new)):
            m = d13 & (a >= lo) & (a < hi)
            r.append(f"{k} n {int(m.sum())} fc {a[m].mean():.3f} imp {imp[m].mean():.3f} v2w {yw[m].mean():.3f}")
        lines.append(f"  [{lo:.2f},{hi:.2f}): " + " | ".join(r))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
