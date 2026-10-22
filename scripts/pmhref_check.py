"""Poor man's HREF viability check (EXPERIMENTS.md, 2026-10-22; exploratory, no live decision).
Day 1 rows of the early_detect cache; M0 = logit(p_v20) recalibrated, M1 = + HRRR (18Z, 00Z) ensemble features,
M2 = + HRRR + NAM nest (12Z, 18Z, 00Z) ensemble features; logistic on official labels, leave-one-month-out.
    V2A_TAG=2run python -m scripts.pmhref_check   -> output/pmhref_check.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "pmhref_check.txt"
THR = (25.4, 50.8)


def members(D):
    """24-h cell-mean QPF (mm) per member: HRRR 18Z D-1 / 00Z D, NAM nest 12Z D-1 / 18Z D-1 / 00Z D (None if missing)."""
    v0 = dt.datetime.strptime(str(D), "%Y%m%d").replace(hour=12)
    out = {}
    for tag, path, lags in (("hrrr", C.PROCESSED / "hrrr" / f"hrrr_d1_{D}.npz", (18, 12)),
                            ("nam", C.PROCESSED / "namnest" / f"nam_d1_{D}.npz", (24, 18, 12))):
        z = np.load(path) if path.exists() else None
        for h in lags:
            k = f"{v0 - dt.timedelta(hours=h):%Y%m%d%H}_mean"
            if z is None or k not in z.files:
                out[f"{tag}{h}"] = None
                continue
            a = z[k].astype(np.float32)
            out[f"{tag}{h}"] = np.nansum(a, 0) if np.isfinite(a).any(axis=(1, 2)).mean() >= 0.9 else None
    return out


def feats(Qs):
    Qs = [q for q in Qs if q is not None]
    if not Qs:
        return None
    nb = [ndi.maximum_filter(np.nan_to_num(q), size=3) for q in Qs]
    return np.stack([np.log1p(np.mean(Qs, 0))] + [np.mean([n >= t for n in nb], 0) for t in THR])


def main():
    from sklearn.linear_model import LogisticRegression
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    lines = ["Poor man's HREF viability check (EXPERIMENTS.md 2026-10-22). Day 1, leave-one-month-out logistic on official labels."]
    z = np.load(CACHE)
    cur = np.load(C.PROCESSED / "early_detect_preds_s49_current.npz")["p_v20"].astype(float)
    d1 = np.flatnonzero(z["day"] == 1)
    iy, ix, val = z["iy"][d1], z["ix"][d1], z["valid"][d1]
    F1 = np.zeros((len(d1), 3)); F2 = np.zeros((len(d1), 3))
    nmem = {"hrrr": [], "nam": []}
    for D in np.unique(val):
        m = members(int(D))
        nmem["hrrr"].append(sum(m[k] is not None for k in m if k.startswith("hrrr")))
        nmem["nam"].append(sum(m[k] is not None for k in m if k.startswith("nam")))
        r = val == D
        f1 = feats([m["hrrr18"], m["hrrr12"]])
        f2 = feats(list(m.values()))
        if f1 is not None:
            F1[r] = f1[:, iy[r], ix[r]].T
        if f2 is not None:
            F2[r] = f2[:, iy[r], ix[r]].T
    for k, v in nmem.items():
        v = np.array(v)
        lines.append(f"{k} members available per day: " + ", ".join(f"{n}: {int((v == n).sum())}" for n in np.unique(v)))
    y = z["label"][d1].astype(float)
    lg = np.log(np.clip(cur[d1], 1e-4, 1 - 1e-4) / (1 - np.clip(cur[d1], 1e-4, 1 - 1e-4)))
    X = {"M0": lg[:, None], "M1": np.column_stack([lg, F1]), "M2": np.column_stack([lg, F2])}
    month = val // 100
    preds = {}
    for k, Xk in X.items():
        p = np.zeros(len(d1))
        for mo in np.unique(month):
            te = month == mo
            clf = LogisticRegression(C=1e4, max_iter=500).fit(Xk[~te], y[~te])
            p[te] = clf.predict_proba(Xk[te])[:, 1]
        full = cur.copy(); full[d1] = p
        preds[k] = full
        clf = LogisticRegression(C=1e4, max_iter=500).fit(Xk, y)
        lines.append(f"{k} coefficients (all data): " + ", ".join(f"{c:+.3f}" for c in clf.coef_[0]) + f"; intercept {clf.intercept_[0]:+.3f}")
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    df, _ = fit_v12.load("v10")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    mm = (df.day == 1).to_numpy() & np.isfinite(cur)
    held = mm & (df.valid >= 20260701).to_numpy()
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", z["label"].astype(float))):
        for nm, msk in (("all", mm), ("Jul-Oct 2026", held)):
            T = {k: fit_v20.cat_table(a, yy, df, msk) for k, a in {"v2.0": cur, **preds}.items()}
            lines.append(f"Day 1 fair BSS {tn:8s} {nm:12s}: " + ", ".join(f"{k} {bss(t):.4f}" for k, t in T.items()) +
                         f"; P(M2 worse than M1) {p_worse(T['M2'], T['M1']):.0%}, P(M1 worse than M0) {p_worse(T['M1'], T['M0']):.0%}")
    paths = [("v2.0", C.PROCESSED / "early_detect_preds_s49_current.npz")]
    for k, a in preds.items():
        p_ = C.PROCESSED / f"early_detect_preds_pmh_{k}.npz"
        np.savez_compressed(p_, **{**{q: z[q] for q in z.files}, "p_v20": a})
        paths.append((k, p_))
    res = builds(paths, "ufvs_v2w_masked")

    def wcsi1(st):
        ws = wt = 0.0
        for lv in LEVELS:
            h, n, fa, nf = st.get(("FG", lv, 1), [0, 0, 0, 0])
            if n >= 10 and lv in WEIGHTS:
                ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    lines.append("Day 1 (v2w events): weighted CSI " + ", ".join(f"{k} {wcsi1(res[k][1]):.4f}" for k in res))
    for lv in (0.15, 0.40):
        lines.append(f"   {int(lv * 100)}% POD / forecast objects / false alarms: " + ", ".join(
            f"{k} {res[k][1][('FG', lv, 1)][0] / max(res[k][1][('FG', lv, 1)][1], 1):.3f} / {res[k][1][('FG', lv, 1)][3]} / {res[k][1][('FG', lv, 1)][2]}" for k in res))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
