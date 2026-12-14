"""Section 172: do HRRR rate / FFG-exceedance features separate verified from wrong live Day 1 MDT+ areas beyond the
live value? (VALIDATION.md 172)
    python -m scripts.s172_hrrr_areas   -> output/s172_hrrr_areas.txt
Day 1 only (HRRR covers only the Day 1 window). Areas, truth and live chain as in section 171.
"""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids

OUTF = C.OUTPUT / "s172_hrrr_areas.txt"
VDIR = C.PROCESSED / "v20_inputs_2run"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
FEATS = ["hrrr_pk1", "hrrr_pk3", "hrrr_tot", "r_hrrr_pk1", "r_hrrr_pk3", "r_hrrr_tot", "p_hrrr_n5"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    return roc_auc_score(y[ok], s[ok]) if len(set(y[ok].tolist())) == 2 else np.nan


def boot(fn, day, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ud = np.unique(day)
    pos = {d: np.flatnonzero(day == d) for d in ud}
    out = []
    for _ in range(n):
        idx = np.concatenate([pos[d] for d in rng.choice(ud, len(ud))])
        out.append(fn(idx))
    out = np.array(out, float)
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    from sklearn.linear_model import LogisticRegression
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] == 1 and k in GC
                  and (VDIR / f"{k[0]}.npz").exists())
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    rows = []
    for k in keys:
        f = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), 1, model), nan=0.0)
        pp = np.asarray(PP[k[0]])
        H = np.load(VDIR / f"{k[0]}.npz")
        hv = {n: H[f"1_{n}"].astype(float) if f"1_{n}" in H.files else None for n in FEATS}
        lab, n = ndi.label((f >= 0.40) & L, K3)
        for j in range(1, n + 1):
            m = lab == j
            near2 = ndi.binary_dilation(m, K3, iterations=2) & L
            near1 = ndi.binary_dilation(m, K3, iterations=1) & L
            pm = int(pp[near2].max())
            if pm not in (0, 1, 2, 3, 4):
                continue
            hf = [np.nanmax(hv[nm][near1]) if hv[nm] is not None and np.isfinite(hv[nm][near1]).any() else np.nan
                  for nm in FEATS]
            rows.append([k[0], k[0] // 100, (k[0] // 100 % 100) in COOL, int(m.sum()), float(f[m].max()), pm] + hf)
    A = np.array(rows, float)
    day, mon, cool, size, fmax, pm = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5]
    Hf = A[:, 6:]
    ver, wro = pm >= 3, pm <= 2
    log(f"Section 172: {len(keys)} Day 1 grids; live MDT+ areas {len(A)}: verified {int(ver.sum())}, wrong {int(wro.sum())}")
    hasH = np.isfinite(Hf).all(axis=1)
    log(f"  areas with all HRRR features {int(hasH.sum())} (verified {int((ver & hasH).sum())}, wrong {int((wro & hasH).sum())})")
    s = hasH  # every area is verified or wrong (PP max <= 2 or >= 3)
    y = ver[s].astype(int)
    d_s = day[s]
    log("\n=== (a) univariate AUC, verified vs wrong (95% day-block bootstrap) ===")
    for nm, x in [("live max value", fmax[s]), ("log size", np.log(size[s]))] + [(nm, Hf[s, i]) for i, nm in enumerate(FEATS)]:
        a = auc(y, x)
        lo, hi = boot(lambda ix: auc(y[ix], x[ix]), d_s)
        mv, mw = np.nanmedian(x[y == 1]), np.nanmedian(x[y == 0])
        log(f"  {nm:16s} AUC {a:.3f} [{lo:.3f}, {hi:.3f}]  median verified {mv:.3g} / wrong {mw:.3g}")
    lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    Xb = np.column_stack([lg(fmax[s]), np.log(size[s]), cool[s]])
    Xh = np.column_stack([Xb, np.log1p(np.clip(Hf[s][:, :3], 0, None)), np.log(np.clip(Hf[s][:, 3:6], 1e-3, None)), Hf[s][:, 6]])
    mo = mon[s]

    def oof(X):
        P = np.full(len(X), np.nan)
        for m_ in np.unique(mo):
            te, tr = mo == m_, mo != m_
            if len(set(y[tr].tolist())) < 2:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            P[te] = LogisticRegression(C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
        return P
    Pb, Ph = oof(Xb), oof(Xh)
    ab, ah = auc(y, Pb), auc(y, Ph)
    log("\n=== (b) area logistic, leave-one-month-out ===")
    log(f"  baseline AUC {ab:.3f}; + HRRR AUC {ah:.3f}; gain {ah - ab:+.3f}")
    gains_ok = []
    for seed in (0, 1, 2):
        lo, hi = boot(lambda ix: auc(y[ix], Ph[ix]) - auc(y[ix], Pb[ix]), d_s, seed=seed)
        gains_ok.append(ah - ab >= 0.05 and lo > 0)
        log(f"  seed {seed}: gain 95% CI [{lo:+.3f}, {hi:+.3f}]")
    log("\n=== (c) operating check: demote areas until 30% of wrong areas are removed ===")
    nw, nv = int((y == 0).sum()), int((y == 1).sum())
    lost = {}
    for nm, P in (("baseline", Pb), ("+HRRR", Ph)):
        ok = np.isfinite(P)
        th = np.quantile(P[ok & (y == 0)], 0.30)
        dem = ok & (P <= th)
        lost[nm] = int((dem & (y == 1)).sum())
        log(f"  {nm:8s}: threshold {th:.3f}; wrong removed {int((dem & (y == 0)).sum())}/{nw}; verified lost {lost[nm]}/{nv} ({lost[nm] / nv:.2f})")
    hi_ = fmax[s] >= 0.70
    log("\n=== Descriptive: live HIGH (>= .70) Day 1 areas ===")
    log(f"  {int(hi_.sum())} areas; with PP HIGH nearby {int((pm[s][hi_] >= 4).sum())}")
    for i, nm in enumerate(FEATS[:2] + FEATS[3:5]):
        j = FEATS.index(nm)
        a_, b_ = Hf[s][hi_ & (pm[s] >= 4), j], Hf[s][hi_ & (pm[s] < 4), j]
        log(f"  {nm:12s} median PP-HIGH {np.nanmedian(a_) if len(a_) else np.nan:.3g} / not {np.nanmedian(b_) if len(b_) else np.nan:.3g}")
    p1 = all(gains_ok)
    p2 = lost["+HRRR"] / nv <= 0.10 and lost["baseline"] - lost["+HRRR"] >= 10
    log("\n=== Pre-declared reading ===")
    log(f"  criterion 1 (AUC gain >= .05, CI > 0, 3 seeds): {'pass' if p1 else 'fail'}")
    log(f"  criterion 2 (<= 10% verified lost and >= 10 fewer than baseline): {'pass' if p2 else 'fail'}")
    log("=> PASS" if p1 and p2 else "=> FAIL")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
