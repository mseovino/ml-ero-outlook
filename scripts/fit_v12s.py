"""Regional logit-shift test for v1.2 (VALIDATION.md section 23): v1.2S vs v1.2, both refit on the fit period only.
    python -m scripts.fit_v12s     -> output/v12s_checks.txt; models/stack_v12s.json only if all checks pass
"""
import hashlib
import json

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from ero import config as C, grid
from scripts.fit_v12 import FIT_END, HOLD_START, cat_bss, fit, load
from scripts.fit_v12_addons import addon_matrix
from scripts.fit_v12r import GROUPS, group_of

SHRINK_DAYS = 30


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def shift(p, b):
    return 1 / (1 + np.exp(-(logit(p) + b)))


def mle_shift(p, y):
    nll = lambda b: -np.mean(y * np.log(np.clip(shift(p, b), 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - shift(p, b), 1e-6, 1)))
    return float(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x)


def main():
    df, Xc = load("v10")
    y = df.label.to_numpy()
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A])
    fitp = (df.init <= FIT_END).to_numpy()
    month = (df.valid // 100).to_numpy()
    grp = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    wcat = df.wpc_cat.values
    lines, held, shifts, ok = [], {}, {}, True
    for day in (1, 2, 3, 4, 5):
        d = (df.day == day).to_numpy()
        fp, hp = d & fitp, d & (df.init >= HOLD_START).to_numpy()
        oof = np.zeros(len(df))
        for mo in np.unique(month[fp]):
            tr, te = fp & (month != mo), fp & (month == mo)
            oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
        cal = iso.predict(oof)
        p12 = iso.predict(fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1])
        pS = p12.copy()
        gh = grp[hp]
        shifts[str(day)] = {}
        for g in sorted(set(GROUPS.values())):
            sel = fp & (grp == g)
            n = len(set(df.valid.values[sel & (y == 1)]))
            b_raw = mle_shift(cal[sel], y[sel])
            b = float(np.clip(b_raw * n / (n + SHRINK_DAYS), -1, 1))
            shifts[str(day)][g] = b
            pS[gh == g] = shift(p12[gh == g], b)
            lines.append(f"Day {day} {g}: shift {b:+.3f} (MLE {b_raw:+.3f}, {n} positive days)")
        yh, ch, vh = y[hp], df.clim.values[hp], df.valid.values[hp]
        b12, bS = cat_bss(p12, yh, ch, vh)[0], cat_bss(pS, yh, ch, vh)[0]
        held[day] = (b12, bS)
        fail = b12 - bS > 0.001
        ok &= not fail
        lines.append(f"Day {day}: held-back BSS v1.2 {b12:.4f} -> v1.2S {bS:.4f}{' [FAIL]' if fail else ''}")
        for g in sorted(set(GROUPS.values())):
            s = gh == g
            parts = []
            for nm, p in (("v1.2", p12), ("v1.2S", pS)):
                k = s & (p >= 0.40)
                parts.append(f"{nm} 40%+ fc {p[k].mean():.2f} obs {yh[k].mean():.2f} n={k.sum()} ({len(set(vh[k]))}d)"
                             if k.sum() else f"{nm} 40%+ none")
            k12, kS = s & (p12 >= 0.4), s & (pS >= 0.4)
            if k12.sum() >= 20 and kS.sum() >= 20 and \
                    abs(pS[kS].mean() - yh[kS].mean()) > abs(p12[k12].mean() - yh[k12].mean()):
                ok = False
                parts.append("[FAIL reliability]")
            parts.append(f"55%+ cells v1.2 {int((s & (p12 >= .55)).sum())} / v1.2S {int((s & (pS >= .55)).sum())}")
            lines.append(f"   {g:6s}: " + " | ".join(parts))
        lo = wcat[hp] <= 2
        hit12, fa12 = int((lo & (p12 >= .4) & (yh == 1)).sum()), int((lo & (p12 >= .4) & (yh == 0)).sum())
        hitS, faS = int((lo & (pS >= .4) & (yh == 1)).sum()), int((lo & (pS >= .4) & (yh == 0)).sum())
        lines.append(f"   early high end (ML>=40%, WPC<=SLGT): hits {hit12} -> {hitS}, false alarms {fa12} -> {faS}")
        if hit12 and (hit12 - hitS) / hit12 > 0.10 and not (fa12 and (fa12 - faS) / fa12 > (hit12 - hitS) / hit12):
            ok = False
            lines.append("   [FAIL early-high-end rule]")
        print("\n".join(lines[-13:]), flush=True)
    m12, mS = np.mean([h[0] for h in held.values()]), np.mean([h[1] for h in held.values()])
    ok &= mS >= m12
    lines.append(f"mean held-back BSS Days 1-5: v1.2 {m12:.4f} -> v1.2S {mS:.4f}")
    lines.append("VERDICT: " + ("v1.2S passes -> candidate saved (not live)" if ok else "v1.2S does NOT pass; v1.2 stays"))
    text = "\n".join(lines)
    print("\n".join(lines[-2:]), flush=True)
    (C.OUTPUT / "v12s_checks.txt").write_text(text + "\n", encoding="utf-8")
    if ok:
        model = json.loads((C.MODELS / "stack_v12.json").read_text())
        model["regional_shift"] = {"groups": GROUPS, "shift": shifts, "rule": "VALIDATION.md section 23"}
        p = C.MODELS / "stack_v12s.json"
        p.write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"saved {p} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
