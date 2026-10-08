"""Calibration tail rule (VALIDATION.md section 20): merge isotonic top blocks until the top block spans >= 30 days.

Tests v1.2 (models/stack_v12.json) and v1.4 (models/stack_v14.json): uncapped vs capped map on the held-back
Jul-Oct 2026 months. Writes capped models as stack_v12c.json / stack_v14c.json when the rule's checks pass.
"""
import hashlib
import json

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ero import config as C
from scripts.fit_v12 import FIT_END, HOLD_START, cat_bss, fit, load
from scripts.fit_v12_addons import addon_matrix
from scripts.fit_v14 import v14_matrix

MIN_DAYS = 30


def capped_map(oof, y, days):
    """Isotonic fit, then merge top blocks until the top block covers >= MIN_DAYS distinct days.
    Returns (calib_x, calib_y) as a step map usable with np.interp (pairs at each block's raw min and max)."""
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof, y)
    cal = iso.predict(oof)
    vals = np.unique(cal)
    blocks = [dict(lo=oof[cal == v].min(), hi=oof[cal == v].max(), sel=(cal == v)) for v in vals]  # ascending
    while len(blocks) > 1 and len(set(days[blocks[-1]["sel"]])) < MIN_DAYS:
        top, nxt = blocks.pop(), blocks.pop()
        blocks.append(dict(lo=nxt["lo"], hi=top["hi"], sel=top["sel"] | nxt["sel"]))
    xs, ys = [], []
    for b in blocks:
        v = float(y[b["sel"]].mean())
        xs += [float(b["lo"]), float(b["hi"])]
        ys += [v, v]
    ys = np.maximum.accumulate(ys)  # keep it monotone after merging
    return iso, (xs, [float(v) for v in ys])


def top_bin(p, y):
    s = p >= 0.55
    return (abs(float(p[s].mean() - y[s].mean())), int(s.sum())) if s.sum() else (None, 0)


def main():
    df, Xc = load("v10")
    y = df.label.to_numpy()
    A, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, A])
    X14 = np.hstack([X12, v14_matrix(df)])
    fitp = (df.init <= FIT_END).to_numpy()
    month = (df.valid // 100).to_numpy()
    report = []
    for name, X, path in (("v1.2", X12, "stack_v12.json"), ("v1.4", X14, "stack_v14.json")):
        model = json.loads((C.MODELS / path).read_text())
        ok, new_days = True, {}
        for day in (1, 2, 3, 4, 5):
            d = (df.day == day).to_numpy()
            fp, hp = d & fitp, d & (df.init >= HOLD_START).to_numpy()
            oof = np.zeros(len(df))
            for mo in np.unique(month[fp]):
                tr, te = fp & (month != mo), fp & (month == mo)
                oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            iso, (cx, cy) = capped_map(oof[fp], y[fp], df.valid.values[fp])
            raw_h = fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1]
            p_unc, p_cap = iso.predict(raw_h), np.interp(raw_h, cx, cy)
            b_unc = cat_bss(p_unc, y[hp], df.clim.values[hp], df.valid.values[hp])[0]
            b_cap = cat_bss(p_cap, y[hp], df.clim.values[hp], df.valid.values[hp])[0]
            t_unc, t_cap = top_bin(p_unc, y[hp]), top_bin(p_cap, y[hp])
            c1 = b_unc - b_cap <= 0.001
            c2 = not (t_unc[1] >= 20 and t_cap[1] >= 20 and t_cap[0] > t_unc[0])
            ok &= c1 and c2
            new_days[str(day)] = dict(calib_x=cx, calib_y=cy)
            report.append(f"{name} Day {day}: top value uncapped {max(iso.y_thresholds_):.2f} -> capped {max(cy):.2f} | "
                          f"held-back BSS {b_unc:.4f} -> {b_cap:.4f} [{'ok' if c1 else 'FAIL'}] | 55%+ |fc-obs| "
                          f"{t_unc} -> {t_cap} [{'ok' if c2 else 'FAIL'}]")
            print(report[-1], flush=True)
        report.append(f"{name}: {'ADOPT capped map' if ok else 'keep uncapped'}")
        print(report[-1], flush=True)
        if ok:
            for k, v in new_days.items():
                model["days"][k].update(v)
            model["calibration"] = f"isotonic, top block merged to >= {MIN_DAYS} days (VALIDATION.md section 20)"
            out = C.MODELS / path.replace(".json", "c.json")
            out.write_text(json.dumps(model, indent=1), encoding="utf-8")
            report.append(f"   saved {out.name} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
            print(report[-1], flush=True)
    (C.OUTPUT / "cap_calibration.txt").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
