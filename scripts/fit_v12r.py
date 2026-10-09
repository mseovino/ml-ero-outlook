"""Regional calibration test for v1.2 (VALIDATION.md section 22): v1.2R vs v1.2, both refit on the fit period only.
    python -m scripts.fit_v12r     -> output/v12r_checks.txt; models/stack_v12r.json only if all checks pass
"""
import hashlib
import json

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ero import config as C, grid, stack, wpc
from scripts.cap_calibration import capped_map
from scripts.fit_v12 import FIT_END, HOLD_START, cat_bss, fit, load
from scripts.fit_v12_addons import addon_matrix

MIN_POS_DAYS = 40
GROUPS = {"PCST": "WEST", "ROCK": "WEST", "SW": "WEST", "NGP": "PLAINS", "SGP": "PLAINS",
          "MDWST": "MDWST", "NE": "NE", "SE": "SE"}


def csu_region(lat, lon):
    lat, lon = np.asarray(lat), np.asarray(lon)
    r = np.full(lat.shape, "SE", dtype=object)
    r[(lon >= -95) & (lon < -80.5) & (lat >= 36.5)] = "MDWST"
    r[(lon >= -80.5) & (lat >= 36.5)] = "NE"
    r[(lon >= -104) & (lon < -95) & (lat >= 40)] = "NGP"
    r[(lon >= -104) & (lon < -95) & (lat < 40)] = "SGP"
    r[(lon >= -117) & (lon < -104) & (lat >= 38)] = "ROCK"
    r[(lon >= -117) & (lon < -104) & (lat < 38)] = "SW"
    r[lon < -117] = "PCST"
    return r


def group_of(lat, lon):
    return np.vectorize(GROUPS.get)(csu_region(lat, lon))


def main():
    df, Xc = load("v10")
    y = df.label.to_numpy()
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A])
    fitp = (df.init <= FIT_END).to_numpy()
    month = (df.valid // 100).to_numpy()
    grp = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values])
    wcat = df.wpc_cat.values
    lines, held, maps = [], {}, {}
    ok = True
    for day in (1, 2, 3, 4, 5):
        d = (df.day == day).to_numpy()
        fp, hp = d & fitp, d & (df.init >= HOLD_START).to_numpy()
        oof = np.zeros(len(df))
        for mo in np.unique(month[fp]):
            tr, te = fp & (month != mo), fp & (month == mo)
            oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[fp], y[fp])
        raw_h = fit(X[fp], y[fp]).predict_proba(X[hp])[:, 1]
        p12 = iso.predict(raw_h)
        pR = p12.copy()
        maps[str(day)] = {}
        gh = grp[hp]
        for g in sorted(set(GROUPS.values())):
            sel = fp & (grp == g)
            npos = len(set(df.valid.values[sel & (y == 1)]))
            if npos < MIN_POS_DAYS:
                lines.append(f"Day {day} {g}: {npos} positive days < {MIN_POS_DAYS} -> CONUS map")
                continue
            _, (cx, cy) = capped_map(oof[sel], y[sel], df.valid.values[sel])
            maps[str(day)][g] = dict(calib_x=cx, calib_y=cy)
            pR[gh == g] = np.interp(raw_h[gh == g], cx, cy)
        yh, ch, vh = y[hp], df.clim.values[hp], df.valid.values[hp]
        b12, bR = cat_bss(p12, yh, ch, vh)[0], cat_bss(pR, yh, ch, vh)[0]
        held[day] = (b12, bR)
        lines.append(f"Day {day}: held-back BSS v1.2 {b12:.4f} -> v1.2R {bR:.4f}")
        ok &= b12 - bR <= 0.001
        for g in sorted(set(GROUPS.values())):
            s = gh == g
            parts = []
            for nm, p in (("v1.2", p12), ("v1.2R", pR)):
                k = s & (p >= 0.40)
                parts.append(f"{nm} 40%+ fc {p[k].mean():.2f} obs {yh[k].mean():.2f} n={k.sum()} ({len(set(vh[k]))}d)"
                             if k.sum() else f"{nm} 40%+ none")
                if nm == "v1.2":
                    k12 = k
            k12, kR = s & (p12 >= 0.4), s & (pR >= 0.4)
            if k12.sum() >= 20 and kR.sum() >= 20:
                e12, eR = abs(p12[k12].mean() - yh[k12].mean()), abs(pR[kR].mean() - yh[kR].mean())
                if eR > e12:
                    ok = False
                    parts.append("[FAIL reliability]")
            n55 = f"55%+ cells v1.2 {int((s & (p12 >= .55)).sum())} / v1.2R {int((s & (pR >= .55)).sum())}"
            lines.append(f"   {g:6s}: " + " | ".join(parts) + " | " + n55)
        lo = wcat[hp] <= 2
        hit12, fa12 = int((lo & (p12 >= .4) & (yh == 1)).sum()), int((lo & (p12 >= .4) & (yh == 0)).sum())
        hitR, faR = int((lo & (pR >= .4) & (yh == 1)).sum()), int((lo & (pR >= .4) & (yh == 0)).sum())
        lines.append(f"   early high end (ML>=40%, WPC<=SLGT): hits {hit12} -> {hitR}, false alarms {fa12} -> {faR}")
        if hit12 and (hit12 - hitR) / hit12 > 0.10 and not (fa12 and (fa12 - faR) / fa12 > (hit12 - hitR) / hit12):
            ok = False
            lines.append("   [FAIL early-high-end rule]")
        print("\n".join(lines[-12:]), flush=True)
    m12, mR = np.mean([h[0] for h in held.values()]), np.mean([h[1] for h in held.values()])
    ok &= mR >= m12
    lines.append(f"mean held-back BSS Days 1-5: v1.2 {m12:.4f} -> v1.2R {mR:.4f}")
    lines.append("VERDICT: " + ("v1.2R passes -> candidate saved (not live)" if ok else "v1.2R does NOT pass; v1.2 stays"))
    text = "\n".join(lines)
    print(text.split("\n")[-2:], flush=True)
    (C.OUTPUT / "v12r_checks.txt").write_text(text + "\n", encoding="utf-8")
    if ok:
        model = json.loads((C.MODELS / "stack_v12.json").read_text())
        model["regional_calibration"] = {"groups": GROUPS, "maps": maps, "rule": "VALIDATION.md section 22"}
        p = C.MODELS / "stack_v12r.json"
        p.write_text(json.dumps(model, indent=1), encoding="utf-8")
        print(f"saved {p} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
