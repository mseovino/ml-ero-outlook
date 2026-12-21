"""Section 198 (f): the candidate B3 as deployable model files, in a scratch folder (data/processed/s198/cand); models/ is never touched.
    V2A_TAG=2run python -m scripts.s198c_candidate stack D    final stack for lead day D on the corrected labels (as hfa.fit / freeze_e2)
    V2A_TAG=2run python -m scripts.s198c_candidate maps       R-east, West Oct-May and Days 4-5 West maps on the refitted stacks
    V2A_TAG=2run python -m scripts.s198c_candidate cal        impact calibration on the clean impact truth (as impact_overlay.fit, s148 MIN30, s178_fit)
    V2A_TAG=2run python -m scripts.s198c_candidate assemble   writes the five candidate files and checks them against the live ones
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import json
import sys

import numpy as np

from ero import config as C, grid
from scripts.s198_flash_refit import COOL, D

CAND = D / "cand"
MDT_T = {"1": 0.40, "2": 0.3635, "3": 0.3277}   # 198b B3


def stack_day(d):
    import pandas as pd
    from scripts import fit_v12, fit_v20
    from scripts.stack_alternatives import lr_fit
    r = np.load(D / f"rows{d}.npz")
    df = pd.DataFrame({c: r[c] for c in ("init", "valid", "day")})
    y = np.load(D / "labels.npz")["ufvs_v2c_masked"][r["k"]].astype(float)
    X = np.load(D / f"X{d}.npy", mmap_mode="r")
    fit_v20.fit = lr_fit(1.0)
    fit_v12.rng = np.random.default_rng(0)
    p, _, _, mapping = fit_v20.preds(X, y, df, d, d <= 3)
    lr = fit_v20.fit(X, y)
    ref = np.load(D / f"oof{d}_a1_s0.npy")
    ok = np.isfinite(p) & np.isfinite(ref)
    CAND.mkdir(exist_ok=True)
    (CAND / f"day{d}.json").write_text(json.dumps({"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]],
                                                   "calib_x": [float(v) for v in mapping["calib_x"]], "calib_y": [float(v) for v in mapping["calib_y"]]}))
    print(f"day {d}: written; out-of-fold vs the scored arm: max |diff| {np.abs(p[ok] - ref[ok]).max():.1e}", flush=True)


def maps():
    from scripts.d45_fixes import frame45
    from scripts.early_detect import CACHE
    from scripts.freeze_e2 import wmaps
    from scripts.lowrate_cal import fit_map, full_maps, regime
    from scripts.ne_analogs import frame
    z, lab = np.load(CACHE), np.load(D / "labels.npz")
    p20, p45 = z["p_v20"].astype(float).copy(), z["p_v12"].astype(float).copy()
    for d in range(1, 6):
        k, o = np.load(D / f"rows{d}.npz")["k"], np.load(D / f"oof{d}_a1_s0.npy")
        t = p20 if d <= 3 else p45
        m = np.isfinite(t[k])
        t[k[m]] = o[m]
    fr = frame()
    fr["p_v20"], fr["label"] = p20[fr.k.values], lab["ufvs_v2c_masked"][fr.k.values].astype(float)
    regional = full_maps(fr)
    fr["label"] = lab["ufvs_v2wc_masked"][fr.k.values].astype(float)
    west = {}
    for d in (1, 2, 3):
        q = fr[(fr.day == d) & (fr.p_v20 >= .05) & (fr.region == "WEST") & fr.month.isin(COOL)]
        q = q[regime(d, q).to_numpy()]
        west[str(d)] = list(fit_map(q.p_v20.values, q.label.values, q.valid.values))
    f45 = frame45(z)
    f45["label"] = lab["ufvs_v2wc_masked"][f45.k.values].astype(float)
    out = {"regional": regional, "west": west, "w_maps_e2": wmaps(f45, p45[f45.k.values])}
    (CAND / "maps_raw.json").write_text(json.dumps(out))
    print(json.dumps(out), flush=True)


def cal():
    from sklearn.linear_model import LogisticRegression
    from scripts import s114_scorecard as S
    from scripts.impact_overlay import MODEL, _feats
    from scripts.s115_overlay import office_counts, rows as srows
    from scripts.s148_office_factor import factor
    from scripts.s157_imp_intensity import attach_features, cleaned_truth, intensity_cols, iso_fit
    from scripts.s198_flash_refit import ml_grids
    model = json.loads(MODEL.read_text())
    dates, T, _ = S.load_truth()
    T = cleaned_truth(dates, T)
    CWA = S.offices()
    R = srows(ml_grids(1), dates, T, S.regions())
    OC, cw = office_counts(dates, T, CWA)
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    n = len(model["office_ids"])
    wo = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > .5 if ((cwf == i) & land).any() else False for i in range(n)])
    tot = sum(OC.values())
    g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
    fac = factor("MIN30", tot, wo, g)
    cf = np.where(cwf >= 0, fac[np.clip(cwf, 0, None)], np.log(g))
    old = np.array(model["cell_factor"])
    print(f"office factor: national {model['office_global']:.3f} -> {np.log(g):.3f}; land cells median change {np.median((cf - old)[land]):+.3f}", flush=True)
    st = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    assert sorted(np.unique(st).tolist()) == model["strata"]
    EX = np.column_stack(intensity_cols(*attach_features(R)))
    days, c1 = {}, {}
    for d in range(1, 6):
        m = R["d"] == d
        X0 = _feats(R["p"][m], R["u"][m], R["d30"][m], cf[R["cell"][m]], st[m], model["strata"])
        for tgt, X in ((days, X0),) + (((c1, np.column_stack([X0, EX[m]])),) if d <= 3 else ()):
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(X, R["y"][m])
            iso = iso_fit(lr.predict_proba(X)[:, 1], R["y"][m])
            tgt[str(d)] = {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "iso_x": iso.X_thresholds_.tolist(), "iso_y": iso.y_thresholds_.tolist()}
        print(f"cal day {d}: {int(m.sum()):,} rows", flush=True)
    (CAND / "cal_raw.json").write_text(json.dumps({"office_factor": fac.tolist(), "office_global": float(np.log(g)), "cell_factor": cf.tolist(), "days": days, "days_c1": c1}))


def assemble():
    M = C.MODELS
    rd = lambda p: json.loads(p.read_text(encoding="utf-8"))
    mp, cl = rd(CAND / "maps_raw.json"), rd(CAND / "cal_raw.json")
    note = "198 B3: refitted on UFVS plus the real flash flood reports"
    for name, days in (("stack_v20_hfa_u_2run.json", (1, 2, 3)), ("stack_e2.json", (4, 5))):
        m = rd(M / name)
        for d in days:
            q = rd(CAND / f"day{d}.json")
            assert len(q["coef"]) == len(m["feats"])
            a, b = np.array(m["days"][str(d)]["coef"]), np.array(q["coef"])
            print(f"day {d}: coefficients vs live corr {np.corrcoef(a, b)[0, 1]:.3f}")
            m["days"][str(d)] = q
        m["labels"] = note
        (CAND / name).write_text(json.dumps(m, indent=1), encoding="utf-8")
    m = rd(M / "lowrate_cal.json")
    m["maps"], m["seasonal"]["WEST"]["maps"] = mp["regional"], mp["west"]
    (CAND / "lowrate_cal.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    m = rd(M / "d45_fixes.json")
    m["w_maps_e2"] = mp["w_maps_e2"]
    (CAND / "d45_fixes.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    m = rd(M / "impact_overlay.json")
    m.update(cl)
    m["rules"]["mdt_t"] = {k: v for k, v in MDT_T.items() if v != 0.40}
    (CAND / "impact_overlay.json").write_text(json.dumps(m), encoding="utf-8")
    print("candidate files:", sorted(p.name for p in CAND.iterdir()))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"stack": lambda: stack_day(int(a[1])), "maps": maps, "cal": cal, "assemble": assemble}[a[0]]()
