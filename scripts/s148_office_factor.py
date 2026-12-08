"""Section 148: office factor in the impact calibration - shrink thin offices (VALIDATION.md 148).
    python -m scripts.s148_office_factor   -> output/s148_office_factor.txt
Variants CUR / CAP1 / MIN30 / K50 / WREG of the calibration's office factor; leave-one-month-out refit exactly as
section 115 candidate C; each through the deployed chain (s133_d45 shadow); category CSI vs PP v5 (West, national,
western WA box), Days 1-5; pre-registered pass / selection rule and day-block bootstrap seed check.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import iso_fit, office_counts, rows as srows, to_grids

OUTF = C.OUTPUT / "s148_office_factor.txt"
NAMES = ("CUR", "CAP1", "MIN30", "K50", "WREG")
ORDER = ("CAP1", "MIN30", "K50", "WREG")          # simplicity order for ties
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def factor(name, tot, west_off, g):
    imp, exc = tot[:, 0], tot[:, 1]
    cur = np.log((imp + 5 * g) / (exc + 5))
    if name == "CUR":
        return cur
    if name == "CAP1":
        return np.clip(cur, -1, 1)
    if name == "MIN30":
        return np.where(exc < 30, np.log(g), cur)
    if name == "K50":
        return np.log((imp + 50 * g) / (exc + 50))
    if name == "WREG":
        w = np.log((imp[west_off].sum() + 5 * g) / (exc[west_off].sum() + 5))
        return np.where(west_off, w, cur)
    raise ValueError(name)


def candidate_c(R, OC, cw, name, west_off):
    """Section 115 candidate C (s115_overlay.candidates) with the office factor rule `name`."""
    n = len(R["p"])
    out = np.full(n, np.nan, np.float32)
    months = np.unique(R["month"])
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = np.unique(strata)
    lp_all = np.log(np.clip(R["p"], 1e-3, 0.999) / (1 - np.clip(R["p"], 1e-3, 0.999)))
    oh_all = (strata[:, None] == ust[None, :]).astype(np.float32)
    for d in range(1, 6):
        md = R["d"] == d
        for mth in months:
            te = md & (R["month"] == mth)
            tr = md & (R["month"] != mth)
            if not te.any():
                continue
            tot = sum(v for k, v in OC.items() if k != mth)
            g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
            fac = factor(name, tot, west_off, g)
            cell_fac = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))

            def X(sel):
                return np.column_stack([lp_all[sel], R["u"][sel], R["d30"][sel], cell_fac[R["cell"][sel]], oh_all[sel]])

            lr = LogisticRegression(C=1.0, max_iter=500)
            xtr = X(tr)
            lr.fit(xtr, R["y"][tr])
            rc = iso_fit(lr.predict_proba(xtr)[:, 1], R["y"][tr])
            out[te] = rc.predict(lr.predict_proba(X(te))[:, 1])
        print(f"  {name} day {d} done", flush=True)
    return out


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, REG, CWA = S.ml_grids(), S.regions(), S.offices()
    R = srows(ML, dates, T, REG)
    OC, cw = office_counts(dates, T, CWA)
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    cwf = cw.ravel()
    lonf = grid.LON2D.ravel()
    land = S.LAND.ravel()
    west_off = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > 0.5 if ((cwf == i) & land).any() else False
                         for i in range(len(ids))])
    log(f"Section 148: office factor variants; {len(R['p']):,} rows; West offices: {int(west_off.sum())} of {len(ids)}")
    tot = sum(OC.values())
    g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
    full = {nm: factor(nm, tot, west_off, g) for nm in NAMES}
    for nm in NAMES[1:]:
        ch = np.abs(full[nm] - full["CUR"]) > 0.25
        log(f"  {nm}: full-sample factor changes > .25 at {int(ch.sum())} offices; SEW {full['CUR'][ids.index('SEW')]:+.2f} -> "
            f"{full[nm][ids.index('SEW')]:+.2f}, PQR {full['CUR'][ids.index('PQR')]:+.2f} -> {full[nm][ids.index('PQR')]:+.2f}")

    P = {}
    for nm in NAMES:
        P[nm] = candidate_c(R, OC, cw, nm, west_off)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    assert (zc["v"] == R["v"]).all() and (zc["cell"] == R["cell"]).all()
    mx = float(np.nanmax(np.abs(P["CUR"] - zc["p"])))
    log(f"  check: CUR vs s115_C max |diff| {mx:.2e}")
    if not mx < 1e-6:
        log("  STOP: CUR does not reproduce s115_C (pre-registered check)")
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids([k for k in keys if k[1] <= 3]), sev_grids()
    west = (grid.LON2D <= -104) & L
    box = (grid.LAT2D >= 45.75) & (grid.LAT2D <= 49.0) & (grid.LON2D >= -125.0) & (grid.LON2D <= -121.75) & L
    areas = {"West": west, "Nat": L}
    # counts per key: for area, level (SLGT .15 / MDT .40): hits, forecast, observed; plus box MDT+ cells verifying < SLGT
    A = {nm: {} for nm in NAMES}
    for nm in NAMES:
        GC = to_grids(R, P[nm], ML)
        for k in keys:
            if k not in GC:
                continue
            v, d = k
            f = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model), nan=0.0)
            pp = np.asarray(PP[v])
            row = []
            for a in ("West", "Nat"):
                for thr, lv in ((0.15, 2), (0.40, 3)):
                    fm, om = (f >= thr) & areas[a], (pp >= lv) & areas[a]
                    row += [(fm & om).sum(), fm.sum(), om.sum()]
            bm = (f >= 0.40) & box
            row += [(bm & (pp < 2)).sum(), bm.sum(), ((f >= 0.55) & box).sum()]
            A[nm][k] = row
        print(f"  scored {nm}", flush=True)
    common = sorted(set.intersection(*(set(A[nm]) for nm in NAMES)))
    csi = lambda s, j: s[j] / max(s[j + 1] + s[j + 2] - s[j], 1)
    COL = {("West", "SLGT"): 0, ("West", "MDT"): 3, ("Nat", "SLGT"): 6, ("Nat", "MDT"): 9}
    tab = {}
    for d in (1, 2, 3, 4, 5):
        K = [k for k in common if k[1] == d]
        log(f"\n=== Day {d}: {len(K)} valid dates ===")
        for nm in NAMES:
            s = np.array([A[nm][k] for k in K], float).sum(0)
            tab[(nm, d)] = s
            log(f"  {nm:5s}: West SLGT+ {csi(s, 0):.3f} MDT+ {csi(s, 3):.3f} | Nat SLGT+ {csi(s, 6):.3f} MDT+ {csi(s, 9):.3f} "
                f"(MDT+ area {int(s[10])} vs PP {int(s[11])}) | WA box MDT+ {int(s[13])} cells, below SLGT {int(s[12])}, >=.55 {int(s[14])}")
    log("\n=== Pre-registered rule ===")
    fa = {nm: sum(tab[(nm, d)][12] for d in (1, 2, 3)) for nm in NAMES}
    passing = []
    for nm in NAMES[1:]:
        c1 = fa[nm] <= 0.5 * fa["CUR"]
        c2 = all(csi(tab[(nm, d)], j) >= csi(tab[("CUR", d)], j) - 0.005 for d in (1, 2, 3) for j in (0, 3))
        c3 = (all(csi(tab[(nm, d)], 6) >= csi(tab[("CUR", d)], 6) - 0.005 and csi(tab[(nm, d)], 9) >= csi(tab[("CUR", d)], 9) - 0.01
                  for d in (1, 2, 3)) and all(csi(tab[(nm, d)], 6) >= csi(tab[("CUR", d)], 6) - 0.005 for d in (4, 5)))
        log(f"  {nm}: (1) WA box MDT+ below SLGT {int(fa[nm])} vs CUR {int(fa['CUR'])} {'pass' if c1 else 'FAIL'}; "
            f"(2) West CSI {'pass' if c2 else 'FAIL'}; (3) national CSI {'pass' if c3 else 'FAIL'}")
        if c1 and c2 and c3:
            passing.append(nm)
    if not passing:
        log("  => no variant passes: keep CUR")
    else:
        score = {nm: sum(csi(tab[(nm, d)], 0) + csi(tab[(nm, d)], 3) for d in (1, 2, 3)) for nm in passing}
        top = max(score.values())
        pick = next(nm for nm in ORDER if nm in passing and score[nm] >= top - 0.002)
        log(f"  passing {passing}; West (SLGT+ + MDT+) CSI sums {({k: round(v, 3) for k, v in score.items()})}; pick {pick}")
        ok = True
        for d in (1, 2, 3):
            K = [k for k in common if k[1] == d]
            vday = np.array([k[0] for k in K])
            days = np.unique(vday)
            idx = [np.where(vday == u)[0] for u in days]
            X = np.array([A[pick][k] for k in K], float)
            Y = np.array([A["CUR"][k] for k in K], float)
            for j, nmj in ((6, "SLGT+"), (9, "MDT+")):
                for seed in (148, 2):
                    rng = np.random.default_rng(seed)
                    bs = []
                    for _ in range(1000):
                        sel = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                        bs.append(csi(X[sel].sum(0), j) - csi(Y[sel].sum(0), j))
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    ok &= lo >= -0.01
                    log(f"  Day {d} national {nmj} {pick} - CUR {csi(X.sum(0), j) - csi(Y.sum(0), j):+.3f}, seed {seed} CI {lo:+.3f}..{hi:+.3f}")
        log(f"  => seed check {'PASS: deploy ' + pick if ok else 'FAIL: keep CUR'}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


def refit(rule, write=False):
    """All-months refit of the deployed calibration (impact_overlay.fit procedure) with office factor rule `rule`.
    Only office_factor / office_global / cell_factor / days change; rules, strata, regions and notes are kept.
    Returns (new model, max |coef diff| vs the deployed file)."""
    from sklearn.isotonic import IsotonicRegression
    from scripts.impact_overlay import MODEL, _feats, calibrate
    old = json.loads(MODEL.read_text())
    dates, T, _ = S.load_truth()
    ML, REG, CWA = S.ml_grids(), S.regions(), S.offices()
    R = srows(ML, dates, T, REG)
    OC, cw = office_counts(dates, T, CWA)
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    assert ids == old["office_ids"]
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    west_off = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > 0.5 if ((cwf == i) & land).any() else False
                         for i in range(len(ids))])
    tot = sum(OC.values())
    g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
    fac = factor(rule, tot, west_off, g)
    cell_fac = np.where(cwf >= 0, fac[np.clip(cwf, 0, None)], np.log(g))
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = sorted(np.unique(strata).tolist())
    assert ust == old["strata"]
    new = dict(old)
    new.update(office_factor=fac.tolist(), office_global=float(np.log(g)), cell_factor=cell_fac.tolist(), days={})
    check, dmax = {}, 0.0
    for d in range(1, 6):
        m = R["d"] == d
        X = _feats(R["p"][m], R["u"][m], R["d30"][m], cell_fac[R["cell"][m]], strata[m], ust)
        lr = LogisticRegression(C=1.0, max_iter=500).fit(X, R["y"][m])
        z = lr.predict_proba(X)[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(z, R["y"][m])
        new["days"][str(d)] = {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
                               "iso_x": iso.X_thresholds_.tolist(), "iso_y": iso.y_thresholds_.tolist()}
        dmax = max(dmax, float(np.max(np.abs(np.array(new["days"][str(d)]["coef"]) - np.array(old["days"][str(d)]["coef"])))))
        check[d] = (m, iso.predict(z))
    mx = 0.0   # the stand-alone apply path (stored cell factors) must reproduce fit-time values
    for d, (m, ref) in check.items():
        idx = np.flatnonzero(m)
        for v in np.unique(R["v"][idx])[::7]:
            sel = idx[R["v"][idx] == v]
            a = np.full(grid.NY * grid.NX, np.nan); a[R["cell"][sel]] = R["p"][sel]
            d30 = np.zeros(grid.NY * grid.NX); d30[R["cell"][sel]] = R["d30"][sel]
            out = calibrate(a.reshape(grid.NY, grid.NX), d, int(v), d30.reshape(grid.NY, grid.NX), new)
            mx = max(mx, float(np.nanmax(np.abs(out.ravel()[R["cell"][sel]] - ref[np.searchsorted(idx, sel)]))))
    log(f"refit {rule}: max |coef - deployed| {dmax:.2e}; apply-path consistency max |diff| {mx:.2e}")
    assert mx < 1e-9, "apply path does not reproduce the fit"
    if write:
        new["office_rule"] = "MIN30 (VALIDATION 148): offices with < 30 Stage IV > FFG cell-days get the national factor"
        new["source"] = old["source"] + "; office factor MIN30 (148, 2026-12-07)"
        MODEL.write_text(json.dumps(new), encoding="utf-8")
        log(f"wrote {MODEL}")
    return new, dmax


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "deploy":
        _, dcur = refit("CUR")
        assert dcur < 1e-6, f"CUR refit does not reproduce the deployed file ({dcur:.2e})"
        refit("MIN30", write=True)
    else:
        main()
