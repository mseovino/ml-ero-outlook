"""Impact-scale first guess (VALIDATION.md 115-115c; display-only shadow, Phase 2): candidate C fitted on all
16 months, then S(15) SLGT small-area, D(20) MDT small-area, M(.025) MRGL line and guard G' (VALIDATION 115e).
    python -m scripts.impact_overlay fit     -> models/impact_overlay.json (+ in-sample consistency check)
    apply_init(init, probs) -> {day: grid}   (probs = {day: the live chain's final prob grid}, Days 1-5)
"""
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

MODEL = C.ROOT / "models" / "impact_overlay.json"
L = grid.land_mask()
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def _logit(p):
    q = np.clip(p, 1e-3, 0.999)
    return np.log(q / (1 - q))


def _feats(p, u, d30, fac, strata, ust):
    # float32 inputs, exactly as in the fit (the isotonic map has near-vertical steps, so precision matters)
    p, u, d30 = (np.asarray(a, np.float32) for a in (p, u, d30))
    oh =(strata[:, None] == np.asarray(ust, object)[None, :]).astype(np.float64)
    return np.column_stack([_logit(p), u, d30, fac, oh])


def fit():
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import rows, office_counts
    dates, T, _ = S.load_truth()
    ML = S.ml_grids()
    REG, CWA = S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    OC, cw = office_counts(dates, T, CWA)
    tot = sum(OC.values())
    g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
    fac = np.log((tot[:, 0] + 5 * g) / (tot[:, 1] + 5))
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    cell_fac = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = sorted(np.unique(strata).tolist())
    model = {"office_ids": ids, "office_factor": fac.tolist(), "office_global": float(np.log(g)), "strata": ust,
             "rules": {"S_n": 15, "D_n": 20, "M_t": 0.025, "buf_km": 60.0, "guard": "cap_slgt"}, "days": {},
             "source": "VALIDATION 115/115c; fitted on all months 2025-07..2026-10"}
    check = {}
    for d in range(1, 6):
        m = R["d"] == d
        X = _feats(R["p"][m], R["u"][m], R["d30"][m], cell_fac[R["cell"][m]], strata[m], ust)
        lr = LogisticRegression(C=1.0, max_iter=500).fit(X, R["y"][m])
        z = lr.predict_proba(X)[:, 1]
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(z, R["y"][m])
        model["days"][str(d)] = {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
                                 "iso_x": iso.X_thresholds_.tolist(), "iso_y": iso.y_thresholds_.tolist()}
        check[d] = (m, iso.predict(z))
        print(f"day {d}: {m.sum():,} rows fitted", flush=True)
    MODEL.write_text(json.dumps(model), encoding="utf-8")
    # consistency: the stand-alone apply path must reproduce the fit-time in-sample values on every row
    mx = 0.0
    regs = S.regions()
    for d, (m, ref) in check.items():
        idx = np.flatnonzero(m)
        for v in np.unique(R["v"][idx])[:: 7]:
            sel = idx[R["v"][idx] == v]
            init = None
            a = np.full(grid.NY * grid.NX, np.nan); a[R["cell"][sel]] = R["p"][sel]
            d30 = np.zeros(grid.NY * grid.NX); d30[R["cell"][sel]] = R["d30"][sel]
            out = calibrate(a.reshape(grid.NY, grid.NX), d, int(v), d30.reshape(grid.NY, grid.NX), model, regs, CWA)
            mx = max(mx, float(np.nanmax(np.abs(out.ravel()[R["cell"][sel]] - ref[np.searchsorted(idx, sel)]))))
    print(f"consistency (apply vs fit, every 7th valid day): max |diff| {mx:.2e}", flush=True)
    assert mx < 1e-9, "apply path does not reproduce the fit"


def _strata_grid(valid, regs):
    mon = valid // 100 % 100
    season = "cool" if mon in COOL else "warm"
    return np.where(regs != "", np.char.add(np.char.add(regs.astype(str), "|"), season), "").astype(object)


def calibrate(p, day, valid, d30, model, regs=None, cwa=None, key="days", extra=None):
    """Candidate C value grid for one lead day (NaN where p is NaN). With regs / cwa None, the per-cell region labels
    and office factors stored in the model file are used (live: no shapefiles needed)."""
    md = model[key][str(day)]
    if cwa is None:
        fac = np.array(model["cell_factor"]).reshape(grid.NY, grid.NX)
        regs = np.array(model["cell_region"], object).reshape(grid.NY, grid.NX)
    else:
        fac_of = dict(zip(model["office_ids"], model["office_factor"]))
        fac = np.vectorize(lambda c: fac_of.get(c, model["office_global"]))(cwa)
    U = np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"]
    st = _strata_grid(valid, regs)
    m = np.isfinite(p) & L
    X = _feats(p[m], U[m], np.nan_to_num(d30[m]), fac[m], st[m], model["strata"])
    if extra is not None:   # 178: intensity columns (grids), appended as in the fit
        X = np.column_stack([X] + [np.asarray(e)[m] for e in extra])
    z = 1 / (1 + np.exp(-(X @ np.array(md["coef"]) + md["intercept"])))
    out = np.full(p.shape, np.nan)
    out[m] = np.interp(z, md["iso_x"], md["iso_y"])
    return out


def intensity_cols(r, cape):
    """157 / 178 intensity columns: log(clip(r, .05, 3)), min(CAPE, 3000) / 1000, missing indicators (value 0).
    r = max(AIFS ENS, AIGEFS) peak 6-h rain / 6-h FFG; CAPE = GEFS mean CAPE, max over the day (ingr_inputs)."""
    r, cape = np.asarray(r, float), np.asarray(cape, float)
    mr, mc = ~np.isfinite(r), ~np.isfinite(cape)
    lr = np.where(mr, 0.0, np.log(np.clip(np.nan_to_num(r, nan=1.0), 0.05, 3.0)))
    cc = np.where(mc, 0.0, np.minimum(np.nan_to_num(cape), 3000.0) / 1000.0)
    return lr, cc, mr.astype(float), mc.astype(float)


def calibrate_c1(p, day, valid, d30, model, r, cape):
    """178 H1: the intensity calibration (model "days_c1", Days 1-3) for one lead day."""
    return calibrate(p, day, valid, d30, model, key="days_c1", extra=intensity_cols(r, cape))


def h1_hybrid(c0, c1, t):
    """178: the deployed calibration at and above the MDT remap point t, the intensity calibration (capped just below t)
    below it, so calibrated MDT+ cells are never changed or created."""
    return np.where(np.isfinite(c0) & (c0 >= t), c0, np.minimum(c1, t - 1e-6))


def _small(p, lo, hi_peak, cap, n_min, buf):
    q = np.where(np.isfinite(p), p, 0.0)
    m = (q >= lo) & L
    if not m.any():
        return p
    b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=buf) & L
    lab, n = ndi.label(b, structure=np.ones((3, 3)))
    out = p.copy()
    for k in range(1, n + 1):
        g = (lab == k) & m
        if g.sum() < n_min and q[g].max() < hi_peak:
            out[g] = np.minimum(out[g], cap)
    return out


def guard_cap(c, raw, top=2):
    """G' (115e): the category is never below min(raw category - 1, top) (top 2 = SLGT); raised to the bottom of the floor
    band."""
    thr = np.array([0.05, 0.15, 0.40, 0.70])
    bot = np.array([0.0, 0.05, 0.15, 0.40, 0.70])
    rc = np.searchsorted(thr, np.nan_to_num(raw, nan=0.0), side="right")
    fc = np.searchsorted(thr, np.nan_to_num(c, nan=0.0), side="right")
    floor = np.minimum(np.maximum(rc - 1, 0), top)
    return np.where(np.isfinite(c) & (fc < floor), bot[floor], c)


def sev_override(c, cal, sev, tau):
    """115j rule V' (v3.2): where Model B severity >= tau and the calibration-only value >= .40 (a calibrated MDT the
    area rules removed), the shadow is restored to max(final, calibration-only). Never overrides the calibration."""
    if sev is None or tau is None:
        return c
    m = np.isfinite(c) & (np.nan_to_num(sev, nan=0.0) >= float(tau)) & (np.nan_to_num(cal, nan=0.0) >= 0.40)
    return np.where(m, np.maximum(c, cal), c)


def keep_corroborated(c2, c1, aifs_in, q_in, n_min, buf):
    """115l K2: a MDT group the D rule removed (cells >= .40 of c1, the grid before D, with a buf-km buffer; fewer than
    n_min cells; peak < .70) keeps its calibrated values when AIFS Single 24-h QPF >= q_in inches at any of its cells."""
    if aifs_in is None:
        return c2
    q = np.where(np.isfinite(c1), c1, 0.0)
    m = (q >= 0.40) & L
    if not m.any():
        return c2
    from scipy import ndimage as ndi
    b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=buf) & L
    lab, n = ndi.label(b, structure=np.ones((3, 3)))
    a = np.nan_to_num(aifs_in, nan=0.0)
    out = c2.copy()
    for k in range(1, n + 1):
        g = (lab == k) & m
        if g.any() and g.sum() < n_min and q[g].max() < 0.70 and (a[g] >= q_in).any():
            out[g] = c1[g]
    return out


def mdt_remap(c, t):
    """Impact-scale MDT (VALIDATION 127/128): calibrated value t -> .40, with .15 and .70 fixed, piecewise linear."""
    if t == 0.40:
        return c
    q = c.copy()
    lo = np.isfinite(c) & (c >= 0.15) & (c < t)
    hi = np.isfinite(c) & (c >= t) & (c < 0.70)
    q[lo] = 0.15 + (c[lo] - 0.15) * (0.25 / (t - 0.15))
    q[hi] = 0.40 + (c[hi] - t) * (0.30 / (0.70 - t))
    return q


def day_rules(model, day):
    """(MDT remap t, MDT small-area minimum) for a lead day; per-day overrides in rules mdt_t / D_n_day (128)."""
    r = model["rules"]
    return r.get("mdt_t", {}).get(str(day), 0.40), r.get("D_n_day", {}).get(str(day), r["D_n"])


def rules(c, model, raw, aifs_in=None, day=None, regime_r=None):
    """115e chain: S(15) SLGT small-area -> D(20) MDT small-area -> [115l K2: keep D-removed MDT groups with AIFS >=
    2 in] -> M(.025; per lead via rules M_t_day since 175) MRGL line -> guard G' against raw, then (115g) the QPF floor: raw >= Q_r and AIFS 24-h QPF >= Q_in
    inches -> at least SLGT (AIFS steps skipped if aifs_in None)."""
    r = model["rules"]
    dn = r["D_n"] if day is None else day_rules(model, day)[1]
    c = _small(c, 0.15, 0.40, 0.149, r["S_n"], r["buf_km"])
    c1 = c
    c = _small(c, 0.40, 0.70, 0.399, dn, r["buf_km"])
    if r.get("K"):
        c = keep_corroborated(c, c1, aifs_in, r["K"]["q_in"], dn, r["buf_km"])
    mt = r.get("M_t_day", {}).get(str(day), r["M_t"]) if day is not None else r["M_t"]   # 175: per-lead MRGL line
    if regime_r is not None and "M_t_R" in r and day in r.get("M_t_R_days", []):   # 176: higher line in regime R
        mt = np.where(regime_r, max(mt, r["M_t_R"]), mt)
    c = np.where(np.isfinite(c) & (c >= mt) & (c < 0.05), 0.05, c)
    g = guard_cap(c, raw)
    gr = r.get("guard_R") if regime_r is not None and day in r.get("M_t_R_days", []) else None   # 177 (dormant unless set)
    if gr == "mrgl":
        g = np.where(regime_r, guard_cap(c, raw, top=1), g)
    elif gr == "off":
        g = np.where(regime_r, c, g)
    c = g
    if aifs_in is not None and "Q_r" in r:
        m = np.isfinite(c) & (np.nan_to_num(raw, nan=0.0) >= r["Q_r"]) & (np.nan_to_num(aifs_in, nan=0.0) >= r["Q_in"]) & (c < 0.15)
        c = np.where(m, 0.15, c)
    return c


def apply_init_detail(init, probs, valid_of, d30, aifs_in=None, sevs=None, cal_override=None, regimes=None, inten=None, cf=None):
    """As apply_init, but returns {day: (final grid, calibrated grid before the area rules / guard / QPF floor)}.
    The second grid is display-only (map readout). sevs {day: (severity grid, tau)} enables rule V (115i, v3.1).
    regimes {day: bool grid of regime R cells} enables the 176 MRGL line there (missing day -> live line).
    inten {day: (r grid, CAPE grid)} enables the 178 intensity calibration below the MDT remap point on rules H1_days
    (not where the nudger replaced the calibration); cf, a dict, receives {day: final grid with the plain calibration}
    for those days (counterfactual, display / verification only)."""
    model = json.loads(MODEL.read_text())
    aifs_in, sevs, regimes, inten = aifs_in or {}, sevs or {}, regimes or {}, inten or {}
    h1_days = model["rules"].get("H1_days", []) if "days_c1" in model else []
    use_v = model["rules"].get("V", False)
    out = {}
    for d, p in probs.items():
        c0 = (cal_override or {}).get(d)   # section 155: the impact nudger's calibrated grid replaces Candidate C
        t = day_rules(model, d)[0]
        base = c0 if c0 is not None else calibrate(p, d, valid_of[d], d30, model)
        h1 = c0 is None and d in h1_days and d in inten
        raw_cal = h1_hybrid(base, calibrate_c1(p, d, valid_of[d], d30, model, *inten[d]), t) if h1 else base
        cal = mdt_remap(raw_cal, t)   # 128: Day 3 t .35
        fin = rules(cal, model, p, aifs_in.get(d), d, regimes.get(d))
        if use_v and d in sevs:
            fin = sev_override(fin, cal, *sevs[d])
        if h1 and cf is not None:   # 178 counterfactual: the same chain on the plain calibration
            cal0 = mdt_remap(base, t)
            f0 = rules(cal0, model, p, aifs_in.get(d), d, regimes.get(d))
            cf[d] = sev_override(f0, cal0, *sevs[d]) if use_v and d in sevs else f0
        out[d] = (fin, cal)
    return out


def apply_init(init, probs, valid_of, d30, aifs_in=None):
    """probs {day: final live prob grid}; valid_of {day: valid YYYYMMDD}; d30 grid for the init; aifs_in {day: AIFS
    24-h QPF grid in inches} (Days 1-3; missing days skip the QPF floor) -> {day: grid}."""
    model = json.loads(MODEL.read_text())
    aifs_in = aifs_in or {}
    return {d: rules(mdt_remap(calibrate(p, d, valid_of[d], d30, model), day_rules(model, d)[0]), model, p, aifs_in.get(d), d)
            for d, p in probs.items()}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "fit":
    fit()
