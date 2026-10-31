"""Section 80: target-specific calibration of the existing Layer 1 score to FFG and ARI (rules: VALIDATION.md
section 80). Investigation only; nothing live changes.
    V2A_TAG=2run python -m scripts.calib80   -> output/calib80.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
from scipy import ndimage as ndi
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from ero import config as C, grid

REPORT = C.OUTPUT / "calib80.txt"
SAMPLE = (20250702, 20261004)
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
EMBARGO = 10
BINS = ((0.15, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 1.01))
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def iso_fit(x, y):
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(x, y)


def oos(s, y, valid, day, mask, by=None):
    """System-safe out-of-sample isotonic calibration: per lead (and per group if by), each valid month from a map
    fitted on the other months minus a +/- EMBARGO-day buffer."""
    out = np.full(len(s), np.nan)
    od = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in valid])
    month = valid // 100
    groups = [None] if by is None else list(np.unique(by[mask]))
    for d in (1, 2, 3):
        for g in groups:
            m = mask & (day == d) & (True if g is None else by == g)
            for mo in np.unique(month[m]):
                te = m & (month == mo)
                lo, hi = od[te].min(), od[te].max()
                tr = m & ((od < lo - EMBARGO) | (od > hi + EMBARGO))
                if tr.sum() < 100 or y[tr].sum() == 0:
                    continue
                out[te] = iso_fit(s[tr], y[tr]).predict(s[te])
    return out


def bboot_brier(a, b, y, valid, n=2000, seed=80):
    od = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in valid]) // 14
    ub, inv = np.unique(od, return_inverse=True)
    da = np.bincount(inv, weights=(a - y) ** 2 - (b - y) ** 2); nn = np.bincount(inv).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(ub), (n, len(ub)))
    return da[pick].sum(1) / nn[pick].sum(1)


def main():
    from scripts.early_detect import CACHE, components, near
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts import hfa
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 80: target-specific calibration of the existing Layer 1 score (VALIDATION.md section 80). Investigation only.")
    c = np.load(C.PROCESSED / "ufvs_layers79.npz")
    dates = c["dates"].tolist(); Z = c["Z"].astype(bool); avail = c["ari_avail"]
    di = {d: i for i, d in enumerate(dates)}
    z0 = np.load(CACHE)
    zz = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", zz)
    df, _ = load("v10")
    fr = frame()
    fr["p_v20"] = zz["p_v20"][fr.k.values]
    k = fr.k.values
    pre = deployed(fr, zz["p_v20"].astype(float), yw)
    vd = fr.valid.values
    rows = np.flatnonzero((vd >= SAMPLE[0]) & (vd <= SAMPLE[1]) & np.isfinite(pre[k]) & np.isin(vd, dates))
    s = pre[k][rows]; v = vd[rows]; day = fr.day.values[rows]; iy = fr.iy.values[rows]; ix = fr.ix.values[rows]
    region = fr.region.to_numpy()[rows]
    ti = np.array([di[x] for x in v])
    yF = Z[ti, 0, iy, ix].astype(float); yA = Z[ti, 1, iy, ix].astype(float); aa = avail[ti]
    yU = Z[ti, :, iy, ix].any(1).astype(float)
    f = np.load(C.PROCESSED / "ffw_truth.npz"); FW = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    ffw = np.array([FW[x][a, b] if x in FW else False for x, a, b in zip(v, iy, ix)])
    log(f"rows {len(rows)} (Days 1-3) on {len(np.unique(v))} days; FFG prevalence {yF.mean():.4f}; ARI prevalence (ARI days) {yA[aa].mean():.4f}")

    allm = np.ones(len(s), bool)
    cal = {"FFG": oos(s, yF, v, day, allm), "ARI": oos(s, yA, v, day, aa)}
    calB = {"FFG": oos(s, yF, v, day, allm, by=region), "ARI": oos(s, yA, v, day, aa, by=region)}
    T = {"FFG": (yF, allm), "ARI": (yA, aa)}
    verdict = {}
    for tn, (y, m0) in T.items():
        m = m0 & np.isfinite(cal[tn])
        log(f"\n===== {tn} probability (A: one CONUS map per lead), rows {int(m.sum())} =====")
        d = bboot_brier(cal[tn][m], s[m], y[m], v[m])
        b0, b1 = np.mean((s[m] - y[m]) ** 2), np.mean((cal[tn][m] - y[m]) ** 2)
        r1 = b1 < b0 and np.mean(d < 0) >= 0.90
        log(f"(1) Brier vs {tn}: score s {b0:.5f} -> calibrated {b1:.5f}; P(better) {np.mean(d < 0):.0%} -> {r1}")
        r2 = True
        rel = []
        for lo, hi in BINS:
            q = m & (cal[tn] >= lo) & (cal[tn] < hi)
            if q.sum() >= 200:
                gap = abs(cal[tn][q].mean() - y[q].mean())
                r2 &= gap <= 0.05
                rel.append(f"[{lo:.2f}) n={int(q.sum())} {cal[tn][q].mean():.3f}/{y[q].mean():.3f}{'' if gap <= 0.05 else ' X'}")
            else:
                rel.append(f"[{lo:.2f}) n={int(q.sum())} (< 200)")
        log(f"(2) reliability (calibrated fc/obs): " + "; ".join(rel) + f" -> {r2}")
        a0, a1 = roc_auc_score(y[m], s[m]), roc_auc_score(y[m], cal[tn][m])
        r3 = abs(a1 - a0) <= 0.002
        log(f"(3) AUC: s {a0:.4f} -> calibrated {a1:.4f} -> {r3}")
        r4 = True
        if tn == "FFG":
            for r in REGS:
                q = m & (region == r) & (cal[tn] >= 0.40)
                qb = m & (region == r) & (calB[tn] >= 0.40) & np.isfinite(calB[tn])
                if q.sum():
                    gap = cal[tn][q].mean() - y[q].mean()
                    ok = abs(gap) <= 0.10
                    r4 &= ok
                    log(f"(4) {r:6s} A 40%+: n={int(q.sum())} fc {cal[tn][q].mean():.3f} obs {y[q].mean():.3f} (gap {gap:+.3f}) -> {ok}"
                        + (f" | B (regional map, diagnostic) 40%+: n={int(qb.sum())} fc {calB[tn][qb].mean():.3f} obs {y[qb].mean():.3f}" if qb.any() else ""))
                else:
                    log(f"(4) {r:6s} A 40%+: none")
        verdict[tn] = r1 and r2 and r3 and r4
        log(f"{tn} single-map calibration: {'ADEQUATE' if verdict[tn] else 'NOT ADEQUATE'}  [(1) {r1} (2) {r2} (3) {r3} (4) {r4 if tn == 'FFG' else 'n/a'}]")
        for d_ in (1, 2, 3):
            q = m & (day == d_)
            full = iso_fit(s[q], y[q])
            xs = np.linspace(0, 1, 2001); ys = full.predict(xs)
            at = {t: (xs[np.argmax(ys >= t)] if (ys >= t).any() else np.nan) for t in (0.40, 0.70)}
            log(f"   Day {d_}: score s at which calibrated {tn} reaches 0.40: {at[0.40]:.3f}; 0.70: {at[0.70]:.3f}")
        if tn == "FFG":
            for r in REGS:
                q = m & (region == r)
                xs = np.linspace(0, 1, 2001); ys = iso_fit(s[q], y[q]).predict(xs)
                log(f"   {r:6s} (pooled leads, regional map): s at calibrated FFG 0.40: {xs[np.argmax(ys >= 0.40)] if (ys >= 0.40).any() else float('nan'):.3f}")

    # area, detection, WPC comparison (FFG)
    log("\n===== Moderate-level comparison against FFG truth (Days 1-3 pooled) =====")
    area = (0.5 * 111.32) ** 2 * np.cos(np.radians(grid.LATS))  # km^2 per 0.5-deg cell (approximation by latitude)
    ca = area[iy]
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(a), int(b)): g for a, b, g in zip(wz["valid"], wz["day"], wz["cat"])}
    wm = np.array([W[(x, d_)][a, b] >= 3 if (x, d_) in W else False for x, d_, a, b in zip(v, day, iy, ix)])
    haspair = np.array([(x, d_) in W for x, d_ in zip(v, day)])
    Lm = grid.land_mask(); norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    uf = np.load(C.PROCESSED / "ufvs_ffg_masked.npz"); UF = dict(zip(uf["dates"].tolist(), uf["obs"].astype(bool)))
    evc = {}
    npair = len({(x, d_) for x, d_ in zip(v[haspair], day[haspair])})
    for nm, sel in (("score s >= 0.40 (union scale, current)", haspair & (s >= 0.40)),
                    ("calibrated FFG >= 0.40", haspair & (np.nan_to_num(cal["FFG"]) >= 0.40)),
                    ("WPC 08Z Moderate+", haspair & wm)):
        hits = nev = 0
        for (x, d_), idx in __import__("pandas").DataFrame({"v": v[haspair], "d": day[haspair]}).groupby(["v", "d"]).indices.items():
            rr = np.flatnonzero(haspair)[idx]
            if x not in evc:
                pp = ndi.gaussian_filter(np.where(Lm, UF.get(int(x), np.zeros(Lm.shape, bool)).astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
                evc[x] = [near(e) for e in components(pp >= 0.40)]
            g = np.zeros(Lm.shape, bool)
            g[iy[rr], ix[rr]] = sel[rr]
            for e in evc[x]:
                nev += 1
                hits += bool((g & e).any())
        log(f"   {nm:40s} area/day {ca[sel].sum() / npair:9,.0f} km^2 | FFG-verified fraction of cells {yF[sel].mean():.3f} | FFW rate {ffw[sel].mean():.3f} | "
            f"40% FFG events detected {hits}/{nev}")

    # 10/31 audit cases
    log("\n===== 10/31 run audit cases (maps fitted on the full sample; out of sample for these dates) =====")
    live = C.OUTPUT / "live" / "20261031"
    boxes = {"California": (32.5, 42, -124.5, -117.5), "Arizona/SW": (31, 42, -117, -102), "Florida": (24.5, 31, -88, -79.5),
             "Dakotas/MN": (42.5, 49, -104, -90)}
    LA, LO = grid.LAT2D, grid.LON2D
    for d_ in (1, 2, 3):
        pth = live / f"day{d_}_modelb20.npz"
        if not pth.exists():
            continue
        g = np.load(pth)["precap"].astype(float)
        mF = iso_fit(s[day == d_], yF[day == d_]); mA = iso_fit(s[(day == d_) & aa], yA[(day == d_) & aa])
        for nm, (a1, a2, o1, o2) in boxes.items():
            bm = Lm & (LA >= a1) & (LA <= a2) & (LO >= o1) & (LO <= o2) & (g >= 0.15)
            if not bm.any():
                continue
            j = np.argmax(np.where(bm, g, -1)); y_, x_ = np.unravel_index(j, g.shape)
            pf, pa = mF.predict([g[y_, x_]])[0], mA.predict([g[y_, x_]])[0]
            n40 = int((bm & (g >= 0.40)).sum()); nF = int((bm & (mF.predict(np.clip(g, 0, 1).ravel()).reshape(g.shape) >= 0.40)).sum())
            log(f"   Day {d_} {nm:11s}: max score {g[y_, x_]:.2f} at {grid.LATS[y_]:.1f}N {abs(grid.LONS[x_]):.1f}W -> calibrated FFG {pf:.2f}, ARI {pa:.2f}; "
                f"cells >= 40%: score {n40}, calibrated FFG {nF}")
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
