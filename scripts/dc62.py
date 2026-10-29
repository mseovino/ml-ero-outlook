"""Section 62 double checks for the Days 4-5 K-lin pass: determinism, forward split (fit on the past only, W map refit
forward too), map-level SLGT frequency / objects vs WPC after the small-area rule, office-scale rates, and a replay of
the recent live runs (Days 4-5) against WPC's 08Z outlooks.
    V2A_TAG=2run python -m scripts.dc62   -> output/dc62.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.consol62 import REGS, KLin, cat, fit_all, lin_design, lomo, raw45

REPORT = C.OUTPUT / "dc62.txt"
SPLIT = 202604


def main():
    from shapely import STRtree, points
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import COOL as COOL45, frame45, gap45
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.ec_instability import COOL
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.gar58 import pw_anomaly, row_anom
    from scripts.lowrate_cal import apply_map, fit_map
    from scripts.office_scale import cwas
    from scripts.truth_v2w_maps import truth_labels
    lines = ["Section 62 double checks (Days 4-5 K-lin)."]
    log = lambda s: (lines.append(s), print(s, flush=True))
    z0 = np.load(CACHE)
    z45 = {k: z0[k] for k in z0.files}
    y45, _ = truth_labels("ufvs_v2w_masked", z45)
    df, _ = fit_v12.load("v10")
    A = pw_anomaly(sorted(int(i) for i in np.unique(z45["init"])))
    f45 = frame45(z45)
    f45["label"] = y45[f45.k.values]
    base45 = z45["p_v12"].astype(float).copy()
    p = f45.p_v12.to_numpy(float)
    LON = grid.LON2D
    rate = np.fmax(f45.ag_peak6.to_numpy(float), f45.gf_peak6.to_numpy(float))
    pac45 = (f45.region == "WEST").to_numpy() & (LON[f45.iy, f45.ix] < -117)
    mo = (f45.valid // 100).to_numpy()

    def w_g(train_mask_fn):
        """Current W + G with the W map fit per test month on train_mask_fn(test_month) rows."""
        W_ = p.copy()
        for day in (4, 5):
            dm = (f45.day == day).to_numpy() & (f45.region == "WEST").to_numpy() & f45.month.isin(COOL45).to_numpy() & (p >= 0.05) & (f45.cape_max.to_numpy() < 500)
            idx = np.where(dm)[0]
            for mm in np.unique(mo[idx]):
                tr = idx[train_mask_fn(mo[idx], mm)]
                te = idx[mo[idx] == mm]
                if len(tr) == 0:
                    continue
                a_, b_ = fit_map(p[tr], f45.label.values[tr], f45.valid.values[tr])
                W_[te] = apply_map(p[te], a_, b_, True)
        with np.errstate(invalid="ignore"):
            g45 = (W_ >= 0.15) & (f45.cape_max.to_numpy(float) < 50) & np.isfinite(rate) & (rate < 1.0) & ~pac45
        out = base45.copy(); q = W_.copy(); q[g45] = 0.14; out[f45.k.values] = q
        return out
    cur45 = w_g(lambda m, mm: m != mm)
    ref = np.load(C.PROCESSED / "early_detect_preds_s62d45_current.npz")["p_v12"]
    klin_ref = np.load(C.PROCESSED / "early_detect_preds_s62d45_K-lin.npz")["p_v12"]
    b = np.isfinite(ref)
    log(f"current W+G rebuild vs section 62 current: max |diff| {np.max(np.abs(cur45[b] - ref[b])):.2e}")
    f45["pwa"] = row_anom(A, f45.init.values, f45.day.values, f45.iy.values, f45.ix.values)
    f45["cool"] = f45.month.isin(COOL).to_numpy()
    f45["pac"] = pac45
    f45["rcode"] = f45.region.map({r: i for i, r in enumerate(REGS)}).to_numpy()

    def cols45(d):
        g = lambda n: (d.p_v12.to_numpy(float) if n == "p" else d.rcode.to_numpy(float) if n == "region" else d[n].to_numpy(float))
        return raw45(g)
    # 1. determinism
    a = base45.copy()
    for day in (4, 5):
        rows = f45[(f45.day == day) & (f45.p_v12 >= 0.05)]
        a[rows.k.values] = lomo(cols45, rows, f45.label.values[rows.index.values], "lin")
    bb = np.isfinite(klin_ref)
    log(f"1. determinism: K-lin LOMO refit vs section 62 file max |diff| {np.max(np.abs(a[bb] - klin_ref[bb])):.2e}")
    klin = a
    # 2. forward split
    fwd = base45.copy()
    for day in (4, 5):
        rows = f45[(f45.day == day) & (f45.p_v12 >= 0.05)]
        X, names = lin_design(cols45(rows))
        rm = (rows.valid.values // 100)
        tr, te = rm < SPLIT, rm >= SPLIT
        mdl = KLin().fit(X[tr], f45.label.values[rows.index.values][tr])
        fwd[rows.k.values[te]] = mdl.predict(X[te])
    cur_fwd = w_g(lambda m, mm: m < min(mm, SPLIT))  # W map fit only on months before the split (and before the test month)
    fimp = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(fimp["dates"].tolist(), fimp["obs"].astype(bool)))
    rr_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(rr_["dates"].tolist(), rr_["obs"].astype(bool)))
    imp45 = np.zeros(len(base45))
    for v, idx in f45.groupby("valid").indices.items():
        if v in F:
            imp45[f45.k.values[idx]] = F[v][f45.iy.values[idx], f45.ix.values[idx]] | (R[v][f45.iy.values[idx], f45.ix.values[idx]] if v in R else False)
    vm = (df.valid.values // 100)
    mt = (df.day >= 4).to_numpy() & np.isfinite(base45) & (vm >= SPLIT)
    for tn, yy in (("impact", imp45), ("v2w", y45), ("official", z45["label"].astype(float))):
        T0 = fit_v20.cat_table(cur_fwd, yy, df, mt)
        T1 = fit_v20.cat_table(fwd, yy, df, mt)
        log(f"2. forward (fit < {SPLIT}, test {SPLIT}-202610, Days 4-5) fair BSS {tn:8s}: current(W fwd) {bss(T0):.4f} -> K-lin {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
    for sn, months in (("warm Jun-Sep", (6, 7, 8, 9)), ("cool Apr-May + Oct", (4, 5, 10))):
        ms = mt & np.isin(vm % 100, months)
        T0 = fit_v20.cat_table(cur_fwd, imp45, df, ms); T1 = fit_v20.cat_table(fwd, imp45, df, ms)
        log(f"   forward impact, {sn}: current {bss(T0):.4f} -> K-lin {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
    # 2b. LOMO (section 62 predictions) by season and region x season, Days 4-5 impact
    m45 = (df.day >= 4).to_numpy() & np.isfinite(base45)
    seas = np.isin(vm % 100, (6, 7, 8, 9))
    grp45 = np.full(len(df), "", object)
    grp45[m45] = group_of(grid.LATS[df.iy.values[m45]], grid.LONS[df.ix.values[m45]])
    for sn, sm in (("warm Jun-Sep", seas), ("cool Oct-May", ~seas)):
        T0 = fit_v20.cat_table(cur45, imp45, df, m45 & sm); T1 = fit_v20.cat_table(klin, imp45, df, m45 & sm)
        log(f"2b. LOMO impact {sn}: current {bss(T0):.4f} -> K-lin {bss(T1):.4f} (P(worse) {p_worse(T1, T0):.0%})")
        for r in REGS:
            mm = m45 & sm & (grp45 == r)
            if imp45[mm].sum() < 50:
                continue
            T0 = fit_v20.cat_table(cur45, imp45, df, mm); T1 = fit_v20.cat_table(klin, imp45, df, mm)
            log(f"      {r:7s}: current {bss(T0):+.4f} -> K-lin {bss(T1):+.4f} (P(worse) {p_worse(T1, T0):.0%})")
    # 3. map-level SLGT frequency and objects (after the small-area rule) vs WPC
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    L = grid.land_mask()
    keys = pd.DataFrame({"init": z45["init"], "day": z45["day"], "valid": z45["valid"]})
    stats = {k: [] for k in ("current", "K-lin", "WPC")}
    for (i, d, v), idx in keys[keys.day >= 4].groupby(["init", "day", "valid"]).indices.items():
        if (int(v), int(d)) not in W:
            continue
        for k, arr in (("current", cur45), ("K-lin", klin)):
            g = np.zeros((grid.NY, grid.NX))
            g[z45["iy"][idx], z45["ix"][idx]] = np.nan_to_num(arr[idx])
            g = small_rule(g)
            s = (g >= 0.15) & L
            lab, n = ndi.label(s, structure=np.ones((3, 3)))
            stats[k].append((int(s.any()), n, int(s.sum()), [int((lab == j).sum()) for j in range(1, n + 1)]))
        s = (W[(int(v), int(d))] >= 2) & L
        lab, n = ndi.label(s, structure=np.ones((3, 3)))
        stats["WPC"].append((int(s.any()), n, int(s.sum()), [int((lab == j).sum()) for j in range(1, n + 1)]))
    for k, st in stats.items():
        sizes = [x for s_ in st for x in s_[3]]
        log(f"3. maps {len(st)}: {k:8s} SLGT+ on {np.mean([s_[0] for s_ in st]):.0%} of maps; objects {sum(s_[1] for s_ in st)}, "
            f"median object {np.median(sizes) if sizes else 0:.0f} cells; SLGT+ cells {sum(s_[2] for s_ in st)}")
    # 4. office-scale rates
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~L] = ""
    for k, arr in (("current", cur45), ("K-lin", klin)):
        g_ = gap45(arr, z45, W, cell_cwa, tree, ids)
        log(f"4. office scale {k}: gap {g_[0]:.3f}; detail {g_[1:]}")
    # 5. recent live runs (Days 4-5) vs WPC 08Z
    from scripts.build_d45_inputs import OUT as D45_DIR
    G = group_of(grid.LAT2D, grid.LON2D)
    rc = np.vectorize({r: i for i, r in enumerate(REGS)}.get)(G).astype(float)
    pacg = ((G == "WEST") & (grid.LON2D < -117)).astype(float)
    models = {}
    for day in (4, 5):
        rows = f45[(f45.day == day) & (f45.p_v12 >= 0.05)]
        models[day] = fit_all(cols45, rows, f45.label.values[rows.index.values], "lin")
    log("5. recent live runs: SLGT+ land cells (after small-area rule) current live / K-lin / WPC 08Z, and overlap with WPC SLGT+")
    agree = {"current": [0, 0], "K-lin": [0, 0]}
    for init in pd.date_range("2026-10-17", "2026-10-28"):
        ii = int(f"{init:%Y%m%d}")
        try:
            an = pw_anomaly([ii])[ii]
            d45 = np.load(D45_DIR / f"{ii}.npz")
        except Exception as e:
            log(f"   {ii}: inputs missing ({e!r})"); continue
        wp = None
        try:
            wp = np.load(C.PROCESSED / "wpc_cycles" / f"wpc_{ii}.npz")
        except FileNotFoundError:
            pass
        for day in (4, 5):
            try:
                pa = np.load(C.OUTPUT / "live" / f"{ii}" / f"day{day}_v12.npz")["prob"].astype(float)
                fin = np.load(C.OUTPUT / "live" / f"{ii}" / f"day{day}_modelb20.npz")["prob"]
            except FileNotFoundError:
                continue
            valid = init + dt.timedelta(days=day - 1)
            m = L & (pa >= 0.05)
            if not m.any():
                log(f"   {init:%m/%d} Day {day}: no cells >= 5%")
                continue
            live = {n: d45[f"{day}_{n}"].astype(float) for n in ("cape_max", "ag_peak6", "gf_peak6")}
            live.update(p=pa, region=rc, cool=np.full(pa.shape, float(valid.month in COOL)), pac=pacg, pwa=an[day - 1])
            X, names = lin_design(raw45(lambda n: live[n][m]))
            mdl, nm = models[day]
            assert nm == names
            q = pa.copy(); q[m] = mdl.predict(X)
            q = small_rule(q)
            o = (fin >= 0.15) & L
            k_ = (q >= 0.15) & L
            msg = f"   {init:%m/%d} Day {day} (valid {valid:%m/%d}): current {int(o.sum())} / K-lin {int(k_.sum())}"
            if wp is not None and f"c08_d{day}" in wp.files:
                w = (wp[f"c08_d{day}"] >= 2) & L
                msg += f" / WPC {int(w.sum())}; overlap current {int((o & w).sum())}, K-lin {int((k_ & w).sum())}"
                agree["current"][0] += int((o & w).sum()); agree["K-lin"][0] += int((k_ & w).sum())
                agree["current"][1] += int(w.sum()); agree["K-lin"][1] += int(w.sum())
            reg_k = {r: int((k_ & (G == r)).sum()) for r in REGS if (k_ & (G == r)).any()}
            log(msg + f"; K-lin by region {reg_k}")
    for k, (h, n) in agree.items():
        log(f"   share of WPC 08Z SLGT+ cells also SLGT+ in {k}: {h}/{n} = {h / max(n, 1):.2f}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
