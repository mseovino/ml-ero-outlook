"""VALIDATION.md section 112: one target, two models (P(impact), P(impact or FFG exceedance)); retrospective screen.
    V2A_TAG=2run python -m scripts.s112_target   -> output/s112_target.txt, data/processed/s112/preds.npz
Offline only: reads the frozen inputs, writes nothing under models/.
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, grid

OUTD = C.PROCESSED / "s112"
REPORT = C.OUTPUT / "s112_target.txt"
THR = np.array([0.05, 0.15, 0.40, 0.70])
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
NREP = 2000
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def design():
    """The deployed v2.0 HFA + urban design matrix (as scripts/hfa.fit(urban=True)) over all cache rows."""
    from scripts import fit_v12, fit_v20, hfa
    from scripts.fit_v12_addons import addon_matrix
    df, Xc = fit_v12.load("v10")
    A, _, _ = addon_matrix(df)
    X = np.hstack([Xc, A, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    off = Xc.shape[1] + A.shape[1]
    X = np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                        X[:, off + fit_v20.NAMES.index("r_ag_pk6")])])
    return df, X


def lomo(X, y, rows, day_arr, month, valid):
    """Leave one month out over all months: coefficients from the other months, capped map from the other months'
    out-of-fold predictions. Returns calibrated probabilities on rows (NaN elsewhere)."""
    from scripts import fit_v12, fit_v20
    from scripts.cap_calibration import capped_map
    from scripts.stack_alternatives import lr_fit
    fit = lr_fit(1.0)
    out = np.full(len(y), np.nan)
    for d in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        r = rows & (day_arr == d)
        raw = np.full(len(y), np.nan)
        mos = np.unique(month[r])
        for mo in mos:
            tr, te = r & (month != mo), r & (month == mo)
            raw[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        for mo in mos:
            tr, te = r & (month != mo), r & (month == mo)
            cx, cy = capped_map(raw[tr], y[tr], valid[tr])[1]
            out[te] = np.interp(raw[te], cx, cy)
        log(f"  day {d}: {len(mos)} months, rows {int(r.sum()):,}, event rate {y[r].mean():.4f}")
    return out


def main():
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    OUTD.mkdir(parents=True, exist_ok=True)
    log(f"Section 112, {dt.datetime.now():%Y-%m-%d %H:%M} (VALIDATION.md section 112; retrospective development screen).")
    z0 = np.load(CACHE)
    z = {k: z0[k] for k in z0.files}
    n = len(z["init"])
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    L = np.load(C.PROCESSED / "ufvs_layers79.npz")
    ldates = L["dates"].tolist()
    li = {d: i for i, d in enumerate(ldates)}
    Z = L["Z"].astype(bool)
    fr = frame()
    k = fr.k.values
    inl = np.isin(fr.valid.values, ldates)
    lab, _, _ = impact_labels(fr)
    I = np.zeros(n); U = np.zeros(n); rows = np.zeros(n, bool)
    I[k] = lab
    ti = np.array([li.get(v, 0) for v in fr.valid.values])
    lay = Z[ti, :, fr.iy.values, fr.ix.values]
    nonrec = lay[:, 0] | lay[:, 2] | lay[:, 3] | lay[:, 4]
    U[k] = np.maximum(lab, nonrec & inl)
    rows[k[inl]] = True
    off = z["label"].astype(float)
    Cy = np.maximum(I, 0.5 * U)
    day_arr, valid = z["day"], z["valid"]
    month = valid // 100
    log(f"rows {int(rows.sum()):,} (Days 1-3 frame rows on {len(ldates)} layer days); rates: official {off[rows].mean():.4f}, "
        f"U {U[rows].mean():.4f}, I {I[rows].mean():.4f}, C {Cy[rows].mean():.4f}; I <= U on every row: {bool((I[rows] <= U[rows]).all())}")

    # label composition (112.3)
    reg = group_of(grid.LATS[z["iy"]], grid.LONS[z["ix"]]).astype(object)
    lon = grid.LONS[z["ix"]]
    reg = np.where((reg == "WEST") & (lon < -117), "Pacific", np.where(reg == "WEST", "WEST other", reg))
    cool = np.isin(valid // 100 % 100, COOL)
    rec_only = np.zeros(n, bool)
    rec_only[k] = lay[:, 1] & ~nonrec & ~lab.astype(bool) & inl
    ffw = np.zeros(n, bool)
    _, ffw_f, _ = impact_labels(fr)
    ffw[k] = ffw_f
    log("\n### Label composition (share of rows): I, U without I, recurrence-only (counts 0), FFW share of I")
    for g in ("Pacific", "WEST other", "PLAINS", "MDWST", "SE", "NE"):
        for sn, sm in (("cool", cool), ("warm", ~cool)):
            m = rows & (reg == g) & sm
            if m.sum() == 0:
                continue
            log(f"  {g:10s} {sn}: rows {int(m.sum()):9,} | I {I[m].mean():.4f}  U-only {(U[m] - I[m]).mean():.4f}  recurrence-only "
                f"{rec_only[m].mean():.4f} | FFW share of I {ffw[m & (I > 0)].mean() if (m & (I > 0)).any() else np.nan:.2f}")

    # fits (112.2)
    f = OUTD / "preds.npz"
    if f.exists():
        P = dict(np.load(f))
        log(f"\nreusing fitted predictions {f.name}")
    else:
        df, X = design()
        assert (df.init.values == z["init"]).all()
        P = {}
        for nm, y in (("official", off), ("I", I), ("U", U)):
            log(f"\nfit target {nm}:")
            P[nm] = lomo(X, y, rows, day_arr, month, valid)
        del X
        np.savez_compressed(f, **P)
    for nm in ("official", "I", "U"):
        assert np.isfinite(P[nm][rows]).all()
    mono = rows & (P["I"] > P["U"])
    log(f"\nmonotonicity: P(I) > P(U) on {mono.sum() / rows.sum():.2%} of rows; mean excess {np.mean((P['I'] - P['U'])[mono]) if mono.any() else 0:.4f}, "
        f"max {np.max((P['I'] - P['U'])[mono]) if mono.any() else 0:.4f} (not clipped)")

    # products: maps (M1 = deployed design, refit leave one month out on each component's truth) and D2b
    sev = z["sev"][k]

    def mapped(p_full, truth_full, west_truth_full):
        q = fr.copy()
        q["p_v20"] = p_full[k]
        q["label"] = truth_full[k]
        base = np.where(np.isfinite(p_full), p_full, 0.0)
        out = deployed(q, base, west_truth_full)
        return np.where(rows, out, np.nan)

    def d2b(p_full):
        conv, _, _ = gates(fr, np.nan_to_num(p_full[k]), sev)
        out = p_full.copy()
        out[k[conv]] = np.minimum(p_full[k], 0.39)[conv]
        return out
    Imap, Umap = mapped(P["I"], I, I), mapped(P["U"], U, U)
    prod = {"baseline": d2b(mapped(P["official"], off, yw)),
            "C-M0": d2b(0.5 * P["I"] + 0.5 * P["U"]),
            "C-M1": d2b(0.5 * Imap + 0.5 * Umap),
            "C-M0 w.25": d2b(0.25 * P["I"] + 0.75 * P["U"]),
            "C-M0 w.75": d2b(0.75 * P["I"] + 0.25 * P["U"]),
            "live": np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"].astype(float)}
    np.savez_compressed(OUTD / "products.npz", **prod)
    for nm, p in prod.items():
        assert np.isfinite(p[rows]).all(), nm

    # scoring
    ordv = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in valid])
    blk = (ordv - ordv[rows].min()) // 14
    truths = {"C": Cy, "I": I, "U": U, "official": off}

    def ref(y, m):
        r = np.zeros(n)
        for d in (1, 2, 3):
            md = m & (day_arr == d)
            if md.any():
                r[md] = y[md].mean()
        return r

    def boot(pa, pb, y, m, seed=112):
        """plain BSS a, b; delta = b - a; P(delta > 0); fn(m) -> P(delta < -m)."""
        rr = ref(y, m)
        nb = int(blk[m].max()) + 1
        A_ = np.bincount(blk[m], weights=(pa[m] - y[m]) ** 2, minlength=nb)
        B_ = np.bincount(blk[m], weights=(pb[m] - y[m]) ** 2, minlength=nb)
        R_ = np.bincount(blk[m], weights=(rr[m] - y[m]) ** 2, minlength=nb)
        g = np.random.default_rng(seed)
        W = np.stack([np.bincount(g.integers(0, nb, nb), minlength=nb) for _ in range(NREP)]).astype(float)
        dd = (W @ A_ - W @ B_) / (W @ R_)
        ba, bb = 1 - A_.sum() / R_.sum(), 1 - B_.sum() / R_.sum()
        return ba, bb, bb - ba, float((dd > 0).mean()), (lambda mg: float((dd < -mg).mean())), nb

    log("\n### Plain BSS, Days 1-3 pooled (reference = lead-day mean of the truth)")
    for tn, y in truths.items():
        log(f"  {tn:8s}: " + ", ".join(f"{nm} {boot(prod['baseline'], p, y, rows)[1]:.4f}" for nm, p in prod.items()))
    log("\n### Reliability (pooled): mean forecast / observed per truth in the 5-15 / 15-40 / 40-70 / 70+ bins")
    for nm in ("baseline", "C-M0", "C-M1"):
        p = prod[nm]
        parts = []
        for lo, hi in ((.05, .15), (.15, .40), (.40, .70), (.70, 1.01)):
            s = rows & (p >= lo) & (p < hi)
            parts.append(f"[{lo:.2f},{min(hi, 1):.2f}) n {int(s.sum()):,} fc {p[s].mean():.3f} C {Cy[s].mean():.3f} I {I[s].mean():.3f} "
                         f"U {U[s].mean():.3f} off {off[s].mean():.3f}" if s.any() else f"[{lo:.2f}) -")
        log(f"  {nm}:\n    " + "\n    ".join(parts))

    def gate_table(cand):
        log(f"\n### {cand} vs baseline")
        res = {}
        strata = {"pooled": rows, **{f"Day {d}": rows & (day_arr == d) for d in (1, 2, 3)},
                  "cool": rows & cool, "warm": rows & ~cool, "WEST cool": rows & cool & np.isin(reg, ["Pacific", "WEST other"]),
                  **{f"region {g}": rows & (reg == g) for g in ("Pacific", "WEST other", "PLAINS", "MDWST", "SE", "NE")}}
        for tn in ("C", "I", "U", "official"):
            for sn, m in strata.items():
                ba, bb, d0, pg, pl, nb = boot(prod["baseline"], prod[cand], truths[tn], m)
                res[(tn, sn)] = (d0, pg, pl)
                log(f"  {tn:8s} {sn:18s}: {ba:.4f} -> {bb:.4f}  delta {d0:+.4f}  P(>0) {pg:.0%}  P(<-.001) {pl(.001):.0%}  "
                    f"P(<-.002) {pl(.002):.0%}  (blocks {nb})")
        return res, strata

    know = np.full(n, -1)
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    for (v, d), g in pd.DataFrame({"v": valid[rows], "d": day_arr[rows]}).groupby(["v", "d"]).indices.items():
        c = W.get((int(v), int(d)))
        if c is not None:
            idx = np.flatnonzero(rows)[g]
            know[idx] = c[z["iy"][idx], z["ix"][idx]]

    def glaring(p):
        return int((rows & (know == 0) & (p >= 0.40)).sum())

    ev_rows = rows & (I > 0)
    evk = pd.Series(1, index=pd.MultiIndex.from_arrays([valid[ev_rows], reg[ev_rows]])).groupby(level=[0, 1]).size()
    events = set(evk[evk >= 3].index)

    def detect(p, d):
        m = ev_rows & (day_arr == d)
        key = list(zip(valid[m], reg[m]))
        s = pd.Series(p[m], index=pd.MultiIndex.from_tuples(key))
        s = s[[t in events for t in key]]
        det = s.groupby(level=[0, 1]).max().ge(0.15)
        md = rows & (day_arr == d)
        area = (p[md] >= 0.15).sum() / len(np.unique(valid[md]))
        fa = np.mean(U[md][p[md] >= 0.15] == 0)
        return det.mean(), len(det), area, fa

    log("\n### Glaring cells (>= 40%, WPC none) and impact-event detection at >= 15% with area")
    for nm, p in prod.items():
        log(f"  {nm:10s}: glaring {glaring(p):5d} | " + " | ".join(
            "Day {0}: det {1:.0%} of {2} events, >=15% area {3:.0f} cells/day, >=15% cells without U {4:.0%}".format(d, *detect(p, d))
            for d in (3, 2, 1)))

    verdict = {}
    for cand in ("C-M0", "C-M1"):
        res, strata = gate_table(cand)
        a = res[("C", "pooled")][0] > 0 and res[("C", "pooled")][1] >= 0.90
        b = res[("I", "pooled")][0] > 0 and res[("I", "pooled")][1] >= 0.90
        c = res[("U", "pooled")][2](0.001) < 0.80 and res[("U", "cool")][2](0.002) < 0.80 and res[("U", "WEST cool")][2](0.002) < 0.80
        dd = all(res[(t, s)][2](0.002) < 0.80 for t in ("C", "I") for s in strata if s.startswith("Day") or s.startswith("region"))
        e = glaring(prod[cand]) <= glaring(prod["baseline"])
        d3c, _, a3c, _ = detect(prod[cand], 3)
        d3b, _, a3b, _ = detect(prod["baseline"], 3)
        f_ = (d3c >= d3b - 0.03) and (a3c <= a3b)
        verdict[cand] = (a, b, c, dd, e, f_)
        log(f"  {cand}: (a) C {a}; (b) I {b}; (c) U {c}; (d) days / regions {dd}; (e) glaring {e}; (f) Day 3 detection at equal or "
            f"smaller area {f_} (det {d3b:.0%} -> {d3c:.0%}, area {a3b:.0f} -> {a3c:.0f}) -> {'PASS' if all(verdict[cand]) else 'FAIL'}")
    m0, m1 = all(verdict["C-M0"]), all(verdict["C-M1"])
    log("\n### Section 112.4 reading")
    log(f"  C-M0 (primary): {'PASS' if m0 else 'FAIL'}; C-M1 (maps): {'PASS' if m1 else 'FAIL'}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
