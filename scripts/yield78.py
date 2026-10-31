"""Section 78: precipitation-regime impact yield of high model probabilities (diagnostic; rules: VALIDATION.md
section 78). Measurement only.
    V2A_TAG=2run python -m scripts.yield78   -> output/yield78.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np

from ero import config as C, grid

REPORT = C.OUTPUT / "yield78.txt"
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def systems(region, valid):
    """System id per row: (region, run of consecutive valid dates with gaps <= 1 day)."""
    sid = np.full(len(valid), -1)
    od = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in valid])
    nxt = 0
    for r in np.unique(region):
        m = region == r
        ud = np.unique(od[m])
        lab, s = {}, -1
        for i, d in enumerate(ud):
            if i == 0 or d - ud[i - 1] > 1:
                s += 1
            lab[d] = nxt + s
        sid[m] = [lab[d] for d in od[m]]
        nxt += s + 1
    return sid


def yields(rows, imp, off, region, w):
    """Per-region yields and the land-weighted standardized yield over regions with data (renormalized weights)."""
    out = {}
    for r in REGS:
        v = rows & off & (region == r)
        out[r] = (imp[v].sum(), v.sum())
    ok = [r for r in REGS if out[r][1] > 0]
    std = sum(w[r] * out[r][0] / out[r][1] for r in ok) / max(sum(w[r] for r in ok), 1e-9) if ok else np.nan
    return out, std, ok


def main():
    from scripts.cap70 import Wet
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts.fit_v12r import group_of
    from scripts import fit_v20, hfa
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    from ero import stack
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 78: precipitation-regime impact yield (VALIDATION.md section 78). Measurement only.")
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    df, Xc = load("v10")
    assert (df.init.values == z["init"]).all()
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    k = fr.k.values
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    conv, _, _ = gates(fr, pre[k], z["sev"][k].astype(float))
    c0 = pre.copy()
    c0[k[conv]] = np.minimum(pre[k[conv]], 0.39)
    ref = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"]
    both = np.isfinite(c0) & np.isfinite(ref)
    log(f"reproduction C0 vs section 71 D2b array: max |diff| {np.max(np.abs(c0[both] - ref[both])):.2e}")
    p = c0[k]

    V = fit_v20.v20_matrix(df)
    jt, jp, jm = (fit_v20.NAMES.index(n) for n in ("l_aifs_tot", "l_aifs_pk6", "miss_aifs"))
    tot = np.expm1(V[k, jt].astype(float)) * 25.4
    pk6 = np.expm1(V[k, jp].astype(float)) * 25.4
    miss = V[k, jm] > 0
    share = np.where(~miss & (tot >= 12.7), pk6 / np.maximum(tot, 1e-9), np.nan)
    cape = fr.cape_max.to_numpy(float)
    th = np.load(C.PROCESSED / "terrain_hyps.npz")["q"]
    terr_g = (th[19] - th[1]) >= 500.0
    terr = terr_g[fr.iy.values, fr.ix.values]
    region = fr.region.to_numpy()
    cool = np.isin(fr.month.to_numpy(), COOL)
    yo = z["label"].astype(float)[k] > 0
    imp_i, ffw, rep = impact_labels(fr)
    imp = imp_i > 0
    Lm = grid.land_mask()
    G = group_of(grid.LAT2D, grid.LON2D)
    w = {r: float((Lm & (G == r)).sum()) / float(Lm.sum()) for r in REGS}
    log("fixed regional weights (land-cell shares): " + ", ".join(f"{r} {w[r]:.3f}" for r in REGS))

    hp = np.isfinite(p) & (p >= 0.40)
    defined = np.isfinite(share)
    with np.errstate(invalid="ignore"):
        P = hp & (cape < 250) & defined & (share < 0.4) & ~terr & cool
    Q = hp & cool & defined & ~P
    log(f"high-probability rows (C0 >= 40%, Days 1-3): {int(hp.sum())}; cool {int((hp & cool).sum())}; cool with undefined concentration "
        f"{int((hp & cool & ~defined).sum())} (AIFS < 0.5 in or missing); P {int(P.sum())}, Q {int(Q.sum())}")

    def describe(rows, nm):
        v = rows & yo
        s = systems(region[rows], fr.valid.values[rows])
        sv = systems(region[v], fr.valid.values[v]) if v.any() else np.array([])
        log(f"   {nm}: cells {int(rows.sum())} on {fr.valid[rows].nunique()} days / {len(np.unique(s))} systems; official verified {int(v.sum())} "
            f"({v.sum() / max(rows.sum(), 1):.3f}) on {len(np.unique(sv))} systems; impact | verified {int((v & imp).sum())}/{int(v.sum())} = "
            f"{(v & imp).sum() / max(v.sum(), 1):.3f}; FFW | verified {int((v & ffw).sum())}/{int(v.sum())} = {(v & ffw).sum() / max(v.sum(), 1):.3f}; "
            f"report | verified {int((v & rep).sum())}/{int(v.sum())} = {(v & rep).sum() / max(v.sum(), 1):.3f}; impact | not verified "
            f"{int((rows & ~yo & imp).sum())}/{int((rows & ~yo).sum())} = {(rows & ~yo & imp).sum() / max((rows & ~yo).sum(), 1):.3f}")

    log("\n===== Primary contrast P vs Q =====")
    describe(P, "P (low CAPE, long-duration, non-terrain, cool)")
    describe(Q, "Q (complement, cool, defined concentration)")
    yP, sP, okP = yields(P, imp, yo, region, w)
    yQ, sQ, okQ = yields(Q, imp, yo, region, w)
    ok = [r for r in REGS if yP[r][1] > 0 and yQ[r][1] > 0]
    stdP = sum(w[r] * yP[r][0] / yP[r][1] for r in ok) / sum(w[r] for r in ok) if ok else np.nan
    stdQ = sum(w[r] * yQ[r][0] / yQ[r][1] for r in ok) / sum(w[r] for r in ok) if ok else np.nan
    diff = stdP - stdQ
    log("   region yields (impact | official verified; numerator/denominator; P systems):")
    sysP = systems(region[P & yo], fr.valid.values[P & yo]) if (P & yo).any() else np.array([])
    regP = region[P & yo]
    qual = 0
    lower = 0
    for r in REGS:
        nsys = len(np.unique(sysP[regP == r])) if len(sysP) else 0
        a = f"{yP[r][0]}/{yP[r][1]} = {yP[r][0] / yP[r][1]:.3f}" if yP[r][1] else "n/a"
        b = f"{yQ[r][0]}/{yQ[r][1]} = {yQ[r][0] / yQ[r][1]:.3f}" if yQ[r][1] else "n/a"
        q_ok = yP[r][1] >= 20 and nsys >= 3 and yQ[r][1] > 0
        if q_ok:
            qual += 1
            lower += int(yP[r][0] / yP[r][1] < yQ[r][0] / yQ[r][1])
        log(f"      {r:6s} P {a:22s} ({nsys} systems) | Q {b}{'  [qualifying]' if q_ok else ''}")
    # clustered bootstrap over systems, P and Q resampled independently
    rng = np.random.default_rng(78)
    def boot(rows):
        idx = np.flatnonzero(rows & yo)
        sid = systems(region[idx], fr.valid.values[idx])
        u = np.unique(sid)
        groups = [idx[sid == s] for s in u]
        return groups
    gP, gQ = boot(P), boot(Q)
    draws = []
    for _ in range(2000):
        def stdz(groups):
            pick = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
            rows = np.concatenate(pick) if pick else np.array([], int)
            out = {}
            for r in ok:
                m = rows[region[rows] == r]
                out[r] = imp[m].mean() if len(m) else np.nan
            vals = [(w[r], out[r]) for r in ok if np.isfinite(out[r])]
            return sum(a * b for a, b in vals) / sum(a for a, _ in vals) if vals else np.nan
        draws.append(stdz(gP) - stdz(gQ))
    draws = np.array([d for d in draws if np.isfinite(d)])
    q05, q95 = (np.percentile(draws, [5, 95]) if len(draws) else (np.nan, np.nan))
    nverP = int((P & yo).sum())
    nsysP = len(np.unique(sysP)) if len(sysP) else 0
    log(f"   standardized yield (regions with data in both: {ok}): P {stdP:.3f}, Q {stdQ:.3f}, difference {diff:+.3f} (5/95% {q05:+.3f} / {q95:+.3f}); "
        f"qualifying regions {qual}, with P lower {lower}")
    if nverP < 100 or nsysP < 8:
        verdict = "INSUFFICIENT"
    elif diff <= -0.15 and q95 < 0 and lower >= 3:
        verdict = "SYSTEMATIC LOW-YIELD REGIME"
    elif q05 <= 0 <= q95 and abs(diff) < 0.10:
        verdict = "NO SYSTEMATIC DIFFERENCE"
    else:
        verdict = "INCONCLUSIVE"
    log(f"   VERDICT: {verdict}  (P official-verified cells {nverP}, systems {nsysP})")

    log("\n===== Descriptive bins (high-probability rows; CAPE x concentration x terrain x season) =====")
    cb = np.select([cape < 250, cape < 1000], ["<250", "250-1000"], ">1000")
    for sn, sm in (("cool", cool), ("warm", ~cool)):
        for cn in ("<250", "250-1000", ">1000"):
            for kn, km in (("long <0.4", defined & (np.nan_to_num(share, nan=9) < 0.4)), ("conc >=0.4", defined & (np.nan_to_num(share) >= 0.4))):
                for tn, tm in (("flat", ~terr), ("terrain", terr)):
                    rows = hp & sm & (cb == cn) & km & tm
                    if not rows.any():
                        continue
                    v = rows & yo
                    s = systems(region[rows], fr.valid.values[rows])
                    log(f"   {sn:4s} CAPE {cn:8s} {kn:10s} {tn:7s}: cells {int(rows.sum()):5d} days {fr.valid[rows].nunique():3d} systems {len(np.unique(s)):3d}; "
                        f"verified {int(v.sum()):5d} ({v.sum() / rows.sum():.2f}); yield {int((v & imp).sum())}/{int(v.sum())} = "
                        f"{(v & imp).sum() / max(v.sum(), 1):.3f}")
        rows = hp & sm & ~defined
        log(f"   {sn:4s} concentration undefined (AIFS < 0.5 in or missing): cells {int(rows.sum())}; verified {int((rows & yo).sum())}; "
            f"yield {int((rows & yo & imp).sum())}/{int((rows & yo).sum())}")

    log("\n===== Exploratory (labelled): yield by tertiles fixed on the P+Q predictor distribution (cool, high-probability, defined) =====")
    base = P | Q
    wet = Wet()
    wr = np.full(len(fr), np.nan)
    for init, idx in fr[base].groupby("init").indices.items():
        rr = np.flatnonzero(base)[idx]
        s30, n30 = wet.raw(int(init))[30]
        wr[rr] = (s30[fr.iy.values[rr], fr.ix.values[rr]] + 5.0) / (n30[fr.iy.values[rr], fr.ix.values[rr]] + 5.0)
    H = hfa.extra_columns(df.iloc[k].reset_index(drop=True))
    agp = H[:, hfa.NAMES.index("a_gefs_prev")]
    xs = {"30-day wetness ratio": wr, "forecast antecedent (a_gefs_prev)": agp, "6-h FFG": fr.ffg6.to_numpy(float),
          "AIGEFS spread (aigefs_std)": Xc[k, stack.V12_FEATS.index("aigefs_std")], "GEFS agreement (gefs_agree)": Xc[k, stack.V12_FEATS.index("gefs_agree")]}
    key = {(int(i), int(d), int(a), int(b)): j for j, (i, d, a, b) in enumerate(zip(fr.init.values, fr.day.values, fr.iy.values, fr.ix.values))}
    rtr = np.full(len(fr), np.nan)
    for j in np.flatnonzero(base):
        i0 = dt.date(fr.init.values[j] // 10000, fr.init.values[j] // 100 % 100, fr.init.values[j] % 100) - dt.timedelta(days=1)
        jj = key.get((int(i0.strftime("%Y%m%d")), int(fr.day.values[j]) + 1, int(fr.iy.values[j]), int(fr.ix.values[j])))
        if jj is not None and np.isfinite(p[jj]):
            rtr[j] = abs(p[j] - p[jj])
    xs["|run-to-run change| (Days 1-2)"] = rtr
    for nm, x in xs.items():
        ok_ = base & np.isfinite(x)
        if ok_.sum() < 30:
            log(f"   {nm}: insufficient rows")
            continue
        t1, t2 = np.percentile(x[ok_], [100 / 3, 200 / 3])
        parts = []
        for lo, hi, lab in ((-np.inf, t1, "low"), (t1, t2, "mid"), (t2, np.inf, "high")):
            rows = ok_ & (x >= lo) & (x < hi) if lab != "high" else ok_ & (x >= lo)
            v = rows & yo
            parts.append(f"{lab} {int((v & imp).sum())}/{int(v.sum())} = {(v & imp).sum() / max(v.sum(), 1):.3f}")
        log(f"   {nm} (tertile cuts {t1:.3g}, {t2:.3g}): " + " | ".join(parts))
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
