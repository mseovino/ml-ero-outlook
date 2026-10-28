"""Section 57 scoring (rules frozen in VALIDATION.md section 57 + amendments A1-A4). All comparisons candidate minus
incumbent C0.

Level 1 (2025 base test, safety screen): 0.5 (v2 + v3) Days 1-3, smoothed as it enters the stack; fair categorical BSS
on official masked UFVS and impact truth; the WEST impact result is a veto (A3).
Level 2 (decides): recursive stack chains (scripts.recursive_stack, cal=recursive) + G-conv, scored Apr 1 - Oct 4 2026
(only the rows the recursive run scored); rules (1)-(6) as sections 55b / 56 vs C0, plus the West gate.
West gate: West Days 1-3 impact fair BSS, paired bootstrap over fixed 7-day calendar blocks (Level 2 from 2026-04-01,
Level 1 from 2025-01-01); exceedance = Ck - C0 < -0.005; pass if the exceedance rate < 10% at BOTH levels; Level 2 with
< 10 usable blocks or < 5 distinct West systems = INCONCLUSIVE = fail (A2).
    V2A_TAG=2run python -m scripts.score57 [C1 C2 ...]   -> output/ablation57.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"  # reference climatology as section 56

import datetime as dt

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

ROOT = C.PROCESSED / "ablation"
REPORT = C.OUTPUT / "ablation57.txt"
L2_START, L1_START = "2026-04-01", "2025-01-01"
MARGINS = (0.0025, 0.005, 0.01)
WINDOW_TRUTH = "abl57_v2w_window"  # truth file restricted to the scored Level 2 dates (event builds)


def rec_path(cfg, cal="recursive"):
    return ROOT / f"recursive_{'v10' if cfg == 'C0' else 'abl_' + cfg}_{cal}.npz"


def block_gate(T1, T0, start, seed=0, B=2000):
    """(observed Ck - C0 fair BSS, {margin: exceedance rate}, usable blocks) - paired bootstrap of fixed 7-day
    calendar blocks counted from `start` (blocks never bridge a gap: they are calendar weeks)."""
    j = T1.join(T0, lsuffix="_n", rsuffix="_o")
    v = pd.to_datetime(j.index.get_level_values("valid").astype(str))
    blk = ((v - pd.Timestamp(start)).days // 7).to_numpy()
    per = j.groupby(blk)[["e_n", "ec_n", "e_o", "ec_o"]].sum().to_numpy()
    f = lambda s: (1 - s[..., 0] / s[..., 1]) - (1 - s[..., 2] / s[..., 3])
    obs = float(f(per.sum(0)))
    idx = np.random.default_rng(seed).integers(0, len(per), (B, len(per)))
    diff = f(per[idx].sum(1))
    return obs, {m: float(np.mean(diff < -m)) for m in MARGINS}, len(per)


def west_systems(dates, truth):
    """Distinct West systems with observed peak >= SLGT on impact truth: per valid day, 15% practically-perfect
    components mostly in WEST; components on consecutive days that overlap (60-km dilation) are one system."""
    from scripts.early_detect import components
    from scripts.fit_v12r import group_of
    from scripts.report_data import PP_SIGMA
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    n, days, prev, prev_day = 0, 0, [], None
    for v in sorted(dates):
        if v not in truth:
            continue
        pp = ndi.gaussian_filter(np.where(Lm, truth[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        comps = [e for e in components(pp >= 0.15) if (GRP[e] == "WEST").mean() > 0.5]
        d = dt.date(v // 10000, v // 100 % 100, v % 100)
        days += bool(comps)
        linked = prev if prev_day is not None and (d - prev_day).days == 1 else []
        for e in comps:
            grown = ndi.binary_dilation(e, iterations=2)  # 2 cells ~ 60-100 km
            if not any((grown & p).any() for p in linked):
                n += 1
        prev, prev_day = comps, d
    return n, days


def impact_truth():
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    r = np.load(C.PROCESSED / "ufvs_reports.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    R = dict(zip(r["dates"].tolist(), r["obs"].astype(bool)))
    return {v: F.get(v, False) | R.get(v, False) for v in set(F) | set(R)}


def level1(cfgs, lines):
    from ero import verify
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.fit_v20 import cat_table
    from scripts.impact_gate import impact_labels
    K = ["init", "day", "iy", "ix"]
    src = {"C0": (C.PROCESSED / "v3" / "v2_forward_2024cal_pred.parquet", C.PROCESSED / "v3" / "test_pred.parquet")}
    src.update({c: (ROOT / c / "v2_pred.parquet", ROOT / c / "v3_pred.parquet") for c in cfgs if c != "C0"})
    df = pd.read_parquet(src["C0"][1], columns=K + ["valid"])
    P = {}
    for c, (a2, a3) in src.items():
        x2, x3 = pd.read_parquet(a2), pd.read_parquet(a3)
        assert (x2[K].to_numpy() == df[K].to_numpy()).all() and (x3[K].to_numpy() == df[K].to_numpy()).all(), c
        g = df.copy()
        g["prob"] = 0.5 * x2.prob.to_numpy() + 0.5 * x3.prob.to_numpy()
        P[c] = verify.smooth_oof(g).astype(float)
    z = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    zw = np.load(C.PROCESSED / "ufvs_v2w_masked.npz")
    UW = dict(zip(zw["dates"].tolist(), zw["obs"].astype(bool)))
    keep = df.valid.isin(list(U)).to_numpy() & df.valid.isin(list(UW)).to_numpy()
    df = df[keep].reset_index(drop=True)
    P = {c: p[keep] for c, p in P.items()}
    yo, yw = np.zeros(len(df)), np.zeros(len(df))
    for v, idx in df.groupby("valid").indices.items():
        yo[idx] = U[v][df.iy.values[idx], df.ix.values[idx]]
        yw[idx] = UW[v][df.iy.values[idx], df.ix.values[idx]]
    df["label"] = yw
    df["clim"] = verify._climatology(df)
    imp = impact_labels(df)[0].astype(float)
    west = group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values]) == "WEST"
    lines.append(f"\n== Level 1: 2025 base test, Days 1-3 ({df.valid.nunique()} valid days, {len(df):,} rows), "
                 f"0.5 (v2 + v3) smoothed")
    for tn, y in (("official", yo), ("impact", imp)):
        for d in (1, 2, 3, "pooled"):
            m = np.ones(len(df), bool) if d == "pooled" else (df.day == d).to_numpy()
            T0 = cat_table(P["C0"], y, df, m)
            lines.append(f"  fair BSS {tn:8s} Day {d}: C0 {bss(T0):.4f} | " + ", ".join(
                f"{c} {bss(cat_table(P[c], y, df, m)) - bss(T0):+.4f} ({p_worse(cat_table(P[c], y, df, m), T0):.0%})"
                for c in cfgs if c != "C0"))
    veto = {}
    T0 = cat_table(P["C0"], imp, df, west)
    for c in cfgs:
        if c == "C0":
            continue
        obs, rates, nb = block_gate(cat_table(P[c], imp, df, west), T0, L1_START)
        veto[c] = rates[0.005] < 0.10
        lines.append(f"  WEST impact (veto): {c} - C0 {obs:+.4f}; exceedance rate (decline > 0.0025 / 0.005 / 0.01) "
                     f"{rates[0.0025]:.1%} / {rates[0.005]:.1%} / {rates[0.01]:.1%}; {nb} blocks -> "
                     f"{'pass' if veto[c] else 'FAIL'} (< 10%), {'pass' if rates[0.005] < 0.20 else 'fail'} at 20%")
    return veto


def level2(cfgs, lines):
    from scripts import fit_v12, fit_v20
    from scripts.d45_fixes import gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.ec_instability import with_gconv
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.office_scale import cwas
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from shapely import STRtree, points
    z0 = np.load(CACHE)
    z = {k: z0[k] for k in z0.files}
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    sev = z["sev"][fr.k.values]
    df, _ = fit_v12.load("v10")
    chain = {}
    for c in cfgs:
        fin = np.load(rec_path(c))["final"]
        chain[c] = with_gconv(fr, fin, sev)[0]
    d13 = (df.day <= 3).to_numpy() & np.isfinite(chain["C0"])
    for c in cfgs:
        assert np.array_equal(np.isfinite(chain[c]) & (df.day <= 3).to_numpy(), d13), f"{c}: scored rows differ from C0"
    vals = sorted(set(df.valid.values[d13].tolist()))
    lines.append(f"\n== Level 2: recursive stack chain, Days 1-3, scored valid {vals[0]}..{vals[-1]} ({len(vals)} days)")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    y = z["label"].astype(float)
    prim, pooled = {}, {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", y)):
        for d in (1, 2, 3, "pooled"):
            mm = d13 if d == "pooled" else d13 & (df.day == d).to_numpy()
            T0 = fit_v20.cat_table(chain["C0"], yy, df, mm)
            row = []
            for c in cfgs:
                if c == "C0":
                    continue
                T1 = fit_v20.cat_table(chain[c], yy, df, mm)
                row.append(f"{c} {bss(T1) - bss(T0):+.4f} ({p_worse(T1, T0):.0%})")
                if tn == "impact":
                    if d == "pooled":
                        pooled[c] = (bss(T1), p_worse(T1, T0), bss(T0))
                    else:
                        prim.setdefault(c, []).append(bss(T1) > bss(T0))
                if tn == "v2w" and d == "pooled":
                    pooled[c] += (bss(T1) >= bss(T0),)
            lines.append(f"  fair BSS {tn:8s} Day {d}: C0 {bss(T0):.4f} | " + ", ".join(row))
    # West gate, Level 2
    west = np.zeros(len(df), bool)
    west[d13] = group_of(grid.LATS[df.iy.values[d13]], grid.LONS[df.ix.values[d13]]) == "WEST"
    ns, ndays = west_systems(vals, impact_truth())
    T0 = fit_v20.cat_table(chain["C0"], imp, df, west)
    gate2 = {}
    for c in cfgs:
        if c == "C0":
            continue
        obs, rates, nb = block_gate(fit_v20.cat_table(chain[c], imp, df, west), T0, L2_START)
        conclusive = nb >= 10 and ns >= 5
        gate2[c] = conclusive and rates[0.005] < 0.10
        lines.append(f"  WEST impact gate: {c} - C0 {obs:+.4f}; exceedance rate {rates[0.0025]:.1%} / {rates[0.005]:.1%} / "
                     f"{rates[0.01]:.1%}; {nb} blocks, {ndays} West verified-SLGT days, {ns} distinct West systems -> "
                     + ("INCONCLUSIVE (fails)" if not conclusive else "pass" if gate2[c] else "FAIL")
                     + f"; at 20%: {'pass' if conclusive and rates[0.005] < 0.20 else 'fail'}")
    # event CSI / POD on the scored dates only
    zt = np.load(C.PROCESSED / "ufvs_v2w_masked.npz")
    keep = np.isin(zt["dates"], vals)
    np.savez_compressed(C.PROCESSED / f"{WINDOW_TRUTH}.npz", dates=zt["dates"][keep], obs=zt["obs"][keep])
    paths = {}
    for c in cfgs:
        paths[c] = ROOT / f"early_detect_preds_s57_{c}.npz"
        np.savez_compressed(paths[c], **{**z, "p_v20": np.where(d13, chain[c], np.nan)})
    res = builds(list(paths.items()), WINDOW_TRUTH)

    def wcsi(st):
        ws = wt = 0.0
        for lv in LEVELS:
            for d in (1, 2, 3):
                h, n, fa, nf = st.get(("FG", lv, d), [0, 0, 0, 0])
                if n >= 10 and lv in WEIGHTS:
                    ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                    wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")

    def pod40(st):
        return sum(st.get(("FG", 0.40, d), [0, 0])[0] for d in (1, 2, 3)) / max(sum(st.get(("FG", 0.40, d), [0, 0])[1] for d in (1, 2, 3)), 1)
    ev = {c: (wcsi(res[c][1]), pod40(res[c][1])) for c in res}
    lines.append("  weighted event CSI / 40% POD (v2w): " + ", ".join(f"{c} {a:.4f} / {b:.3f}" for c, (a, b) in ev.items()))
    # Day 1 office gap on the scored Day 1 rows
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): cc for v, d, cc in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    z1 = {k: (np.where((z["day"] == 1) & d13, 4, 0) if k == "day" else z[k]) for k in ("day", "valid", "iy", "ix")}
    W1 = {(v, 4): cc for (v, d), cc in W.items() if d == 1}
    gap = {c: gap45(chain[c], z1, W1, cell_cwa, tree, ids)[0] for c in cfgs}
    lines.append("  Day 1 office-scale gap: " + ", ".join(f"{c} {v:.3f}" for c, v in gap.items()))
    Uw = {v: g for v, g in U.items() if v in set(vals)}
    wsp = {c: west_summer_pod(np.where(d13, chain[c], np.nan), z, Uw)[0] for c in cfgs}
    lines.append("  WEST Jun-Sep 15% event POD: " + ", ".join(f"{c} {v:.3f}" for c, v in wsp.items()))
    rules = {}
    for c in cfgs:
        if c == "C0":
            continue
        rules[c] = [all(prim[c]) and pooled[c][1] < 0.20, ev[c][0] >= ev["C0"][0], ev[c][1] >= 0.97 * ev["C0"][1],
                    gap[c] <= gap["C0"] + 0.02, wsp[c] >= 0.95 * wsp["C0"], pooled[c][3], gate2[c]]
    return rules, {**{c: pooled[c][0] for c in pooled}, "C0": next(iter(pooled.values()))[2]}


def main(cfgs):
    cfgs = ["C0"] + [c for c in cfgs if c != "C0"]
    lines = ["Section 57: base ablation (VALIDATION.md section 57, frozen 2026-10-24 + amendments). Ck - C0 throughout."]
    veto = level1(cfgs, lines)
    rules, pooled = level2(cfgs, lines)
    names = ["(1) impact better each day, P(worse)<20%", "(2) CSI >= 1.00x", "(3) 40% POD >= 0.97x",
             "(4) office gap", "(5) WEST Jun-Sep POD", "(6) v2w pooled not lower", "West gate L2"]
    lines.append("\n== Verdicts")
    passing = []
    for c, r in rules.items():
        ok = all(r) and veto[c]
        lines.append(f"  {c}: " + "; ".join(f"{n} {'ok' if v else 'FAIL'}" for n, v in zip(names, r))
                     + f"; West veto L1 {'ok' if veto[c] else 'FAIL'} -> {'PASS' if ok else 'fail'}")
        if ok:
            passing.append(c)
    best = max(passing, key=lambda c: pooled[c]) if passing else None
    if best and pooled[best] - pooled["C0"] <= 0.0005:
        lines.append(f"  best passing {best} within 0.0005 of C0 ({pooled[best]:.4f} vs {pooled['C0']:.4f}): C0 wins the tie")
        best = None
    if best:
        near = [c for c in passing if pooled[best] - pooled[c] <= 0.0005]
        singles = [c for c in near if c != "C4"]  # within 0.0005 the simpler: a single change before the combination
        best = max(singles, key=lambda c: pooled[c]) if singles else best
        lines.append(f"SELECTED: {best} (pooled Level 2 impact fair BSS {pooled[best]:.4f}); prospective confirmation "
                     f"required before any forecast change (section 57)")
    if not best:
        lines.append("SELECTED: none - C0 stays")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or ["C1", "C2", "C3", "C4"])
