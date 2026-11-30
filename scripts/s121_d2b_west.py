"""Section 121: D2b ceiling, WEST cool season, high pre-cap tail (descriptive; VALIDATION.md section 121).
Population built exactly as scripts/cap71.py Days 1-3.
    V2A_TAG=2run python -m scripts.s121_d2b_west -> output/s121_d2b_west.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid

OUTF = C.OUTPUT / "s121_d2b_west.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def boot(y, valid, m, n=2000, seed=121):
    """rate and 90% interval, 14-day block bootstrap over valid dates."""
    if not m.any():
        return np.nan, np.nan, np.nan
    v = valid[m]
    d = (v // 10000 * 372 + v // 100 % 100 * 31 + v % 100) // 14
    yy = y[m].astype(float)
    ub, inv = np.unique(d, return_inverse=True)
    s, c = np.bincount(inv, yy), np.bincount(inv)
    rng = np.random.default_rng(seed)
    r = []
    for _ in range(n):
        k = rng.integers(0, len(ub), len(ub))
        r.append(s[k].sum() / max(c[k].sum(), 1))
    return yy.mean(), np.quantile(r, .05), np.quantile(r, .95)


def main():
    from scripts import hfa
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    conv, _, _ = gates(fr, pre[fr.k.values], sev)
    cur = pre.copy(); cur[fr.k.values[conv]] = 0.14
    ref = np.load(C.PROCESSED / "early_detect_preds_s60_current.npz")["p_v20"]
    both = np.isfinite(cur) & np.isfinite(ref)
    log(f"Section 121, reproduction vs section 60 current: max |diff| {np.max(np.abs(cur[both] - ref[both])):.2e}")
    lab, ffw, rep = impact_labels(fr)
    pk = pre[fr.k.values]
    v2 = yw[fr.k.values]
    valid = fr.valid.to_numpy()
    wc = (fr.region == "WEST").to_numpy() & fr.month.isin(COOL).to_numpy() & np.isfinite(pk)
    log(f"WEST cool rows {int(wc.sum())}; governed {int((wc & conv).sum())}; valid {valid[wc].min()}..{valid[wc].max()}")
    ref_s = wc & ~conv & (pk >= .15) & (pk < .40)
    r0 = boot(lab, valid, ref_s)
    log(f"ordinary ungoverned SLGT (.15-.40): n {int(ref_s.sum())}, days {len(np.unique(valid[ref_s]))}, impact {r0[0]:.3f} "
        f"[{r0[1]:.3f}, {r0[2]:.3f}], v2w {v2[ref_s].mean():.3f}")
    for lo, hi in ((.15, .40), (.40, .55), (.55, .70), (.70, 1.01), (.55, 1.01)):
        out = []
        for nm, g in (("governed", conv), ("ungoverned", ~conv)):
            m = wc & g & (pk >= lo) & (pk < hi)
            r = boot(lab, valid, m)
            nd = len(np.unique(valid[m]))
            out.append((nm, m, r, nd))
            log(f"  pre-cap {lo:.2f}-{hi:.2f} {nm:10s}: n {int(m.sum()):5d}, days {nd:3d}, impact {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}], "
                f"FFW {ffw[m].mean() if m.any() else np.nan:.3f}, v2w {v2[m].mean() if m.any() else np.nan:.3f}")
        if lo >= .40:
            (_, mg, rg, ndg), (_, mu, ru, _) = out
            if ndg < 5:
                rd = "inconclusive (fewer than 5 days)"
            elif rg[0] < r0[0] and rg[2] < ru[0]:
                rd = "(a) supports D2b"
            elif rg[0] >= ru[0]:
                rd = "(b) evidence against the ceiling"
            else:
                rd = "(c) inconclusive"
            log(f"    reading: {rd}")
    m = wc & conv & (pk >= .55)
    log("governed .55+ by valid day (cells / impact cells / max pre-cap):")
    for v in np.unique(valid[m]):
        k = m & (valid == v)
        la, lo_ = grid.LATS[fr.iy.to_numpy()[k]], grid.LONS[fr.ix.to_numpy()[k]]
        log(f"    {v}: {int(k.sum())} / {int(lab[k].sum())} / {pk[k].max():.2f}; days {sorted(set(fr.day.to_numpy()[k].tolist()))}; "
            f"lat {la.min():.1f}-{la.max():.1f}, lon {lo_.min():.1f}-{lo_.max():.1f}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
