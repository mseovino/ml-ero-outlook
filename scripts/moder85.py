"""Section 85: meteorological character of our Moderate footprint vs WPC Moderate (VALIDATION.md section 85; descriptive).
    V2A_TAG=2run python -m scripts.moder85 A   -> output/moder85_A.txt (character only; reads no outcomes)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import sys

import numpy as np

from ero import config as C, grid
from scripts.edge82 import SAMPLE, systems

GROUPS = ["OURS-ONLY", "SHARED", "WPC-ONLY", "OUR-SLIGHT"]
RATE = ["LOW", "MODERATE", "HIGH", "unknown"]
CAPE = ["<150", "150-500", ">=500", "unknown"]
SEV = ["<2%", ">=2%", "unknown"]
REGS = ["NE", "SE", "MDWST", "PLAINS", "WEST"]
_lines = []


def log(s):
    print(s, flush=True)
    _lines.append(s)


def build():
    """Rows of the sample (Days 1-3, pairs with WPC) with group, typology and character fields. No outcomes."""
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts import hfa
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)  # only the deployed score's out-of-sample calibration uses it (as sections 71-84)
    load("v10")
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    k = fr.k.values
    pre = deployed(fr, z["p_v20"].astype(float), yw)
    sev_all = z["sev"].astype(float)
    conv, _, _ = gates(fr, pre[k], sev_all[k])
    c0 = pre.copy()
    c0[k[conv]] = np.minimum(pre[k[conv]], 0.39)
    ref = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"]
    both = np.isfinite(c0) & np.isfinite(ref)
    dmax = float(np.max(np.abs(c0[both] - ref[both])))
    log(f"Reproduction: first guess vs section 71 D2b array, max |diff| {dmax:.2e}")
    if dmax > 1e-6:
        raise SystemExit("STOP: reproduction failed")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(a), int(b)): g for a, b, g in zip(wz["valid"], wz["day"], wz["cat"])}
    vd, day = fr.valid.to_numpy(), fr.day.to_numpy()
    insamp = (vd >= SAMPLE[0]) & (vd <= SAMPLE[1]) & (day <= 3)
    pairs = {(int(a), int(b)) for a, b in zip(vd[insamp], day[insamp])}
    haspair = np.array([(int(a), int(b)) in W for a, b in zip(vd, day)]) & insamp
    log(f"(valid, lead) pairs in sample: {len(pairs)}; with a WPC outlook: {len({p for p in pairs if p in W})}; "
        f"dropped (no WPC): {len({p for p in pairs if p not in W})}")
    r = np.flatnonzero(haspair)
    iy, ix = fr.iy.values[r], fr.ix.values[r]
    wc = np.array([W[(int(a), int(b))][y, x] for a, b, y, x in zip(vd[r], day[r], iy, ix)])
    ours = c0[k[r]]
    g = np.full(len(r), "", object)
    g[(ours >= 0.40) & (wc < 3)] = "OURS-ONLY"
    g[(ours >= 0.40) & (wc >= 3)] = "SHARED"
    g[(ours < 0.40) & (wc >= 3)] = "WPC-ONLY"
    g[(ours >= 0.15) & (ours < 0.40) & (wc < 3)] = "OUR-SLIGHT"
    d = day[r]
    cape = fr.cape_max.to_numpy(float)[r]
    ffg6 = fr.ffg6.to_numpy(float)[r]
    pk1, rh1 = fr.hrrr_pk1.to_numpy(float)[r], fr.r_hrrr_pk1.to_numpy(float)[r]
    ra, rg_ = fr.r_aifs_pk6.to_numpy(float)[r], fr.r_ag_pk6.to_numpy(float)[r]
    with np.errstate(invalid="ignore"):
        pk6 = np.fmax(ra * ffg6, rg_ * ffg6)
        r6 = np.fmax(ra, rg_)
        known = np.where(d == 1, np.isfinite(pk1) & np.isfinite(rh1), np.isfinite(pk6) & np.isfinite(r6))
        low = np.where(d == 1, pk1 < 12.7, pk6 < 25.4)
        high = np.where(d == 1, rh1 >= 1, r6 >= 1)
    rate = np.where(~known, "unknown", np.where(low, "LOW", np.where(high, "HIGH", "MODERATE")))
    capec = np.where(~np.isfinite(cape), "unknown", np.where(cape < 150, "<150", np.where(cape < 500, "150-500", ">=500")))
    sv = sev_all[k[r]]
    sevc = np.where(~np.isfinite(sv), "unknown", np.where(sv >= 0.02, ">=2%", "<2%"))
    area = ((0.5 * 111.32) ** 2 * np.cos(np.radians(grid.LATS)))[iy]
    return dict(g=g, v=vd[r], day=d, region=fr.region.to_numpy()[r], month=fr.month.to_numpy()[r], rate=rate, cape=capec,
                sev=sevc, capev=cape, peak=fr.peak_frac.to_numpy(float)[r], area=area, npair=len({p for p in pairs if p in W}))


def phase_a():
    log("Section 85 Phase A: character of our Moderate footprint vs WPC Moderate (VALIDATION.md section 85). Reads no outcomes.")
    R = build()
    g, area, npair = R["g"], R["area"], R["npair"]
    warm = np.isin(R["month"], [5, 6, 7, 8, 9])
    log("\n=== Group sizes ===")
    for G in GROUPS:
        m = g == G
        log(f"{G:11s} cells {int(m.sum()):7d}  area {area[m].sum():13,.0f} km^2  per (valid, lead) pair {area[m].sum() / npair:9,.0f} km^2  "
            f"valid days {len(np.unique(R['v'][m])):4d}  systems {systems(R['v'][m]) if m.any() else 0:4d}")
    for name, key, cats in (("Rate", "rate", RATE), ("Instability (GEFS CAPE)", "cape", CAPE), ("Severity support (Model B)", "sev", SEV)):
        log(f"\n=== {name}: share of cells / share of area ===")
        for G in GROUPS:
            m = g == G
            out = [f"{c} {np.mean(R[key][m] == c):.1%}/{area[m & (R[key] == c)].sum() / max(area[m].sum(), 1):.1%}" for c in cats]
            log(f"{G:11s} " + "  ".join(out))
    log("\n=== 18 types (rate x CAPE x severity), share of area (cells); unknown classes pooled as 'unknown' ===")
    types = [(a, b, c) for a in RATE[:3] for b in CAPE[:3] for c in SEV[:2]]
    log(f"{'type':28s} " + " ".join(f"{G:>20s}" for G in GROUPS))
    unk = np.ones(len(g), bool)
    for t in types:
        sel = (R["rate"] == t[0]) & (R["cape"] == t[1]) & (R["sev"] == t[2])
        unk &= ~sel
        cells = []
        for G in GROUPS:
            m = g == G
            cells.append(f"{area[m & sel].sum() / max(area[m].sum(), 1):6.1%} ({int((m & sel).sum()):6d})")
        log(f"{' / '.join(t):28s} " + " ".join(f"{c:>20s}" for c in cells))
    log(f"{'unknown (any dimension)':28s} " + " ".join(f"{area[(g == G) & unk].sum() / max(area[g == G].sum(), 1):6.1%} ({int(((g == G) & unk).sum()):6d})".rjust(20) for G in GROUPS))
    log("\n=== Concentration (GEFS peak 6-h share of 24-h total; 0 where total < 1 mm): median [quartiles] ===")
    for G in GROUPS:
        m = (g == G) & np.isfinite(R["peak"])
        q = np.percentile(R["peak"][m], [25, 50, 75]) if m.any() else [np.nan] * 3
        log(f"{G:11s} {q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}]  (n {int(m.sum())})")
    log("\n=== Region and season: share of area (cells) ===")
    for G in GROUPS:
        m = g == G
        rs = "  ".join(f"{rg} {area[m & (R['region'] == rg)].sum() / max(area[m].sum(), 1):.1%} ({int((m & (R['region'] == rg)).sum())})" for rg in REGS)
        log(f"{G:11s} {rs}  | warm {area[m & warm].sum() / max(area[m].sum(), 1):.1%} cool {area[m & ~warm].sum() / max(area[m].sum(), 1):.1%}")
    log("\n=== By lead: area per (valid, lead) pair ===")
    for dd in (1, 2, 3):
        np_d = len({(a, b) for a, b in zip(R["v"], R["day"]) if b == dd})
        log(f"Day {dd} ({np_d} pairs): " + "  ".join(f"{G} {area[(g == G) & (R['day'] == dd)].sum() / max(np_d, 1):,.0f}" for G in GROUPS))
    m = g == "OURS-ONLY"
    nr = m & (R["rate"] == "LOW") & (R["capev"] >= 50) & (R["capev"] < 150)
    log(f"\nOURS-ONLY within reach of a D2b boundary change (low-rate, CAPE 50-150): {nr.sum()} cells, "
        f"{area[nr].sum() / max(area[m].sum(), 1):.1%} of OURS-ONLY area")
    (C.OUTPUT / "moder85_A.txt").write_text("\n".join(_lines) + "\n", encoding="utf-8")
    log(f"wrote {C.OUTPUT / 'moder85_A.txt'}")


if __name__ == "__main__":
    if sys.argv[1:] == ["A"]:
        phase_a()
