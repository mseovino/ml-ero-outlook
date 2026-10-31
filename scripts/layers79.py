"""Section 79: decomposition of the official UFVS target into its five layers (measurement; rules: VALIDATION.md
section 79). No model change, no retraining.
    V2A_TAG=2run python -m scripts.layers79   -> output/layers79.txt (layer cache data/processed/ufvs_layers79.npz)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
from itertools import product

import numpy as np
from sklearn.metrics import roc_auc_score

from ero import config as C, grid, ufvs

REPORT = C.OUTPUT / "layers79.txt"
CACHE79 = C.PROCESSED / "ufvs_layers79.npz"
SAMPLE = (20250702, 20261004)
NAMES = ("FFG", "ARI", "LSRF", "LSRR", "USGS")
LAYER = {"FFG": "ST4gFFG", "ARI": "ST4gARI", "LSRF": "LSRFLASH", "LSRR": "LSRREG", "USGS": "USGS"}
REGS = ("NE", "SE", "MDWST", "PLAINS", "WEST")
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def build_layers(dates):
    from scripts.frozen_mask import FROZEN_SHARE, cell_frozen
    Z = np.zeros((len(dates), len(NAMES), grid.NY, grid.NX), np.uint8)
    avail = np.zeros(len(dates), bool)
    for i, v in enumerate(dates):
        d = dt.datetime.strptime(str(v), "%Y%m%d").date()
        fz = cell_frozen(d)
        frozen = (fz > FROZEN_SHARE) if fz is not None else np.zeros((grid.NY, grid.NX), bool)
        for j, n in enumerate(NAMES):
            g = ufvs._rasterize_day(d, [LAYER[n]])
            g = g if g is not None else np.zeros((grid.NY, grid.NX), bool)
            if n in ("FFG", "ARI"):
                g = g & ~frozen
            Z[i, j] = g
        avail[i] = (ufvs.RAW_DIR / f"ST4gARI_{d:%Y%m%d}.geojson").exists()
        if i % 50 == 0:
            print(f"layers {v}", flush=True)
    np.savez_compressed(CACHE79, dates=np.array(dates), Z=Z, ari_avail=avail)


def systems(region, valid):
    sid = np.full(len(valid), -1)
    od = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in valid])
    nxt = 0
    for r in np.unique(region):
        m = region == r
        ud = np.unique(od[m]); lab, s = {}, -1
        for i, d in enumerate(ud):
            if i == 0 or d - ud[i - 1] > 1:
                s += 1
            lab[d] = nxt + s
        sid[m] = [lab[d] for d in od[m]]
        nxt += s + 1
    return sid


def main():
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts import hfa
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 79: decomposition of the official UFVS target into its five layers (VALIDATION.md section 79). Measurement only.")
    off = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    Uoff = dict(zip(off["dates"].tolist(), off["obs"].astype(bool)))
    ffm = np.load(C.PROCESSED / "ufvs_ffg_masked.npz")
    Uffg = dict(zip(ffm["dates"].tolist(), ffm["obs"].astype(bool)))
    dates = sorted(v for v in Uoff if SAMPLE[0] <= v <= SAMPLE[1])
    if not CACHE79.exists():
        build_layers(dates)
    c = np.load(CACHE79)
    assert c["dates"].tolist() == dates
    Z, avail = c["Z"].astype(bool), c["ari_avail"]
    Lm = grid.land_mask()
    bad_u = sum(int(((Z[i].any(0) != Uoff[v]) & Lm).sum() > 0) for i, v in enumerate(dates))
    bad_f = sum(int(((Z[i, 0] != Uffg[v]) & Lm).sum() > 0) for i, v in enumerate(dates))
    log(f"reproduction gate: days where the union of the 5 rebuilt layers != ufvs_v2_masked: {bad_u} of {len(dates)}; "
        f"rebuilt FFG != ufvs_ffg_masked: {bad_f}")
    if bad_u or bad_f:
        REPORT.write_text("\n".join(lines) + "\n")
        log("STOP (reproduction gate)")
        return
    log(f"ARI layer available on {int(avail.sum())} of {len(dates)} sample days; absent days by month: "
        + ", ".join(f"{m}:{n}" for m, n in sorted({(v // 100): 0 for v in dates}.items()) for n in [sum(1 for v, a in zip(dates, avail) if v // 100 == m and not a)] if n))

    # forecast: Layer 1 model before rule; C0 for the WPC comparison
    z0 = np.load(CACHE)
    zz = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", zz)
    df, _ = load("v10")
    fr = frame()
    fr["p_v20"] = zz["p_v20"][fr.k.values]
    k = fr.k.values
    pre = deployed(fr, zz["p_v20"].astype(float), yw)
    conv, _, _ = gates(fr, pre[k], zz["sev"][k].astype(float))
    c0 = pre.copy(); c0[k[conv]] = np.minimum(pre[k[conv]], 0.39)
    vd = fr.valid.values
    inS = (vd >= SAMPLE[0]) & (vd <= SAMPLE[1]) & np.isfinite(pre[k]) & np.isin(vd, dates)
    rows = np.flatnonzero(inS)
    p = pre[k][rows]; pc0 = c0[k][rows]
    v = vd[rows]; day = fr.day.values[rows]; iy = fr.iy.values[rows]; ix = fr.ix.values[rows]
    region = fr.region.to_numpy()[rows]; cool = np.isin(fr.month.to_numpy()[rows], COOL)
    di = {d_: i for i, d_ in enumerate(dates)}
    ti = np.array([di[x] for x in v])
    lab = {n: Z[ti, j, iy, ix] for j, n in enumerate(NAMES)}
    aa = avail[ti]
    official = np.array([Uoff[x][a, b] for x, a, b in zip(v, iy, ix)])
    assert np.array_equal(official, np.column_stack([lab[n] for n in NAMES]).any(1))
    rep = lab["LSRF"] | lab["LSRR"] | lab["USGS"]
    f = np.load(C.PROCESSED / "ffw_truth.npz"); FW = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    ffw = np.array([FW[x][a, b] if x in FW else False for x, a, b in zip(v, iy, ix)])
    log(f"rows (Days 1-3, model before rule): {len(rows)} on {len(np.unique(v))} days; official verified {int(official.sum())}")

    # ---- 1. indicators and combinations
    def combos(mask, title):
        m = mask & official
        log(f"\n  {title}: official-verified cells {int(m.sum())}")
        log("    layer prevalence among them: " + ", ".join(f"{n} {lab[n][m].mean():.3f}" for n in NAMES))
        F, A, R = lab["FFG"], lab["ARI"], rep
        for nm, cm in (("FFG only", F & ~A & ~R), ("ARI only", ~F & A & ~R), ("report only", ~F & ~A & R), ("FFG+ARI", F & A & ~R),
                       ("FFG+report", F & ~A & R), ("ARI+report", ~F & A & R), ("all three", F & A & R)):
            q = m & cm
            log(f"    {nm:12s} {int(q.sum()):7d} ({q.sum() / max(m.sum(), 1):.3f}); FFW {int((q & ffw).sum())}/{int(q.sum())} = "
                f"{(q & ffw).sum() / max(q.sum(), 1):.3f}; systems {len(np.unique(systems(region[q], v[q]))) if q.any() else 0}")
        full = {}
        for bits in product((0, 1), repeat=5):
            if not any(bits):
                continue
            q = m.copy()
            for n, b in zip(NAMES, bits):
                q &= lab[n] if b else ~lab[n]
            if q.any():
                full["+".join(n for n, b in zip(NAMES, bits) if b)] = int(q.sum())
        log("    all 5-layer combinations (count): " + "; ".join(f"{a} {b}" for a, b in sorted(full.items(), key=lambda t: -t[1])))

    log("\n===== 1. Layers and combinations (ARI-available days; primary) =====")
    for title, mask in (("all cells", aa), ("model >= 40%", aa & (p >= 0.40))):
        combos(mask, title)
        for r in REGS:
            combos(mask & (region == r), f"{title} | {r}")
        for sn, sm in (("cool", cool), ("warm", ~cool)):
            combos(mask & sm, f"{title} | {sn}")
    log("\n  sensitivity - all days, ARI absent read as zero:")
    combos(np.ones(len(rows), bool), "all cells (all days)")
    combos(p >= 0.40, "model >= 40% (all days)")

    # ---- 2. per-target scoring
    def score(y, mask, name):
        if mask.sum() == 0 or y[mask].sum() == 0:
            log(f"    {name:26s} no events")
            return
        yy, pp = y[mask].astype(float), p[mask]
        prev = yy.mean()
        br = np.mean((pp - yy) ** 2)
        clim = prev * (1 - prev)
        bss = 1 - br / clim
        vv = v[mask]; od = np.array([dt.date(x // 10000, x // 100 % 100, x % 100).toordinal() for x in vv]) // 14
        ub, inv = np.unique(od, return_inverse=True)
        se = np.bincount(inv, weights=(pp - yy) ** 2); sy = np.bincount(inv, weights=yy); nn = np.bincount(inv).astype(float)
        pick = np.random.default_rng(79).integers(0, len(ub), (2000, len(ub)))
        S, Y, N = se[pick].sum(1), sy[pick].sum(1), nn[pick].sum(1)
        pr = Y / N
        bs = 1 - (S / N) / np.maximum(pr * (1 - pr), 1e-12)
        auc = roc_auc_score(yy, pp)
        rel = []
        for lo, hi in ((0.05, 0.15), (0.15, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 1.01)):
            q = (pp >= lo) & (pp < hi)
            if q.any():
                rel.append(f"{lo:.2f}+ {int(q.sum())}: {pp[q].mean():.2f}/{yy[q].mean():.2f}")
        log(f"    {name:26s} prev {prev:.4f} fc {pp.mean():.4f} | Brier {br:.5f} BSS {bss:+.3f} ({np.percentile(bs, 5):+.3f}/{np.percentile(bs, 95):+.3f}) "
            f"AUC {auc:.3f} | days {len(np.unique(vv))} | rel (n: fc/obs) " + "; ".join(rel))

    log("\n===== 2. Same probabilities scored against each target =====")
    T = {"FFG": (lab["FFG"], None), "ARI (ARI days)": (lab["ARI"], aa), "ARI (all days, absent=0)": (lab["ARI"], None),
         "flash-flood LSR": (lab["LSRF"], None), "regular-flood LSR": (lab["LSRR"], None), "USGS": (lab["USGS"], None),
         "official union (as trained)": (official, None), "official union (ARI days)": (official, aa),
         "FFG or report (no ARI)": (lab["FFG"] | rep, None)}
    strata = [("pooled Days 1-3", np.ones(len(rows), bool))] + [(f"Day {d}", day == d) for d in (1, 2, 3)] + \
             [(r, region == r) for r in REGS] + [("cool", cool), ("warm", ~cool), ("WEST cool", (region == "WEST") & cool),
                                                  ("WEST warm", (region == "WEST") & ~cool)]
    for sn, sm in strata:
        log(f"\n  [{sn}]")
        for tn, (y, am) in T.items():
            score(y, sm & (am if am is not None else True), tn)

    # ---- 4. WPC mismatch
    log("\n===== 4. WPC mismatch (section 75): our Moderate+ (C0 >= 40%) cells, ARI-available days =====")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(a), int(b)): (g >= 3) & Lm for a, b, g in zip(wz["valid"], wz["day"], wz["cat"])}
    wpc_mdt_pair = np.array([bool(W[(x, d)].any()) if (x, d) in W else False for x, d in zip(v, day)])
    has_pair = np.array([(x, d) in W for x, d in zip(v, day)])
    for nm, m in (("pairs where WPC had no Moderate+", (pc0 >= 0.40) & has_pair & ~wpc_mdt_pair & aa),
                  ("pairs where WPC had Moderate+", (pc0 >= 0.40) & has_pair & wpc_mdt_pair & aa)):
        combos(m, nm)
        for r in REGS:
            q = m & (region == r)
            if (q & official).sum() >= 1:
                log(f"      {r}: verified {int((q & official).sum())}/{int(q.sum())}; ARI-only share {((q & official) & ~lab['FFG'] & lab['ARI'] & ~rep).sum() / max((q & official).sum(), 1):.3f}; "
                    f"FFW | verified {(q & official & ffw).sum() / max((q & official).sum(), 1):.3f}")

    # ---- declared comparisons
    log("\n===== Declared comparisons =====")
    for sn, sm in [("CONUS", np.ones(len(rows), bool))] + [(r, region == r) for r in REGS]:
        m = sm & aa & (p >= 0.40) & official
        ao = m & ~lab["FFG"] & lab["ARI"] & ~rep
        fi = m & lab["FFG"]
        log(f"   {sn:6s} (i) ARI-only share of model-40%+ verified cells {int(ao.sum())}/{int(m.sum())} = {ao.sum() / max(m.sum(), 1):.3f} | "
            f"(iii) FFW rate ARI-only {(ao & ffw).sum() / max(ao.sum(), 1):.3f} ({int(ao.sum())}) vs FFG-involved {(fi & ffw).sum() / max(fi.sum(), 1):.3f} ({int(fi.sum())})")
    log("   (ii) see section 2: FFG vs official union rows per stratum.")
    log("\n===== 5. Cases (10/31 run, valid 10/31-11/02): pending final UFVS (sample ends 2026-10-04) =====")
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
