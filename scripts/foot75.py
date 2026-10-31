"""Section 75: Moderate footprint diagnostics with a grid-resolution control (measurement only; rules: VALIDATION.md
section 75).
    V2A_TAG=2run python -m scripts.foot75   -> output/foot75.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import zipfile
from collections import defaultdict

import numpy as np
import shapefile
from pyproj import Transformer
from scipy import ndimage as ndi
from shapely import area, box, contains_xy, intersection, make_valid, unary_union
from shapely.geometry import shape
from shapely.ops import transform

from ero import config as C, grid

REPORT = C.OUTPUT / "foot75.txt"
SAMPLE = (20250702, 20261004)
EIGHT = np.ones((3, 3))
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def main():
    from scripts.doctrine_gate import gates
    from scripts.early_detect import CACHE, components, near
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts.fit_v12r import group_of
    from scripts import hfa
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 75: Moderate footprint diagnostics with a grid-resolution control (VALIDATION.md section 75). Measurement only.")
    Lm = grid.land_mask()
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform
    # cell squares and equal-area cell areas
    cells = np.empty((grid.NY, grid.NX), object)
    for iy in range(grid.NY):
        for ix in range(grid.NX):
            cells[iy, ix] = transform(fwd, box(grid.LONS[ix] - 0.25, grid.LATS[iy] - 0.25, grid.LONS[ix] + 0.25, grid.LATS[iy] + 0.25))
    A = area(cells).astype(float)
    domain = unary_union(cells[Lm])
    log(f"land cells {int(Lm.sum())}; cell area km^2 min {A[Lm].min() / 1e6:.0f} median {np.median(A[Lm]) / 1e6:.0f} max {A[Lm].max() / 1e6:.0f}")

    # ---- C0 (current doctrine) as section 74
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    df, _ = load("v10")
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
    P = {}
    for (v, d), idx in fr.groupby(["valid", "day"]).indices.items():
        if SAMPLE[0] <= v <= SAMPLE[1] and d <= 3:
            g = np.zeros((grid.NY, grid.NX))
            g[fr.iy.values[idx], fr.ix.values[idx]] = np.nan_to_num(c0[k[idx]])
            P[(int(v), int(d))] = g

    # ---- WPC 08Z Moderate+ polygons (raw archive)
    polys = defaultdict(list)
    for y in (2025, 2026):
        zf = zipfile.ZipFile(C.RAW / f"wpc_ero_{y}_d15.zip")
        stem = next(n for n in zf.namelist() if n.endswith(".shp"))[:-4]
        r = shapefile.Reader(shp=zf.open(stem + ".shp"), dbf=zf.open(stem + ".dbf"), shx=zf.open(stem + ".shx"))
        for sr in r.iterShapeRecords():
            rec = sr.record
            if rec["CYCLE"] != C.WPC_CYCLE or rec["CATEGORY"] != "CATEGORICAL" or int(rec["DAY"]) > 3:
                continue
            key = (int(rec["ISSUE"][:8]), int(rec["DAY"]))
            if key in P and rec["THRESHOLD"] in ("MDT", "HIGH"):
                polys[key].append(make_valid(shape(sr.shape.__geo_interface__)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    Wold = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    keys = sorted(kk for kk in P if kk in Wold)  # days with a WPC issuance in the existing grids
    log(f"(valid, lead) pairs in sample with WPC 08Z issuance: {len(keys)} (Days 1-3); with WPC Moderate+: {sum(1 for kk in keys if polys.get(kk))}")
    Wtrue, Wa, Wb, Wc = {}, {}, {}, {}
    nsmall = 0
    mism = 0
    for kk in keys:
        ga, gb, gc = (np.zeros((grid.NY, grid.NX), bool) for _ in range(3))
        Wtrue[kk] = 0.0
        if polys.get(kk):
            u = unary_union(polys[kk])
            ga = contains_xy(u, grid.LON2D, grid.LAT2D) & Lm
            up = make_valid(transform(fwd, u))
            Wtrue[kk] = float(area(intersection(up, domain)))
            for g_ in (up.geoms if hasattr(up, "geoms") else [up]):
                if area(g_) < np.median(A[Lm]):
                    nsmall += 1
            ia = area(intersection(cells, up)).astype(float)
            gb = (ia > 0) & Lm
            gc = (ia >= 0.5 * A) & Lm
        mism += int(((Wold[kk] >= 3) & Lm).sum() != ga.sum() or ((Wold[kk] >= 3) & Lm & ~ga).any())
        Wa[kk], Wb[kk], Wc[kk] = ga, gb, gc
    log(f"reproduction: WPC rule (a) vs the existing grids (cat >= MDT): {mism} (valid, lead) pairs differ")
    Ours = {kk: (P[kk] >= 0.40) & Lm for kk in keys}

    # ---- truths
    f = np.load(C.PROCESSED / "ffw_truth.npz"); F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    r_ = np.load(C.PROCESSED / "ufvs_reports.npz"); R = dict(zip(r_["dates"].tolist(), r_["obs"].astype(bool)))
    u_ = np.load(C.PROCESSED / "ufvs_v2_masked.npz"); U = dict(zip(u_["dates"].tolist(), u_["obs"].astype(bool)))
    TR = {"impact": lambda v: (F.get(v, np.zeros(Lm.shape, bool)) | R.get(v, np.zeros(Lm.shape, bool))) & Lm,
          "official": lambda v: U.get(v, np.zeros(Lm.shape, bool)) & Lm}
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    EV, VF = {}, {}
    for tn, fn in TR.items():
        for v in sorted({kk[0] for kk in keys}):
            pp = ndi.gaussian_filter(np.where(Lm, fn(v).astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
            EV[(tn, v)] = [near(e) for e in components(pp >= 0.40)]
            VF[(tn, v)] = (pp >= 0.40) & Lm
    km2 = lambda m: float(A[m].sum()) / 1e6
    G = group_of(grid.LAT2D, grid.LON2D)

    # ---- Part 1
    log("\n===== Part 1: resolution control (Moderate+, km^2 per day; pooled ratios = sum/sum) =====")
    for d in (1, 2, 3):
        kd = [kk for kk in keys if kk[1] == d]
        t = np.array([Wtrue[kk] for kk in kd]) / 1e6
        a_, b_, c_ = (np.array([km2(W[kk]) for kk in kd]) for W in (Wa, Wb, Wc))
        o = np.array([km2(Ours[kk]) for kk in kd])
        has = t > 0
        both_ = has & (o > 0)
        vanished = int((has & (a_ == 0)).sum())
        small = [km2(m) for kk in kd for m in [Ours[kk]] if m.any()]
        lab_sizes = []
        for kk in kd:
            lab, n = ndi.label(Ours[kk], structure=EIGHT)
            for j in range(1, n + 1):
                mm = lab == j
                lab_sizes.append((int(mm.sum()), km2(mm)))
        sm_area = sum(s for c_n, s in lab_sizes if c_n <= 2) / max(sum(s for _, s in lab_sizes), 1e-9)
        log(f"Day {d}: {len(kd)} days; WPC Moderate+ on {int(has.sum())}, ours on {int((o > 0).sum())}")
        log(f"   mean km^2/day: WPC true {t.mean():,.0f} | WPC (a) centre {a_.mean():,.0f} | (b) any {b_.mean():,.0f} | (c) >=50% {c_.mean():,.0f} | ours {o.mean():,.0f}")
        log(f"   rasterization factor WPC-x / WPC-true (pooled): (a) {a_.sum() / max(t.sum(), 1e-9):.2f}  (b) {b_.sum() / max(t.sum(), 1e-9):.2f}  (c) {c_.sum() / max(t.sum(), 1e-9):.2f}")
        log(f"   ours / WPC-true pooled {o.sum() / max(t.sum(), 1e-9):.2f}; ours / WPC-(a) {o.sum() / max(a_.sum(), 1e-9):.2f}, (b) {o.sum() / max(b_.sum(), 1e-9):.2f}, (c) {o.sum() / max(c_.sum(), 1e-9):.2f}")
        if both_.any():
            log(f"   median per-day ratio on days both have Moderate+ (n={int(both_.sum())}): ours/WPC-true {np.median(o[both_] / t[both_]):.2f}, "
                f"ours/WPC-(a) {np.median(o[both_] / np.maximum(a_[both_], 1e-9)):.2f} (days with WPC-(a) zero excluded from that median: {int((both_ & (a_ == 0)).sum())})")
        log(f"   WPC Moderate+ outlooks vanished under (a): {vanished} of {int(has.sum())}; our Moderate+ area in 1-2 cell patches: {sm_area:.1%} "
            f"({sum(1 for c_n, _ in lab_sizes if c_n <= 2)} of {len(lab_sizes)} patches)")
        fac = a_.sum() / max(t.sum(), 1e-9)
        log(f"   reading: rasterization {'NOT a material contributor' if 0.8 <= fac <= 1.25 else 'a material contributor'} (factor {fac:.2f}); "
            f"decomposition ours/WPC-true {o.sum() / max(t.sum(), 1e-9):.2f} = ours/WPC-(a) {o.sum() / max(a_.sum(), 1e-9):.2f} x {fac:.2f}")
    log(f"WPC polygon parts smaller than one median cell: {nsmall}")

    # ---- Part 2
    def metrics(M, kd):
        out = {}
        ar = np.array([km2(M[kk]) for kk in kd])
        out["area"] = (ar.mean(), np.median(ar), np.percentile(ar, 90), int((ar > 0).sum()))
        nreg, sizes = [], []
        for kk in kd:
            lab, n = ndi.label(M[kk], structure=EIGHT)
            if n:
                nreg.append(n)
                sizes += [km2(lab == j) for j in range(1, n + 1)]
        out["regions"] = (np.mean(nreg) if nreg else 0, np.median(sizes) if sizes else 0, np.percentile(sizes, 90) if sizes else 0)
        for tn in TR:
            det = nev = 0
            hit_a = tot_a = in_v = v_a = v_cov = 0.0
            for kk in kd:
                m = M[kk]
                for e in EV[(tn, kk[0])]:
                    nev += 1
                    det += bool((m & e).any())
                obs = TR[tn](kk[0])
                tot_a += A[m].sum(); hit_a += A[m & obs].sum()
                vf = VF[(tn, kk[0])]
                in_v += A[m & vf].sum(); v_a += A[vf].sum(); v_cov += A[m & vf].sum()
            out[tn] = dict(det=det, nev=nev, area_per_det=(tot_a / 1e6) / max(det, 1), frac=hit_a / max(tot_a, 1e-9),
                           in_v=in_v / max(tot_a, 1e-9), cov_v=v_cov / max(v_a, 1e-9))
        return out

    def show(name, mt):
        a = mt["area"]; rg = mt["regions"]
        s = (f"   {name:22s} area/day mean {a[0]:9,.0f} median {a[1]:8,.0f} p90 {a[2]:9,.0f} (days {a[3]:3d}); regions/day {rg[0]:.1f}, "
             f"size median {rg[1]:,.0f} p90 {rg[2]:,.0f} km^2")
        for tn in TR:
            q = mt[tn]
            s += (f"\n{'':26s}{tn:8s}: events detected {q['det']}/{q['nev']}; km^2 per detected event {q['area_per_det']:,.0f}; "
                  f"verified fraction of area {q['frac']:.3f}; area inside verified footprint {q['in_v']:.3f}; footprint covered {q['cov_v']:.3f}")
        log(s)

    log("\n===== Part 2: footprint diagnostics (Moderate+) =====")
    sl_rate = {}
    for d in (1, 2, 3):
        kd = [kk for kk in keys if kk[1] == d]
        log(f"\nDay {d} ({len(kd)} days)")
        mt_wa = metrics(Wa, kd)
        for nm, M in (("ours (C0 >= 40%)", Ours), ("WPC (a) centre", Wa), ("WPC (b) any [sens]", Wb), ("WPC (c) >=50% [sens]", Wc)):
            show(nm, metrics(M, kd) if nm != "WPC (a) centre" else mt_wa)
        log("   contraction of ours:")
        wa_mean = mt_wa["area"][0]
        first = None
        steps = [(f"C0 >= {t:.2f}", {kk: (P[kk] >= t) & Lm for kk in kd}) for t in (0.40, 0.45, 0.50, 0.55, 0.60, 0.70)]
        steps += [(f"erode {n} ring{'s' if n > 1 else ''}", {kk: ndi.binary_erosion(Ours[kk], structure=EIGHT, iterations=n) & Lm for kk in kd}) for n in (1, 2)]
        for nm, M in steps:
            mt = metrics(M, kd)
            log(f"      {nm:14s} area/day {mt['area'][0]:9,.0f}; detected impact {mt['impact']['det']}/{mt['impact']['nev']}, official "
                f"{mt['official']['det']}/{mt['official']['nev']}; impact fraction {mt['impact']['frac']:.3f}")
            if first is None and nm.startswith("C0") and mt["area"][0] <= wa_mean:
                first = (nm, mt)
        if first:
            log(f"   first probability step at or below WPC-(a) area ({wa_mean:,.0f}): {first[0]}: detected impact {first[1]['impact']['det']}/{first[1]['impact']['nev']} "
                f"vs WPC {mt_wa['impact']['det']}/{mt_wa['impact']['nev']}; official {first[1]['official']['det']}/{first[1]['official']['nev']} vs WPC "
                f"{mt_wa['official']['det']}/{mt_wa['official']['nev']}")
        else:
            log(f"   no probability step reaches WPC-(a) area ({wa_mean:,.0f})")
        # Part 3 inputs
        ring = {kk: Ours[kk] & ~ndi.binary_erosion(Ours[kk], structure=EIGHT) for kk in kd}
        slight = {kk: (P[kk] >= 0.15) & (P[kk] < 0.40) & Lm for kk in kd}
        log("\n   Part 3 (impact truth; area-weighted rates; official alongside):")
        for reg in (None, "NE", "SE", "MDWST", "PLAINS", "WEST"):
            msk = (G == reg) if reg else np.ones(Lm.shape, bool)
            def rate(M, tn):
                hit = sum(A[M[kk] & msk & TR[tn](kk[0])].sum() for kk in kd)
                tot = sum(A[M[kk] & msk].sum() for kk in kd)
                return hit / tot if tot else np.nan, tot / 1e6
            rr, ra = rate(ring, "impact"); wr, _ = rate(Wa, "impact"); sr_, _ = rate(slight, "impact")
            ir, _ = rate({kk: Ours[kk] & ~ring[kk] for kk in kd}, "impact")
            ro, _ = rate(ring, "official")
            if np.isnan(rr):
                log(f"      {reg or 'CONUS':6s} no Moderate+ periphery")
                continue
            reading = ("excess includes meaningful risk" if (not np.isnan(wr) and rr >= wr) else
                       "excess mainly low-confidence periphery" if rr <= sr_ else "mixed")
            log(f"      {reg or 'CONUS':6s} ring impact {rr:.3f} (area {ra:,.0f} km^2; official {ro:.3f}) | interior {ir:.3f} | WPC-(a) Moderate+ {wr:.3f} | "
                f"our Slight {sr_:.3f} -> {reading}")
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
