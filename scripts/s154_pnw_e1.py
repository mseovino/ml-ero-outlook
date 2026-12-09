"""Section 154: Pacific NW AR check (VALIDATION.md 154, pre-registered). In western WA / OR (lon <= -120.5, lat >= 41.5),
cool season, Days 1-3: a first-guess cell >= .40 keeps MDT+ only if the 3x3 max of E1 (GEFS 5-member mean 24-h QPF
percentile vs its 2002-2019 model climate, s137) >= .97; else .39.
    python -m scripts.s154_pnw_e1   -> output/s154_pnw_e1.txt
"""
import base64
import datetime as dt
import json

import numpy as np
import requests
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s137_highsep import pct

OUTF = C.OUTPUT / "s154_pnw_e1.txt"
SITE = "https://mseovino.github.io/ml-ero-site/map/{}.json"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
REGION = S.LAND & (grid.LON2D <= -120.5) & (grid.LAT2D >= 41.5)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def e1(v, d, nbhd=True):
    init = dt.datetime.strptime(str(v), "%Y%m%d") - dt.timedelta(days=d - 1)
    f = C.PROCESSED / "sev5_inputs" / f"{init:%Y%m%d}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        k = f"{d}_g5_mean24_in"
        if k not in z.files:
            return None
        x = z[k].astype(float)
    p = pct(x, max(d, 2), "g5_mean24_in", v)
    p = np.where(np.isfinite(x), p, np.nan)
    return ndi.maximum_filter(np.nan_to_num(p, nan=-1), 3, mode="nearest") if nbhd else p


def gate(f, e, thr):
    if e is None:
        return f
    drop = REGION & (f >= 0.40) & (e >= 0) & (e < thr)
    return np.where(drop, 0.39, f)


def part_a():
    from scripts.s115_overlay import office_counts, rows as srows, to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import pp_backtest
    from scripts.s133_d45 import shadow
    from scripts.s148_office_factor import candidate_c
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML = {k: v for k, v in S.ml_grids().items() if k[1] <= 3}
    REG, CWA = S.regions(), S.offices()
    R = srows(ML, dates, T, REG)
    OC, cw = office_counts(dates, T, CWA)
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    west_off = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > 0.5 if ((cwf == i) & land).any() else False
                         for i in range(len(ids))])
    GC = to_grids(R, candidate_c(R, OC, cw, "MIN30", west_off), ML)
    keys = sorted(k for k in GC if 20251001 <= k[0] <= 20260531)
    PP = pp_backtest({k[0] for k in keys})
    AI, SV = aifs_grids(keys), sev_grids()
    return {("A",) + k: (np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=0.0), np.asarray(PP[k[0]]))
            for k in keys if k[0] in PP}


def part_b():
    from scripts.pp_live import build
    v0, v1 = dt.date(2026, 10, 14), dt.date(2026, 11, 11)
    valids = [v0 + dt.timedelta(days=k) for k in range((v1 - v0).days + 1)]
    PP = build(valids)
    out = {}
    for i0 in [dt.date(2026, 10, 14) + dt.timedelta(days=k) for k in range(27)]:   # inits 10/14..11/09
        r = requests.get(SITE.format(f"{i0:%Y%m%d}"), timeout=120)
        if r.status_code != 200:
            continue
        days = r.json()["days"]
        for d in (1, 2, 3):
            v = i0 + dt.timedelta(days=d - 1)
            p = PP.get(v)
            fl = days.get(str(d), {}).get("fields", {}).get("fg_imp")
            if v < v0 or v > v1 or p is None or str(p.get("status")) != "final" or fl is None:
                continue
            e = np.frombuffer(base64.b64decode(fl["grid"]), np.uint8).reshape(grid.NY, grid.NX).astype(float)
            out[("B", int(f"{v:%Y%m%d}"), d)] = (np.where(e == 255, 0.0, e * 0.01), np.asarray(p["cat"]))
    return out


def row(f, pp):
    fm, om = (f >= 0.40) & REGION, (pp >= 3) & REGION
    return np.array([(fm & om).sum(), fm.sum(), om.sum(), (fm & (pp < 2)).sum(), int(((pp >= 4) & REGION).any())], float)


def main():
    from scripts.s124_pp import HIGH_SEV, MRGL_HALO, WEST_FULL
    assert HIGH_SEV == 0.15 and MRGL_HALO == (3.0, 0.05) and WEST_FULL   # PP v5.2
    log(f"Section 154: Pacific NW AR check vs PP v5.2; region {int(REGION.sum())} land cells")
    D = {**part_a(), **part_b()}
    D = {k: v for k, v in D.items() if (k[1] // 100) % 100 in COOL}
    E = {k: (e1(k[1], k[2]), e1(k[1], k[2], nbhd=False)) for k in D}
    arms = {"B0": lambda f, e, ec: f, "G": lambda f, e, ec: gate(f, e, 0.97),
            "G_.95 (rep)": lambda f, e, ec: gate(f, e, 0.95), "G_.99 (rep)": lambda f, e, ec: gate(f, e, 0.99),
            "G_cell (rep)": lambda f, e, ec: gate(f, ec, 0.97)}
    A = {nm: {k: row(fn(f, *E[k]), pp) for k, (f, pp) in D.items()} for nm, fn in arms.items()}
    log(f"  grids: part A {sum(k[0] == 'A' for k in D)}, part B {sum(k[0] == 'B' for k in D)}; "
        f"with GEFS E1 {sum(E[k][0] is not None for k in D)}")
    csi = lambda s: s[0] / max(s[1] + s[2] - s[0], 1)
    K = sorted(D)
    for sn, ks in {"Days 1-3 pooled": K, **{f"Day {d}": [k for k in K if k[2] == d] for d in (1, 2, 3)},
                   "part A": [k for k in K if k[0] == "A"], "part B": [k for k in K if k[0] == "B"]}.items():
        log(f"\n=== {sn} ({len(ks)} grids), region MDT+ ===")
        for nm in arms:
            s = np.sum([A[nm][k] for k in ks], 0) if ks else np.zeros(5)
            log(f"  {nm:13s} CSI {csi(s):.3f} | MDT+ cells {int(s[1])} hits {int(s[0])} PP MDT+ {int(s[2])} false(<SLGT) {int(s[3])}")
    sB, sG = np.sum([A["B0"][k] for k in K], 0), np.sum([A["G"][k] for k in K], 0)
    r1 = sG[3] <= 0.7 * sB[3]
    r2 = sG[0] >= 0.85 * sB[0]
    r3 = csi(sG) >= csi(sB)
    days = sorted({k[1] for k in K})
    idx = {v: [i for i, k in enumerate(K) if k[1] == v] for v in days}
    X, Y = np.array([A["G"][k] for k in K]), np.array([A["B0"][k] for k in K])
    r4 = True
    for seed in (154, 2):
        rng = np.random.default_rng(seed)
        bs = [csi(X[s].sum(0)) - csi(Y[s].sum(0)) for s in
              (np.concatenate([idx[days[i]] for i in rng.integers(0, len(days), len(days))]) for _ in range(1000))]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        r4 &= lo >= -0.01
        log(f"  bootstrap seed {seed}: G - B0 {csi(sG) - csi(sB):+.3f}, 95% {lo:+.3f}..{hi:+.3f}")
    hi_days = [k for k in K if A["B0"][k][4] and A["B0"][k][0] > 0]
    r5 = all(A["G"][k][0] > 0 for k in hi_days)
    log("\n=== region MDT+ grids (B0) ===")
    for k in K:
        if A["B0"][k][1] > 0:
            e = E[k][0]
            f, pp = D[k]
            m = REGION & (f >= 0.40)
            log(f"  {k}: MDT+ {int(A['B0'][k][1])} hits {int(A['B0'][k][0])} false {int(A['B0'][k][3])} | E1 max "
                f"{'n/a' if e is None else f'{np.max(e[m]):.3f}'} | PP max in region {int(pp[REGION].max())} | G keeps {int(A['G'][k][1])}")
    log(f"\n=== Pre-registered rule ===\n  (1) false MDT {int(sB[3])} -> {int(sG[3])} (>= 30% cut) {'pass' if r1 else 'FAIL'}; "
        f"(2) hits {int(sB[0])} -> {int(sG[0])} (>= 85% kept) {'pass' if r2 else 'FAIL'}; (3) CSI {csi(sB):.3f} -> {csi(sG):.3f} "
        f"{'pass' if r3 else 'FAIL'}; (4) bootstrap {'pass' if r4 else 'FAIL'}; (5) HIGH days keep a hit ({len(hi_days)}) {'pass' if r5 else 'FAIL'}")
    log(f"=> {'PASS: narrow live rule after forecaster OK' if all((r1, r2, r3, r4, r5)) else 'FAIL: recorded; next candidate ERA5 PW / IMFC percentiles'}")
    # descriptive, v5-ext 2021-09..2025-06 (v5 build), Day 2 E1 on region cells
    ze = np.load(C.PROCESSED / "pp_v5ext.npz")
    a, b = [], []
    for v, c in zip(ze["dates"], ze["cat"]):
        v = int(v)
        if not (20210901 <= v <= 20250630) or (v // 100) % 100 not in COOL:
            continue
        e = e1(v, 2, nbhd=False)
        if e is None:
            continue
        a += list(e[REGION & (c >= 3)]); b += list(e[REGION & (c < 2)])
    a, b = np.array(a), np.array(b)
    log(f"\nDescriptive (v5-ext cool 2021-09..2025-06, Day 2 cell E1): PP MDT+ cells n={len(a)} median {np.nanmedian(a):.3f}, "
        f">= .97 {np.nanmean(a >= .97):.0%}; PP < SLGT cells n={len(b)} median {np.nanmedian(b):.3f}, >= .97 {np.nanmean(b >= .97):.1%}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
