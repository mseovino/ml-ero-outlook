"""Section 153: RRFS support check for Day 1 MDT (VALIDATION.md 153, pre-registered).
A Day 1 impact first-guess cell >= .40 keeps MDT+ only if the 00Z RRFS Day 1 cell-max APCP >= .8 x FFG6; else .39.
Part A: deployed chain rebuilt, valid 2026-08-14..09-30, PP v5.2 from pp_backtest.
Part B: published Day 1 fg_imp (site map/<init>.json), valid 2026-10-14..12-03, PP v5.2 from scripts.pp_live.build.
    python -m scripts.s153_rrfs_gate   -> output/s153_rrfs_gate.txt
"""
import base64
import datetime as dt
import json

import numpy as np
import requests
from scipy import ndimage as ndi

from ero import config as C, ffg, grid
from scripts import s114_scorecard as S

OUTF = C.OUTPUT / "s153_rrfs_gate.txt"
SITE = "https://mseovino.github.io/ml-ero-site/map/{}.json"
A0, A1, B0_, B1 = 20260814, 20260930, dt.date(2026, 10, 14), dt.date(2026, 12, 3)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def rrfs_ffg(v):
    """(RRFS Day 1 cell max, FFG6) for valid YYYYMMDD (00Z init = valid date), or None."""
    f = C.PROCESSED / "rrfs" / f"rrfs_{v}00.npz"
    d = dt.date(v // 10000, v // 100 % 100, v % 100)
    g = ffg.load(d)
    if not f.exists() or g is None:
        return None
    with np.load(f) as z:
        return z["d1_max"].astype(float), g["ffg6"].astype(float)


def gate(p, rm, f6, thr=0.8, nbhd=False):
    r = ndi.maximum_filter(np.nan_to_num(rm, nan=-1), 3, mode="nearest") if nbhd else rm
    ok = np.isfinite(rm) & np.isfinite(f6) & (f6 > 0)
    drop = (p >= 0.40) & ok & (r < thr * f6)
    return np.where(drop, 0.39, p)


def part_a():
    from scripts.s115_overlay import office_counts, rows as srows, to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import pp_backtest
    from scripts.s133_d45 import shadow
    from scripts.s148_office_factor import candidate_c
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML = {k: v for k, v in S.ml_grids().items() if k[1] == 1}
    REG, CWA = S.regions(), S.offices()
    R = srows(ML, dates, T, REG)
    OC, cw = office_counts(dates, T, CWA)
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    cwf, lonf, land = cw.ravel(), grid.LON2D.ravel(), S.LAND.ravel()
    west_off = np.array([np.mean(lonf[(cwf == i) & land] <= -104) > 0.5 if ((cwf == i) & land).any() else False
                         for i in range(len(ids))])
    GC = to_grids(R, candidate_c(R, OC, cw, "MIN30", west_off), ML)
    keys = sorted(k for k in GC if A0 <= k[0] <= A1)
    PP = pp_backtest({k[0] for k in keys})
    AI, SV = aifs_grids(keys), sev_grids()
    out = {}
    for k in keys:
        if k[0] in PP:
            out[k[0]] = (np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), 1, model), nan=0.0), np.asarray(PP[k[0]]))
    return out


def part_b():
    from scripts.pp_live import build
    valids = [B0_ + dt.timedelta(days=k) for k in range((B1 - B0_).days + 1)]
    PP = build(valids)
    out = {}
    for v in valids:
        key = int(f"{v:%Y%m%d}")
        d = PP.get(key, PP.get(v))
        if d is None or str(d.get("status")) != "final":
            log(f"  part B {key}: PP {'missing' if d is None else d.get('status')}, dropped")
            continue
        r = requests.get(SITE.format(key), timeout=120)
        if r.status_code != 200:
            log(f"  part B {key}: no site run, dropped")
            continue
        fl = r.json()["days"]["1"]["fields"].get("fg_imp")
        if fl is None:
            log(f"  part B {key}: no fg_imp, dropped")
            continue
        e = np.frombuffer(base64.b64decode(fl["grid"]), np.uint8).reshape(grid.NY, grid.NX).astype(float)
        out[key] = (np.where(e == 255, 0.0, e * 0.01), np.asarray(d["cat"]))
    return out


def row(f, pp, L):
    fm, om = (f >= 0.40) & L, (pp >= 3) & L
    return np.array([(fm & om).sum(), fm.sum(), om.sum(), (fm & (pp < 2)).sum()], float)


def main():
    from scripts.s124_pp import HIGH_SEV, MRGL_HALO, WEST_FULL, L
    assert HIGH_SEV == 0.15 and MRGL_HALO == (3.0, 0.05) and WEST_FULL   # PP v5.2
    log("Section 153: RRFS support check for Day 1 MDT vs PP v5.2")
    D = {"A": part_a(), "B": part_b()}
    arms = {"B0": lambda p, r, f: p, "G": lambda p, r, f: gate(p, r, f),
            "G_nbhd3x3 (rep)": lambda p, r, f: gate(p, r, f, nbhd=True),
            "G_.6 (rep)": lambda p, r, f: gate(p, r, f, 0.6), "G_1.0 (rep)": lambda p, r, f: gate(p, r, f, 1.0)}
    A = {nm: {} for nm in arms}
    for part, G in D.items():
        n0 = len(G)
        for v, (f, pp) in sorted(G.items()):
            rf = rrfs_ffg(v)
            if rf is None:
                continue
            for nm, fn in arms.items():
                A[nm][(part, v)] = row(fn(f, *rf), pp, L)
        log(f"  part {part}: {n0} days with forecast + PP, {sum(1 for k in A['B0'] if k[0] == part)} with RRFS + FFG")
    csi = lambda s: s[0] / max(s[1] + s[2] - s[0], 1)
    K = sorted(A["B0"])
    subsets = {"pooled": K, "A (Aug 14-Sep 30)": [k for k in K if k[0] == "A"], "B (Oct 14-Dec 3)": [k for k in K if k[0] == "B"],
               "Nov-Dec": [k for k in K if k[1] >= 20261101]}
    tab = {}
    for sn, ks in subsets.items():
        log(f"\n=== {sn} ({len(ks)} days) Day 1 MDT+ ===")
        for nm in arms:
            s = np.sum([A[nm][k] for k in ks], 0) if ks else np.zeros(4)
            tab[(sn, nm)] = s
            hd = sum(1 for k in ks if A[nm][k][0] > 0)
            log(f"  {nm:16s} CSI {csi(s):.3f} | MDT+ cells {int(s[1])} hits {int(s[0])} PP MDT+ {int(s[2])} false(<SLGT) {int(s[3])} | hit days {hd}")
    c = lambda sn, nm: csi(tab[(sn, nm)])
    r1 = c("pooled", "G") - c("pooled", "B0") >= 0.01
    r2 = all(c(sn, "G") >= c(sn, "B0") for sn in ("A (Aug 14-Sep 30)", "B (Oct 14-Dec 3)"))
    days = sorted({k[1] for k in K})
    idx = {v: [i for i, k in enumerate(K) if k[1] == v] for v in days}
    X = np.array([A["G"][k] for k in K])
    Y = np.array([A["B0"][k] for k in K])
    r3 = True
    log("")
    for seed in (153, 2):
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(1000):
            sel = np.concatenate([idx[days[i]] for i in rng.integers(0, len(days), len(days))])
            bs.append(csi(X[sel].sum(0)) - csi(Y[sel].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        r3 &= lo >= -0.01
        log(f"  bootstrap seed {seed}: G - B0 {csi(X.sum(0)) - csi(Y.sum(0)):+.3f}, 95% {lo:+.3f}..{hi:+.3f}")
    hd = lambda nm: sum(1 for k in K if A[nm][k][0] > 0)
    r4 = tab[("pooled", "G")][0] >= 0.8 * tab[("pooled", "B0")][0] and hd("G") >= 0.9 * hd("B0")
    log(f"\n=== Pre-registered rule ===\n  (1) pooled G - B0 {c('pooled', 'G') - c('pooled', 'B0'):+.3f} (>= +.010) {'pass' if r1 else 'FAIL'}; "
        f"(2) each part G >= B0 {'pass' if r2 else 'FAIL'}; (3) bootstrap {'pass' if r3 else 'FAIL'}; "
        f"(4) hits kept {int(tab[('pooled', 'G')][0])}/{int(tab[('pooled', 'B0')][0])}, hit days {hd('G')}/{hd('B0')} {'pass' if r4 else 'FAIL'}")
    log(f"=> {'PASS: live Day 1 rule after forecaster OK' if all((r1, r2, r3, r4)) else 'FAIL: recorded; RRFS stays display-only'}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
