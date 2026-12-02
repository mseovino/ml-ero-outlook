"""Section 136 (descriptive): where the high-end signal is lost (VALIDATION.md 136).
    python -m scripts.s136_highend_trace SITE_MAP_DIR   -> output/s136_highend_trace.txt"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows as srows, to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s124_pp import L, catgrid, pp_backtest
from scripts.s133_d45 import shadow

OUTF = C.OUTPUT / "s136_highend_trace.txt"
K3 = np.ones((3, 3), bool)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def cls(fg, cal, fin):
    if fin >= 0.70:
        return "c kept"
    if max(fg, cal) >= 0.55:
        return "b removed"
    return "a absent"


def mx(a, m):
    return float(np.nanmax(np.where(m, np.nan_to_num(a), np.nan))) if a is not None and m.any() else float("nan")


def main(site):
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, W, REG = S.ml_grids(), S.wpc_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids(R, zc["p"], ML)
    AI, SV = aifs_grids([k for k in GC if k[1] <= 3]), sev_grids()
    PP = pp_backtest({k[0] for k in GC})
    vds = sorted(v for v in PP if v <= 20260930)
    cases = [v for v in vds if (PP[v] >= 4).any() or any(k in W and (catgrid(W[k]) >= 4).any() for k in ((v, 1), (v, 2), (v, 3)))]
    log("Section 136: high-end trace (descriptive). Event area = PP v5 MDT+ | WPC HIGH, dilated 2 cells. Values = max over the area.")
    log("class: a = never there (first guess and calibration < .55); b = there but capped / removed (>= .55, final < .70); c = HIGH kept (final >= .70)")
    tally = {d: {"a absent": 0, "b removed": 0, "c kept": 0} for d in (1, 2, 3)}
    log(f"\nBACKTEST: {len(cases)} cases (WPC HIGH at any of Days 1-3, or PP v5 HIGH)")
    log("valid    | PP max | WPC D3/D2/D1 | per lead: first guess / severity / calibration / final [class]")
    for v in cases:
        pp = PP[v]
        area = ndi.binary_dilation((pp >= 3) | np.any([(catgrid(W[(v, d)]) >= 4) if (v, d) in W else np.zeros_like(L) for d in (1, 2, 3)], 0), K3, iterations=2) & L
        if not area.any():
            continue
        wc = "/".join(str(int(catgrid(W[(v, d)])[area].max())) if (v, d) in W else "-" for d in (3, 2, 1))
        parts = []
        for d in (5, 4, 3, 2, 1):
            k = (v, d)
            if k not in GC:
                parts.append(f"D{d} -")
                continue
            fin = shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model)
            a, s, c, f = mx(ML[k], area), mx(SV.get(k), area), mx(GC[k], area), mx(fin, area)
            tag = ""
            if d <= 3:
                cl = cls(a, c, f)
                tally[d][cl] += 1
                tag = f" [{cl[0]}]"
            parts.append(f"D{d} {a:.2f}/{s:.2f}/{c:.2f}/{f:.2f}{tag}")
        log(f"{v} | {int(pp[area].max())} | {wc} | " + "  ".join(parts))
    log("\nClass counts (backtest cases):")
    for d in (3, 2, 1):
        log(f"  Day {d}: " + ", ".join(f"{k}: {n}" for k, n in tally[d].items()))
    # false-alarm side: non-case days with first guess >= .70 (Days 2-3) or calibration >= .70
    log("\nFalse-alarm side (backtest, non-case days): days where the first guess reached >= .70 at Days 2-3, and the PP v5 max within 2 cells")
    for d in (2, 3):
        hits = []
        for v in vds:
            if v in cases or (v, d) not in ML:
                continue
            m = (np.nan_to_num(ML[(v, d)]) >= 0.70) & L
            if m.any():
                hits.append(int(PP[v][ndi.binary_dilation(m, K3, iterations=2) & L].max()))
        a = np.array(hits)
        log(f"  Day {d}: {len(a)} days; PP v5 nearby: HIGH {int((a >= 4).sum())}, MDT {int((a == 3).sum())}, SLGT {int((a == 2).sum())}, "
            f"MRGL {int((a == 1).sum())}, none {int((a == 0).sum())}")
    # live
    site = Path(site)
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX).astype(float)
    pv = lambda f: None if f is None else (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]))
    runs = {f.stem: json.loads(f.read_text()) for f in sorted(site.glob("2026*.json"))}
    log("\nLIVE since 10/14 (published grids): valid days with WPC HIGH at any lead or PP v5 HIGH")
    log("valid    | PP max | WPC D3/D2/D1 | per lead: first guess before low-CAPE rule / first guess / impact pre-rules / impact final")
    valids = sorted({x["valid"] for r in runs.values() for x in r["days"].values()})
    for vs in valids:
        v = int(vs.replace("-", ""))
        ppf = C.PROCESSED / "pp_live" / f"{v}.npz"
        pp = np.load(ppf)["cat"] if ppf.exists() else None
        W3 = {}
        for d in (1, 2, 3):
            init = f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}"
            x = runs.get(init, {}).get("days", {}).get(str(d))
            if x and x.get("wpc", {}).get("08Z"):
                W3[d] = dec(x["wpc"]["08Z"]["grid"])
        if not ((pp is not None and (pp >= 4).any()) or any((w >= 4).any() for w in W3.values())):
            continue
        area = ((pp >= 3) if pp is not None else np.zeros_like(L)) | np.any([w >= 4 for w in W3.values()] or [np.zeros_like(L)], 0)
        area = ndi.binary_dilation(area, K3, iterations=2) & L
        wc = "/".join(str(int(W3[d][area].max())) if d in W3 else "-" for d in (3, 2, 1))
        parts = []
        for d in (5, 4, 3, 2, 1):
            init = f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}"
            x = runs.get(init, {}).get("days", {}).get(str(d))
            if not x:
                parts.append(f"D{d} -")
                continue
            f = x.get("fields", {})
            pre = pv(x.get("pre")) if isinstance(x.get("pre"), dict) else None
            vals = [mx(pre, area), mx(pv(x["fg"]), area), mx(pv(f.get("fg_imp_pre")), area), mx(pv(f.get("fg_imp")), area)]
            parts.append(f"D{d} " + "/".join("-" if np.isnan(u) else f"{u:.2f}" for u in vals))
        log(f"{v} | {'not built' if pp is None else int(pp[area].max())} | {wc} | " + "  ".join(parts))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
