"""Section 146 (descriptive): lead-to-lead consistency, drop-and-return counts (VALIDATION.md 146).
    python -m scripts.s146_consistency [LIVE_DIR]   -> output/s146_consistency.txt
LIVE_DIR (optional) = folder of output/live/<init>/dayN_impactov.npz copies (results branch) for the live listing.
"""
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
from scripts.s124_pp import L, pp_backtest
from scripts.s133_d45 import shadow

OUTF = C.OUTPUT / "s146_consistency.txt"
LEVELS = (("SLGT+", 0.15, 2), ("MDT+", 0.40, 3))
NEAR = 2
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def grow(m, n=NEAR):
    return ndi.binary_dilation(m, np.ones((3, 3)), iterations=n) & L if m.any() else m


def analyse(F, PP, tag):
    """F: {valid: {lead: final grid}}. Logs drop-and-return and keep rates."""
    res = {}
    for name, thr, t in LEVELS:
        log(f"\n  --- {tag} {name} ---")
        for d in (4, 3, 2):
            pairs, drops, days = 0, 0, []
            for v, g in sorted(F.items()):
                if not all(x in g for x in (d - 1, d, d + 1)):
                    continue
                a, c = (np.nan_to_num(g[d + 1]) >= thr) & L, (np.nan_to_num(g[d - 1]) >= thr) & L
                ov = grow(a) & grow(c)
                if not ov.any():
                    continue
                pairs += 1
                mid = (np.nan_to_num(g[d]) >= thr) & L
                if not (mid & grow(ov)).any():
                    drops += 1
                    near = grow(ov, 4)
                    pv = int(PP[v][near].max()) if PP is not None and v in PP else -1
                    days.append((v, int(a.sum()), int(round(np.nan_to_num(g[d])[grow(ov)].max() * 100)), int(c.sum()), pv))
            res[(name, d)] = (pairs, drops)
            log(f"  middle lead {d}: outer pairs {pairs}, drop-and-return {drops} ({drops / max(pairs, 1):.0%})")
            if name == "MDT+":
                for x in days:
                    log(f"      valid {x[0]}: lead {d + 1} cells {x[1]}, lead {d} max near the area {x[2]}%, lead {d - 1} cells {x[3]}, "
                        f"PP v5 max near {'n/a' if x[4] < 0 else ['none', 'MRGL', 'SLGT', 'MDT', 'HIGH'][x[4]]}")
        for d in (4, 3, 2, 1):
            n, keep = 0, 0
            for v, g in F.items():
                if d in g and d + 1 in g:
                    a = (np.nan_to_num(g[d + 1]) >= thr) & L
                    if a.any():
                        n += 1
                        keep += bool(((np.nan_to_num(g[d]) >= thr) & grow(a)).any())
            log(f"  keep rate lead {d + 1} -> {d}: {keep}/{n} ({keep / max(n, 1):.0%})")
    return res


def main(live=None):
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, REG = S.ml_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    assert (zc["v"] == R["v"]).all() and (zc["cell"] == R["cell"]).all()
    GC = to_grids(R, zc["p"], ML)
    AI, SV = aifs_grids([k for k in GC if k[1] <= 3]), sev_grids()
    PP = pp_backtest({k[0] for k in GC if k[0] <= 20260930})
    F = {}
    for k in GC:
        v, d = k
        if v > 20260930 or v < 20250702:
            continue
        F.setdefault(v, {})[d] = shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model)
    log("Section 146: lead-to-lead consistency (descriptive). Backtest 2025-07-02..2026-09-30, deployed chain on the "
        f"leave-one-month-out calibration; {len(F)} valid dates; 'near' = within {NEAR} cells (~100 km).")
    res = analyse(F, PP, "backtest")
    p3, d3 = res[("MDT+", 3)]
    r = {d: res[("MDT+", d)][1] / max(res[("MDT+", d)][0], 1) for d in (2, 3, 4)}
    go = d3 >= 3 and r[3] > r[2] and r[3] > r[4]
    log(f"\n  DECISION (pre-registered): MDT+ drop-and-return at lead 3 on {d3} dates (rate {r[3]:.0%}; lead 2 {r[2]:.0%}, "
        f"lead 4 {r[4]:.0%}) -> {'Part 2 GOES AHEAD' if go else 'no Part 2 (Day 3 dip uncommon / not worse than other leads)'}")
    if live:
        Fl = {}
        for f in sorted(Path(live).glob("*/day*_impactov.npz")):
            init, d = f.parent.name, int(f.name[3])
            if init < "20261202":
                continue
            v = int((dt.datetime.strptime(init, "%Y%m%d") + dt.timedelta(days=d - 1)).strftime("%Y%m%d"))
            Fl.setdefault(v, {})[d] = np.load(f)["prob"].astype(float)
        log(f"\n=== Live runs from init 20261202 (deployed Days 2-3 MDT rules): {len(Fl)} valid dates ===")
        analyse(Fl, None, "live")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
