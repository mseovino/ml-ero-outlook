"""Section 117 out of sample: the U2 and Q1 replays (scripts/s117_replay.py, inits 10/14-11/09) -> first guess and
impact-scale shadow (U2: the deployed impact_overlay.json; Q1: impact_overlay_q1.json), against WPC 08Z and the 115k.1
impact truth. High-end classes as 116 (valid 10/18-11/09, so every lead comes from a replayed init).
    python -m scripts.s117_oos REP_U2 REP_Q1 SITE_DIR   -> output/s117_oos.txt
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts import s114_scorecard as S

OUTF = C.OUTPUT / "s117_oos.txt"
L = grid.land_mask()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def products(rep, model_path, inp):
    from scripts import impact_overlay as IO
    from scripts.live_impact_overlay import write
    saved = IO.MODEL
    IO.MODEL = Path(model_path)
    FG, SH = {}, {}
    try:
        for od in sorted(Path(rep).iterdir()):
            s = od.name
            if not (od / "day1_modelb20.npz").exists() or f"{s}_d30" not in inp.files:
                continue
            aifs = {d: inp[f"{s}_{d}_aifs_in"] for d in (1, 2, 3) if f"{s}_{d}_aifs_in" in inp.files}
            write(s, od, inp[f"{s}_d30"], aifs, "s117 replay")
            d0 = dt.date(int(s[:4]), int(s[4:6]), int(s[6:]))
            for d in range(1, 6):
                f1, f2 = od / f"day{d}_modelb20.npz", od / f"day{d}_impactov.npz"
                if f1.exists() and f2.exists():
                    v = int(f"{d0 + dt.timedelta(days=d - 1):%Y%m%d}")
                    FG[(v, d)] = np.load(f1)["prob"].astype(float)
                    SH[(v, d)] = np.load(f2)["prob"].astype(float)
    finally:
        IO.MODEL = saved
    return FG, SH


def busts(G, W, yo, REG, lv):
    regs = [r for r in np.unique(REG) if r]
    nmin, fmax = {2: (5, 0.05), 3: (3, 0.15)}[lv]
    mo = wo = 0
    for (v, d), g in G.items():
        if d > 3 or (v, d) not in W:
            continue
        y = yo(v)
        if y is None:
            continue
        c = S.cat_of(np.nan_to_num(g, nan=0)); c[~np.isfinite(g)] = 0
        for r in regs:
            rm = (REG == r) & np.isfinite(g)
            bm = (rm & (c >= lv)).sum() >= nmin and y[rm & (c >= lv)].mean() < fmax
            bw = (rm & (W[(v, d)] >= lv)).sum() >= nmin and y[rm & (W[(v, d)] >= lv)].mean() < fmax
            mo += bm and not bw; wo += bw and not bm
    return mo, wo


def main():
    from scripts.s115l_truth import truth as truth_oos
    from scripts.s116_highend import events, lead, sig_truth
    rep_u2, rep_q1, site = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    inp = np.load(C.PROCESSED / "shadow_hindcast_inputs.npz")
    REG = S.regions()
    A14 = np.load(C.PROCESSED / "atlas14_100yr.npz")["ari100_24h"]
    SIG = sig_truth()
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    WO = {}
    for s in sorted(r["init"] for r in json.loads((site / "inits.json").read_text())["runs"]):
        rec = json.loads((site / f"{s}.json").read_text())
        for dd_, dd in rec["days"].items():
            w = dd.get("wpc", {}).get("08Z")
            if w:
                v = int(f"{dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=int(dd_) - 1):%Y%m%d}")
                WO[(v, int(dd_))] = dec(w["grid"]).astype(np.uint8)

    def yo(v):
        y, tag = truth_oos(dt.date(v // 10000, v // 100 % 100, v % 100))
        return y if (y is not None and tag.startswith("final")) else None
    P = {}
    P["U2"] = products(rep_u2, C.MODELS / "impact_overlay.json", inp)
    P["Q1"] = products(rep_q1, C.MODELS / "impact_overlay_q1.json", inp)
    od = [int(f"{dt.date(2026, 10, 18) + dt.timedelta(days=k):%Y%m%d}") for k in range(23)]
    log(f"Section 117 out of sample, {dt.datetime.now():%Y-%m-%d %H:%M}: valid 10/18-11/09; grids U2 {len(P['U2'][0])}, Q1 {len(P['Q1'][0])}")
    for nm, (FG, SH) in P.items():
        ev = pd.DataFrame(events(yo, od, {"shadow": SH, "fg": FG, "WPC": WO}, REG, "oos", A14, SIG))
        for cls, sel in (("all", np.ones(len(ev), bool)), ("high-end H2|H3", ((ev.sig >= 1) | (ev.ext >= 1)).to_numpy())):
            x = ev[sel]
            a, f, b = lead(x, "shadow", "s"), lead(x, "fg", "s"), lead(x, "WPC", "s")
            am = lead(x, "shadow", "m")
            log(f"  {nm} {cls} ({len(x)} events): SLGT lead shadow {a.mean():.2f} / first guess {f.mean():.2f} / WPC {b.mean():.2f}; "
                f"shadow earlier {np.mean(a > b):.0%} later {np.mean(a < b):.0%}; shadow-only misses {int(((a == 0) & (b > 0)).sum())}; "
                f"shadow MDT lead {am.mean():.2f}")
        log(f"  {nm} busts Days 1-3 ML-only/WPC-only: shadow SLGT+ {busts(SH, WO, yo, REG, 2)}, MDT+ {busts(SH, WO, yo, REG, 3)}; "
            f"first guess SLGT+ {busts(FG, WO, yo, REG, 2)}")
    # the Southwest AR, valid 11/01 (WEST other): leads by product
    y, _ = truth_oos(dt.date(2026, 11, 1))
    ev = y & (REG == "WEST other")
    for nm, (FG, SH) in P.items():
        row = []
        for d in (5, 4, 3, 2, 1):
            k = (20261101, d)
            if k in FG:
                row.append(f"D{d} fg {np.mean(FG[k][ev] >= .15):.0%} shadow {np.mean(SH[k][ev] >= .15):.0%}")
        log(f"  11/01 Southwest SLGT+ coverage of impacts, {nm}: " + "; ".join(row))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
