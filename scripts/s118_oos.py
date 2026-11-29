"""Section 118 out of sample: rerun the first-guess chain (scripts/live_modelb.run) on the U2 replays (s117_replay,
inits 10/14-11/09) with the Days 4-5 G cap as deployed and with the R50 / R75 exemptions, then score Days 4-5 against
WPC 08Z with the 115k.1 impact truth: high-end SLGT detection / lead (116 classes) and SLGT+ busts.
    python -m scripts.s118_oos REP_U2 SITE_DIR   -> output/s118_oos.txt
"""
import base64
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts import s114_scorecard as S

OUTF = C.OUTPUT / "s118_oos.txt"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    from scripts import live_modelb
    from scripts.s115l_truth import truth as truth_oos
    from scripts.s116_highend import events, lead, sig_truth
    rep, site = Path(sys.argv[1]), Path(sys.argv[2])
    feats = np.load(C.PROCESSED / "s116_feats.npz")
    orig = live_modelb.doctrine45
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
                WO[(int(f"{dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=int(dd_) - 1):%Y%m%d}"), int(dd_))] = dec(w["grid"]).astype(np.uint8)

    def yo(v):
        y, tag = truth_oos(dt.date(v // 10000, v // 100 % 100, v % 100))
        return y if (y is not None and tag.startswith("final")) else None
    P = {}
    for name, r in (("current", None), ("R50", 0.50), ("R75", 0.75)):
        def patched(init, day, pa, e2=False, keep=None, r=r):
            kp = []
            out, info = orig(init, day, pa, e2, kp)
            if r is None or len(kp) < 2:
                return out, info
            pre, m = kp[0], kp[1]
            g = feats[f"{init:%Y%m%d}_{day}_rel"] if f"{init:%Y%m%d}_{day}_rel" in feats.files else None
            ex = (np.nan_to_num(g, nan=0.0) >= r) if g is not None else np.zeros(m.shape, bool)
            if keep is not None:
                keep.extend([pre, m & ~ex])
            return np.where(m & ~ex, 0.14, pre).astype(np.float32), f"{info}; R{int(r * 100)} exempted {int((m & ex).sum())}"
        live_modelb.doctrine45 = patched
        G = {}
        for od in sorted(rep.iterdir()):
            s = od.name
            init = dt.datetime.strptime(s, "%Y%m%d")
            tmp = rep.parent / "_s118_tmp" / s
            if tmp.exists():
                shutil.rmtree(tmp)
            shutil.copytree(od, tmp)
            live_modelb.run(init, tmp, v12_dir=tmp, base="v20", v20_dir=tmp)
            for d in (4, 5):
                f = tmp / f"day{d}_modelb20.npz"
                if f.exists():
                    G[(int(f"{init.date() + dt.timedelta(days=d - 1):%Y%m%d}"), d)] = np.load(f)["prob"].astype(float)
            shutil.rmtree(tmp)
        P[name] = G
    live_modelb.doctrine45 = orig
    od = [int(f"{dt.date(2026, 10, 18) + dt.timedelta(days=k):%Y%m%d}") for k in range(26)]
    log(f"Section 118 out of sample, {dt.datetime.now():%Y-%m-%d %H:%M}: valid 10/18-11/12, Days 4-5 only")
    regs = [r for r in np.unique(REG) if r]
    for name, G in P.items():
        ev = pd.DataFrame(events(yo, od, {"fg": G, "WPC": WO}, REG, "oos", A14, SIG))
        hi = ev[(ev.sig >= 1) | (ev.ext >= 1)]
        det = {d: int((hi[f"fg_s{d}"] >= 0.25).sum()) for d in (4, 5)}
        wdet = {d: int((hi[f"WPC_s{d}"] >= 0.25).sum()) for d in (4, 5)}
        mo = wo = 0
        for (v, d), g in G.items():
            if (v, d) not in WO:
                continue
            y = yo(v)
            if y is None:
                continue
            c = S.cat_of(np.nan_to_num(g, nan=0))
            for r in regs:
                rm = REG == r
                bm = (rm & (c >= 2)).sum() >= 5 and y[rm & (c >= 2)].mean() < 0.05
                bw = (rm & (WO[(v, d)] >= 2)).sum() >= 5 and y[rm & (WO[(v, d)] >= 2)].mean() < 0.05
                mo += bm and not bw; wo += bw and not bm
        log(f"  {name:7s}: high-end events {len(hi)}; detected Day 4 {det[4]} / Day 5 {det[5]} (WPC {wdet[4]} / {wdet[5]}); "
            f"Days 4-5 SLGT+ busts ML-only/WPC-only {mo}/{wo}")
    y, _ = truth_oos(dt.date(2026, 11, 1))
    e = y & (REG == "WEST other")
    for name, G in P.items():
        log(f"  11/01 Southwest {name}: " + "; ".join(f"D{d} SLGT+ {np.mean(G[(20261101, d)][e] >= .15):.0%} max {np.nanmax(G[(20261101, d)][e]):.2f}"
                                                    for d in (5, 4) if (20261101, d) in G))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
