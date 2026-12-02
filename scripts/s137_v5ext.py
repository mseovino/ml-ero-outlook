"""Section 137 step 1: PP v5 extended back to 2021-09 ("v5-ext") and its check against the locked v5 (VALIDATION.md 137).
v5-ext = the v5 definition with IEM flash-flood LSRs (rain-driven, within 40 km) in place of the UFVS LSRFLASH layer,
which starts 2025-07. Same majority-of-duration warning timing, damage tags, IEM report evidence and pp_v5 rules.
    python -m scripts.s137_v5ext   -> data/processed/pp_v5ext.npz (dates, cat) + output/s137_v5ext.txt
"""
import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts import s124_pp as Q

TIMING_EXT = C.PROCESSED / "ffw_timing_lost_ext.npz"
OUT = C.PROCESSED / "pp_v5ext.npz"
D0, D1 = 20210901, 20260930
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    L = Q.L
    if not TIMING_EXT.exists():
        Q.build_timing(D0, D1, out=TIMING_EXT)
    zt = np.load(TIMING_EXT)
    LO = {int(v): a.astype(bool) for v, a in zip(zt["dates"], zt["lost"])}
    F = np.load(C.PROCESSED / "ffw_truth.npz")
    fi = {int(v): i for i, v in enumerate(F["dates"])}
    TG, RP = Q.tags(), Q.reports()
    df = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    fl = df[df.cause == "flash_rain"]
    flash = {int(d): grid.points_within(g.lat.values.astype(float), g.lon.values.astype(float)) for d, g in fl.groupby("eroday")}
    z0 = np.zeros_like(L)
    dates, cats = [], []
    for v in sorted(fi):
        if not (D0 <= v <= D1) or v not in TG:
            continue
        lost = LO.get(v, z0)
        ffw = F["obs"][fi[v]].astype(bool) & ~lost
        rep, s2 = RP.get(v, (z0, z0))
        strict = (ffw | flash.get(v, z0)) & L
        con, cat = TG[v]
        _, c = Q.pp_v5((strict | rep) & L, strict, con & ~lost & L, cat & ~lost & L, rep & L, s2 & L)
        dates.append(v)
        cats.append(c.astype(np.uint8))
    np.savez_compressed(OUT, dates=np.array(dates), cat=np.array(cats))
    log(f"v5-ext: {len(dates)} days {dates[0]}..{dates[-1]}")
    # ---- check vs the locked v5 on the overlap
    PPV = Q.pp_backtest([v for v in dates if 20250702 <= v <= 20260930])
    di = {v: i for i, v in enumerate(dates)}
    agree_cells = tot_cells = 0
    dm = dh = n = 0
    conf = np.zeros((5, 5), int)
    for v, p in PPV.items():
        e = cats[di[v]]
        n += 1
        dm += int((p >= 3).any() == (e >= 3).any())
        dh += int((p >= 4).any() == (e >= 4).any())
        np.add.at(conf, (p[L].astype(int), e[L].astype(int)), 1)
    log(f"overlap {n} days: MDT+ day agreement {dm / n:.1%}, HIGH day agreement {dh / n:.1%} (criterion >= 90% each)")
    log("cell confusion on land (rows v5, columns v5-ext, none..HIGH):")
    for i in range(5):
        log("   " + " ".join(f"{x:8d}" for x in conf[i]))
    ok = dm / n >= 0.90 and dh / n >= 0.90
    log(f"=> v5-ext {'USABLE' if ok else 'NOT usable'} for development")
    ex = np.array(cats)
    yrs = np.array(dates) // 10000
    for y in sorted(set(yrs)):
        m = yrs == y
        log(f"  {y}: days {int(m.sum())}, MDT+ days {int((ex[m] >= 3).any(axis=(1, 2)).sum())}, HIGH days {int((ex[m] >= 4).any(axis=(1, 2)).sum())}")
    (C.OUTPUT / "s137_v5ext.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
