"""Section 139: rebuild the IEM flood-report cells from the per-day pull and measure the effect on PP v5 (VALIDATION.md 139).
    python -m scripts.s139_repair   -> data/processed/iem_lsr_cells.npz + iem_lsr_reports.parquet (old kept as *_monthlypull)
                                       and output/s139_repair.txt"""
import datetime as dt
import shutil

import numpy as np
import pandas as pd

from ero import config as C
from scripts import s124_lsr as R

lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def pp_summary(tag):
    import importlib
    from scripts import s124_pp as Q
    importlib.reload(Q)
    d, _, _ = Q.truth_v5()
    P = Q.pp_backtest([v for v in d if v <= 20260930])
    c = np.array(list(P.values()))
    L = Q.L
    days_m, days_h = int((c >= 3).any(axis=(1, 2)).sum()), int((c >= 4).any(axis=(1, 2)).sum())
    cells = [int((c[:, L] == k).sum()) for k in (1, 2, 3, 4)]
    log(f"PP v5 backtest ({tag}): {len(c)} days; MDT+ days {days_m}, HIGH days {days_h}; cells MRGL/SLGT/MDT/HIGH {cells}")
    return P


def main():
    old_c, old_r = C.PROCESSED / "iem_lsr_cells_monthlypull.npz", C.PROCESSED / "iem_lsr_reports_monthlypull.parquet"
    if not old_c.exists():
        shutil.copy2(R.CELLS, old_c)
        shutil.copy2(R.REPS, old_r)
    P0 = pp_summary("monthly pull, before")
    df = R.classify(R.daily_rows(dt.date(2021, 9, 1), dt.date(2026, 11, 29)), dt.date(2021, 9, 1), dt.date(2026, 11, 29))
    R.build(df)
    a, b = pd.read_parquet(old_r), pd.read_parquet(R.REPS)
    for nm, x in (("monthly", a), ("daily", b)):
        y = x.eroday // 10000
        log(f"reports ({nm}): total {len(x)}; rain-driven by year " + ", ".join(
            f"{yy}: {int(((y == yy) & x.cause.isin(['flash_rain', 'flood_rain'])).sum())}" for yy in sorted(set(y))) +
            f"; S2 rain-driven {int((x.cause.isin(['flash_rain', 'flood_rain']) & (x.sev >= 2)).sum())}")
    P1 = pp_summary("per-day pull, after")
    ch = sorted(((int((P0[v] != P1[v]).sum()), v) for v in P0 if v in P1), reverse=True)
    up = sum(1 for v in P0 if v in P1 and (P1[v] >= 4).any() and not (P0[v] >= 4).any())
    dn = sum(1 for v in P0 if v in P1 and (P0[v] >= 4).any() and not (P1[v] >= 4).any())
    log(f"days whose PP v5 changed: {sum(1 for n, _ in ch if n)} of {len(ch)}; HIGH days gained {up}, lost {dn}")
    log("most changed days: " + ", ".join(f"{v} ({n} cells)" for n, v in ch[:10]))
    (C.OUTPUT / "s139_repair.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
