"""Section 197d (audit): (1) UFVS ST4gFFG against our own Stage IV 24-h / 6-h rain and FFG, day by day and with the day shifted; (2) Flash Flood
Warnings: products, days, sizes, and reports inside warnings by day shift.
    python -m scripts.s197d_rain_warning_check"""
import collections
import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, grid, stage4, ufvs

D = lambda v: dt.datetime.strptime(str(v), "%Y%m%d").date()


def main():
    L = grid.land_mask()
    days = [f"{d:%Y%m%d}" for d in pd.date_range("2025-07-05", "2026-11-25", freq="9D")]
    from scripts.build_dryness import _cell_index
    idx = _cell_index()
    ok = idx >= 0
    R = {l: {s: [] for s in (-1, 0, 1)} for l in ("ST4gFFG", "ST4gARI")}
    cover = collections.defaultdict(list)
    for v in days:
        for l in R:
            o = ufvs._rasterize_day(D(v), [l])
            if o is None:
                continue
            for s in (-1, 0, 1):
                p = stage4.day_path(D(v) + dt.timedelta(days=s))
                if not p.exists():
                    continue
                with np.load(p) as z:
                    q6 = np.nan_to_num(z["q6"].ravel())
                m = np.zeros(grid.NY * grid.NX)
                np.maximum.at(m, idx[ok], q6[ok])
                m = m.reshape(L.shape)
                if (o & L).any():
                    # rank of the layer's cells in that day's 6-h rain over land
                    a, b = m[o & L], m[~o & L]
                    R[l][s].append((np.searchsorted(np.sort(b), a) / max(len(b), 1)).mean())
            cover[l].append((o & L).mean())
    for l in R:
        print(f"{l}: {len(cover[l])} sample days; mean rank of its cells in Stage IV 6-h rain by day shift " + ", ".join(f"{s:+d}: {np.mean(x):.2f} (n{len(x)})" for s, x in R[l].items()))
    F = np.load(C.PROCESSED / "ffw_truth.npz")
    W = {int(d): a.astype(bool) for d, a in zip(F["dates"], F["obs"])}
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    r = r[(r.typetext == "FLASH FLOOD") & (r.eroday >= 20250701) & (r.eroday <= 20261012)]
    iy = np.rint((grid.LAT2D[0, 0] - r.lat.astype(float)) / C.RES).astype(int).values
    ix = np.rint((r.lon.astype(float) - grid.LON2D[0, 0]) / C.RES).astype(int).values
    g = (iy >= 0) & (iy < grid.NY) & (ix >= 0) & (ix < grid.NX)
    r, iy, ix = r[g], iy[g], ix[g]
    vs, inv = np.unique(r.eroday.values, return_inverse=True)
    for s in (-1, 0, 1):
        G = np.stack([W.get(int((D(v) + dt.timedelta(days=s)).strftime("%Y%m%d")), np.zeros(L.shape, bool)) for v in vs])
        h = G[inv, iy, ix]
        print(f"flash flood reports inside a warned cell, day shift {s:+d}: {h.mean():.0%} of {len(h)}")
    lost = np.load(C.PROCESSED / "ffw_timing_lost.npz") if (C.PROCESSED / "ffw_timing_lost.npz").exists() else None
    if lost is not None:
        LO = lost["lost"]
        n = sum((W[int(d)] & L).sum() for d in lost["dates"] if int(d) in W)
        print(f"warning cell-days moved off a day by the majority-of-duration rule: {int((LO & L).sum())} of {n}")


if __name__ == "__main__":
    main()
