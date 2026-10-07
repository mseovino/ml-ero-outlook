"""Reproduce WPC's 'ERO Bulk Probabilities by Threshold' chart (Day 1-3, last 12 months) under both truths.

WPC's chart: FFG only vs FFG + ARI + USGS + mPING + LSRs. Our truths: ufvs_ffg.npz and ufvs_v2.npz (no mPING).
"""
import sys

import numpy as np

from ero import config as C, grid, wpc

START, END = int(sys.argv[1]), int(sys.argv[2])
cats, _ = wpc.load()
land = grid.land_mask()
for tag, f in (("FFG only", "ufvs_ffg.npz"), ("all layers", "ufvs_v2.npz")):
    z = np.load(C.PROCESSED / f)
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    for day in (1, 2, 3):
        hit = np.zeros(5); n = np.zeros(5); daily = [[] for _ in range(5)]
        for (v, d), cat in cats.items():
            if d != day or not START <= v <= END or v not in U:
                continue
            for k in range(1, 5):
                ring = (cat == k) & land
                if ring.any():
                    hit[k] += U[v][ring].sum(); n[k] += ring.sum(); daily[k].append(U[v][ring].mean())
        print(f"{tag:10s} Day {day}: pooled " + "  ".join(f"{nm} {100 * hit[k] / n[k]:5.1f}" if n[k] else f"{nm}   n/a"
              for k, nm in enumerate(["", "MRGL", "SLGT", "MDT", "HIGH"]) if k) +
              "   | mean of daily " + "  ".join(f"{100 * np.mean(daily[k]):5.1f}" if daily[k] else "  n/a" for k in range(1, 5)))
