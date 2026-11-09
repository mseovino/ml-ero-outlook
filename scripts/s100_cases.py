"""Section 100 illustration: classify the AUDIT_CASES boxes' Day 1 Slight+ cells by the frozen factors (live inputs:
ingredient files, v2.0 live inputs, CPC live percentile).   python -m scripts.s100_cases -> output/s100_cases.txt
"""
import datetime as dt

import numpy as np

from ero import config as C, grid, provisional
from scripts.audit_final_1104 import BOXES, iem_lsr, layers
from scripts.cpc_soil import live_grid
from scripts.live_modelb import V20_INPUTS
from scripts.live_twotruth import ffw_grids
from scripts.ne_fix import OUT_DIR as INGR

L = grid.land_mask()


def main():
    out = []
    boxes = BOXES + [("20261031", "Arizona", 31.0, 37.0, -115.0, -109.0),
                     ("20261106", "S New England + NJ", 39.0, 43.0, -75.5, -69.5),
                     ("20261106", "N New England", 43.0, 47.5, -75.5, -66.5)]
    for vs in sorted({b[0] for b in boxes}):
        fi, fv = INGR / f"{vs}.npz", V20_INPUTS / f"{vs}.npz"
        if not (fi.exists() and fv.exists()):
            out.append(f"{vs}: live inputs not on the laptop"); continue
        ing, v = np.load(fi), np.load(fv)
        cor, cape = ing["1_corfidi"].astype(float), ing["1_cape_max"].astype(float)
        r = np.fmax(v["1_r_aifs_pk6"].astype(float), v["1_r_ag_pk6"].astype(float))
        pct, st = live_grid(int(vs))
        p = np.load(C.OUTPUT / "live" / vs / "day1_modelb20.npz")["prob"]
        vd = dt.datetime.strptime(vs, "%Y%m%d").date()
        cov = provisional.truth(vd)["obs"] & L
        lay = layers(vd); lsr = iem_lsr(vd)
        g = (grid.points_within(np.array([x["lat"] for x in lsr]), np.array([x["lon"] for x in lsr])) & L) if lsr else np.zeros_like(L)
        imp = (ffw_grids([vd])[vd] & L) | lay["LSRFLASH"] | lay["LSRREG"] | lay["USGS"] | g
        out.append(f"\n{vs} Day 1 (CPC {st})")
        RU = (cor >= 15) | ((cape < 250) & (r < 0.25))
        SU = pct <= 30 if pct is not None else np.zeros_like(L)
        cls = np.where(RU & SU, "J", np.where(RU, "R", np.where(SU, "S", "N")))
        F = (cor < 10) & (cape >= 250) & (pct >= 70 if pct is not None else False)
        for b in boxes:
            if b[0] != vs:
                continue
            B = L & (grid.LAT2D >= b[2]) & (grid.LAT2D <= b[3]) & (grid.LON2D >= b[4]) & (grid.LON2D <= b[5]) & (p >= .15)
            if not B.any():
                out.append(f"  {b[1]:36s} no Day 1 Slight+"); continue
            sh = ", ".join(f"{q} {np.mean(cls[B] == q):.0%}" for q in "JRSN") + f", F {np.mean(F[B]):.0%}"
            out.append(f"  {b[1]:36s} SLGT+ {B.sum():3d}: {sh} | median corfidi {np.nanmedian(cor[B]):.0f} m/s, CAPE {np.nanmedian(cape[B]):.0f}, "
                       f"r {np.nanmedian(r[B]):.2f}, CPC {np.nanmedian(pct[B]) if pct is not None else np.nan:.0f} | cov {cov[B].mean():.2f} imp {imp[B].mean():.2f}")
    (C.OUTPUT / "s100_cases.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
