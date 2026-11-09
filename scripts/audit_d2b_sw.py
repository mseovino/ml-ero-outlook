"""AUDIT_CASES.md D2b rows, Southwest: 10/31 Day 1 (N Arizona governed cells; Arizona ungoverned up to 57%) and 11/01
Day 2 (172 governed cells AZ/UT/NM/NV), on final UFVS coverage and impacts (as scripts/audit_final_1104.py).
    python -m scripts.audit_d2b_sw -> output/audit_d2b_sw.txt
"""
import datetime as dt

import numpy as np
from scipy.ndimage import binary_dilation

from ero import config as C, grid, provisional
from scripts.audit_final_1104 import iem_ffw, iem_lsr, layers
from scripts.live_twotruth import ffw_grids
from scripts.viewer import wpc_for

L = grid.land_mask()
LIVE = C.OUTPUT / "live"
SW = L & (grid.LAT2D >= 31) & (grid.LAT2D <= 42) & (grid.LON2D >= -120) & (grid.LON2D <= -102)
AZ = L & (grid.LAT2D >= 31) & (grid.LAT2D <= 37) & (grid.LON2D >= -115) & (grid.LON2D <= -109)
NAMES = ["none", "MRGL", "SLGT", "MDT", "HIGH"]


def main():
    rep = open(C.OUTPUT / "audit_d2b_sw.txt", "w", encoding="utf-8")

    def log(s=""):
        rep.write(s + "\n"); rep.flush(); print(s, flush=True)
    for run, day, region, rn in (("20261031", 1, AZ, "Arizona"), ("20261031", 2, SW, "AZ/UT/NM/NV (31-42N, 120-102W)")):
        init = dt.datetime.strptime(run, "%Y%m%d").date()
        v = init + dt.timedelta(days=day - 1)
        t = provisional.truth(v)
        lay = layers(v)
        cov = t["obs"] & L
        lsr = iem_lsr(v)
        lg = (grid.points_within(np.array([x["lat"] for x in lsr]), np.array([x["lon"] for x in lsr])) & L) \
            if lsr else np.zeros_like(L)
        imp = ffw_grids([v])[v] & L | lay["LSRFLASH"] | lay["LSRREG"] | lay["USGS"] | lg
        covd, impd = binary_dilation(cov, np.ones((3, 3))), binary_dilation(imp, np.ones((3, 3)))
        z = np.load(LIVE / run / f"day{day}_modelb20.npz")
        p, pre, cap = z["prob"], z["precap"], z["capped"].astype(bool)
        w = wpc_for(run)
        wc = np.asarray(w[day]) if w is not None and w.get(day) is not None else None
        ffws, _ = iem_ffw(v)
        nf = [x for x in ffws if np.any(region & (np.abs(grid.LAT2D - x["lat"]) < .5) & (np.abs(grid.LON2D - x["lon"]) < .5))]
        log(f"\n=== run {run} Day {day}, valid {v:%m/%d} ({t['source']}), {rn}: {region.sum()} land cells; coverage obs "
            f"{(cov & region).sum()} (FFG {(lay['ST4gFFG'] & region).sum()}, ARI {(lay['ST4gARI'] & region).sum()}), impact cells "
            f"{(imp & region).sum()}, FFW polygons {len(nf)} (emergency {sum(1 for x in nf if x.get('EMERGENC'))}), "
            f"flood LSRs {sum(1 for x in lsr if grid.points_within(np.array([x['lat']]), np.array([x['lon']]))[region].any())}")
        groups = [("D2b-governed", region & cap), ("ungoverned >= 15%", region & ~cap & (p >= .15)),
                  ("ungoverned >= 40%", region & ~cap & (p >= .40))]
        for nm, m in groups:
            if not m.any():
                log(f"  {nm}: none"); continue
            log(f"  {nm}: {m.sum()} cells, prob {p[m].min():.2f}-{p[m].max():.2f} (before rule {pre[m].min():.2f}-{pre[m].max():.2f}; "
                f"{(m & (pre > p + 1e-6)).sum()} lowered) | coverage {cov[m].mean():.2f} (+1 {covd[m].mean():.2f}) | impacts "
                f"{imp[m].mean():.2f} (+1 {impd[m].mean():.2f}) | obs cells inside {(cov & m).sum()} / impact cells inside {(imp & m).sum()}")
            if wc is not None:
                log(f"     WPC 08Z on these cells: " + ", ".join(f"{NAMES[k]} {int(((wc == k) & m).sum())}" for k in range(5) if ((wc == k) & m).any()))
        m = region & (p >= .15)
        log(f"  POD: ours Slight+ holds {(cov & m).sum()}/{(cov & region).sum()} coverage, {(imp & m).sum()}/{(imp & region).sum()} impact cells"
            + (f"; WPC Slight+ {(cov & region & (wc >= 2)).sum()} / {(imp & region & (wc >= 2)).sum()}" if wc is not None else ""))
        rows = sorted([(p[i, j], grid.LATS[i], grid.LONS[j], cap[i, j], pre[i, j], cov[i, j], covd[i, j], imp[i, j])
                       for i, j in zip(*np.where(region & (p >= .15)))], reverse=True)[:14]
        for r in rows:
            log(f"     {r[1]:.1f}N {-r[2]:.1f}W p {r[0]:.2f} (pre {r[4]:.2f}) {'D2b' if r[3] else '   '} cov {int(r[5])} (+1 {int(r[6])}) imp {int(r[7])}")
    rep.close()


if __name__ == "__main__":
    main()
