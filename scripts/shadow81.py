"""Daily shadow review report (VALIDATION.md section 81; display / review only, never changes a forecast).
Live first guess vs the FFG-scale shadow for one run: category transitions by lead and region (cells, area), Moderate
retained / demoted / shadow-only, and the live-WPC shared Moderate cells retained or lost (WPC issuance of the init
date for the same valid day: 08Z, else 16Z, else 20Z; never the 01Z Day 1 update dated the init date, which is for the
previous valid day; "not yet issued" when none exists - the nightly (07Z) report precedes 08Z, so the later cloud runs
rerun it and the review uses that version). Verification (FFG detections, impact yield) is computed by the section 81
evaluation once UFVS is final, not here.
    python -m scripts.shadow81 [YYYYMMDD]   -> output/live/<init>/shadow81.txt (default: the latest run)
"""
import datetime as dt
import sys

import numpy as np

from ero import config as C, grid

LIVE = C.OUTPUT / "live"
CYCLES = (8, 16, 20)  # issuances dated the init date for its Days 1-3
THR = np.array([0.05, 0.15, 0.40, 0.70])
CAT = ["none", "MRGL", "SLGT", "MDT", "HIGH"]
REGS = ["NE", "SE", "MDWST", "PLAINS", "WEST"]


def cat(p):
    return np.searchsorted(THR, np.nan_to_num(p), side="right")


def report(s=None):
    from scripts.fit_v12r import group_of
    from scripts.map_export import wpc_cycles
    s = s or sorted(p.name for p in LIVE.iterdir() if p.is_dir() and len(p.name) == 8 and p.name.isdigit())[-1]
    L = grid.land_mask()
    reg = group_of(grid.LAT2D, grid.LON2D)
    area = (0.5 * 111.32) ** 2 * np.cos(np.radians(grid.LAT2D))
    try:
        W = wpc_cycles(s)
    except Exception:
        W = {}
    out = [f"Shadow review, run {s} 00Z (live first guess vs FFG-scale shadow; VALIDATION.md section 81). Display only.",
           f"Generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%MZ}; WPC comparison uses the 08Z issuance of {s} (else 16Z, else 20Z)."]
    for day in (1, 2, 3):
        fl, fs = LIVE / s / f"day{day}_modelb20.npz", LIVE / s / f"day{day}_ffg81.npz"
        if not (fl.exists() and fs.exists()):
            out.append(f"\nDay {day}: not available ({'no live file' if not fl.exists() else 'no shadow file'})")
            continue
        with np.load(fl) as a, np.load(fs) as b:
            cl, cs = np.where(L, a["cat"].astype(int), 0), np.where(L, cat(b["shadow"]), 0)  # live: the issued categories
        wk = next(((c, day) for c in CYCLES if (c, day) in W), None)
        wc = W[wk] if wk is not None else None
        out.append(f"\nDay {day} (WPC: {'%02dZ issuance' % wk[0] if wk else 'not yet issued'})")
        ch = L & (cl != cs)
        out.append(f"  cells changing category: {int(ch.sum())} ({area[ch].sum():,.0f} km^2)")
        for rg in REGS + ["CONUS"]:
            m = ch & ((reg == rg) if rg != "CONUS" else True)
            if not m.any():
                continue
            tr = {}
            for i, j in zip(cl[m], cs[m]):
                tr[(i, j)] = tr.get((i, j), 0) + 1
            out.append(f"  {rg:6s} " + "; ".join(f"{CAT[i]}->{CAT[j]} {n}" for (i, j), n in sorted(tr.items())))
        lm, sm = L & (cl >= 3), L & (cs >= 3)
        out.append(f"  Moderate+: live {int(lm.sum())} cells ({area[lm].sum():,.0f} km^2); retained {int((lm & sm).sum())} "
                   f"({area[lm & sm].sum():,.0f}); demoted {int((lm & ~sm).sum())} ({area[lm & ~sm].sum():,.0f}); "
                   f"shadow-only {int((sm & ~lm).sum())}")
        for rg in REGS:
            q = lm & (reg == rg)
            if q.any():
                out.append(f"    {rg:6s} live {int(q.sum())}, retained {int((q & sm).sum())}, demoted {int((q & ~sm).sum())}")
        if wc is not None:
            sh = lm & (wc >= 3)
            out.append(f"  live-WPC shared Moderate: {int(sh.sum())} cells ({area[sh].sum():,.0f} km^2); retained by shadow "
                       f"{int((sh & sm).sum())} ({area[sh & sm].sum():,.0f}); lost {int((sh & ~sm).sum())} ({area[sh & ~sm].sum():,.0f})")
    txt = "\n".join(out) + "\n"
    (LIVE / s / "shadow81.txt").write_text(txt, encoding="utf-8")
    print(txt, flush=True)


if __name__ == "__main__":
    report(sys.argv[1] if len(sys.argv) > 1 else None)
