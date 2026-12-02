"""Live-period ERD case sheets (2026-10-23, for reading): for each init Oct 12-22, Days 1-3 with a finished window, the
first guess as issued vs WPC 08Z disagreement objects (SLGT and MDT level) with states and verification (provisional /
final UFVS coverage; FFW + reports), followed by the matching 08Z ERD text for that day.
    python -m scripts.erd_live_sheets   -> output/erd_live_sheets.txt (local only: contains verbatim NWS discussion text; gitignored)
"""
import datetime as dt
import re

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid, provisional, wpc
from scripts.erd_study import cell_states, parse, states_in
from scripts.live_twotruth import ffw_grids, report_grid

L = grid.land_mask()
OUT = C.OUTPUT / "erd_live_sheets.txt"
THR = [0.05, 0.15, 0.40, 0.70]


def fg(s, d):
    for p in (C.OUTPUT / "live" / s / f"day{d}_modelb20.npz", C.OUTPUT / "modelb_shadow" / s / f"day{d}_modelb20.npz",
              C.OUTPUT / "live" / s / f"day{d}_v20.npz"):
        if p.exists():
            return np.load(p)["prob"], p.parent.name + "/" + p.name
    return None, None


def main():
    E = parse()
    ST = cell_states()
    lines = []
    last = dt.date(2026, 10, 22)
    for s0 in range(12, 23):
        init = dt.date(2026, 10, s0)
        s = f"{init:%Y%m%d}"
        Wc = wpc.issued_all(init)
        for d in (1, 2, 3):
            v = init + dt.timedelta(days=d - 1)
            if v > last:
                continue
            p, src = fg(s, d)
            w = Wc.get((8, d))
            if p is None or w is None:
                continue
            t = provisional.truth(v) or {"obs": np.zeros(L.shape, bool), "source": "none posted yet"}
            obs = t["obs"] & L
            imp = ffw_grids([v])[v] & L
            r = report_grid(v)
            if r is not None:
                imp |= r & L
            c = np.searchsorted(THR, p, side="right")
            lines.append(f"\n{'=' * 100}\nINIT {s} DAY {d} valid 12Z {v:%a %b %d} | FG {src} | truth {t['source']} "
                         f"({int(obs.sum())} cells), impact {int(imp.sum())} cells")
            lines.append(f"   SLGT+ cells: FG {int((c >= 2).sum())}, WPC {int((w >= 2).sum())}; MDT+: FG {int((c >= 3).sum())}, "
                         f"WPC {int((w >= 3).sum())}; observed inside SLGT+: FG {int(((c >= 2) & obs).sum())}, WPC {int(((w >= 2) & obs).sum())}")
            for kind, m in (("WPC SLGT+, FG < SLGT", (w >= 2) & (c < 2)), ("FG SLGT+, WPC < SLGT", (c >= 2) & (w < 2)),
                            ("FG MDT+, WPC < MDT", (c >= 3) & (w < 3)), ("WPC MDT+, FG < MDT", (w >= 3) & (c < 3))):
                lb, n = ndi.label(m & L, structure=np.ones((3, 3)))
                for k in range(1, n + 1):
                    o = lb == k
                    if o.sum() < 3:
                        continue
                    sts = sorted(set(ST[o]) - {""})
                    lines.append(f"   [{kind}] {int(o.sum())} cells, {'/'.join(sts)} ({grid.LAT2D[o].mean():.1f}N {-grid.LON2D[o].mean():.1f}W): "
                                 f"FG mean {p[o].mean():.2f}, WPC max {int(w[o].max())}; observed {int((o & obs).sum())}, impact {int((o & imp).sum())}")
            secs = E.get((init, d)) or []
            for h, txt in secs:
                if h == "summary":
                    continue
                lines.append(f"   --- ERD {h} [{'/'.join(sorted(states_in(h + ' ' + txt)))}]")
                for chunk in re.findall(r".{1,118}(?:\s|$)", txt):
                    lines.append("      " + chunk.strip())
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
