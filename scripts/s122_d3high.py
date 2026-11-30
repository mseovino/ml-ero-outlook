"""Section 122: Day 3 HIGH with a strict severity bar (descriptive + candidate H3; VALIDATION.md section 122).
    V2A_TAG=2run python -m scripts.s122_d3high -> output/s122_d3high.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

OUTF = C.OUTPUT / "s122_d3high.txt"
L = grid.land_mask()
TAU, BAR = 0.133, 0.203
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    from scripts import fit_v12
    from scripts.early_detect import CACHE
    from scripts.high_fl_check import ari100_targets
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    z = np.load(CACHE)
    pa_all = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"].astype(float)
    fr = frame()
    df, _ = fit_v12.load("v10")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    sel = np.flatnonzero(z["day"] == 3)
    groups = pd.Series(sel).groupby(z["valid"][sel]).indices
    valids = sorted(int(v) for v in groups)
    T100 = ari100_targets(valids)
    log(f"Section 122: Day 3, {len(valids)} valid days {valids[0]}..{valids[-1]}; 100-yr target for {len(T100)}")

    def g(arr, rows):
        out = np.full(L.shape, np.nan)
        out[z["iy"][rows], z["ix"][rows]] = arr[rows]
        return out
    acc, objs = {}, []
    for v, j in groups.items():
        rows = sel[j]
        v = int(v)
        pa, sev = np.nan_to_num(g(pa_all, rows)), np.nan_to_num(g(z["sev"], rows))
        yo, yi = np.nan_to_num(g(z["label"].astype(float), rows)) > 0, np.nan_to_num(g(imp, rows)) > 0
        t = T100.get(v)
        for pl in (0.40, 0.70):
            for nm, lo, hi in (("< .133", -1, TAU), (".133-.203", TAU, BAR), (">= .203", BAR, 9)):
                m = L & (pa >= pl) & (sev >= lo) & (sev < hi)
                a = acc.setdefault((pl, nm), [0, 0, 0, 0, 0, set()])
                a[0] += int(m.sum()); a[1] += int((m & yi).sum()); a[2] += int((m & yo).sum())
                if t is not None:
                    a[3] += int((m & t).sum()); a[4] += int(m.sum())
                if m.any():
                    a[5].add(v)
        cand = L & (sev >= BAR) & (pa >= 0.70)
        lb, n = ndi.label(cand, structure=np.ones((3, 3)))
        for k in range(1, n + 1):
            o = lb == k
            if o.sum() >= 3:
                objs.append(dict(valid=v, cells=int(o.sum()), lat=grid.LAT2D[o].mean(), lon=grid.LON2D[o].mean(), pmax=pa[o].max(),
                                 sevmax=sev[o].max(), imp=yi[o].mean(), off=yo[o].mean(),
                                 a100=np.nan if t is None else (o & t).mean(), n=int(o.sum()), ni=int((o & yi).sum()),
                                 n100=0 if t is None else int((o & t).sum())))
    for pl in (0.40, 0.70):
        log(f"\nChain >= {pl:.2f} by Day 3 severity: cells (days) | impact / official | 100-yr within 100 km")
        for nm in ("< .133", ".133-.203", ">= .203"):
            a = acc[(pl, nm)]
            log(f"  {nm:10s}: {a[0]:5d} ({len(a[5]):3d}) | {a[1] / max(a[0], 1):.2f} / {a[2] / max(a[0], 1):.2f} | {a[3] / max(a[4], 1):.2f}")
    log(f"\nH3 objects (severity >= {BAR}, chain >= .70, >= 3 cells): {len(objs)}")
    for o in objs:
        log(f"  {o['valid']} {o['cells']:3d} cells {o['lat']:.1f}N {o['lon']:.1f}W p {o['pmax']:.2f} sev {o['sevmax']:.2f} | "
            f"impact {o['imp']:.2f} official {o['off']:.2f} 100-yr {o['a100']:.2f}")
    if objs:
        n = sum(o["n"] for o in objs)
        ok = [len({o["valid"] for o in objs}) >= 3, sum(o["ni"] for o in objs) / n >= 0.60,
              sum(o["n100"] for o in objs) / n >= 0.30, sum(o["imp"] < 0.25 for o in objs) <= len(objs) / 3]
        log(f"criteria (i) days {len({o['valid'] for o in objs})} {ok[0]}; (ii) impact {sum(o['ni'] for o in objs) / n:.2f} {ok[1]}; "
            f"(iii) 100-yr {sum(o['n100'] for o in objs) / n:.2f} {ok[2]}; (iv) weak objects {sum(o['imp'] < 0.25 for o in objs)} {ok[3]}")
        log(f"VERDICT (122): {'PASS - propose to the forecaster' if all(ok) else 'FAIL'}")
    else:
        log("VERDICT (122): FAIL (no objects)")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
