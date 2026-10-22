"""Two desk-requested diagnostics (2026-10-22; descriptive, no live decision), out of sample Jul 2025 - Oct 2026:
(A) track record of the first guess's HIGH (Model B gate on the deployed v2.0 Day 1-3 probabilities: severity >= tau,
    v2.0 >= 40%, >= 3 connected cells; Days 1 and 3) vs its MDT and WPC's MDT / HIGH at the same lead;
(B) SE Florida urban corridor (Miami-Dade - Broward - Palm Beach coast): how often FFW / reports hit it and whether the
    first guess (raw and after the small-area rule) and WPC had at least MRGL there, vs the rest of CONUS.
Truths: official masked UFVS, v2w, impact (FFW + UFVS reports), and the Model B target (Stage IV >= Atlas 14 100-yr,
24 h or 6 h, within 100 km).
    V2A_TAG=2run python -m scripts.high_fl_check   -> output/high_fl_check.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
import json

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

REPORT = C.OUTPUT / "high_fl_check.txt"
L = grid.land_mask()
CORR = L & (grid.LAT2D >= 25.25) & (grid.LAT2D <= 26.95) & (grid.LON2D >= -80.55) & (grid.LON2D <= -79.95)


def ari100_targets(valids, km=100.0):
    """{valid: bool grid} Stage IV >= 100-yr (24 h or 6 h) within km; 2025 from the Model B raw hits, 2026 computed."""
    from scripts import fit_modelb3 as F
    from ero import features3, stage4
    out = {}
    z = np.load(F.RAWHITS)
    have = set(int(v) for v in z["valid"])
    hv, hc = z["hit_valid"], z["hit_cell"]
    for v in valids:
        if v in have:
            k = hc[hv == v]
            iy, ix = np.unravel_index(k, (grid.NY, grid.NX))
        else:
            x = stage4.load_day(dt.datetime.strptime(str(v), "%Y%m%d").date())
            if x is None:
                continue
            q24 = features3._to_grid(x[0].astype(np.float32))[1]
            q6 = features3._to_grid(x[1].astype(np.float32))[1]
            with np.errstate(invalid="ignore"):
                hit = L & ((q24 >= F.A14["ari100_24h"]) | (q6 >= F.A14["ari100_6h"]))
            iy, ix = np.nonzero(hit)
        out[v] = (grid.points_within(grid.LAT2D[iy, ix], grid.LON2D[iy, ix], km=km) & L) if len(iy) else np.zeros(L.shape, bool)
    return out


def main():
    from scripts import fit_v12, live_modelb as LB
    from scripts.early_detect import CACHE
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    lines = ["Desk diagnostics 2026-10-22 (descriptive): (A) first-guess HIGH track record; (B) SE Florida urban corridor."]
    z = np.load(CACHE)
    pa_all = np.load(C.PROCESSED / "early_detect_preds_s49_current.npz")["p_v20"].astype(float)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    df, _ = fit_v12.load("v10")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    m = json.load(open(C.MODELS / json.load(open(C.MODELS / "modelb_shadow.json"))["model"]))
    tau = {int(d): m["days"][d]["tau"] for d in m["days"]}
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    sel = np.flatnonzero(z["day"] <= 3)
    groups = pd.Series(sel).groupby([z["valid"][sel], z["day"][sel]]).indices
    valids = sorted({int(v) for v, _ in groups})
    T100 = ari100_targets(valids)
    lines.append(f"{len(valids)} valid days {valids[0]}..{valids[-1]}; Stage IV 100-yr target available for {len(T100)}")

    def g(arr, rows):
        out = np.zeros(L.shape)
        out[z["iy"][rows], z["ix"][rows]] = np.nan_to_num(arr[rows])
        return out

    # (A) HIGH track record
    acc = {}  # (lead, product) -> [cells, official, v2w, impact, ari100_cells, ari100_n]
    objs = {1: [], 2: [], 3: []}
    fl = []
    for (v, d), j in groups.items():
        rows = sel[j]
        v, d = int(v), int(d)
        pa, sev = g(pa_all, rows), g(z["sev"], rows)
        yo, yv, yi = g(z["label"].astype(float), rows) > 0, g(yw, rows) > 0, g(imp, rows) > 0
        t = T100.get(v)
        high = np.zeros(L.shape, bool)
        if d in (1, 3) and np.isfinite(z["sev"][rows]).any():
            cand = L & (sev >= tau[d]) & (pa >= 0.40)
            lb, n = ndi.label(cand, structure=np.ones((3, 3)))
            if n:
                sizes = np.bincount(lb.ravel())
                high = np.isin(lb, np.flatnonzero(sizes[1:] >= LB.MIN_CELLS) + 1)
        mdt = L & (pa >= 0.40) & ~high
        w = W.get((v, d))
        prods = {"ML HIGH": high, "ML MDT (not HIGH)": mdt}
        if w is not None:
            prods.update({"WPC HIGH": L & (w == 4), "WPC MDT": L & (w == 3)})
        for k, msk in prods.items():
            a = acc.setdefault((d, k), [0, 0, 0, 0, 0, 0, 0])
            a[0] += int(msk.sum()); a[1] += int((msk & yo).sum()); a[2] += int((msk & yv).sum()); a[3] += int((msk & yi).sum())
            if t is not None:
                a[4] += int((msk & t).sum()); a[5] += int(msk.sum())
            a[6] += int(msk.any())
        if high.any():
            lb, n = ndi.label(high, structure=np.ones((3, 3)))
            for k in range(1, n + 1):
                o = lb == k
                objs[d].append(dict(valid=v, day=d, cells=int(o.sum()), lat=float(grid.LAT2D[o].mean()), lon=float(grid.LON2D[o].mean()),
                                    pmax=float(pa[o].max()), off=float(yo[o].mean()), imp=float(yi[o].mean()),
                                    ari100=None if t is None else bool((o & t).any()),
                                    wpc=None if w is None else int(w[o].max())))
        # (B) corridor
        c_raw = float(pa[CORR].max())
        c_small = float(LB.small_rule(pa.astype(np.float32))[CORR].max())
        fl.append(dict(valid=v, day=d, imp=bool(yi[CORR].any()), off=bool(yo[CORR].any()), ml_raw=c_raw, ml_small=c_small,
                       wpc=None if w is None else int(w[CORR].max()),
                       ml_cells_imp=(int((yi & L & ~CORR).sum()), int((yi & L & ~CORR & (pa >= 0.05)).sum()),
                                     int((yi & CORR).sum()), int((yi & CORR & (pa >= 0.05)).sum())),
                       wpc_cells_imp=None if w is None else (int((yi & L & ~CORR).sum()), int((yi & L & ~CORR & (w >= 1)).sum()),
                                                             int((yi & CORR).sum()), int((yi & CORR & (w >= 1)).sum()))))
    lines.append("\n(A) Cells by product and lead: n cells (days with any) | verified fraction official / v2w / impact | "
                 "Stage IV 100-yr within 100 km")
    for d in (1, 2, 3):
        for k in ("ML HIGH", "WPC HIGH", "ML MDT (not HIGH)", "WPC MDT"):
            a = acc.get((d, k))
            if not a or not a[0]:
                lines.append(f"  Day {d} {k:18s}: none")
                continue
            lines.append(f"  Day {d} {k:18s}: {a[0]:5d} cells ({a[6]:3d} days) | {a[1] / a[0]:.2f} / {a[2] / a[0]:.2f} / {a[3] / a[0]:.2f}"
                         f" | {a[4] / max(a[5], 1):.2f}")
    for d in (1, 3):
        lines.append(f"\n  Day {d} ML HIGH objects ({len(objs[d])}): valid, cells, centre, v2.0 max, official / impact "
                     "fraction verified, any 100-yr, WPC max cat at that lead")
        for o in sorted(objs[d], key=lambda o: o["valid"]):
            lines.append(f"    {o['valid']} {o['cells']:2d} cells {o['lat']:.1f}N {-o['lon']:.1f}W p {o['pmax']:.2f} | "
                         f"{o['off']:.2f} / {o['imp']:.2f} | {o['ari100']} | WPC {o['wpc']}")
    F = pd.DataFrame(fl)
    lines.append("\n(B) SE Florida corridor (25.25-26.95N, 80.55-79.95W land cells, "
                 f"{int(CORR.sum())} cells), Days 1-3:")
    for d in (1, 2, 3):
        f = F[F.day == d]
        ev = f[f.imp]
        fw = ev[ev.wpc.notna()]
        lines.append(f"  Day {d}: {len(f)} days, {len(ev)} with FFW/report impact in the corridor ({int(f.off.sum())} official). "
                     f"MRGL+ on impact days: ML raw {int((ev.ml_raw >= .05).sum())}, ML after small-area rule "
                     f"{int((ev.ml_small >= .05).sum())}, WPC {int((fw.wpc >= 1).sum())}/{len(fw)}. "
                     f"MRGL+ on non-impact days: ML raw {int((f[~f.imp].ml_raw >= .05).sum())}, ML small {int((f[~f.imp].ml_small >= .05).sum())}, "
                     f"WPC {int((f[~f.imp & f.wpc.notna()].wpc >= 1).sum())}")
        a = np.sum([x for x in f.ml_cells_imp], axis=0)
        b = np.sum([x for x in f.wpc_cells_imp.dropna()], axis=0)
        lines.append(f"     impact cells inside MRGL+ (cell POD): ML rest of CONUS {a[1] / max(a[0], 1):.2f}, corridor {a[3] / max(a[2], 1):.2f} "
                     f"({a[2]} cells); WPC rest {b[1] / max(b[0], 1):.2f}, corridor {b[3] / max(b[2], 1):.2f}")
    ev = F[F.imp & (F.day == 1)].sort_values("valid")
    lines.append("  Day 1 corridor impact days (valid: ML raw max / after small-area rule / WPC cat): " +
                 "; ".join(f"{r.valid}: {r.ml_raw:.2f}/{r.ml_small:.2f}/{'-' if pd.isna(r.wpc) else int(r.wpc)}" for r in ev.itertuples()))
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
