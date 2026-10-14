"""Yardsticks 2 and 3 (2026-10-14, measurement only): size and impact verification of our categories vs WPC's.

On valid days Jul 2025 - Oct 2026 with our out-of-sample forecasts (prediction cache) and WPC 08Z outlooks:
  2. per lead, cells per day at SLGT+ (>= 15% / WPC SLGT+) and MDT+ (>= 40% / WPC MDT+), and the fraction of those cells
     with a flash flood warning (data/processed/ffw_truth.npz) and with a masked-UFVS hit (official truth).
  3. consistency: our Day 2/3 MDT+ / SLGT+ areas vs WPC's eventual Day 1 for the same valid day (cells, overlap).
v2.0 for Days 1-3, v1.2 for Days 4-5 (the first guess is v2.0 + HIGH gate + small-area rule; sizes at SLGT/MDT match).
    python -m scripts.ffw_yardsticks   -> output/ffw_yardsticks.txt
"""
import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "ffw_yardsticks.txt"


def main():
    L = grid.land_mask()
    z = np.load(C.PROCESSED / "early_detect_preds.npz")
    f = np.load(C.PROCESSED / "ffw_truth.npz")
    F = dict(zip(f["dates"].tolist(), f["obs"].astype(bool)))
    u = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    df = pd.DataFrame({k: z[k] for k in ("day", "valid", "iy", "ix", "p_v12", "p_v20")})
    grids = {}
    for (v, d), idx in df.groupby(["valid", "day"]).indices.items():
        col = "p_v20" if d <= 3 else "p_v12"
        p = df[col].values[idx]
        if not np.isfinite(p).any():
            continue
        g = np.zeros((grid.NY, grid.NX), np.float32)
        g[df.iy.values[idx], df.ix.values[idx]] = np.nan_to_num(p)
        grids[(int(v), int(d))] = g
    valids = sorted({v for v, d in grids if v in F and v in U and all((v, dd) in W for dd in (1, 2, 3))})
    lines = [f"Yardsticks (measurement only). Valid days {len(valids)} ({valids[0]}..{valids[-1]}) with our forecasts at "
             "every lead available, WPC 08Z Days 1-3, FFW truth and masked UFVS.",
             "Columns: cells/day, then fraction of those cells with a flash flood warning (FFW) / masked-UFVS hit."]
    rows = []
    for d in (1, 2, 3, 4, 5):
        for lv, (thr, wc) in (("SLGT+", (0.15, 2)), ("MDT+", (0.40, 3))):
            ours = wpc_ = ffo = ffw_ = uo = uw = 0
            n = 0
            for v in valids:
                if (v, d) not in grids or (v, d) not in W:
                    continue
                n += 1
                mo = (grids[(v, d)] >= thr) & L
                mw = (W[(v, d)] >= wc) & L
                ours += mo.sum(); wpc_ += mw.sum()
                ffo += (mo & F[v]).sum(); ffw_ += (mw & F[v]).sum()
                uo += (mo & U[v]).sum(); uw += (mw & U[v]).sum()
            if n:
                rows.append((d, lv, n, ours / n, ffo / max(ours, 1), uo / max(ours, 1), wpc_ / n, ffw_ / max(wpc_, 1), uw / max(wpc_, 1)))
    lines.append(f"\n{'lead':4s} {'level':6s} {'days':>4s} | {'ours cells/day':>14s} {'FFW':>5s} {'UFVS':>5s} | {'WPC cells/day':>13s} {'FFW':>5s} {'UFVS':>5s}")
    for d, lv, n, a, b, c, e, g, h in rows:
        lines.append(f"D{d:<3d} {lv:6s} {n:4d} | {a:14.1f} {b:5.2f} {c:5.2f} | {e:13.1f} {g:5.2f} {h:5.2f}")
    # FFW-day coverage: of FFW cells, share inside each forecast's area
    lines.append("\nShare of FFW-warned cells inside the area (POD vs FFW):")
    for d in (1, 2, 3):
        for lv, (thr, wc) in (("SLGT+", (0.15, 2)), ("MDT+", (0.40, 3))):
            tot = io = iw = 0
            for v in valids:
                if (v, d) not in grids:
                    continue
                ff = F[v] & L
                tot += ff.sum()
                io += (ff & (grids[(v, d)] >= thr)).sum()
                iw += (ff & (W[(v, d)] >= wc)).sum()
            lines.append(f"   D{d} {lv:6s}: ours {io / max(tot, 1):.2f}, WPC {iw / max(tot, 1):.2f}")
    # 3. consistency with WPC's eventual Day 1
    lines.append("\nOur Day 2/3 vs WPC's eventual Day 1 (same valid day): cells/day ours, WPC D1, overlap share of ours, of WPC D1;"
                 " and on days WPC D1 has the level, ours / WPC D1 area ratio (median)")
    for d in (2, 3):
        for lv, (thr, wc) in (("SLGT+", (0.15, 2)), ("MDT+", (0.40, 3))):
            a = b = ov = 0
            ratios = []
            for v in valids:
                if (v, d) not in grids:
                    continue
                mo = (grids[(v, d)] >= thr) & L
                m1 = (W[(v, 1)] >= wc) & L
                a += mo.sum(); b += m1.sum(); ov += (mo & m1).sum()
                if m1.sum() >= 3:
                    ratios.append(mo.sum() / m1.sum())
            lines.append(f"   D{d} {lv:6s}: ours {a / len(valids):5.1f}, WPC D1 {b / len(valids):5.1f}; overlap {ov / max(a, 1):.2f} of ours, "
                         f"{ov / max(b, 1):.2f} of WPC D1; median area ratio {np.median(ratios) if ratios else float('nan'):.2f} (n={len(ratios)})")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
