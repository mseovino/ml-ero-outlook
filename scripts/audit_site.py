"""Verification audit, parts 1-2: reproduce the scores WPC prints on its ERO verification images from our own pipeline.

Inputs exactly as the backtests use them: WPC outlook grids (data/processed/wpc_ero.npz, keyed by valid date and lead)
and the ST4 > FFG-only truth (data/processed/ufvs_ffg.npz). Also re-rasterizes the truth from the raw GeoJSON to check
the stored grids match a fresh build.
Part 1: fractional coverage (FC) per category ring (exactly that category) and per ">= category", Days 1-3.
Part 2: candidate BSS formulas vs the printed BSS.
    python -m scripts.audit_site      -> output/audit/site_fc.csv, site_bss.csv + printed summary
"""
import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, grid, ufvs, wpc
from ero.verify import WPC_NOMINAL

OUT = C.OUTPUT / "audit"
OUT.mkdir(parents=True, exist_ok=True)
L = grid.land_mask()
CATS = ["MRGL", "SLGT", "MDT", "HIGH"]


def main():
    site = pd.read_csv(C.PROCESSED / "site_scores.csv")
    site = site[site["product"] == "WPC"]
    W, _ = wpc.load()
    z = np.load(C.PROCESSED / "ufvs_ffg.npz")
    F = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    clim_rate = np.mean([F[d][L].mean() for d in F])
    fc_rows, bss_rows, rebuild = [], [], []
    for r in site.itertuples():
        v, day = int(r.valid), int(r.day)
        if (v, day) not in W or v not in F:
            continue
        cat, obs = W[(v, day)], F[v]
        fresh = ufvs._rasterize_day(dt.date(v // 10000, v // 100 % 100, v % 100), ["ST4gFFG"])
        if fresh is not None:
            rebuild.append(float((fresh[L] == obs[L]).mean()))
        for k, nm in enumerate(CATS, 1):
            site_v = getattr(r, nm)
            ring, atl = L & (cat == k), L & (cat >= k)
            if ring.sum() == 0 and pd.isna(site_v):
                continue
            fc_rows.append(dict(valid=v, day=day, cat=nm, site=site_v, n=int(ring.sum()),
                                ring=obs[ring].mean() if ring.any() else np.nan,
                                atleast=obs[atl].mean() if atl.any() else np.nan))
        if not pd.isna(r.BSS):
            y = obs[L].astype(float)
            p = WPC_NOMINAL[cat[L]]
            bs = np.mean((p - y) ** 2)
            base = y.mean()
            cand = {"ref=daily base rate": 1 - bs / max(base * (1 - base), 1e-9),
                    "ref=no-risk forecast": 1 - bs / max(np.mean(y ** 2), 1e-9),
                    "ref=long-run base rate": 1 - bs / np.mean((clim_rate - y) ** 2)}
            # within the outlooked area only (cells with any risk)
            m = L & (cat >= 1)
            if m.any():
                ym, pm = obs[m].astype(float), WPC_NOMINAL[cat[m]]
                cand["in-outlook, ref=no-risk"] = 1 - np.mean((pm - ym) ** 2) / max(np.mean(ym ** 2), 1e-9)
            bss_rows.append(dict(valid=v, day=day, site=r.BSS, **cand))
    fc, bs = pd.DataFrame(fc_rows), pd.DataFrame(bss_rows)
    fc.to_csv(OUT / "site_fc.csv", index=False)
    bs.to_csv(OUT / "site_bss.csv", index=False)
    print(f"stored FFG truth vs fresh re-rasterization: mean cell agreement {np.mean(rebuild) * 100:.3f}% over "
          f"{len(rebuild)} day-leads (min {np.min(rebuild) * 100:.2f}%)")
    print("\nPART 1: fractional coverage, ours vs WPC's printed value (rings with >= 3 land cells)")
    g = fc.dropna(subset=["site", "ring"])
    g = g[g.n >= 3]
    for (day, nm), t in g.groupby(["day", "cat"]):
        if len(t) < 3:
            continue
        for col in ("ring", "atleast"):
            e = t[col] - t.site
            print(f"  Day {day} {nm:4s} {col:7s}: n={len(t):3d}  MAE {e.abs().mean():.3f}  bias {e.mean():+.3f}  "
                  f"r {np.corrcoef(t[col], t.site)[0, 1]:.3f}  |err|>0.05 in {int((e.abs() > 0.05).sum())}")
    worst = g.assign(err=(g.ring - g.site).abs()).sort_values("err", ascending=False).head(12)
    print("  largest ring differences:\n" + worst[["valid", "day", "cat", "n", "site", "ring", "err"]].to_string(index=False))
    miss = fc[fc.site.notna() & (fc.n == 0)]
    extra = fc[fc.site.isna() & (fc.n > 0)]
    print(f"  category present on WPC image but absent in our grid: {len(miss)}; present in ours, absent on image: "
          f"{len(extra)}")
    if len(miss):
        print(miss.head(10).to_string(index=False))
    if len(extra):
        print(extra.head(10).to_string(index=False))
    print("\nPART 2: BSS candidates vs printed BSS")
    for c in [c for c in bs.columns if c not in ("valid", "day", "site")]:
        e = bs[c] - bs.site
        print(f"  {c:28s}: n={len(bs)} MAE {e.abs().mean():.3f} bias {e.mean():+.3f} r {np.corrcoef(bs[c], bs.site)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
