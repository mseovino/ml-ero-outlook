"""Rough sensitivity check: would the 63 days missing from WPC's UFVS GeoJSON flip ML vs WPC?

Truth on the missing days comes from WPC's "Verification Only" images (ero/ufvs_img.py; ~3-5 pts SLGT-coverage error
per day, so this is a sensitivity check, not a score). v1.0 = 2025 forward test + 2026 predictions, Days 1-3.
WPC best-case probabilities and the climatology reference are fitted on the normal (GeoJSON) days and then applied
unchanged to the missing days.
"""
import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, grid, ufvs_img, verify

K = ["init", "day", "iy", "ix"]


def main():
    a = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    b = pd.read_parquet(C.OUTPUT / "sealed_2026" / "blend_pred_2026.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    df = pd.concat([a, b], ignore_index=True)
    df = df[df.wpc_cat >= 0].copy()
    df["p_ml"] = verify.smooth_oof(df)
    z = np.load(C.PROCESSED / "ufvs_v2.npz")
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    missing = sorted(v for v in df.valid.unique() if v not in U)
    print(f"{len(missing)} valid days in the ML sample have no GeoJSON; digitizing their images", flush=True)
    for v in missing:
        g = ufvs_img.rasterize(dt.datetime.strptime(str(v), "%Y%m%d").date(), layers=("ffg", "ari", "lsr", "usgs"))
        if g is not None:
            U[v] = g
    df = df[df.valid.isin(list(U))].copy()
    lab = np.empty(len(df), np.int8)
    for v, idx in df.groupby("valid").indices.items():
        lab[idx] = U[v][df.iy.values[idx], df.ix.values[idx]]
    df["label"] = lab
    df["missing"] = df.valid.isin(missing)
    normal = df[~df.missing]
    df["clim"] = verify._climatology(df)  # per-gridpoint monthly frequency (includes the missing days' labels)
    rec = normal.groupby([normal.valid // 10000, "day", "wpc_cat"]).label.mean()
    df["p_wpc"] = [rec.get((v // 10000, d, c), np.nan) for v, d, c in zip(df.valid, df.day, df.wpc_cat)]
    y = df.label.astype(float)
    df["e_ml"], df["e_w"], df["e_c"] = (df.p_ml - y) ** 2, (df.p_wpc - y) ** 2, (df.clim - y) ** 2
    land = grid.land_mask()
    for day in (1, 2, 3):
        d = df[df.day == day]
        per = d.groupby(["valid", "missing"])[["e_ml", "e_w", "e_c"]].sum().reset_index()
        m = per[per.missing]
        s = lambda t: (1 - t.e_ml.sum() / t.e_c.sum(), 1 - t.e_w.sum() / t.e_c.sum())
        ml_n, w_n = s(per[~per.missing])
        ml_a, w_a = s(per)
        ml_m, w_m = s(m) if len(m) else (np.nan, np.nan)
        print(f"Day {day}: normal days ({(~per.missing).sum()}) ML {ml_n:.3f} vs WPC {w_n:.3f} | missing days "
              f"({len(m)}) ML {ml_m:.3f} vs WPC {w_m:.3f}, ML better on {np.mean(m.e_ml < m.e_w):.0%} of them | "
              f"all days ML {ml_a:.3f} vs WPC {w_a:.3f}", flush=True)
        big = m.sort_values("e_c", ascending=False).head(8)
        print("   biggest missing days (ML BS-WPC BS, negative = ML better): " + ", ".join(
            f"{v} ({(r.e_ml - r.e_w) / r.e_c:+.2f})" for v, r in zip(big.valid, big.itertuples())), flush=True)


if __name__ == "__main__":
    main()
