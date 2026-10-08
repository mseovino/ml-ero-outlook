"""High-end (Moderate+) days where the ML did notably better than WPC, re-picked on the frozen-masked full UFVS truth.

Sample: v1.0 2025 forward test + 2026, Days 1-3. A day qualifies if WPC or the ML had MDT+, or it verified like a
Moderate (practically perfect >= 40%), with real flooding (> 1% of land cells). Days with notable frozen
precipitation among the observed cells (> 10% of them in mostly-frozen cells) are dropped as a second safeguard.
WPC's CSU-MLP score for the same day (from WPC's own images, where available) is listed for reference; note WPC's
site scores CSU and WPC against different observation sets, so those numbers aren't directly comparable to ours.
"""
import datetime as dt
import os

os.environ["ERO_UFVS_PATH"] = os.path.join("data", "processed", "ufvs_v2_masked.npz")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ero import config as C, grid, verify  # noqa: E402
from scripts.frozen_mask import FROZEN_SHARE, cell_frozen  # noqa: E402
from scripts.report_data import THR, practically_perfect  # noqa: E402

K = ["init", "day", "iy", "ix"]


def main():
    a = pd.read_parquet(C.PROCESSED / "v3" / "blend_clean_pred.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    b = pd.read_parquet(C.OUTPUT / "sealed_2026" / "blend_pred_2026.parquet", columns=K + ["valid", "wpc_cat", "prob"])
    df = pd.concat([a, b], ignore_index=True)
    df = df[df.wpc_cat >= 0].copy()
    df["prob_s"] = verify.smooth_oof(df)
    df = verify._apply_ufvs_truth(df)
    df["clim"] = verify._climatology(df)
    df["recal"] = df.groupby([df.valid // 10000, "day", "wpc_cat"]).label.transform("mean")
    df["ml_cat"] = np.searchsorted(THR, df.prob_s.to_numpy(), side="right")
    y = df.label.astype(float)
    df["e_ml"], df["e_w"], df["e_c"] = (df.prob_s - y) ** 2, (df.recal - y) ** 2, (df.clim - y) ** 2
    per = df.groupby(["valid", "day"]).agg(e_ml=("e_ml", "sum"), e_w=("e_w", "sum"), e_c=("e_c", "sum"),
                                           obs=("label", "mean"), wmax=("wpc_cat", "max"),
                                           mlmax=("ml_cat", "max")).reset_index()
    per["pp"] = per.valid.map(practically_perfect())
    per["bss_ml"], per["bss_wpc"] = 1 - per.e_ml / per.e_c, 1 - per.e_w / per.e_c
    per["diff"] = per.bss_ml - per.bss_wpc
    hi = per[((per.wmax >= 3) | (per.mlmax >= 3) | (per.pp >= 0.4)) & (per.obs > 0.01)].copy()
    # second safeguard: frozen share among the (unmasked) observed cells
    z = np.load(C.PROCESSED / "ufvs_v2.npz")
    Uraw = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    land = grid.land_mask()
    fz = {}
    for v in hi.valid.unique():
        f = cell_frozen(dt.datetime.strptime(str(v), "%Y%m%d").date())
        g = Uraw.get(v, np.zeros_like(land)) & land
        fz[v] = float((f[g] > FROZEN_SHARE).mean()) if (f is not None and g.any()) else np.nan
    hi["frozen_share"] = hi.valid.map(fz)
    hi = hi[~(hi.frozen_share > 0.10)]
    site = pd.read_csv(C.PROCESSED / "site_scores.csv")
    csu = site[site["product"] == "CSU_UFVS"].set_index(["valid", "day"]).BSS
    wsite = site[site["product"] == "WPC"].set_index(["valid", "day"]).BSS
    hi["csu_site_bss"] = [csu.get((v, d), np.nan) for v, d in zip(hi.valid, hi.day)]
    hi["wpc_site_bss"] = [wsite.get((v, d), np.nan) for v, d in zip(hi.valid, hi.day)]
    cols = ["valid", "day", "obs", "pp", "wmax", "mlmax", "bss_ml", "bss_wpc", "diff", "frozen_share",
            "wpc_site_bss", "csu_site_bss"]
    pd.set_option("display.width", 250)
    print(f"{len(hi)} high-end (valid, lead) pairs after the frozen safeguard\n")
    print("ML notably better than WPC:\n", hi.sort_values("diff", ascending=False)[cols].head(15).round(3).to_string(index=False))
    hi[cols].to_csv(C.OUTPUT / "highend_cases_masked.csv", index=False)


if __name__ == "__main__":
    main()
