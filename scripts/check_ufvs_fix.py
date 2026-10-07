"""Compare ring fractional coverage from our scorer (old vs corrected UFVS rasterization) with WPC's site values."""
import numpy as np
import pandas as pd

from ero import config as C, grid, wpc

site = pd.read_csv(C.PROCESSED / "site_scores.csv")
site = site[(site["product"] == "WPC") & (site.day == 1)]
cats, _ = wpc.load()
land = grid.land_mask()
truth = {}
for tag, f in (("old", "ufvs.npz"), ("new", "ufvs_v2.npz")):
    z = np.load(C.PROCESSED / f)
    truth[tag] = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
rows = []
for _, r in site.iterrows():
    v = int(r.valid)
    if (v, 1) not in cats or v not in truth["new"]:
        continue
    cat = cats[(v, 1)]
    for k, name in enumerate(["MRGL", "SLGT", "MDT", "HIGH"], 1):
        ring = (cat == k) & land
        if ring.sum() < 3 or pd.isna(r[name]):
            continue
        rows.append(dict(valid=v, cat=name, n=int(ring.sum()), site=r[name],
                         old=truth["old"][v][ring].mean(), new=truth["new"][v][ring].mean()))
df = pd.DataFrame(rows)
print(f"{len(df)} (date, category) rings over {df.valid.nunique()} dates")
for name, g in df.groupby("cat", sort=False):
    print(f"{name:5s} n={len(g):3d}  mean site {g.site.mean():.3f}  old {g.old.mean():.3f}  new {g.new.mean():.3f}   "
          f"MAE old {np.abs(g.old - g.site).mean():.3f}  new {np.abs(g.new - g.site).mean():.3f}   "
          f"corr old {np.corrcoef(g.old, g.site)[0, 1]:.2f} new {np.corrcoef(g.new, g.site)[0, 1]:.2f}")
