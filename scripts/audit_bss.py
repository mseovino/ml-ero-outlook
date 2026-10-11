"""Verification audit, part 2b: which BSS definition reproduces the BSS WPC prints on its ERO verification images?

Erickson et al. (2021, WAF): BSS = 1 - BS(WPC) / BS(UFVS climatology), verification on a 10-km grid. We don't have
WPC's climatology field, so candidates are built from our ST4 > FFG archive (ufvs_ffg.npz, Jun 2024+):
  forecast probabilities: lower bounds (.05/.15/.40/.70), midpoints (.10/.275/.55/.85), our nominal (.10/.27/.55/.80)
  reference: per-cell climatology (all days), per-cell climatology by month, smoothed versions; domain: land / all cells
Prints MAE / correlation against the printed BSS for each combination.
    python -m scripts.audit_bss
"""
import itertools

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid, wpc

L = grid.land_mask()
PROBS = {"lower bounds": [0, .05, .15, .40, .70], "midpoints": [0, .10, .275, .55, .85],
         "our nominal": [.02, .10, .27, .55, .80], "nominal, none=0": [0, .10, .27, .55, .80]}


def main():
    site = pd.read_csv(C.PROCESSED / "site_scores.csv")
    site = site[(site["product"] == "WPC") & site.BSS.notna()]
    W, _ = wpc.load()
    z = np.load(C.PROCESSED / "ufvs_ffg.npz")
    dates, obs = z["dates"], z["obs"].astype(bool)
    F = dict(zip(dates.tolist(), obs))
    mon = dates // 100 % 100
    clim_all = obs.mean(0)
    clim_mon = {m: obs[mon == m].mean(0) for m in np.unique(mon)}
    refs = {"cell clim": lambda v: clim_all,
            "cell clim smoothed": lambda v: ndi.gaussian_filter(clim_all, 2),
            "cell clim by month": lambda v: clim_mon[v // 100 % 100],
            "cell clim by month smoothed": lambda v: ndi.gaussian_filter(clim_mon[v // 100 % 100], 2),
            "domain-mean rate": lambda v: np.full(L.shape, clim_all[L].mean())}
    rows = []
    for r in site.itertuples():
        v, day = int(r.valid), int(r.day)
        if (v, day) not in W or v not in F:
            continue
        o, cat = F[v].astype(float), W[(v, day)]
        row = dict(valid=v, day=day, site=r.BSS)
        for (pn, pv), (rn, rf), dom in itertools.product(PROBS.items(), refs.items(), ("land", "all")):
            M = L if dom == "land" else np.ones(L.shape, bool)
            p = np.array(pv)[cat]
            bs_ref = np.mean((rf(v)[M] - o[M]) ** 2)
            row[f"{pn} | {rn} | {dom}"] = 1 - np.mean((p[M] - o[M]) ** 2) / bs_ref if bs_ref > 0 else np.nan
        rows.append(row)
    d = pd.DataFrame(rows)
    res = []
    for c in [c for c in d.columns if "|" in c]:
        ok = d[c].notna() & np.isfinite(d[c])
        e = d.loc[ok, c] - d.loc[ok, "site"]
        res.append((e.abs().mean(), c, e.mean(), np.corrcoef(d.loc[ok, c], d.loc[ok, "site"])[0, 1], ok.sum()))
    print(f"{len(d)} WPC images with a printed BSS")
    for mae, c, bias, rr, n in sorted(res)[:12]:
        print(f"  MAE {mae:.3f}  bias {bias:+.3f}  r {rr:.3f}  n={n}  {c}")
    print("  ... worst:", sorted(res)[-1][1], f"MAE {sorted(res)[-1][0]:.3f}")


if __name__ == "__main__":
    main()
