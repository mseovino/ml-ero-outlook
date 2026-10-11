"""Verification audit, part 1b: WPC's Day 2/3 verification images use the ~2030Z update ("Issued 21 UTC"), while our
comparisons use the 08Z issuance. Re-score each Day 2/3 image with the 2030Z issuance (fetched from IEM: issued on
valid - (day - 1) days, cycle 20) and compare fractional coverage with the printed values.
    python -m scripts.audit_site_20z
"""
import datetime as dt
import pickle

import numpy as np
import pandas as pd

from ero import config as C, grid, wpc

L = grid.land_mask()
CACHE = C.OUTPUT / "audit" / "wpc_20z_cache.pkl"


def main():
    site = pd.read_csv(C.PROCESSED / "site_scores.csv")
    site = site[(site["product"] == "WPC") & (site.day >= 2)]
    z = np.load(C.PROCESSED / "ufvs_ffg.npz")
    F = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    W08, _ = wpc.load()
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    rows = []
    for r in site.itertuples():
        v, day = int(r.valid), int(r.day)
        if v not in F:
            continue
        issue = dt.date(v // 10000, v // 100 % 100, v % 100) - dt.timedelta(days=day - 1)
        if issue not in cache:
            try:
                cache[issue] = wpc.issued_for(issue, cycle=20)
            except Exception as e:
                print("fetch failed", issue, e)
                cache[issue] = None
        c20 = cache[issue]
        if c20 is None:
            continue
        for k, nm in enumerate(["MRGL", "SLGT", "MDT"], 1):
            sv = getattr(r, nm)
            r20 = L & (c20[day] == k)
            r08 = L & (W08[(v, day)] == k) if (v, day) in W08 else np.zeros(L.shape, bool)
            if pd.isna(sv) or r20.sum() < 3:
                continue
            rows.append(dict(valid=v, day=day, cat=nm, site=sv, n20=int(r20.sum()), fc20=F[v][r20].mean(),
                             n08=int(r08.sum()), fc08=F[v][r08].mean() if r08.sum() >= 3 else np.nan))
    CACHE.write_bytes(pickle.dumps(cache))
    d = pd.DataFrame(rows)
    d.to_csv(C.OUTPUT / "audit" / "site_fc_20z.csv", index=False)
    for (day, nm), t in d.groupby(["day", "cat"]):
        e20 = t.fc20 - t.site
        t8 = t.dropna(subset=["fc08"])
        e08 = t8.fc08 - t8.site
        print(f"Day {day} {nm:4s}: n={len(t):3d} | 2030Z issuance MAE {e20.abs().mean():.3f} r {np.corrcoef(t.fc20, t.site)[0, 1]:.3f} "
              f"|err|>.05 {int((e20.abs() > .05).sum())} | 08Z issuance MAE {e08.abs().mean():.3f} (n={len(t8)})")
    w = d.assign(err=(d.fc20 - d.site).abs()).sort_values("err", ascending=False).head(8)
    print("largest remaining differences (2030Z):\n" + w[["valid", "day", "cat", "n20", "site", "fc20", "err"]].to_string(index=False))


if __name__ == "__main__":
    main()
