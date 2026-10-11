"""Verification audit, part 3: is everything aligned in time? Score WPC's 08Z outlook and the ML base model (v1.0
leave-one-out predictions, as used in fitting) against the truth shifted by -2..+2 days, Days 1-3. With correct
alignment, skill must peak sharply at shift 0 for both, at every lead.
    python -m scripts.audit_timing
"""
import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C
from ero.verify import WPC_NOMINAL
from scripts.fit_v12 import load


def shifted(v, k):
    d = dt.date(v // 10000, v // 100 % 100, v % 100) + dt.timedelta(days=k)
    return int(f"{d:%Y%m%d}")


def main():
    df, _ = load("v10")
    z = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    U = dict(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    out = []
    for day in (1, 2, 3):
        t = df[df.day == day]
        iy, ix, vv = t.iy.values, t.ix.values, t.valid.values
        pw, pm = WPC_NOMINAL[t.wpc_cat.values], t.p_base.values
        for k in (-2, -1, 0, 1, 2):
            y = np.full(len(t), np.nan)
            for v, idx in pd.Series(np.arange(len(t))).groupby(vv).indices.items():
                s = shifted(int(v), k)
                if s in U:
                    y[idx] = U[s][iy[idx], ix[idx]]
            ok = ~np.isnan(y)
            yy = y[ok]
            base = yy.mean()
            ref = np.mean((base - yy) ** 2)
            out.append(dict(day=day, shift=k, n=int(ok.sum()),
                            bss_wpc=1 - np.mean((pw[ok] - yy) ** 2) / ref,
                            bss_ml=1 - np.mean((pm[ok] - yy) ** 2) / ref,
                            corr_ml=np.corrcoef(pm[ok], yy)[0, 1]))
    d = pd.DataFrame(out)
    print(d.round(4).to_string(index=False))
    for day, g in d.groupby("day"):
        best_w, best_m = g.loc[g.bss_wpc.idxmax(), "shift"], g.loc[g.bss_ml.idxmax(), "shift"]
        print(f"Day {day}: best shift WPC {best_w:+d}, ML {best_m:+d} -> {'OK' if best_w == 0 and best_m == 0 else 'CHECK'}")


if __name__ == "__main__":
    main()
