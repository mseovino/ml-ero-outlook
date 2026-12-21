"""Section 190 candidate rule on our own maps (description): Oct-May, Pacific Northwest, a SLGT+ cell on ground below its 70th-percentile soil
moisture is shown at .14. Backtest through the live chain vs PP v5.3, and this season's published maps vs provisional PP.
    python -m scripts.s190c_pnw_rule [live grids npz]"""
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

from scripts import s114_scorecard as S
from scripts.s190_pnw_soil import region

COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def soil_fetch(v, d):
    from scripts.east_cool import gate_inputs
    ini = (dt.datetime.strptime(str(v), "%Y%m%d") - dt.timedelta(d - 1)).strftime("%Y%m%d")
    for _ in range(3):
        try:
            return gate_inputs(ini, [d])[d][1]
        except Exception:
            pass
    return None


def main(live=None):
    from ero import config as C
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import pp_backtest
    R = region()
    t = ds.dataset("data/processed/dataset_d15m.parquet").to_table(
        columns=["soilw", "iy", "ix", "day", "valid"], filter=(pc.field("iy") <= 10) & (pc.field("ix") <= 10)).to_pandas()
    t["v"] = t["valid"].astype(str).str.replace("-", "").str[:8].astype(int)
    t = t[(t.v // 100 % 100).isin(COOL) & np.isfinite(t.soilw)]
    q70 = np.full(R.shape, np.nan)
    g = t[t.day == 4].groupby(["iy", "ix"]).soilw.quantile(.7)
    q70[[int(a) for a, _ in g.index], [int(b) for _, b in g.index]] = g.values
    print("70th percentile from", t.v.min(), t.v.max(), "| region cells without it", int((R & np.isnan(q70)).sum()))
    s = {}
    for (v, d), x in t[t.v >= 20250702].groupby(["v", "day"]):
        a = np.full(R.shape, np.nan)
        a[x.iy.astype(int), x.ix.astype(int)] = x.soilw
        s[int(v), int(d)] = a

    def score(name, F, P, leads):
        need = [k for k in F if k not in s and ((np.nan_to_num(F[k]) >= .15) & R).any()]
        with ThreadPoolExecutor(5) as ex:
            for k, a in zip(need, ex.map(lambda k: soil_fetch(*k), need)):
                if a is not None:
                    s[k] = a
        print(f"\n{name}: soil fetched for {len(need)}, still missing {sum(k not in s for k in need)}")
        for lab, ld in leads:
            n = {"now": np.zeros(5), "rule": np.zeros(5)}
            ev = []
            for k in sorted(F):
                if k[1] not in ld:
                    continue
                f, p = np.nan_to_num(F[k]), np.asarray(P[k[0]])
                p = np.where(p > 4, 0, p)
                a = f >= .15
                b = a & ~(s[k] < q70) if k in s else a
                for nm, m in (("now", a & R), ("rule", b & R)):
                    n[nm] += m.sum(), (m & (p >= 2)).sum(), ((p >= 2) & R).sum(), (m & (p >= 1)).sum(), m.sum() >= 5
                if (a & R).sum() >= 5:
                    ev.append(f"{k[0]}D{k[1]}:{(a & R).sum()}->{(b & R).sum()}({(a & R & (p >= 2)).sum()}->{(b & R & (p >= 2)).sum()})")
            for nm, c in n.items():
                print(f"  {lab} {nm:4s} SLGT+ cells {c[0]:4.0f} | on PP SLGT+ {c[1]:3.0f} of {c[2]:.0f} | on PP MRGL+ {c[3]:3.0f} | CSI {c[1] / max(c[0] + c[2] - c[1], 1):.3f} | bias {c[0] / max(c[2], 1):.2f} | days with 5+ cells {c[4]:.0f}")
            if ld != (1, 2, 3):
                print("    cells now->rule (hits now->rule):", " ".join(ev))

    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    model["rules"].pop("guard_R", None)
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    ks = [k for k in ML if 20250702 <= k[0] <= 20260930 and k in GC and k[0] // 100 % 100 in COOL]
    P = pp_backtest({k[0] for k in ks})
    ks = [k for k in ks if k[0] in P]
    AI, SV = aifs_grids([k for k in ks if k[1] <= 3]), sev_grids()
    F = {k: shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model) for k in ks}   # Days 1-3 without the later 176 / 178 steps
    LD = (("Days 4-5", (4, 5)), ("Days 1-3", (1, 2, 3)))
    score("Backtest vs PP v5.3", F, P, LD)
    if live:
        z = np.load(live)
        P2 = {int(k[3:]): z[k] for k in z.files if k.startswith("pp_")}
        F2 = {(int(k.split("_")[2]), int(k.split("_")[3])): z[k] for k in z.files if k.startswith("fg_imp_") and "pre" not in k}
        score("This season, published maps vs provisional PP (context)", {k: f for k, f in F2.items() if k[0] in P2}, P2, LD)


if __name__ == "__main__":
    main(*sys.argv[1:2])
