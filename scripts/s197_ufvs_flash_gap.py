"""Section 197 (audit): flash flood storm reports missing from UFVS. WPC's LSRFLASH layer is a copy of the USGS gauge layer (section 156).
Are the real reports in another UFVS layer, and what does adding them do to the truth by region and season?
    python -m scripts.s197_ufvs_flash_gap DIR"""
import json
import sys

import numpy as np
import pandas as pd

from ero import config as C, grid, ufvs
from scripts.s193_slight_line import load
from scripts.s194_ufvs_events import ufvs_this_season

near = lambda t: grid.points_within(t.lat.values.astype(float), t.lon.values.astype(float))


def points(layer, v):
    p = ufvs.RAW_DIR / f"{layer}_{v}.geojson"
    if not p.exists():
        return None
    o = []
    for g, _ in ufvs._geometries(json.loads(p.read_text())):
        o += [g["coordinates"]] if g["type"] == "Point" else g["coordinates"] if g["type"] == "MultiPoint" else []
    return np.array([x[:2] for x in o if not (x[0] == 0 and x[1] == 0)], float).reshape(-1, 2)


def main(D):
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    r = r[(r.eroday >= 20240622)]
    # 1. are the reports in any UFVS point layer (same place within .02 deg)?
    n = dict.fromkeys(("FLASH FLOOD", "FLOOD"), 0)
    hit = {(t, l): 0 for t in n for l in ("LSRFLASH", "LSRREG", "USGS")}
    for v, x in r[r.typetext.isin(n)].groupby("eroday"):
        P = {l: points(l, v) for l in ("LSRFLASH", "LSRREG", "USGS")}
        if P["LSRREG"] is None:
            continue
        for t, y in x.groupby("typetext"):
            n[t] += len(y)
            for l, p in P.items():
                if p is not None and len(p):
                    d = np.abs(y[["lon", "lat"]].values.astype(float)[:, None] - p[None]).max(-1).min(1)
                    hit[t, l] += int((d < .02).sum())
    for t in n:
        print(f"{t} reports since 2024-06-22: {n[t]}; found in " + ", ".join(f"{l} {hit[t, l] / max(n[t], 1):.0%}" for l in ("LSRFLASH", "LSRREG", "USGS")))
    # 2. truth with the real flash flood reports added
    FL = {int(d): near(x) for d, x in r[r.cause == "flash_rain"].groupby("eroday")}
    F, P, F2, P2, REG = load(D)
    land = np.load(f"{D}/live_45.npz")["land"]
    q = np.load(C.PROCESSED / "s188_preds.npz")
    U = {}
    for v in np.unique(q["v"]):
        s = q["v"] == v
        g = np.full(land.size, np.nan)
        g[q["cell"][s]] = q["yo"][s]
        U[int(v)] = g.reshape(land.shape)
    U = {k: np.nan_to_num(a) > 0 for k, a in U.items()}
    z = np.zeros(land.shape, bool)
    i, j = np.indices(land.shape)
    lat, lon = 50 - .5 * i, -125 + .5 * j
    B = {**REG, "PNW box": land & (lat >= 45) & (lon <= -120)}
    W = REG["Pacific rest"] | REG["WEST other"]
    B["  S CA"], B["  AZ/NM"] = W & (lon <= -114.5) & (lat < 37.5), W & (lon > -114.5) & (lat < 37)
    print("\nUFVS cells without / with the reports, and the share missing, valid days 7/2025-9/2026")
    for b, R in B.items():
        o = []
        for lab, mo in (("Oct-May", (10, 11, 12, 1, 2, 3, 4, 5)), ("Jun-Sep", (6, 7, 8, 9))):
            a = c = 0
            for v, u in U.items():
                if v // 100 % 100 in mo and v <= 20260930:
                    a += (u & R).sum()
                    c += ((u | FL.get(v, z)) & R).sum()
            o.append(f"{lab} {a} -> {c} ({1 - a / max(c, 1):.0%} missing)")
        print(f"  {b:13s} " + " | ".join(o))
    # 3. section 194 / 196 observed frequencies again
    U2 = {k: np.asarray(a) > 0 for k, a in ufvs_this_season(D).items() if k <= int(r.eroday.max())}
    print("\nDays 4-5 cells the x1.5 raise would add: observed on UFVS -> with the reports (Slight needs 15%)")
    B["  N CA"] = W & (lon <= -119) & (lat >= 37.5) & (lat < 42)
    for lab, f, u in (("last season", {k: v for k, v in F.items() if k[0] // 100 % 100 not in (6, 7, 8, 9)}, U), ("this season to 11/29", F2, U2)):
        for b in ("  S CA", "  AZ/NM", "  N CA"):
            x = []
            for k, g in f.items():
                if k[1] in (4, 5) and k[0] in u:
                    m = (g * 1.5 >= .15) & (g < .15) & (g >= .05) & B[b]
                    x.append(np.stack([u[k[0]][m], (u[k[0]] | FL.get(k[0], z))[m]]))
            x = np.concatenate(x, 1)
            print(f"  {lab:20s} {b.strip():6s} n{x.shape[1]:4d} {x[0].mean():.0%} -> {x[1].mean():.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
