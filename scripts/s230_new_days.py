"""Section 230 (b): the frozen recipe on days after 12-19, preliminary truth without the IEM archive.
    V2A_TAG=2run python -m scripts.s230_new_days"""
import datetime as dt

import numpy as np
import requests
from shapely import box, intersects, make_valid
from shapely.geometry import shape

from ero import config as C, grid, provisional
from scripts import refs_last as R
from scripts.s124_pp import pp_v5
from scripts.s226_hrrr_last import PR, ratio, vd

L, DAYS, UTC = R.L, (20261220, 20261221, 20261222), dt.timezone.utc
cells, out = box(grid.LON2D - .25, grid.LAT2D - .25, grid.LON2D + .25, grid.LAT2D + .25), []


def warnings():
    """{valid: grid} of flash flood warnings from the NWS feed; the day holds the larger part of the warning. Times carry an offset."""
    g, url, n = {v: np.zeros_like(L) for v in DAYS}, "https://api.weather.gov/alerts", 0
    q = {"event": "Flash Flood Warning", "start": "2026-12-20T00:00:00Z", "end": "2026-12-23T14:00:00Z", "limit": 500}
    while url:
        r = requests.get(url, params=q, headers={"User-Agent": "ero-briefing-client"}, timeout=40)
        r.raise_for_status()
        j = r.json()
        for f in j["features"]:
            p = f["properties"]
            if not f["geometry"] or p["messageType"] == "Cancel":
                continue
            a, b = (dt.datetime.fromisoformat(x).astimezone(UTC) for x in (p.get("onset") or p["effective"], p.get("ends") or p["expires"]))
            v = int((a + (b - a) / 2 - dt.timedelta(hours=12)).strftime("%Y%m%d"))
            if v in g:
                g[v] |= intersects(cells, make_valid(shape(f["geometry"])))
                n += 1
        url, q = j.get("pagination", {}).get("next") if len(j["features"]) == 500 else None, None
    return {v: x & L for v, x in g.items()}, n


W, n = warnings()
U, P = {}, {}
for v in DAYS:
    t = provisional.truth(dt.datetime.strptime(str(v), "%Y%m%d").date())
    z0 = np.zeros_like(L)
    U[v] = ((t["obs"] if t else z0) | W[v]) & L
    c = pp_v5(W[v], W[v], z0, z0, W[v], z0)[1]
    P[v] = np.where(c > 4, 0, c)
    out.append(f"{v}: warned cells {W[v].sum()}, UFVS or warned {U[v].sum()} ({t['source'] if t else 'none'}), prelim PP Slight+ {(P[v] >= 2).sum()}, Moderate+ {(P[v] >= 3).sum()}")
out.append(f"{n} warnings and updates read")
A = np.load(PR / "s217" / "finished.npz")
T, best = {}, {}
for run in R.RUNS:
    d, kind = int(run[1]), {"d": "live", "o": "live", "u": "16z", "m": "u20"}[run[0]]
    for v in DAYS:
        s = vd(v, 1 - d)
        k = f"{kind}_{s}_{d}"
        if k not in A.files:
            continue
        if run == "o3":
            from scripts.s200_rrfs_d2 import rain
            with np.load(PR / "rrfs_hourly" / f"rrfs_{s}.npz") as z:
                r = rain(z["d3_mean"], z["d3_max"])
            f = np.load(PR / "ffg" / f"ffg_{s}.npz") if (PR / "ffg" / f"ffg_{s}.npz").exists() else None
            sig, src = (None if f is None or r is None else ratio(r["pk1"], r["pk3"], f["ffg1"], f["ffg3"])), "rrfs"
        else:
            h = "12" if run[0] in "um" else "00"
            q = next((p for p in (PR / n / f"refs_{s}{h}.npz" for n in ("refs", "refs_s215", "refs_s221")) if p.exists() and R.refs_signal(p, *R.HOURS[run]) is not None), None)
            sig, src = (R.refs_signal(q, *R.HOURS[run]) if q else None), "refs"
        if sig is None:
            out.append(f"{run} valid {v}: no signal")
            continue
        M = {"live": A[k], "new": R.apply(run, A[k], sig, v, source=src), "new+MDT": R.apply(run, A[k], sig, v, moderates=True, source=src)}
        row = []
        for nm, g in M.items():
            x = np.nan_to_num(g)
            b = (x >= .15) & L
            c = np.array([[(b & o).sum(), b.sum(), o.sum()] for o in (W[v], U[v], P[v] >= 2)], float)
            m = (x >= .40) & L
            e = ((x - U[v])[L] ** 2).sum()
            T.setdefault(nm, []).append((run, c, e, m.sum(), (m & W[v]).sum()))
            row.append(f"{nm} {int(c[0, 1])} drawn, warned {int(c[0, 0])}/{int(c[0, 2])}, UFVS {int(c[1, 0])}/{int(c[1, 2])}, MDT {m.sum()}")
        out.append(f"{run} valid {v}: " + " | ".join(row))
csi = lambda q: q[0] / max(q[1] + q[2] - q[0], 1)
for nm, x in T.items():
    c = sum(r[1] for r in x)
    out.append(f"ALL {len(x)} maps, {nm:8s}: Slight CSI vs warnings {csi(c[0]):.3f}, UFVS {csi(c[1]):.3f}, prelim PP {csi(c[2]):.3f}; drawn {c[0, 1]:.0f}, warned inside {c[0, 0]:.0f} of {c[0, 2]:.0f}; Brier {sum(r[2] for r in x):.1f}; Moderate cells {sum(r[3] for r in x)}, warned {sum(r[4] for r in x)}")
print("\n".join(out))
(C.OUTPUT / "s230_new.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
