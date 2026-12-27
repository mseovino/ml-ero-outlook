"""Numbers behind the charts on the site's Scores tab: our map and WPC's outlook on the same days, against observed flooding (UFVS) and PP.
    V2A_TAG=2run python -m scripts.score_record        -> scripts/map_assets/score_record.json
Days to 2026-10-13: our maps rebuilt with today's rules (case_table rerun); after that the maps as they are on the site (new runs are fetched from it, three grids a day kept in
data/processed/score_site/). Only days with all four on file. Run it again when PP and UFVS are final for more days, then commit the file."""
import base64
import datetime as dt
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
import requests

from ero import config as C, grid
from scripts import case_table as T

L = grid.land_mask()
SITE, KEEP, LIVE = "https://mseovino.github.io/ml-ero-site/map/", C.PROCESSED / "score_site", 20261014
OUT = Path(__file__).with_name("map_assets") / "score_record.json"
# the regions used in ERO verification: name, south, north, west, east. A cell on a shared line is counted once, in the region north or east of it
REGIONS = (("West Coast", 32, 49, -125, -117), ("Southwest", 28, 42, -117, -104), ("Inter-Mountain West", 42, 49, -117, -104), ("Northern Plains", 38, 49, -104, -85), ("Southern Plains", 24, 38, -104, -90),
           ("Southeast", 24, 38, -90, -75), ("Northeast", 38, 49, -85, -66))
# the pieces that are counted: the West Coast in two at 42N, the others whole
PIECES = ("California", "Oregon and Washington") + tuple(r[0] for r in REGIONS[1:])


b64 = lambda a: base64.b64encode(np.asarray(a).astype(np.uint8).tobytes()).decode()


def pieces():
    """Piece number of each land cell, 255 elsewhere."""
    la, lo = np.meshgrid(50 - .5 * np.arange(L.shape[0]), -125 + .5 * np.arange(L.shape[1]), indexing="ij")
    a = np.full(L.shape, 255, np.uint8)
    for i, (_, s, n, w, e) in enumerate(REGIONS):
        a[L & (la >= s) & ((la < n) | (n == 49)) & (lo >= w) & (lo < e)] = i + 1        # 49.5N, one cell in Minnesota, goes with the Northern Plains
    a[(a == 1) & (la < 42)] = 0
    assert (a[L] < 8).all()
    return a


def counts(f, p, u, a):
    """Boxes by forecast category (5) x PP category (5) x flooded or not (2) inside a."""
    return np.bincount((f[a] * 10 + p[a] * 2 + u[a]).astype(int), minlength=50)


def fetch(run):
    """First guess (%) and WPC 08Z categories of one run on the site, kept as a small file."""
    f = KEEP / f"{run}.npz"
    if not f.exists():
        r = requests.get(f"{SITE}{run}.json", timeout=120, headers={"User-Agent": "ero-briefing-client"})
        r.raise_for_status()
        o, dec = {}, lambda q: np.frombuffer(base64.b64decode(q["grid"]), np.uint8).reshape(L.shape)
        for d, q in r.json()["days"].items():
            v = q["valid"].replace("-", "")
            if q["fields"].get("fg_imp"):
                o[f"fg_{v}_{d}"] = dec(q["fields"]["fg_imp"])
            if "08Z" in q.get("wpc", {}):
                o[f"wpc_{v}_{d}"] = dec(q["wpc"]["08Z"])
        np.savez_compressed(f, **o)
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def maps():
    """(ours, WPC) by (valid, lead)."""
    z = np.load(C.PROCESSED / "s300" / "rerun.npz")
    O = {tuple(map(int, k.split("_"))): z[k] for k in z.files}
    O = {k: g for k, g in O.items() if k[0] < LIVE}
    w = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(w["valid"], w["day"], w["cat"]) if v < LIVE}
    KEEP.mkdir(parents=True, exist_ok=True)
    runs = requests.get(f"{SITE}inits.json", timeout=60, headers={"User-Agent": "ero-briefing-client"}).json()["runs"]
    today = f"{dt.datetime.now(dt.timezone.utc):%Y%m%d}"
    with ThreadPoolExecutor(4) as ex:
        for o in ex.map(fetch, [r["init"] for r in runs if r["init"] < today and not r.get("early")]):      # today's run can still change
            for k, g in o.items():
                n, v, d = k.split("_")
                if int(v) >= LIVE:
                    (O if n == "fg" else W)[int(v), int(d)] = np.where(g == 255, 0, g / 100.) if n == "fg" else np.where(g > 4, 0, g).astype(np.uint8)
    return O, W


def _seen(v):
    """UFVS flood reports and gauges of one day (both already spread to 40 km)."""
    from ero import ufvs
    o = np.zeros(L.shape, bool)
    for q in ("LSRREG", "USGS"):
        try:
            g = ufvs._rasterize_day(dt.date(v // 10000, v // 100 % 100, v % 100), [q])
        except Exception:      # a day without that layer
            g = None
        if g is not None:
            o |= np.asarray(g) > 0
    return v, o & L


def seen(vs):
    """{valid: flooding that somebody saw or a gauge measured, within 40 km}: rain-caused flood and flash flood reports, or gauges (section 318)."""
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    from ero import grid
    f = KEEP.parent / "seen_ufvs.npz"
    G = {}
    if f.exists():
        with np.load(f) as z:
            G = dict(zip(z["v"].tolist(), z["g"]))
    new = [v for v in vs if v not in G]
    if new:
        with ProcessPoolExecutor(4) as ex:
            G.update(ex.map(_seen, new, chunksize=8))
        np.savez_compressed(f, v=np.array(sorted(G)), g=np.array([G[v] for v in sorted(G)]))
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet", columns=["eroday", "lat", "lon", "cause"])
    r = r[r.cause.isin(["flash_rain", "flood_rain"]) & r.eroday.isin(vs)]
    I = {int(v): grid.points_within(g.lat.to_numpy(float), g.lon.to_numpy(float)) for v, g in r.groupby("eroday")}
    return {v: (G[v] | I[v]) & L if v in I else G[v] for v in vs}


def main():
    from scripts.pp_live import PP_VERSION
    from scripts.s200_score import truth
    from scripts.s253_ne_moderates import full_truth
    O, W = maps()
    P = {int(v): c for v, c in full_truth().items() if v > 20250701}
    U = truth()[0]
    area = pieces()
    ks = sorted(k for k in O if k in W and k[0] in P and k[0] in U)
    S, Z = seen(sorted({v for v, _ in ks})), {}      # Z: boxes by category (5) where the flooding was seen
    N = {}                                  # {"lead|season|area": [ours 50, WPC 50]}, season 0 = October-May, 1 = June-September
    for v, d in ks:
        f, w, p, u = T.cats(O[v, d]), np.where(L, np.minimum(W[v, d], 4), 0), np.where(L, np.minimum(P[v], 4), 0), (U[v] & L).astype(int)
        s = int(v // 100 % 100 in (6, 7, 8, 9))
        for i in range(len(PIECES)):
            r = N.setdefault(f"{d}|{s}|{i}", [np.zeros(50, int), np.zeros(50, int)])
            r[0] += counts(f, p, u, area == i)
            r[1] += counts(w, p, u, area == i)
            q, m = Z.setdefault(f"{d}|{s}|{i}", [np.zeros(5, int), np.zeros(5, int)]), (area == i) & S[v]
            q[0] += np.bincount(f[m].astype(int), minlength=5)
            q[1] += np.bincount(w[m].astype(int), minlength=5)
    # share of forecasts with a Slight or higher at each cell, in steps of 0.2%: "lead group|season": first guess, WPC, PP, observed flooding
    freq = {}
    for g, ds in (("13", (1, 2, 3)), ("45", (4, 5))):
        for s in (0, 1):
            k = [q for q in ks if q[1] in ds and int(q[0] // 100 % 100 in (6, 7, 8, 9)) == s]
            x = [np.mean([T.cats(O[q])[L] >= 2 for q in k], 0), np.mean([W[q][L] >= 2 for q in k], 0), np.mean([P[q[0]][L] >= 2 for q in k], 0), np.mean([U[q[0]][L] for q in k], 0)]
            freq[f"{g}|{s}"] = [b64(np.minimum(np.round(y * 500), 255)) for y in x]
    top = lambda c: max((k for k in (1, 2, 3, 4) if (c >= k).sum() >= 1), default=0)
    days = {}
    for v, d in ks:
        r = days.setdefault(v, [["-"] * 5, ["-"] * 5, top(np.where(L, P[v], 0))])
        r[0][d - 1], r[1][d - 1] = str(top(T.cats(O[v, d]))), str(top(np.where(L, W[v, d], 0)))
    nmaps = {f"{d}|{s}": sum(1 for v, e in ks if e == d and int(v // 100 % 100 in (6, 7, 8, 9)) == s) for d in range(1, 6) for s in (0, 1)}
    out = {"built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"), "first": ks[0][0], "last": ks[-1][0], "pp": PP_VERSION, "live_from": LIVE, "pieces": PIECES, "regions": [[r[0], [0, 1] if i == 0 else [i + 1]] for i, r in enumerate(REGIONS)], "parts": [[PIECES[0], [0]], [PIECES[1], [1]]], "maps": nmaps, "area": b64(area), "freq": freq,
           "counts": {k: [x.tolist() for x in r] for k, r in N.items()}, "seen": {k: [x.tolist() for x in r] for k, r in Z.items()}, "days": {str(v): ["".join(r[0]), "".join(r[1]), r[2]] for v, r in days.items()}}
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(OUT, OUT.stat().st_size, "bytes;", len(ks), "maps,", len(days), "days", ks[0][0], ks[-1][0])
    return out


if __name__ == "__main__":
    main()
