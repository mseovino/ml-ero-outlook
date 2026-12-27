"""Section 300: the case archive as one self-contained HTML file (VALIDATION.md 300). Not on the site; a local draft for the forecaster.
    V2A_TAG=2run S251_DIR=s251d python -m scripts.case_archive update   -> everything below in order, after any change to the map rules or PP: the same cases (scripts/case_list.json), new maps and labels
    V2A_TAG=2run python -m scripts.case_archive reports        -> data/processed/s300/reports.json  (storm reports of the cases; one IEM request per day after 11/29/2026)
    V2A_TAG=2run python -m scripts.case_archive build SITE_MAP -> output/case_archive.html          (after case_table rerun and pick)
Page: scripts/case_page.html. Our maps, WPC's 08Z outlooks, CSU-MLP ("ari" version, 00Z), UFVS layers and PP v5.6; WPC and CSU are shown for context, never used by the model."""
import base64
import datetime as dt
import gzip
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C, grid
from scripts.case_table import D, L, SEASON, areas, cats, everything, live

LEV, CAT = [.05, .15, .25, .40, .55, .70, 1.01], (.5, 1.5, 2.5, 3.5)
NAME = ["nothing", "Marginal", "Slight", "Moderate", "High"]
day = lambda v: dt.datetime.strptime(str(v), "%Y%m%d")
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def reports():
    """Rain-caused flood reports by case (lat, lon, flash 0/1, serious 0/1, county, state)."""
    import pandas as pd
    from scripts.pp_live import _lsr_rows, classify
    V = [c["valid"] for c in json.loads((D / "cases.json").read_text())]
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    old = json.loads((D / "reports.json").read_text()) if (D / "reports.json").exists() else {}   # delete the file to ask again (days that were not final)
    new = [day(v).date() for v in V if v > 20261128 and str(v) not in old]
    r = r[r.eroday <= 20261128]
    if new:
        r = pd.concat([r, classify(_lsr_rows(new), min(new), max(new))])
    r = r[r.cause.isin(["flash_rain", "flood_rain"])]
    out = {k: x for k, x in old.items() if int(k) in V}
    for v in V:
        if str(v) in out:
            continue
        q = r[r.eroday == v]
        out[str(v)] = [[round(float(a), 2), round(float(o), 2), int(c == "flash_rain"), int(s >= 2), str(k).title(), str(t)] for a, o, c, s, k, t in zip(q.lat, q.lon, q.cause, q.sev, q.county, q.st if "st" in q else q.state)]
    (D / "reports.json").write_text(json.dumps(out))
    print({k: (len(x), sum(q[3] for q in x)) for k, x in out.items()})


def tracks():
    from scripts.tc_coverage import btk2026, hurdat
    return [hurdat(), btk2026()]


def regime(v, region, lat, lon, T):
    """A plain season / setting tag by fixed rules (not a diagnosis of the event)."""
    a, m = day(v) + dt.timedelta(hours=6), v // 100 % 100
    for t in T:
        for r in t.itertuples() if hasattr(t, "itertuples") else []:
            if a <= r.time <= a + dt.timedelta(hours=36) and np.hypot(r.lat - lat, (r.lon - lon) * np.cos(np.radians(lat))) * 111 < 600:
                return "Tropical system or remnant nearby"
    if region in ("California", "Pacific Northwest") and m in (10, 11, 12, 1, 2, 3, 4):
        return "West Coast wet season"
    if region in ("Southwest", "Rockies", "California") and lat < 42 and (m in (7, 8, 9) or (m == 6 and v % 100 >= 15)):
        return "Southwest monsoon season"
    if m in (11, 12, 1, 2, 3):
        return "Cool-season storm"
    return "Warm-season storms" if m in (5, 6, 7, 8, 9) else "Spring or fall storm"


def shapes(job):
    """One contour job in a worker process: ('bands' | 'cat', key, grid)."""
    from scripts.map_export import bands, lines
    kind, key, g = job
    return key, slim(bands(g, LEV, .02, .01) if kind == "bands" else lines(g.astype(float), CAT))


def slim(fs):
    """[[band or category, geometry type, coordinates with 2 decimals], ...]"""
    r = lambda c: round(c, 2) if isinstance(c, float) else [r(x) for x in c] if isinstance(c, (list, tuple)) else c
    return [[f["properties"].get("band", f["properties"].get("cat")), f["geometry"]["type"], r(f["geometry"]["coordinates"])] for f in fs if f.get("geometry")]


def slim_geo(fc):
    """All lines of a feature collection as one MultiLineString."""
    o = []
    for f in fc["features"]:
        g = f["geometry"]
        o += [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"] if g["type"] in ("MultiLineString", "Polygon") else [r for p in g["coordinates"] for r in p]
    return {"type": "MultiLineString", "coordinates": o}


def ufvs(v, site):
    """(rain over FFG polygons, 5-yr ARI points, flood reports, gauges, note) of WPC's verification files; the site's provisional points where these are not posted."""
    q, got = {}, 0
    for k, n in (("ffg", "ST4gFFG"), ("ari", "ST4gARI"), ("rep", "LSRREG"), ("gauge", "USGS")):
        f = next((p for p in (C.RAW / "ufvs" / f"{n}_{v}.geojson", D / "raw" / f"{n}_{v}.geojson") if p.exists()), None)
        q[k] = []
        if f is None:
            continue
        got += 1
        j = json.loads(f.read_text())
        for g in [x["geometry"] for x in j.get("features", [])] if "features" in j else [j]:
            if not g:
                continue
            c = g["coordinates"]
            if k == "ffg":
                p = c if g["type"] == "MultiPolygon" else [c]
                q[k] += [[[[round(x, 2), round(y, 2)] for x, y in r] for r in s] for s in p]
            else:
                q[k] += [[round(x, 2), round(y, 2)] for x, y in ([c] if g["type"] == "Point" else c) if x or y]   # (0, 0) = empty file
    if got < 3:
        q = dict(ffg=[], ari=[], rep=[], gauge=[], any=[p for f in site.get(v, []) for p in f["geometry"]["coordinates"]])
    return q


def county(n):
    """IEM's county names, cut at 20 letters and in title case, made readable."""
    import re
    n = {"City Of Harrisonbur": "Harrisonburg", "Dupage": "DuPage", "De Kalb": "DeKalb"}.get(n, n)
    return re.sub(r"\bMc([a-z])", lambda m: "Mc" + m.group(1).upper(), re.sub(r"^City Of ", "", n))


def stamp():
    from scripts.pp_live import PP_VERSION
    return f"Built {dt.datetime.now(dt.timezone.utc):%B} {dt.datetime.now(dt.timezone.utc).day}, {dt.datetime.now(dt.timezone.utc).year}, with practically perfect {PP_VERSION}"


def fetch_site():
    """The site's run files for the live cases -> data/processed/s300/site. A run the site no longer carries keeps the copy from before."""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    from scripts.case_table import LIST
    d = D / "site"
    d.mkdir(parents=True, exist_ok=True)
    need = sorted({f"{day(v) - dt.timedelta(k):%Y%m%d}" for v, *_ in json.loads(LIST.read_text()) if v >= 20261014 for k in range(5)})

    def one(s):
        r = requests.get(f"https://mseovino.github.io/ml-ero-site/map/{s}.json", timeout=(20, 90))
        if r.status_code == 200:
            json.loads(r.content)
            (d / f"{s}.json").write_bytes(r.content)
        elif r.status_code != 404:
            r.raise_for_status()
        return r.status_code == 200
    with ThreadPoolExecutor(6) as ex:
        ok = list(ex.map(one, need))
    miss = [s for s in need if s >= "20261014" and not (d / f"{s}.json").exists()]
    print("site files", sum(ok), "of", len(need), "| not on file:", miss)
    return d


def update():
    from scripts import case_table
    d = fetch_site()
    case_table.rerun()
    case_table.refresh(d)
    reports()
    build(d)


def build(folder):
    from pathlib import Path
    from scripts import csu_mlp
    from scripts.erd_study import cell_states
    O, K, W, P, S = everything(folder)
    cases, R, A, ST, T = json.loads((D / "cases.json").read_text()), json.loads((D / "reports.json").read_text()), areas(), cell_states(), tracks()
    csu = csu_mlp.grids("ari")
    for f in (D / "raw").glob("EXQPF*.grib2"):
        m = csu_mlp.PAT.match(f.name)
        csu[int(f"{day(m.group(3)) + dt.timedelta(int(m.group(1)) - 1):%Y%m%d}"), int(m.group(1))] = csu_mlp._read(f)
    site, cat, _ = {}, {}, None
    for f in sorted(Path(folder).glob("2*.json")):
        q = json.loads(f.read_text(encoding="utf-8"))["days"].get("1")
        if q:
            v = int(q["valid"].replace("-", ""))
            site[v] = (q.get("obs") or {}).get("points", [])
            g = np.zeros(L.shape, bool)
            for x in (q.get("pp") or {}).get("cat", []):
                for lo, la in x["geometry"]["coordinates"]:
                    g[round((50 - la) * 2), round((lo + 125) * 2)] = True
            cat[v] = g
    z = np.load(C.PROCESSED / "s292" / "days.npz")
    zv, zc = z["v"], z["cat"].astype(bool)
    jobs, out = [], []
    for i, c in enumerate(cases):
        v, a = c["valid"], A[c["region"]]
        for d in range(1, 6):
            if (v, d) in O:
                jobs.append(("bands", (i, "ours", d), np.where(L, np.nan_to_num(O[v, d]).astype(float), 0)))
            if (v, d) in csu:
                jobs.append(("bands", (i, "csu", d), np.where(L, np.nan_to_num(csu[v, d]).astype(float), 0)))
            if (v, d) in W:
                jobs.append(("cat", (i, "wpc", d), np.where(L, W[v, d], 0)))
        jobs.append(("cat", (i, "pp", 0), np.where(L, P[v], 0)))
    with ProcessPoolExecutor(4) as ex:
        X = dict(ex.map(shapes, jobs, chunksize=12))
    pct = lambda g: np.where(L, np.clip(np.floor(np.nan_to_num(g).astype(float) * 100 + 1e-4), 0, 100), 255).astype(np.uint8)
    for i, c in enumerate(cases):
        v, a = c["valid"], A[c["region"]]
        q = [r for r in R[str(v)] if a[min(52, max(0, round((50 - r[0]) * 2))), min(118, max(0, round((r[1] + 125) * 2)))]]
        em = bool(((zc[np.flatnonzero(zv == v)[0]] if v in zv else cat.get(v, np.zeros_like(L))) & a).any())
        g1 = cats(O[v, 1])
        lv = max(c["pp"], c["ours"][0])
        m = (((P[v] >= lv) | (g1 >= lv)) & a)
        st = [s for s, _ in Counter(ST[m].tolist()).most_common(3) if s]
        iy, ix = np.where(m)
        la, lo = float(grid.LAT2D[iy, ix].mean()), float(grid.LON2D[iy, ix].mean())
        top = Counter((r[4], r[5]) for r in q).most_common(3)
        o = dict(id=str(v), valid=str(v), region=c["region"], states=st, season=("Winter", "Spring", "Summer", "Fall")[SEASON[v // 100 % 100]], regime=regime(v, c["region"], la, lo, T), kind=c["kind"], how=c["how"], early=c["early"], status=c["status"],
                 outcome=c["outcome"], pp=c["pp"], ours=c["ours"], wpc=c["wpc"], csu=[None if (v, d) not in csu else int(max((k for k in (1, 2, 3, 4) if ((cats(csu[v, d]) >= k) & a).sum() >= 3), default=0)) for d in range(1, 6)],
                 at=[round(la, 1), round(lo, 1)], flash=sum(r[2] for r in q), flood=sum(1 - r[2] for r in q), serious=sum(r[3] for r in q), emergency=em, counties=[f"{county(x)}, {y}" for (x, y), _ in top],
                 maps={}, grids={}, ufvs=ufvs(v, site), reports=[[r[1], r[0], r[2], r[3]] for r in R[str(v)]])
        for (j, k, d), f in X.items():
            if j == i:
                o["maps"][f"{k}{d or ''}"] = f
        for d in range(1, 6):
            for k, g in (("ours", O.get((v, d))), ("csu", csu.get((v, d)))):
                if g is not None:
                    o["grids"][f"{k}{d}"] = b64(pct(g))
            if (v, d) in W:
                o["grids"][f"wpc{d}"] = b64(np.where(L, W[v, d], 255).astype(np.uint8))
        o["grids"]["pp"] = b64(np.where(L, P[v], 255).astype(np.uint8))
        out.append(o)
    AS = Path(__file__).with_name("map_assets")
    base, bounds = json.loads((AS / "base.json").read_text(encoding="utf-8")), json.loads((AS / "bounds.json").read_text(encoding="utf-8"))
    city = [[x["n"], x["lat"], x["lon"], x["p"]] for x in json.loads((AS / "cities.json").read_text(encoding="utf-8")) if not x["c"]]
    gz = lambda o: base64.b64encode(gzip.compress(json.dumps(o, separators=(",", ":")).encode(), 9)).decode()
    light = [{k: x for k, x in o.items() if k not in ("maps", "grids", "ufvs", "reports")} for o in out]
    parts = {o["id"]: gz({k: o[k] for k in ("maps", "grids", "ufvs", "reports")}) for o in out}
    html = Path(__file__).with_name("case_page.html").read_text(encoding="utf-8")
    html = html.replace("/*DATA*/", f"const VERSION={json.dumps(stamp())},INDEX={json.dumps(light, separators=(',', ':'))},GEO='{gz({**base, **{k: slim_geo(g) for k, g in bounds.items()}, 'city': city})}',PART={json.dumps(parts, separators=(',', ':'))};")
    f = C.OUTPUT / "case_archive.html"
    f.write_text(html, encoding="utf-8")
    print(f, round(f.stat().st_size / 1e6, 1), "MB,", len(out), "cases;", "CSU maps missing", sum(x is None for o in out for x in o["csu"]), "WPC", sum(x is None for o in out for x in o["wpc"]), "ours", sum(x is None for o in out for x in o["ours"]))
    for o in out:
        print(o["valid"], o["region"], "/".join(o["states"]), "|", o["regime"], "|", o["flash"], o["flood"], o["serious"], o["emergency"], o["counties"], "| PP", o["pp"], "ours", o["ours"], "CSU", o["csu"], {k: len(x) for k, x in o["ufvs"].items()})


if __name__ == "__main__":
    {"reports": reports, "build": build, "update": update}[sys.argv[1]](*sys.argv[2:])
