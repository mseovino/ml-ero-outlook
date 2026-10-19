"""Burn-scar split of the flash-flood-warning impact truth (VALIDATION.md section 47, step C).

Fetches the text of every FFW product in data/raw/ffw_iem (IEM api/1/nwstext/<PROD_ID>, cached in
data/raw/ffw_text/), flags a warning as burn-scar when its text mentions a burn scar / burn area / debris flow, and
rebuilds the FFW cell truth (text fetched for WEST warnings only) exactly as scripts/build_ffw_truth.py but from non-burn-scar warnings only
-> data/processed/ffw_truth_noburn.npz (same layout; "burn" = cells hit only by burn-scar warnings).
    python -m scripts.ffw_burnscar
"""
import datetime as dt
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from shapely import STRtree, box
from shapely.geometry import shape
from shapely.validation import make_valid

from ero import config as C, grid
from scripts.build_ffw_truth import records

TXT = C.RAW / "ffw_text"
OUT = C.PROCESSED / "ffw_truth_noburn.npz"
API = "https://mesonet.agron.iastate.edu/api/1/nwstext/{}"
BURN = re.compile(r"BURN\s+SCAR|BURN\s+AREA|BURNED\s+AREA|DEBRIS\s+FLOW", re.I)


def fetch(pid):
    p = TXT / f"{pid}.txt"
    if p.exists():
        return p.read_text(encoding="utf-8", errors="replace")
    for k in range(4):
        try:
            r = requests.get(API.format(pid), timeout=60)
            if r.status_code == 200:
                p.write_text(r.text, encoding="utf-8")
                return r.text
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return None


def main():
    TXT.mkdir(parents=True, exist_ok=True)
    from scripts.fit_v12r import group_of
    recs = list(records())
    # text only for WEST warnings (burn-scar FFWs are a western product); elsewhere every warning counts as non-burn
    west = lambda shp: group_of(np.array([(shp.bbox[1] + shp.bbox[3]) / 2]), np.array([(shp.bbox[0] + shp.bbox[2]) / 2]))[0] == "WEST"
    pids = sorted({r["PROD_ID"] for r, shp in recs if r.get("PROD_ID") and west(shp)})
    with ThreadPoolExecutor(4) as ex:
        texts = dict(zip(pids, ex.map(fetch, pids)))
    burn = {pid for pid, t in texts.items() if t and BURN.search(t)}
    missing = sum(t is None for t in texts.values())
    print(f"WEST FFW products {len(pids)}, text missing {missing}, burn-scar {len(burn)}", flush=True)
    t = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M")
    tree = STRtree([box(lo - 0.25, la - 0.25, lo + 0.25, la + 0.25) for la, lo in zip(grid.LAT2D.ravel(), grid.LON2D.ravel())])
    hits = {}  # valid -> (non-burn cells, burn cells)
    for rec, shp in recs:
        try:
            g = make_valid(shape(shp.__geo_interface__))
            b, e = t(rec["POLY_BEG"]), t(rec["POLY_END"])
        except Exception:
            continue
        idx = tree.query(g, predicate="intersects")
        if not len(idx):
            continue
        k = 1 if rec.get("PROD_ID") in burn else 0
        d = (b - dt.timedelta(hours=12)).date()
        while dt.datetime.combine(d, dt.time(12)) < e:
            ws = dt.datetime.combine(d, dt.time(12))
            if b < ws + dt.timedelta(days=1) and e > ws:
                hits.setdefault(int(f"{d:%Y%m%d}"), (set(), set()))[k].update(idx.tolist())
            d += dt.timedelta(days=1)
    d0, d1 = dt.date(2021, 9, 1), dt.date(2026, 10, 13)
    dates = [int(f"{d0 + dt.timedelta(days=k):%Y%m%d}") for k in range((d1 - d0).days + 1)]
    obs = np.zeros((len(dates), grid.NY, grid.NX), np.uint8)
    bo = np.zeros_like(obs)
    for k, v in enumerate(dates):
        if v in hits:
            a, bb = hits[v]
            obs[k].flat[list(a)] = 1
            bo[k].flat[list(bb - a)] = 1
    np.savez_compressed(OUT, dates=np.array(dates), obs=obs, burn_only=bo)
    print(f"wrote {OUT}: {int(obs.sum())} non-burn cell-days, {int(bo.sum())} burn-only cell-days")


if __name__ == "__main__":
    main()
