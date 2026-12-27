"""Practically perfect ERO (PP-IS v5) for recent finished ERO days, for the interactive map (display only).
Same definition as the backtest (scripts/s124_pp.pp_v5, VALIDATION 128): FFW cells and damage tags on the majority-of-
duration timing (one IEM fetch), UFVS LSRFLASH and rain-checked LSRREG (scripts/s115l_truth), IEM flood reports
classified as in section 124.7 (scripts/s124_lsr.classify).
    python -m scripts.pp_live [N]      -> data/processed/pp_live/<valid>.npz for every finished day since ARCHIVE_START
                                         that is not final yet (N: only the last N days)
A day is "provisional" until the final UFVS posting exists and FINAL_DAYS have passed; then it is frozen (rebuilt only
when PP_VERSION changes, e.g. v5.5 on 2026-12-24: the western rules of VALIDATION 293, scripts/pp_west.py).
v5.6 (2026-12-27, VALIDATION 299) only touches days with a High: a v5.5 file without one gets the new stamp and is not built again. A day without a final posting after SETTLED_DAYS is left as built.
"""
import datetime as dt
import sys
import time

import numpy as np
import requests

from ero import config as C, grid, provisional, ufvs
from scripts import pp_west, s115l_truth as T
from scripts.live_twotruth import _fetch
from scripts.s124_lsr import KEEP, classify
from scripts.s124_pp import L, pp_v5

OUT = C.PROCESSED / "pp_live"
ARCHIVE_START = dt.date(2026, 10, 14)   # first archived run of the current model: the map's run menu starts here
FINAL_DAYS = 6    # final UFVS posting is valid + 5 days; reports keep arriving a little longer
SETTLED_DAYS = 30   # a day still without a final UFVS posting by then is left as built (stays "provisional")
PP_VERSION = "v5.6"   # stamped in each file; a final day built under another PP version is rebuilt once
CHUNK = 15             # days built per IEM round


def _lsr_rows(days):
    """IEM flood / rain LSRs for the given ERO days, one request per ERO day: a long request is silently truncated by the
    server (48 days returned 51 of 73 reports for 10/21/26). Only the days being built: 10/15/26 never got a final UFVS
    posting, and asking for every day since then took minutes per site rebuild (2026-12-23)."""
    rows = []
    for d in days:
        s = dt.datetime.combine(d, dt.time(12))
        e = s + dt.timedelta(days=1)
        for k in range(3):
            try:
                r = requests.get("https://mesonet.agron.iastate.edu/geojson/lsr.geojson",
                                 params=dict(sts=f"{s:%Y%m%d%H%M}", ets=f"{e:%Y%m%d%H%M}"), timeout=(20, 120))
                r.raise_for_status()
                rows += [f["properties"] for f in r.json()["features"] if str(f["properties"].get("typetext", "")).upper() in KEEP]
                break
            except Exception as ex:
                print(f"IEM LSR {d} attempt {k}: {ex}", flush=True)
                if k == 2:
                    raise RuntimeError(f"IEM LSR fetch failed for {d}")
                time.sleep(20 * (k + 1))
        time.sleep(0.5)
    return rows


def build(valids, now=None):
    """{valid: dict} for the given finished valid dates (date objects)."""
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    for k in range(3):
        try:
            g, gm = _fetch(valids)
            break
        except Exception as ex:
            print(f"IEM FFW attempt {k}: {ex}", flush=True)
            if k == 2:
                raise
            time.sleep(30 * (k + 1))
    tags = _fetch.tags
    for v in valids:   # Stage IV for the rain checks (LSRREG and FLOOD reports); re-fetched if it aged out of the state
        if not (C.PROCESSED / "stage4" / f"st4_{v:%Y%m%d}.npz").exists():
            try:
                from ero import stage4
                stage4.process_day(v)
            except Exception as ex:
                print(f"pp_live {v}: Stage IV fetch failed ({ex})", flush=True)
    df = classify(_lsr_rows(sorted(valids)), min(valids), max(valids))
    fa = pp_west.fetch(valids)   # v5.5: rain-caused areal flood warnings in the Pacific Northwest
    out = {}
    for v in valids:
        key = int(f"{v:%Y%m%d}")
        I, src = T.truth(v, gm[v], ufvs_flash=False)
        if I is None:
            print(f"pp_live {v}: no truth ({src})", flush=True)
            continue
        sub = df[(df.eroday == key) & df.cause.isin(["flash_rain", "flood_rain"])]
        rep = grid.points_within(sub.lat.values.astype(float), sub.lon.values.astype(float)) if len(sub) else np.zeros_like(L)
        # v5.3: warning-level impacts = FFW | rain-driven IEM flash-flood LSRs (the v5-ext source, section 137). The UFVS
        # LSRFLASH layer is dropped: WPC serves it as a byte copy of the USGS gauge layer (2026-12-09 check).
        fsub = sub[sub.cause == "flash_rain"]
        flash = grid.points_within(fsub.lat.values.astype(float), fsub.lon.values.astype(float)) if len(fsub) else np.zeros_like(L)
        strict = (gm[v] | flash) & L
        I = I | strict
        s2p = sub[sub.sev >= 2]
        s2 = grid.points_within(s2p.lat.values.astype(float), s2p.lon.values.astype(float)) if len(s2p) else np.zeros_like(L)
        con, cat = tags[v]
        areal = fa.get(key, np.zeros_like(L))
        _, c = pp_v5(I & L, strict, con & L, cat & L, rep & L, s2 & L, firm=pp_west.firm(s2p.lat.values, s2p.lon.values, s2p.remark), areal=areal,
                     spots=(s2p.lat.values.astype(float), s2p.lon.values.astype(float)))
        strict, I = strict | areal, I | areal   # shown as warning impacts
        st4 = (C.PROCESSED / "stage4" / f"st4_{v:%Y%m%d}.npz").exists()   # rain check for LSRREG and FLOOD reports
        final = src == "final" and st4 and now > dt.datetime.combine(v + dt.timedelta(days=FINAL_DAYS), dt.time(12))
        out[v] = dict(cat=c.astype(np.uint8), imp=strict.astype(np.uint8), rep=((I | rep) & L & ~strict).astype(np.uint8),
                      areal=areal.astype(np.uint8), con=(con & ~cat & L).astype(np.uint8), catg=(cat & L).astype(np.uint8),
                      s2_lat=s2p.lat.values.astype(np.float32), s2_lon=s2p.lon.values.astype(np.float32),
                      status="final" if final else "provisional", source=src, pp_version=PP_VERSION)
    return out


LOG = C.OUTPUT / "live" / "d45_mdt_log.csv"   # prospective Days 4-5 MDT log (VALIDATION 135; state, carried nightly)


def log_d45(v, cat, status=""):
    """Record every Days 4-5 impact-scale MDT the model had (before the section 187 display cap) for valid day v, with PP v5 on the MDT cells and within
    ~200 km (4 cells). Rows are replaced when the day is rebuilt (provisional -> final)."""
    import csv
    from scipy import ndimage as ndi
    key = f"{v:%Y%m%d}"
    rows = []
    if LOG.exists():
        with open(LOG, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["valid"] != key]
    for d in (4, 5):
        init = f"{v - dt.timedelta(days=d - 1):%Y%m%d}"
        p = C.OUTPUT / "live" / init / f"day{d}_impactov.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            g = np.nan_to_num(z["pre_ec" if "pre_ec" in z.files else "prob"].astype(float))   # before the 187 East cool cap
        m = (g >= 0.40) & L
        if not m.any():
            continue
        near = ndi.binary_dilation(m, np.ones((3, 3), bool), iterations=4) & L
        rows.append({"valid": key, "run": init, "day": d, "mdt_cells": int(m.sum()), "peak": f"{g[L].max():.2f}",
                     "pp_on_cells": int(cat[m].max()), "pp_within_200km": int(cat[near].max()), "pp_status": status})
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["valid", "run", "day", "mdt_cells", "peak", "pp_on_cells", "pp_within_200km", "pp_status"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["valid"], int(r["day"]))))


def keep_s137_inputs():
    """Copy the GEFS 5-member grids section 137c needs (Days 2-4 ensemble mean and member max) from the short-lived
    sev5_inputs into each run's archive folder (kept in the state), for the prospective cool-season test."""
    src = C.PROCESSED / "sev5_inputs"
    if not src.is_dir():
        return
    for f in sorted(src.glob("2*.npz")):
        run = C.OUTPUT / "live" / f.stem
        dst = run / "s137_inputs.npz"
        if not run.is_dir() or dst.exists():
            continue
        try:
            with np.load(f) as z:
                keep = {k: z[k] for k in z.files if k.split("_", 1)[0] in ("2", "3", "4") and k.split("_", 1)[1] in ("g5_mean24_in", "g5_rmax24")}
            if keep:
                np.savez_compressed(dst, **keep)
                print(f"pp_live: kept 137c inputs for {f.stem} ({len(keep)} grids)", flush=True)
        except Exception as ex:
            print(f"pp_live: 137c inputs for {f.stem} failed ({ex})", flush=True)


def restamp(f):
    """A v5.5 day without a High is the same map in v5.6 (VALIDATION 299): new stamp, no rebuild."""
    with np.load(f) as z:
        if "pp_version" not in z.files or str(z["pp_version"]) != "v5.5" or PP_VERSION != "v5.6" or (z["cat"] >= 4).any():
            return
        d = {k: z[k] for k in z.files}
    d["pp_version"] = PP_VERSION
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, **d)
    tmp.replace(f)


def main(days=None):
    """Every finished day since ARCHIVE_START that is not final yet (days: only the last N days instead)."""
    OUT.mkdir(parents=True, exist_ok=True)
    keep_s137_inputs()
    today = dt.datetime.now(dt.timezone.utc).date()
    first = today - dt.timedelta(days=days) if days else ARCHIVE_START
    cand = [first + dt.timedelta(days=k) for k in range((today - first).days)]
    need = []
    for v in sorted(cand):
        f = OUT / f"{v:%Y%m%d}.npz"
        if not provisional.window_done(v):
            continue
        if f.exists():
            restamp(f)
            with np.load(f) as z:
                same = "pp_version" in z.files and str(z["pp_version"]) == PP_VERSION
                settled = (today - v).days > SETTLED_DAYS and "no Stage IV" not in str(z["source"])   # no final posting is coming (10/15/26)
                if same and (str(z["status"]) == "final" or settled):
                    continue
        need.append(v)
    if not need:
        print("pp_live: nothing to build", flush=True)
        return
    for k in range(len(need), 0, -CHUNK):   # newest first and saved in parts: IEM can stop answering during a long rebuild (2026-12-25); the rest waits for the next run
        for v, d in build(need[max(0, k - CHUNK):k]).items():
            np.savez_compressed(OUT / f"{v:%Y%m%d}.npz", **d)
            try:
                log_d45(v, d["cat"], d["status"])
            except Exception as ex:
                print(f"pp_live {v}: Days 4-5 MDT log failed ({ex})", flush=True)
            n = np.bincount(d["cat"][L], minlength=5)
            print(f"pp_live {v}: {d['status']} ({d['source']}); MRGL/SLGT/MDT/HIGH cells {n[1]}/{n[2]}/{n[3]}/{n[4]}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
