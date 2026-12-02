"""Practically perfect ERO (PP-IS v5) for recent finished ERO days, for the interactive map (display only).
Same definition as the backtest (scripts/s124_pp.pp_v5, VALIDATION 128): FFW cells and damage tags on the majority-of-
duration timing (one IEM fetch), UFVS LSRFLASH and rain-checked LSRREG (scripts/s115l_truth), IEM flood reports
classified as in section 124.7 (scripts/s124_lsr.classify).
    python -m scripts.pp_live          -> data/processed/pp_live/<valid>.npz for finished days in the last DAYS days
A day is "provisional" until the final UFVS posting exists and FINAL_DAYS have passed; then it is frozen (never rebuilt).
"""
import datetime as dt
import sys
import time

import numpy as np
import requests

from ero import config as C, grid, provisional, ufvs
from scripts import s115l_truth as T
from scripts.live_twotruth import _fetch
from scripts.s124_lsr import KEEP, classify
from scripts.s124_pp import L, pp_v5

OUT = C.PROCESSED / "pp_live"
DAYS = 8          # rebuild window (Stage IV daily files are kept 6 days in the cloud state; older days are frozen)
FINAL_DAYS = 6    # final UFVS posting is valid + 5 days; reports keep arriving a little longer


def _lsr_rows(d0, d1):
    s = dt.datetime.combine(d0, dt.time(12))
    e = dt.datetime.combine(d1 + dt.timedelta(days=1), dt.time(12))
    for k in range(3):
        try:
            r = requests.get("https://mesonet.agron.iastate.edu/geojson/lsr.geojson",
                             params=dict(sts=f"{s:%Y%m%d%H%M}", ets=f"{e:%Y%m%d%H%M}"), timeout=300)
            r.raise_for_status()
            return [f["properties"] for f in r.json()["features"] if str(f["properties"].get("typetext", "")).upper() in KEEP]
        except Exception as ex:
            print(f"IEM LSR attempt {k}: {ex}", flush=True)
            time.sleep(20 * (k + 1))
    raise RuntimeError("IEM LSR fetch failed")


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
    df = classify(_lsr_rows(min(valids), max(valids)), min(valids), max(valids))
    out = {}
    for v in valids:
        key = int(f"{v:%Y%m%d}")
        I, src = T.truth(v, gm[v])
        if I is None:
            print(f"pp_live {v}: no truth ({src})", flush=True)
            continue
        fl = T.FL.get(v)
        strict = (gm[v] | (fl if fl is not None else False)) & L
        sub = df[(df.eroday == key) & df.cause.isin(["flash_rain", "flood_rain"])]
        rep = grid.points_within(sub.lat.values.astype(float), sub.lon.values.astype(float)) if len(sub) else np.zeros_like(L)
        s2p = sub[sub.sev >= 2]
        s2 = grid.points_within(s2p.lat.values.astype(float), s2p.lon.values.astype(float)) if len(s2p) else np.zeros_like(L)
        con, cat = tags[v]
        _, c = pp_v5(I & L, strict, con & L, cat & L, rep & L, s2 & L)
        st4 = (C.PROCESSED / "stage4" / f"st4_{v:%Y%m%d}.npz").exists()   # rain check for LSRREG and FLOOD reports
        final = src == "final" and st4 and now > dt.datetime.combine(v + dt.timedelta(days=FINAL_DAYS), dt.time(12))
        out[v] = dict(cat=c.astype(np.uint8), imp=strict.astype(np.uint8), rep=((I | rep) & L & ~strict).astype(np.uint8),
                      con=(con & ~cat & L).astype(np.uint8), catg=(cat & L).astype(np.uint8),
                      s2_lat=s2p.lat.values.astype(np.float32), s2_lon=s2p.lon.values.astype(np.float32),
                      status="final" if final else "provisional", source=src)
    return out


def main(days=DAYS):
    OUT.mkdir(parents=True, exist_ok=True)
    today = dt.datetime.now(dt.timezone.utc).date()
    cand = [today - dt.timedelta(days=k) for k in range(1, days + 1)]
    need = []
    for v in sorted(cand):
        f = OUT / f"{v:%Y%m%d}.npz"
        if not provisional.window_done(v):
            continue
        if f.exists():
            with np.load(f) as z:
                if str(z["status"]) == "final":
                    continue
        need.append(v)
    if not need:
        print("pp_live: nothing to build", flush=True)
        return
    for v, d in build(need).items():
        np.savez_compressed(OUT / f"{v:%Y%m%d}.npz", **d)
        n = np.bincount(d["cat"][L], minlength=5)
        print(f"pp_live {v}: {d['status']} ({d['source']}); MRGL/SLGT/MDT/HIGH cells {n[1]}/{n[2]}/{n[3]}/{n[4]}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else DAYS)
