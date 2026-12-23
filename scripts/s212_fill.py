"""Section 212 data: the fall 2026 inputs that live only in the cloud (AIFS Single, FFG and its 5th percentile, 18Z + 00Z HRRR), fetched again from the public archives.
    python -m scripts.s212_fill inputs | hrrr      (HRRR goes to data/processed/hrrr_s212; existing files are kept)"""
import datetime as dt
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ["HRRR_PULL_DIR"], os.environ["HRRR_PULL_LAGS"] = "hrrr_s212", "18,12"
DAYS = [dt.date(2026, 10, 14) + dt.timedelta(k) for k in range(67)]


def inputs(d):
    from ero import aifs_single, ffg
    from scripts.ffg_q05 import q05_for
    o = [f"{d:%Y%m%d}"]
    for n, f in (("aifs", lambda: aifs_single.download(dt.datetime(d.year, d.month, d.day))), ("ffg", lambda: ffg.process_day(d)), ("q05", lambda: q05_for(d))):
        try:
            o.append(n + (" ok" if f() else " MISSING"))
        except Exception as e:
            o.append(f"{n} FAILED {str(e)[:60]}")
    return " ".join(o)


def hrrr(d):
    from ero import config as C
    from scripts import hrrr_pull
    if any((C.PROCESSED / k / f"hrrr_d1_{d:%Y%m%d}.npz").exists() for k in ("hrrr", "hrrr_live")):
        return ""
    r = hrrr_pull.one_day(d)
    return "" if r[1] in ("ok", "exists") and not r[2] else str(r)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        r = [x for x in ex.map({"inputs": inputs, "hrrr": hrrr}[sys.argv[1]], DAYS) if x and x.count(" ok") < 3]
    print("problems:", r or "none")
