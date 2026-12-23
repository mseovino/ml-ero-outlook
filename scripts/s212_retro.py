"""Section 212 data: hourly rain from NOAA's public RRFS retrospective (Jul 2023, Jan 8 - Feb 8 2024, May 2024; one run, no ensemble), 00Z f013-f084,
reduced as the live RRFS capture (scripts/s200_pull.py) -> data/processed/rrfs_retro/rrfs_<init>.npz. Resumable; 4 workers.
    python -m scripts.s212_retro 20230701 20230731"""
import sys

from ero import config as C
from scripts import s200_pull as P

P.DIRS["rrfs"] = C.PROCESSED / "rrfs_retro"


def url(d):
    s = "summer" if d.startswith("2023") else "winter" if d < "20240301" else "spring"
    return ("https://noaa-rrfs-pds.s3.amazonaws.com/retro_output_final/" + s + "/rrfs.{t:%Y%m%d}/{t:%H}/rrfs.t{t:%H}z.prslev.f{f:03d}.conus.grib2")


P.RR = url(sys.argv[1] if len(sys.argv) > 1 else "20230701")   # set in every worker too: Windows workers re-import this file


def one(a):
    d, first = a
    P.RR = url(first)
    P.DIRS["rrfs"] = C.PROCESSED / "rrfs_retro"
    return P.one("rrfs", d)


if __name__ == "__main__":
    import datetime as dt
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    P.DIRS["rrfs"].mkdir(parents=True, exist_ok=True)
    a, b = (dt.datetime.strptime(x, "%Y%m%d").date() for x in sys.argv[1:3])
    todo = [d for d in (a + dt.timedelta(days=k) for k in range((b - a).days + 1)) if not P.path("rrfs", d).exists()]
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, (d, sys.argv[1])) for d in todo]), 1):
            d, st, m = f.result()
            print(f"{k}/{len(todo)} {d} {st} missing {m} ({(time.time() - t0) / k:.1f} s/day)", flush=True)
