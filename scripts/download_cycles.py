"""History for the trained update versions (VALIDATION.md sections 49b, 50), 2025-07-01 onward, resumable.
    python -m scripts.download_cycles 06 START END   GEFS (v2 fields + extras, v3 control/5-member, f06-f90), AIGEFS,
                                                     AIFS Single, AIFS ENS ep - for the 16Z Day 1 update (U+06)
    python -m scripts.download_cycles 12 START END   AIFS Single and the GEFS extended range (f90-f132) for the 2030Z
                                                     Days 2-5 update (12Z GEFS f06-f90 and AIGEFS come from download_12z)
Files are keyed by init hour, so they never collide with the 00Z ones.
"""
import datetime as dt
import sys
import time

from ero import aifs_single, aiens, gefs, gefs3

FH = list(range(6, 91, 6))
XFH = [6, 18, 30, 42, 54, 66, 78, 90]

if __name__ == "__main__":
    hour, start, end = int(sys.argv[1]), dt.date.fromisoformat(sys.argv[2]), dt.date.fromisoformat(sys.argv[3])
    days = [end - dt.timedelta(days=k) for k in range((end - start).days + 1)]  # newest first
    for k, d in enumerate(days, 1):
        init = dt.datetime(d.year, d.month, d.day, hour)
        t0 = time.time()
        jobs = [("aifs_single", lambda: aifs_single.download(init))]
        if hour == 6:
            jobs = [("gefs", lambda: gefs.download_cycle(init, fhrs=FH)), ("extras", lambda: gefs.download_extras(init, xfhrs=XFH)),
                    ("gefs3", lambda: gefs3.download_operational_cycle(init, fhrs=FH)),
                    ("aigefs", lambda: aiens.download_aigefs(init, fhrs=FH)),
                    ("aifsens_ep", lambda: aiens.download_ep("aifsens_ep", init))] + jobs
        else:
            jobs += [("gefs_ext", lambda: gefs.download_ext(init))]
        status = []
        for name, fn in jobs:
            try:
                fn()
                status.append(f"{name} ok")
            except Exception as e:
                status.append(f"{name} FAILED: {str(e)[:100]}")
        print(f"[{k}/{len(days)}] {hour:02d}Z {d} {'; '.join(status)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"== DONE {hour:02d}z", flush=True)
