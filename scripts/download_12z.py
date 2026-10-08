"""12Z-cycle history for update-time versions (Day 1 16Z/01Z updates, Days 2-5 2030Z update), Jan 2025 onward.

GEFS (v2 fields + extras, v3 control/5-member fields) and AIGEFS for forecast hours 6-90, so the 12Z run covers the
Day 1 update window (~16Z-12Z) through Day 3. Resumable; files are keyed by init hour so they never collide with 00Z.
"""
import datetime as dt
import sys
import time

from ero import aiens, gefs, gefs3

FH = list(range(6, 91, 6))
XFH = [6, 18, 30, 42, 54, 66, 78, 90]

if __name__ == "__main__":
    start = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.date(2025, 1, 1)
    end = dt.date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else dt.date(2026, 10, 7)
    days = [end - dt.timedelta(days=k) for k in range((end - start).days + 1)]  # newest first
    for k, d in enumerate(days, 1):
        init = dt.datetime(d.year, d.month, d.day, 12)
        t0 = time.time()
        status = []
        for name, fn in (("gefs", lambda: gefs.download_cycle(init, fhrs=FH)),
                         ("extras", lambda: gefs.download_extras(init, xfhrs=XFH)),
                         ("gefs3", lambda: gefs3.download_operational_cycle(init, fhrs=FH)),
                         ("aigefs", lambda: aiens.download_aigefs(init, fhrs=FH) if d >= dt.date(2025, 6, 1) else None)):
            try:
                fn()
                status.append(f"{name} ok")
            except Exception as e:
                status.append(f"{name} FAILED: {str(e)[:120]}")
        print(f"[{k}/{len(days)}] 12Z {d} {'; '.join(status)} ({time.time() - t0:.0f}s)", flush=True)
    print("== DONE 12z", flush=True)
