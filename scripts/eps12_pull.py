"""History of the 12-h-lagged ECMWF IFS ENS (EPS) 24-h exceedance probabilities for 00Z inits: the previous day's
12Z run at steps 24-48 .. 120-144 (the same 12Z-12Z ERO days 1-5). Saved as data/ai/ifsens_ep12_<init>.npz, kept apart
from the 00Z files (ifsens_ep_<init>.npz). Approved by the user 2026-10-29 (~15 GB transferred, ~80 MB kept).

    python -m scripts.eps12_pull [START END]     (YYYY-MM-DD; default 2023-01-18 .. yesterday)
"""
import datetime as dt
import sys
import time
import traceback

from ero import aiens as A

LAG = 12


def out_path(init):
    return A.AI_DIR / f"ifsens_ep12_{init:%Y%m%d%H}.npz"


def pull(init):
    p = out_path(init)
    if p.exists():
        return "have"
    run = init - dt.timedelta(hours=LAG)
    A.MIN_INTERVAL = 0.3 if run < dt.datetime(2024, 2, 1) else 0.1  # AWS (0.4-deg beta) throttles; the Google mirror less so
    orig = A.path
    A.path = lambda model, i: p  # download_ep writes to path(model, init); point it at the lagged file name
    try:
        A.download_ep("ifsens_ep", init, workers=4, lag=LAG)
    finally:
        A.path = orig
    return "ok"


def main():
    start = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.date(2023, 1, 18)
    end = dt.date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else dt.date.today() - dt.timedelta(days=1)
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    t0, bad = time.time(), []
    for k, d in enumerate(days, 1):
        init = dt.datetime(d.year, d.month, d.day)
        try:
            s = pull(init)
        except Exception as e:
            s = f"FAILED: {str(e)[:200]}"
            bad.append(d)
            if "disk free" in str(e):
                traceback.print_exc()
                break
        print(f"[{k}/{len(days)}] {d} {s} ({time.time() - t0:.0f}s)", flush=True)
    print(f"done: {len(days) - len(bad)} ok/have, {len(bad)} failed: {[str(b) for b in bad[:40]]}", flush=True)


if __name__ == "__main__":
    main()
