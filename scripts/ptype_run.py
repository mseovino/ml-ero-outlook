"""Download MRMS precipitation type: verification period first, then the 2021+ training years (resumable).
A second pass retries days that failed (they are never written, so a rerun picks them up)."""
import datetime as dt

from ero import ptype

RANGES = [(dt.date(2024, 6, 15), dt.date(2026, 10, 6)), (dt.date(2021, 1, 1), dt.date(2024, 6, 14))]

if __name__ == "__main__":
    for attempt in (1, 2):
        for a, b in RANGES:
            ptype.download_range(a, b, workers=8)
    print("== DONE ptype", flush=True)
