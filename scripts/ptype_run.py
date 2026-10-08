"""Download MRMS precipitation type: verification period first, then the 2021+ training years (resumable)."""
import datetime as dt

from ero import ptype

if __name__ == "__main__":
    ptype.download_range(dt.date(2024, 6, 15), dt.date(2026, 10, 6), workers=10)
    ptype.download_range(dt.date(2021, 1, 1), dt.date(2024, 6, 14), workers=10)
    print("== DONE ptype", flush=True)
