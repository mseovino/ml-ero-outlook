"""Download + process the WPC FFG mosaic (00Z) for a date range.  python -m scripts.ffg_download 2025-07-02 2026-06-30"""
import datetime as dt
import sys

from ero import ffg

if __name__ == "__main__":
    ffg.process_range(dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2]), workers=4)
    print("== DONE", flush=True)
