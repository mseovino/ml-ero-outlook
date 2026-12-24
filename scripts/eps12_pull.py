"""History of the 12-h-lagged ECMWF IFS ENS (EPS) 24-h exceedance probabilities for 00Z inits: the previous day's
12Z run at steps 24-48 .. 120-144 (the same 12Z-12Z ERO days 1-5). Saved as data/ai/ifsens_ep12_<init>.npz, kept apart
from the 00Z files (ifsens_ep_<init>.npz). Approved by the user 2026-10-29 (~15 GB transferred, ~80 MB kept).

    python -m scripts.eps12_pull [START END]     (YYYY-MM-DD; default 2023-01-18 .. yesterday)
Live (section 66 E2, from 2026-10-30): scripts/live_archive.py calls pull(init) for the night's 00Z init.
"""
import datetime as dt
import sys
import time
import traceback

from ero import aiens as A

LAG = 12
# 0.4-degree beta files (runs before 2024-02): ECMWF's AWS bucket throttles to ~8 min per run, so read the same files
# from the Microsoft Planetary Computer mirror (public; anonymous SAS token from its token service, no account)
PC_BASE = "https://ai4edataeuwest.blob.core.windows.net/ecmwf"
PC_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/ai4edataeuwest/ecmwf"
_tok = {"t": None, "exp": 0.0}
_orig_get = A._get


def _pc_get(url, *a, **k):
    if url.startswith(PC_BASE):
        if time.time() > _tok["exp"]:
            import requests
            _tok["t"] = requests.get(PC_TOKEN_URL, timeout=60).json()["token"]
            _tok["exp"] = time.time() + 30 * 60
        url = f"{url}?{_tok['t']}"
    return _orig_get(url, *a, **k)


def use_pc_mirror():
    """History only: read the 0.4-degree beta files from the Planetary Computer mirror (patches ero.aiens)."""
    A._get = _pc_get
    A.ECMWF_AWS = PC_BASE


def out_path(init):
    return A.AI_DIR / f"ifsens_ep12_{init:%Y%m%d%H}.npz"


def pull(init):
    p = out_path(init)
    if p.exists():
        return "have"
    orig, pace = A.path, A.MIN_INTERVAL
    A.MIN_INTERVAL = 0.1
    A.path = lambda model, i: p  # download_ep writes to path(model, init); point it at the lagged file name
    try:
        A.download_ep("ifsens_ep", init, workers=4, lag=LAG)
    finally:
        A.path, A.MIN_INTERVAL = orig, pace
    return "ok"


def main():
    use_pc_mirror()
    start = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.date(2023, 1, 18)
    end = dt.date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else dt.date.today() - dt.timedelta(days=1)
    days = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    t0, bad, tried = time.time(), [], 0
    for k, d in enumerate(days, 1):
        init, tried = dt.datetime(d.year, d.month, d.day), k
        try:
            s = pull(init)
        except Exception as e:
            s = f"FAILED: {str(e)[:200]}"
            bad.append(d)
            if "disk free" in str(e):
                traceback.print_exc()
                break
        print(f"[{k}/{len(days)}] {d} {s} ({time.time() - t0:.0f}s)", flush=True)
    print(f"done: {tried - len(bad)} ok/have, {len(bad)} failed: {[str(b) for b in bad[:40]]}, {len(days) - tried} not tried", flush=True)


if __name__ == "__main__":
    main()
