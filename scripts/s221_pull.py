"""Section 221: REFS FFG / ARI exceedance fields only (product ffri, 12Z run, f03-24 every 3 h), for days the full archive does not hold; same keys and reduction as scripts.refs_backfill.
    python -m scripts.s221_pull 20261130 20261219"""
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor

import pyproj  # noqa: F401  (before eccodes on Linux)

from ero import config as C

OUT = C.PROCESSED / "refs_s221"


def one(s):
    import eccodes
    import numpy as np
    import requests
    from scripts.href_capture import _cells, _messages, _reduce
    from scripts.refs_backfill import fetch
    out, miss, ses, d = {}, 0, requests.Session(), dt.datetime.strptime(s, "%Y%m%d")
    for f in range(3, 25, 3):
        buf = fetch(ses, d, 12, "ffri", f)
        if not buf:
            miss += 1
            continue
        for msg in _messages(buf):
            g = eccodes.codes_new_from_message(msg)
            sn = eccodes.codes_get(g, "shortName")
            if sn in ("tp", "ppffg"):
                lo = eccodes.codes_get(g, "scaledValueOfUpperLimit" if eccodes.codes_get(g, "probabilityType") == 1 else "scaledValueOfLowerLimit")
                m, x = _reduce(eccodes.codes_get_values(g), *_cells(g))
                k = f"ffri|{sn}|{eccodes.codes_get(g, 'stepRange')}|{lo}"
                out[k + "|mean"], out[k + "|max"] = m, x
            eccodes.codes_release(g)
    np.savez_compressed(OUT / f"refs_{s}12.npz", **out)
    return f"{s}: {len(out) // 2} fields, {miss} files missing"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    a, b = (dt.datetime.strptime(x, "%Y%m%d") for x in sys.argv[1:3])
    D = [f"{a + dt.timedelta(k):%Y%m%d}" for k in range((b - a).days + 1)]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, [s for s in D if not (OUT / f"refs_{s}12.npz").exists()]):
            print(r, flush=True)
