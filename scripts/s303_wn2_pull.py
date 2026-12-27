"""Section 303: past forecasts of Google WeatherNext 2 (64-member AI ensemble), 6-hour rain over the U.S., for our own nights (VALIDATION.md 303).
    python -m scripts.s303_wn2_pull 20250702 20261217 [members]      -> data/processed/wn2/<00Z run date>.npz
The 18Z run before each 00Z run (posted about 01:30Z), members 0-31, Days 1-5 (20 steps). Only the U.S. rows of each file are read.
Stored: r (member, step, lat, lon) uint8, rain in mm = (r / 12) ** 2; lat 24-50 N and lon 125-66 W every 0.25 degrees; 0 outside the U.S. boxes.
Data: Google WeatherNext 2 from dynamical.org, (c) 2024-6 Google LLC; forecasts for times in the past are CC BY 4.0. Research only: nothing live reads this."""
import asyncio
import random
import datetime as dt
import struct
import sys
import time

import numpy as np

from ero import config as C, grid

OUT, V = C.PROCESSED / "wn2", "total_precipitation_surface"
URL = "https://google-weathernext2.r2.dynamical.org/google-weathernext2-forecast-{}-virtual/v0.1.0.icechunk"
Y0, Y1, X0, X1 = 456, 561, 940, 1177                      # 24-50 N (south first), 235-294 E
STEPS = range(3, 23)                                      # 6-hour sums ending 24 h ... 138 h after 18Z = Days 1-5 of the 00Z run
LAT, LON = 24 + .25 * np.arange(Y1 - Y0), -125 + .25 * np.arange(X1 - X0)


def session(kind):
    import icechunk
    a = icechunk.containers_credentials({"https://wn.dynamical.org/chunks/": icechunk.Credentials.HttpAccess()})
    return icechunk.Repository.open(icechunk.http_storage(URL.format(kind)), authorize_virtual_chunk_access=a).readonly_session("main").store


def mask():
    """Points within 0.3 degrees of a U.S. land box."""
    L = grid.land_mask()
    i, j = np.round((50 - LAT) * 2).astype(int), np.round((LON + 125) * 2).astype(int)
    from scipy import ndimage as ndi
    big = ndi.binary_dilation(L, np.ones((3, 3)))
    return big[np.clip(i, 0, L.shape[0] - 1)[:, None], np.clip(j, 0, L.shape[1] - 1)[None]]


HOLD = [0.0]                                                  # no request before this time


async def rows(st, key, k):
    """U.S. rows of the k-th map in one stored file, in mm (the file is Blosc-packed: read its index, then only the blocks needed)."""
    from numcodecs import blosc
    from zarr.abc.store import RangeByteRequest as R
    from zarr.core.buffer import default_buffer_prototype
    P = default_buffer_prototype()
    for t in range(8):
        await asyncio.sleep(max(0, HOLD[0] - time.time()))
        try:
            h = (await st.get(key, P, R(0, 1024))).to_bytes()
            ver, lz, fl, ts, nb, bs, cb = struct.unpack("<BBBBIII", h[:16])
            n = -(-nb // bs)
            off = np.frombuffer(h[16:16 + 4 * n], "<i4")
            srt = np.append(np.sort(off), cb)
            end = {o: srt[i + 1] for i, o in enumerate(srt[:-1])}
            lo, hi = (k * 721 + Y0) * 1440 * 4, (k * 721 + Y1) * 1440 * 4
            need = range(lo // bs, (hi - 1) // bs + 1)
            a, b, q = int(min(off[i] for i in need)), int(max(end[off[i]] for i in need)), len(need)
            body, H = (await st.get(key, P, R(a, b))).to_bytes(), 16 + 4 * q
            f = struct.pack("<BBBBIII", ver, lz, fl, ts, min(nb, (need[-1] + 1) * bs) - need[0] * bs, bs, H + len(body)) + np.array([off[i] - a + H for i in need], "<i4").tobytes() + body
            z, o = np.frombuffer(blosc.Blosc().decode(f), "<f4"), lo // 4 - need[0] * bs // 4
            return z[o:o + (hi - lo) // 4].reshape(Y1 - Y0, 1440)[:, X0:X1] * 1000
        except Exception as e:
            if t == 7:
                raise
            if "429" in str(e):                               # the archive asks for less: everything stops for a while, then goes on
                if time.time() > HOLD[0]:
                    print("asked to slow down, pause", flush=True)
                HOLD[0] = max(HOLD[0], time.time() + 60 * (t + 1) + 20 * random.random())
            await asyncio.sleep(2 ** min(t, 5))


async def main(a, b, members=32):
    import pandas as pd
    import zarr
    OUT.mkdir(exist_ok=True)
    M, S, gate = mask(), {}, asyncio.Semaphore(48)
    for kind in ("historical", "operational"):
        st = session(kind)
        g = zarr.open_group(st, mode="r")
        S[kind] = st, pd.DatetimeIndex(pd.to_datetime(g["init_time"][:], unit="s")), g[V].chunks[1]

    async def one(st, key, k):
        async with gate:
            return await rows(st, key, k)

    async def night(day):
        p, t0 = OUT / f"{day:%Y%m%d}.npz", day - pd.Timedelta(hours=6)
        if p.exists():
            return None
        st, it, c = S["historical" if t0.year < 2025 else "operational"]
        if t0 not in it:
            return f"{day:%Y%m%d} no run"
        i = it.get_loc(t0)
        x = np.stack(await asyncio.gather(*[one(st, f"{V}/c/{i}/{m // c}/{s}/0/0", m % c) for m in range(members) for s in STEPS])).reshape(members, len(STEPS), Y1 - Y0, X1 - X0)
        bad = int((~np.isfinite(x[..., M])).any(-1).sum())
        q = np.where(M, np.clip(np.round(12 * np.sqrt(np.clip(np.nan_to_num(x), 0, None))), 0, 255), 0).astype(np.uint8)
        tmp = p.with_suffix(".part.npz")
        np.savez_compressed(tmp, r=q, missing=bad, init=str(t0))
        tmp.replace(p)
        return f"{day:%Y%m%d} ok, max {np.nanmax(x[..., M]):.0f} mm, missing {bad}, {p.stat().st_size / 1e6:.1f} MB"

    D, t = list(pd.date_range(str(a), str(b)))[::-1], time.time()
    for d in D:
        for r in [await night(d)]:
            if r:
                print(f"{r} [{(time.time() - t) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    asyncio.run(main(*map(int, sys.argv[1:])))
