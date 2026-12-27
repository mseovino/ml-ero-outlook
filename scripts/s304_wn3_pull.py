"""Section 304: past hourly rain forecasts of Google WeatherNext 3 (0.1 degree, mean and 90th percentile only) over the U.S. for a sample of our nights (VALIDATION.md 304).
    python -m scripts.s304_wn3_pull [files at a time | check]      -> data/processed/wn3/<00Z run date>.npz ; check: one night with every hour, to see what every third hour loses
The 18Z run before each 00Z run (out about 01Z), Days 1-3, the middle hour of every 3-hour block (8 a day), rain field trained on satellite radar ("experimental").
Stored: r (statistic mean / p90, day, block, lat, lon) uint16, mm per hour = (r / 100) ** 2; lat 24-50 N and lon 125-66 W every 0.1 degree.
A file is one global map (24 MB) that can only be read from the south, so about four fifths of each is read. One job only, with pauses when the archive asks for less.
Speed: no limit is published; it most likely counts requests, and this needs about 100 per night (WeatherNext 2: 1,280; two jobs at 13,600 a minute were fine, four were not), so the laptop's connection is what limits it: 12 files at a time.
Data: Google WeatherNext 3 from dynamical.org, (c) 2024-6 Google LLC; forecasts for times in the past are CC BY 4.0. Research only: nothing live reads this."""
import asyncio
import random
import sys
import time

import numpy as np

from ero import config as C

OUT, V = C.PROCESSED / "wn3", "precipitation_experimental_surface"
URL = "https://google-weathernext3.r2.dynamical.org/google-weathernext3-forecast-15-day-0-1-degree-virtual/v0.2.0.icechunk"
Y0, Y1, X0, X1 = 1140, 1401, 2350, 2941                   # 24-50 N (south first), 235-294 E
LAT, LON = 24 + .1 * np.arange(Y1 - Y0), -125 + .1 * np.arange(X1 - X0)
STAT = {"mean": 0, "p90": 5}
HOURS = [[19 + 24 * d + 3 * b + 1 for b in range(8)] for d in range(3)]                # lead hours after 18Z; Day 1 = 19-42
FIRST, HOLD = 19_000_000, [0.0]


def nights():
    """Every third night October-May, every fifth June-September, all three valid days inside 2025-07-02 to 2026-12-17: about 150, not chosen by weather."""
    import pandas as pd
    D = pd.date_range("2025-07-02", "2026-12-15")
    w = [d for d in D if 6 <= d.month <= 9]
    return sorted(w[::5] + [d for d in D if not 6 <= d.month <= 9][::3])


async def one(st, i, s, h):
    """U.S. part of one hourly map, mm."""
    from compression import zstd
    from zarr.abc.store import RangeByteRequest as R
    from zarr.core.buffer import default_buffer_prototype
    P, key, need = default_buffer_prototype(), f"{V}/c/{i}/{s}/{h - 1}/0/0", Y1 * 3600 * 4
    for t in range(8):
        await asyncio.sleep(max(0, HOLD[0] - time.time()))
        try:
            z = zstd.ZstdDecompressor()
            x = await asyncio.to_thread(z.decompress, (await st.get(key, P, R(0, FIRST))).to_bytes())
            if len(x) < need:
                x += await asyncio.to_thread(z.decompress, (await st.get(key, P, R(FIRST, 26_000_000))).to_bytes())
            return np.frombuffer(x[:need], "<f4").reshape(Y1, 3600)[Y0:, X0:X1] * 1000
        except Exception as e:
            if t == 7:
                raise
            if "429" in str(e):
                if time.time() > HOLD[0]:
                    print("asked to slow down, pause", flush=True)
                HOLD[0] = max(HOLD[0], time.time() + 60 * (t + 1) + 20 * random.random())
            await asyncio.sleep(2 ** min(t, 5))


def opened():
    import icechunk
    import pandas as pd
    import zarr
    a = icechunk.containers_credentials({"https://wn.dynamical.org/chunks/": icechunk.Credentials.HttpAccess()})
    st = icechunk.Repository.open(icechunk.http_storage(URL), authorize_virtual_chunk_access=a).readonly_session("main").store
    return st, pd.DatetimeIndex(pd.to_datetime(zarr.open_group(st, mode="r")["init_time"][:], unit="s"))


def save(p, x, r):
    bad, tmp = int((~np.isfinite(x)).sum()), p.with_suffix(".part.npz")
    np.savez_compressed(tmp, r=np.clip(np.round(100 * np.sqrt(np.clip(np.nan_to_num(x), 0, None))), 0, 65535).astype(np.uint16), missing=bad, init=str(r))
    tmp.replace(p)
    return bad


async def main(files="12"):
    import pandas as pd
    OUT.mkdir(exist_ok=True)
    st, it = opened()
    gate, two, t0 = asyncio.Semaphore(int(files)), asyncio.Semaphore(2), time.time()

    async def get(i, s, h):
        async with gate:
            return await one(st, i, s, h)

    async def night(n):
        p, r = OUT / f"{n:%Y%m%d}.npz", n - pd.Timedelta(hours=6)
        if p.exists():
            return
        if r not in it:
            print(f"{n:%Y%m%d} no run", flush=True)
            return
        async with two:                                       # two nights at a time, so that the connection never waits for a night to be written
            i = it.get_loc(r)
            x = np.stack(await asyncio.gather(*[get(i, s, h) for s in STAT.values() for d in HOURS for h in d])).reshape(2, 3, 8, Y1 - Y0, X1 - X0)
            bad = await asyncio.to_thread(save, p, x, r)
        print(f"{n:%Y%m%d} ok, max mean {np.nanmax(x[0]):.0f} p90 {np.nanmax(x[1]):.0f} mm/h, missing {bad}, {p.stat().st_size / 1e6:.1f} MB [{(time.time() - t0) / 60:.1f} min]", flush=True)
    await asyncio.gather(*[night(n) for n in nights()])


async def check(n="2025-07-04"):
    """Day 1 of one night with all 24 hours of the mean against every third hour times three."""
    import pandas as pd
    st, it = opened()
    i, gate = it.get_loc(pd.Timestamp(n) - pd.Timedelta(hours=6)), asyncio.Semaphore(6)

    async def get(h):
        async with gate:
            return await one(st, i, 0, h)
    x = np.stack(await asyncio.gather(*[get(h) for h in range(19, 43)]))
    a, b = x.sum(0), 3 * x[1::3].sum(0)
    k = a >= 10
    print(f"{n}: max 24 h {a.max():.1f} mm, every third hour {b.max():.1f}; where 10 mm or more: mean difference {np.mean(b[k] / a[k] - 1):+.1%}, typical {np.median(np.abs(b[k] / a[k] - 1)):.1%}, correlation {np.corrcoef(a[k], b[k])[0, 1]:.3f}")


if __name__ == "__main__":
    asyncio.run(check(*sys.argv[2:]) if sys.argv[1:2] == ["check"] else main(*sys.argv[1:]))
