"""v2.0 data: ECMWF AIFS Single (deterministic) 00Z runs from the dynamical.org archive (Apr 2024 onward).

For each 00Z init: precipitation_surface (kg m-2 s-1, as stored by dynamical.org) at leads 6..132 h every 6 h over
CONUS (20-55N, 130-60W, native 0.25 deg), converted to mm per 6 h assuming the value is the mean rate over the
preceding 6 h (checked against a known event before use). Output data/processed/aifs_single/aifs_<YYYYMMDD>.npz
with "tp6" (23, nlat, nlon) float16, "lat", "lon", "lead_h". Resumable, atomic writes.
    python -m scripts.aifs_pull 2024-04-01 2026-10-10
"""
import datetime as dt
import sys
import time

import numpy as np

from ero import config as C

OUT = C.PROCESSED / "aifs_single"
OUT.mkdir(parents=True, exist_ok=True)
LEADS = [f"{h}h" for h in range(6, 133, 6)]


def main(a, b):
    import dynamical_catalog
    ds = dynamical_catalog.open("ecmwf-aifs-single-forecast")
    p = ds["precipitation_surface"]
    inits = [t for t in ds.init_time.values if np.datetime64(a) <= t <= np.datetime64(b) + np.timedelta64(23, "h")
             and str(t)[11:13] == "00"]
    todo = [t for t in inits if not (OUT / f"aifs_{str(t)[:10].replace('-', '')}.npz").exists()]
    print(f"AIFS pull: {len(inits)} 00Z inits, {len(todo)} to do", flush=True)
    t0 = time.time()
    for n, t in enumerate(todo, 1):
        s = str(t)[:10].replace("-", "")
        out = OUT / f"aifs_{s}.npz"
        for k in range(4):
            try:
                x = p.sel(init_time=t, lead_time=LEADS, latitude=slice(55, 20), longitude=slice(-130, -60)).load()
                break
            except Exception as e:
                print(f"{s}: retry {k + 1} ({str(e)[:80]})", flush=True)
                time.sleep(5 * 2 ** k)
        else:
            print(f"{s}: FAILED", flush=True)
            continue
        tp6 = (x.values * 21600.0).astype(np.float16)
        if not np.isfinite(tp6.astype(np.float32)).any():
            print(f"{s}: FAILED (all missing)", flush=True)
            continue
        part = out.with_name(out.stem + ".partial.npz")
        np.savez_compressed(part, tp6=tp6, lat=x.latitude.values.astype(np.float32),
                            lon=x.longitude.values.astype(np.float32), lead_h=np.arange(6, 133, 6))
        part.replace(out)
        if n % 50 == 0:
            rate = (time.time() - t0) / n
            print(f"  {n}/{len(todo)} done, {rate:.1f} s/init, ETA {rate * (len(todo) - n) / 3600:.1f} h", flush=True)
    print("== AIFS DONE", flush=True)


if __name__ == "__main__":
    main(dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2]))
