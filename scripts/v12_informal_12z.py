"""INFORMAL: run the frozen v1.2 on a 12Z cycle (it was trained on 00Z cycles; not part of any test).

ERO days stay the same calendar 12Z-12Z windows as the same-date 00Z run, so every forecast-hour window is shifted
12 h earlier (Day 1 = f00-f24 instead of f12-f36, etc.). Models trained at 00Z lead times are applied 12 h fresher.
    python -m scripts.v12_informal_12z YYYY-MM-DD
Writes output/v12_rerun/<date>_12z/.
"""
import datetime as dt
import os
import sys
import time

import numpy as np

from ero import aiens, config as C, gefs, gefs3

SHIFT = 12


def patch_hours():
    orig = C.day_fhrs

    def shifted(day):
        return [h - SHIFT for h in orig(day)]
    C.day_fhrs = shifted
    for mod in ("ero.features", "ero.features3", "ero.stack", "scripts.predict_base_2026"):
        m = sys.modules.get(mod)
        if m is not None and hasattr(m, "C"):
            m.C.day_fhrs = shifted
    aiens.EP_WINDOWS = {d: f"{24 * (d - 1)}-{24 * d}" for d in (1, 2, 3, 4, 5)}  # 12Z run: 12Z-12Z windows


def inputs(init):
    fh = list(range(6, 133, 6))
    gefs.download_cycle(init, fhrs=list(range(6, 91, 6)))
    gefs.download_extras(init, xfhrs=[6, 18, 30, 42, 54, 66, 78, 90])
    gefs.download_ext(init)
    gefs3.download_operational_cycle(init, fhrs=list(range(6, 91, 6)))
    gefs3.download_operational_cycle(init, fhrs=gefs3.EXT_FHRS, path=gefs3.ext_path(init))
    aiens.download_ep("aifsens_ep", init)
    if os.environ.get("NO_AIGEFS") != "1":
        aiens.download_aigefs(init, fhrs=fh)


def main(date):
    init = dt.datetime.combine(dt.date.fromisoformat(date), dt.time(12))
    patch_hours()
    for k in range(40):  # wait for all 12Z inputs (AIGEFS is last, ~19Z)
        try:
            inputs(init)
            break
        except Exception as e:
            print(f"inputs not ready ({str(e)[:100]}); retry in 10 min", flush=True)
            time.sleep(600)
    else:
        raise SystemExit("12Z inputs never became available")
    from scripts import live_v12
    out = C.OUTPUT / "v12_rerun" / (f"{init:%Y%m%d}_12z" + ("_noaigefs" if os.environ.get("NO_AIGEFS") == "1" else ""))
    out.mkdir(parents=True, exist_ok=True)
    live_v12.run(init, out)
    from ero import grid, plot
    L = grid.land_mask()
    for day in (1, 2, 3, 4, 5):
        p = np.load(out / f"day{day}_v12.npz")["prob"]
        v = init.date() + dt.timedelta(days=day - 1)
        plot.ero_map(np.where(L, p, 0), f"v1.2 INFORMAL 12Z re-run, Day {day}: 12Z {v:%a %b %d} - 12Z "
                     f"{v + dt.timedelta(days=1):%a %b %d}", out / f"day{day}_v12_internal.png", internal=True)
    print("== 12Z informal done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
