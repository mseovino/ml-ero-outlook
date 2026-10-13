"""Score archived live forecasts (output/live/<init>/) against UFVS and WPC's 08Z ERO once UFVS is posted.

Truths (VALIDATION.md sections 9, 11): full UFVS and ST4>FFG-only, both with the MRMS frozen-precipitation mask.
Scores v1.0 (`prob`), v1.1 experimental (`prob_v11`, when archived) and WPC's 08Z outlook at nominal category
probabilities. Appends one row per (init, day) to output/live/scores_v2.csv (rows already scored are skipped).
The original output/live/scores.csv (unmasked, v1.0 only) is left as it was.
    python -m scripts.score_live
"""
import datetime as dt
import json

import numpy as np
import pandas as pd

from ero import config as C, grid, ptype, ufvs, wpc
from ero.verify import WPC_NOMINAL
from scripts.frozen_mask import FROZEN_SHARE, cell_frozen

LIVE = C.OUTPUT / "live"
SCORES = LIVE / "scores_v2.csv"
# WPC posts a day's UFVS files ~21Z the day after the 12Z-12Z window ends and regenerates them daily (late LSRs, USGS)
# through about valid + 4 days ~21Z (Last-Modified headers, Sep-Oct 2026). Score only the settled version.
FINAL_DAYS = 5


def refresh_ufvs(valid):
    """Re-download any cached UFVS file fetched before it was final (old copy kept as *.prelim.geojson)."""
    final_after = dt.datetime.combine(valid + dt.timedelta(days=FINAL_DAYS), dt.time(0))
    for layer in ufvs.LAYERS:
        f = ufvs.RAW_DIR / f"{layer}_{valid:%Y%m%d}.geojson"
        if f.exists() and dt.datetime.utcfromtimestamp(f.stat().st_mtime) < final_after:
            f.replace(f.with_name(f.stem + ".prelim.geojson"))


def truths(valid):
    """(full_masked, ffg_masked) bool grids, or None if UFVS isn't posted yet."""
    refresh_ufvs(valid)
    ufvs.download(valid, valid)
    st4 = ufvs._rasterize_day(valid, ["ST4gFFG", "ST4gARI"])
    if st4 is None:  # vday1 never posted: same recovery rule as the backtests (VALIDATION.md section 13)
        from scripts.fill_ufvs_missing import record, recover_date
        record(valid, recover_date(valid))
        st4 = ufvs._rasterize_day(valid, ["ST4gFFG", "ST4gARI"])
    if st4 is None:
        return None
    ffg = ufvs._rasterize_day(valid, ["ST4gFFG"])
    rep = ufvs._rasterize_day(valid, ["LSRFLASH", "LSRREG", "USGS"])
    zero = np.zeros((grid.NY, grid.NX), bool)
    ffg = ffg if ffg is not None else zero
    rep = rep if rep is not None else zero
    ptype.process_day(valid)
    fz = cell_frozen(valid)
    frozen = fz > FROZEN_SHARE if fz is not None else zero
    return (st4 & ~frozen) | rep, ffg & ~frozen


def main():
    done = set()
    if SCORES.exists():
        prev = pd.read_csv(SCORES)
        done = set(zip(prev.init, prev.day))
    land = grid.land_mask()
    rows = []
    for d in sorted(p for p in LIVE.iterdir() if p.is_dir() and p.name.isdigit()):
        init = dt.datetime.strptime(d.name, "%Y%m%d").date()
        cats, cats16 = None, None
        for day in (1, 2, 3, 4, 5):
            if (int(d.name), day) in done or not (d / f"day{day}.npz").exists():
                continue
            valid = init + dt.timedelta(days=day - 1)
            if valid > dt.datetime.utcnow().date() - dt.timedelta(days=FINAL_DAYS):
                continue  # UFVS not posted yet or still being revised
            t = truths(valid)
            if t is None:
                continue
            if cats is None:
                cats = wpc.issued_for(init)
                cats16 = wpc.issued_for(init, cycle=16)  # WPC's 16Z Day 1 update (covers 16Z-12Z; scored on 12Z-12Z obs)
            z = np.load(d / f"day{day}.npz")
            meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
            row = dict(init=int(d.name), day=day, valid=valid.isoformat(), late=bool(meta.get("late_after_08z", False)))
            for tname, obs in zip(("full", "ffg"), t):
                y = obs[land].astype(float)
                row[f"rate_{tname}"] = y.mean()
                row[f"bs_v10_{tname}"] = np.mean((z["prob"][land] - y) ** 2)
                if "prob_v11" in z.files:
                    row[f"bs_v11_{tname}"] = np.mean((z["prob_v11"][land] - y) ** 2)
                if (d / f"day{day}_v20.npz").exists():
                    row[f"bs_v20_{tname}"] = np.mean((np.load(d / f"day{day}_v20.npz")["prob"][land] - y) ** 2)
                if (d / f"day{day}_modelb20.npz").exists():
                    row[f"bs_modelb20_{tname}"] = np.mean((np.load(d / f"day{day}_modelb20.npz")["prob"][land] - y) ** 2)
                if (d / f"day{day}_modelb.npz").exists():
                    row[f"bs_modelb_{tname}"] = np.mean((np.load(d / f"day{day}_modelb.npz")["prob"][land] - y) ** 2)
                if (d / f"day{day}_v20l.npz").exists():
                    row[f"bs_v20l_{tname}"] = np.mean((np.load(d / f"day{day}_v20l.npz")["prob"][land] - y) ** 2)
                if (d / f"day{day}_v12l.npz").exists():
                    row[f"bs_v12l_{tname}"] = np.mean((np.load(d / f"day{day}_v12l.npz")["prob"][land] - y) ** 2)
                if (d / f"day{day}_v14.npz").exists():
                    row[f"bs_v14_{tname}"] = np.mean((np.load(d / f"day{day}_v14.npz")["prob"][land] - y) ** 2)
                if (d / f"day{day}_v12.npz").exists():
                    row[f"bs_v12_{tname}"] = np.mean((np.load(d / f"day{day}_v12.npz")["prob"][land] - y) ** 2)
                if cats is not None:
                    row[f"bs_wpc_{tname}"] = np.mean((WPC_NOMINAL[cats[day][land]] - y) ** 2)
                if day == 1 and cats16 is not None:
                    row[f"bs_wpc16_{tname}"] = np.mean((WPC_NOMINAL[cats16[1][land]] - y) ** 2)
            rows.append(row)
    if rows:
        new = pd.DataFrame(rows)
        allr = pd.concat([pd.read_csv(SCORES), new]) if SCORES.exists() else new
        allr.to_csv(SCORES, index=False)  # rewrite so columns stay aligned when v1.1 appears
        print(new.to_string(index=False))
    allr = pd.read_csv(SCORES) if SCORES.exists() else pd.DataFrame()
    if len(allr):
        print("\nrunning mean Brier by day (lower is better):")
        cols = [c for c in allr if c.startswith("bs_")]
        print(allr.groupby("day")[cols].mean().round(5).assign(n=allr.groupby("day").size()).to_string())
    else:
        print("nothing scoreable yet")


if __name__ == "__main__":
    main()
    try:  # refresh the local viewer so final scores replace provisional ones; never affects scoring
        from scripts.viewer import main as build_viewer
        build_viewer()
    except Exception as e:
        print(f"viewer failed: {e}")
