"""Diagnose one case: what the GEFS forecast, what Stage IV observed, and one case-specific panel.

    python -m scripts.case_diag YYYY-MM-DD DAY {temp|antecedent|ml}

Panels: GEFS 31-member mean QPF for the ERO day; GEFS probability of > 2 in; Stage IV observed (max within each
0.5-degree cell); and either the GEFS control's minimum 2-m temperature (temp), observed + forecast rain on the
outlook's earlier days (antecedent), or the ML probability (ml). Gray squares: full UFVS observations.
"""
import datetime as dt
import os
import sys

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from ero import config as C, gefs, gefs3, grid, stage4, ufvs, verify
from ero.features3 import _to_grid

PC = ccrs.PlateCarree()
IN = 25.4
QPF_LEV = [0.01, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6]
QPF_COL = ["#d9f0d3", "#a6dba0", "#5aae61", "#1b7837", "#fee08b", "#fdae61", "#f46d43", "#d73027", "#a50026"]


def day_qpf(c, fhrs_key, apcp_key, day, members=True):
    fh = list(c[fhrs_key])
    ii = [fh.index(f) for f in C.day_fhrs(day)]
    a = c[apcp_key][:, ii].astype(np.float32).sum(1) if members else c[apcp_key][ii].astype(np.float32).sum(0)
    return np.nan_to_num(a)


def obs_points(valid):
    g = ufvs.load().get(int(valid.strftime("%Y%m%d")))
    if g is None:
        return np.array([]), np.array([])
    iy, ix = np.nonzero(g & grid.land_mask())
    return grid.LATS[iy], grid.LONS[ix]


def panel(ax, field, title, levels, colors, label, pts, contour=None):
    ax.set_extent([-121, -70, 23.5, 50], PC)
    land = grid.land_mask()
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels + [1e9], cmap.N)
    f = np.where(land & (field >= levels[0]), field, np.nan)
    m = ax.pcolormesh(grid.LONS, grid.LATS, f, cmap=cmap, norm=norm, transform=PC, shading="nearest")
    if contour is not None:
        ax.contour(grid.LONS, grid.LATS, contour[0], levels=[contour[1]], colors="#2166ac", linewidths=1.6,
                   transform=PC)
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="0.45", linewidth=0.4)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)
    ax.scatter(pts[1], pts[0], s=5, marker="s", c="0.25", transform=PC, zorder=5)
    ax.set_title(title, fontsize=10, loc="left")
    cb = plt.colorbar(m, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, ticks=levels)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)


def main():
    valid = dt.datetime.strptime(sys.argv[1], "%Y-%m-%d")
    day, extra = int(sys.argv[2]), sys.argv[3]
    init = valid - dt.timedelta(days=day - 1)
    c = gefs.load_cycle(init, ext=False)
    mem = day_qpf(c, "fhrs", "mem_apcp", day) / IN
    st4 = stage4.load_day(valid.date())
    obs = _to_grid(st4[0])[1] / IN if st4 is not None else np.full((grid.NY, grid.NX), np.nan)
    pts = obs_points(valid)
    ttl = f"valid 12Z {valid:%b %d %Y} (Day {day}, GEFS {init:%m/%d} 00Z)"

    fig = plt.figure(figsize=(16, 10.5))
    proj = ccrs.LambertConformal(central_longitude=-96, standard_parallels=(33, 45))
    axs = [fig.add_subplot(2, 2, k + 1, projection=proj) for k in range(4)]
    panel(axs[0], mem.mean(0), f"GEFS mean 24-h QPF, {ttl}", QPF_LEV, QPF_COL, "inches", pts)
    panel(axs[1], (mem > 2).mean(0) * 100, "GEFS probability of > 2 in (31 members)", [5, 10, 20, 30, 50, 70, 90],
          ["#deebf7", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"], "%", pts)
    panel(axs[2], obs, "Stage IV observed 24-h (max in each 0.5° cell)", QPF_LEV, QPF_COL, "inches", pts)
    info = {}
    if extra == "temp":
        with np.load(gefs3.cycle_path(init)) as z:
            fh = list(z["fhrs"])
            ii = [fh.index(f) for f in C.day_fhrs(day)]
            tmin = (z["ctl_t2m"][ii].min(0) - 273.15) * 9 / 5 + 32
            t850 = z["ctl_t850"][ii].min(0) - 273.15
        panel(axs[3], tmin, "GEFS control min 2-m temp over the day (°F); blue = 850-mb 0°C",
              [-10, 10, 20, 28, 32, 36, 45, 55], ["#3f007d", "#6a51a3", "#9e9ac8", "#c6dbef", "#fee0b6", "#fdb863",
                                                  "#e08214", "#b35806"], "°F", pts, contour=(t850, 0.0))
        g = ufvs.load()[int(valid.strftime("%Y%m%d"))] & grid.land_mask()
        info["obs cells with GEFS min 2-m temp <= 32F"] = f"{(tmin[g] <= 32).mean():.0%} of {g.sum()}"
        info["obs cells with GEFS min 2-m temp <= 34F"] = f"{(tmin[g] <= 34).mean():.0%}"
    elif extra == "antecedent":
        prior = [valid.date() - dt.timedelta(days=k) for k in range(1, day)]
        ob = [stage4.load_day(d) for d in prior]
        obs_prior = sum(_to_grid(x[0])[0] for x in ob if x is not None) / IN
        fc_prior = sum(day_qpf(c, "fhrs", "mem_apcp", d).mean(0) for d in range(1, day)) / IN
        panel(axs[3], obs_prior, f"Observed rain on the outlook's Days 1–{day - 1} (cell mean); "
              f"blue = GEFS fcst 2 in", QPF_LEV, QPF_COL, "inches", pts, contour=(fc_prior, 2.0))
        info["missing Stage IV days"] = sum(x is None for x in ob)
    else:
        df = pd.read_parquet(C.OUTPUT / "sealed_2026" / "blend_pred_2026.parquet")
        df = df[(df.valid == int(valid.strftime("%Y%m%d"))) & (df.day == day)].copy()
        df["prob_s"] = verify.smooth_oof(df)
        p = np.zeros((grid.NY, grid.NX))
        p[df.iy, df.ix] = df.prob_s
        panel(axs[3], p * 100, "ML probability (%)", [5, 15, 40, 70], ["#8fd18f", "#f2e35e", "#e5534b", "#e043d1"],
              "%", pts)
    fig.tight_layout()
    out = C.OUTPUT / f"diag_{valid:%Y%m%d}_day{day}.png"
    fig.savefig(out, dpi=110)
    print(out, info)
    # where the GEFS put the heaviest rain vs where it fell
    for name, f in (("GEFS mean", mem.mean(0)), ("Stage IV", obs)):
        f = np.where(grid.land_mask(), np.nan_to_num(f), 0)
        iy, ix = np.unravel_index(np.argmax(f), f.shape)
        print(f"{name:9s} max {f.max():.2f} in at {grid.LATS[iy]:.1f}N {-grid.LONS[ix]:.1f}W")


if __name__ == "__main__":
    main()
