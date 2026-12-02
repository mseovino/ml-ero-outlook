"""Four-panel comparison for one valid day and lead (local product; CSU-MLP is not published on the site):
impact-scale first guess | WPC 08Z | CSU-MLP | practically perfect ERO (PP-IS v5, with its evidence markers).
    python -m scripts.compare4 SITE_MAP_DIR VALID(YYYYMMDD) DAY [ari|ufvs]   -> output/compare/compare_<valid>_d<day>.png
SITE_MAP_DIR = published map data (the site's map/ folder). Fills drawn as on the map (scripts/map_export contouring).
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import shape

from ero import config as C, grid, plot
from scripts import csu_mlp
from scripts import map_export as M

OUT = C.OUTPUT / "compare"
COL = ["#3fcf3f", "#f2ec3a", "#f0a650", "#f04a43", "#a8403c", "#e64be0"]   # 5 / 15 / 25 / 40 / 55 / 70 %
CATCOL = {1: COL[0], 2: COL[1], 3: COL[3], 4: COL[5]}
L = grid.land_mask()


def _dec(s):
    return np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX).astype(float)


def _prob(f):
    e = _dec(f["grid"])
    return np.where(e == 255, np.nan, e / 100)


def _cnt(g, pp, thr, t):
    f, o = (np.nan_to_num(g, nan=0.0) >= thr) & L, (pp >= t) & L
    h = (f & o).sum()
    return h / max(f.sum() + o.sum() - h, 1)


def _draw_prob(ax, a):
    for feat in M.cat_bands(np.where(L, np.nan_to_num(a), 0.0), M.PROB_LEVELS):
        ax.add_geometries([shape(feat["geometry"])], crs=plot.PC, facecolor=COL[feat["properties"]["band"]],
                          edgecolor="none", alpha=0.9, zorder=2)


def _draw_cat(ax, c):
    R = M.cat_regions(c.astype(float), [0.5, 1.5, 2.5, 3.5])
    for k, g in enumerate(R, 1):
        if g is not None:
            ax.add_geometries([g], crs=plot.PC, facecolor=CATCOL[k], edgecolor="none", alpha=0.9, zorder=2 + k)


def _pts(ax, feats, **kw):
    xy = [p for f in feats or [] for p in f["geometry"]["coordinates"]]
    if xy:
        a = np.array(xy)
        ax.scatter(a[:, 0], a[:, 1], transform=plot.PC, zorder=8, **kw)


def main(site, valid, day, ver="ari"):
    site, day = Path(site), int(day)
    v = dt.datetime.strptime(valid, "%Y%m%d")
    init = f"{v - dt.timedelta(days=day - 1):%Y%m%d}"
    dd = json.loads((site / f"{init}.json").read_text())["days"][str(day)]
    ours = _prob(dd["fields"]["fg_imp"]) if "fg_imp" in dd.get("fields", {}) else _prob(dd["fg"])
    w = dd.get("wpc", {}).get("08Z")
    wpc = _dec(w["grid"]) if w else None
    pp = _dec(dd["pp"]["grid"]) if "pp" in dd else None
    csu = csu_mlp.grids(ver).get((int(valid), day))
    fig, axs = plt.subplots(2, 2, figsize=(18, 11.5), subplot_kw=dict(projection=plot.PC))
    vt = f"Valid {v:%Y-%m-%d} 12Z - {v + dt.timedelta(days=1):%Y-%m-%d} 12Z"
    fig.suptitle(f"Day {day} comparison  |  Init {init} 00Z  |  {vt}", fontsize=15, fontweight="bold")

    def title(name, a, cat=False):
        if a is None:
            return f"{name}  |  not available"
        g = np.where(a >= 4, .7, np.where(a >= 3, .4, np.where(a >= 2, .15, np.where(a >= 1, .05, 0)))) if cat else a
        pk = f"peak {['none', 'MRGL', 'SLGT', 'MDT', 'HIGH'][int(np.nanmax(a))]}" if cat else f"peak {np.nanmax(np.where(L, a, np.nan)):.0%}"
        sc = "" if pp is None or a is pp else f"  |  CSI vs PP: SLGT+ {_cnt(g, pp, .15, 2):.2f}, MDT+ {_cnt(g, pp, .40, 3):.2f}"
        return f"{name}  |  {pk}{sc}"

    panels = [("ML impact-scale", ours, False), ("WPC 08Z", wpc, True),
              (f"CSU-MLP ({'FFG/ARI' if ver == 'ari' else 'UFVS'})", csu, False), ("Practically perfect (v5)", pp, True)]
    for ax, (name, a, cat) in zip(axs.ravel(), panels):
        plot._base(ax, "")
        ax.set_title(title(name, a, cat), fontsize=11.5, fontweight="bold")
        if a is None:
            continue
        (_draw_cat if cat else _draw_prob)(ax, a)
    if pp is not None:
        ax = axs[1, 1]
        P = dd["pp"]
        _pts(ax, P.get("imp"), s=5, c="k")
        _pts(ax, P.get("rep"), s=14, c="#7a3db8")
        _pts(ax, P.get("con"), s=26, marker="s", facecolors="none", edgecolors="#d96f00", linewidths=1)
        _pts(ax, P.get("cat"), s=40, marker="x", c="k", linewidths=1.4)
        if P.get("s2"):
            a = np.array(P["s2"])
            ax.scatter(a[:, 0], a[:, 1], s=36, marker="^", c="#1f5fd1", edgecolors="w", linewidths=0.5, transform=plot.PC, zorder=9)
        ax.set_title(ax.get_title() + f"  |  {P.get('status', '')}", fontsize=11.5, fontweight="bold")
    hd = [Patch(color=c, label=l) for c, l in zip(COL, ["5%  MRGL", "15%  SLGT", "25%", "40%  MDT", "55%", "70%  HIGH"])]
    hd += [Line2D([], [], ls="", marker="o", ms=3, c="k", label="warning impact"),
           Line2D([], [], ls="", marker="o", ms=4, c="#7a3db8", label="report only"),
           Line2D([], [], ls="", marker="s", ms=6, mfc="none", mec="#d96f00", label="CONSIDERABLE"),
           Line2D([], [], ls="", marker="x", ms=7, c="k", label="CATASTROPHIC"),
           Line2D([], [], ls="", marker="^", ms=7, c="#1f5fd1", label="serious report")]
    fig.legend(handles=hd, loc="lower center", ncol=11, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.008, "Categorical products (WPC, PP) drawn at category level. PP v5 is an impact truth built from the data the ML "
             "model trains on; CSU targets FFG/ARI exceedance (or UFVS). Context, not a contest.", ha="center", fontsize=9, color="0.35")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"compare_{valid}_d{day}.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    print(f"wrote {p}")
    return p


if __name__ == "__main__":
    main(*sys.argv[1:])
