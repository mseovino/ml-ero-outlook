"""ERO-style maps: smoothed probabilities contoured at the official 5/15/40/70% category thresholds."""
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy import ndimage as ndi

from . import config as C, grid

COLORS = ["#8fd18f", "#f2e35e", "#e5534b", "#e043d1"]
NAMES = ["Marginal (5%+)", "Slight (15%+)", "Moderate (40%+)", "High (70%+)"]
# WPC's internal levels (adds 25% and 55%), coloured like WPC's internal graphics
INTERNAL_LEVELS = [0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 1.01]
INTERNAL_COLORS = ["#3fcf3f", "#f2ec3a", "#f0a650", "#f04a43", "#a8403c", "#e64be0"]
INTERNAL_NAMES = ["5%", "15%", "25%", "40%", "55%", "70%"]
# coastline, borders and states (Natural Earth 1:50m, public domain) ship with the repository: the nightly run used to download
# them every time, and a server outage would have stopped it (2026-12-24 audit)
cartopy.config["pre_existing_data_dir"] = Path(__file__).with_name("natural_earth")
ZOOM = 5  # 0.5 deg -> 0.1 deg for drawing
PC = ccrs.PlateCarree()


@lru_cache(1)
def _fine():
    lats = np.linspace(grid.LATS[0], grid.LATS[-1], (grid.NY - 1) * ZOOM + 1)
    lons = np.linspace(grid.LONS[0], grid.LONS[-1], (grid.NX - 1) * ZOOM + 1)
    return lons, lats, grid.fine_land_mask(lons, lats)


def upsample_exact(field, order=1):
    """0.5-deg field -> the 0.1-deg drawing grid, every grid point landing exactly on its fine node (2026-12-02: ndi.zoom
    stretched the grid, shifting fills by up to ~0.4 deg toward the far corner of the domain)."""
    lons, lats, _ = _fine()
    yy, xx = np.meshgrid(np.arange(len(lats)) / ZOOM, np.arange(len(lons)) / ZOOM, indexing="ij")
    return ndi.map_coordinates(np.asarray(field, float), [yy, xx], order=order, mode="nearest")


def _upsample(field):
    lons, lats, land = _fine()
    f = upsample_exact(field)
    return lons, lats, np.where(land, f, np.nan)


def _base(ax, title):
    ax.set_extent([-121, -70, 23.5, 50], PC)
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="0.45", linewidth=0.4)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)
    ax.set_title(title, fontsize=11, loc="left")


def _draw_categories(ax, field, levels, colors=None):
    lons, lats, f = _upsample(field)
    ax.contourf(lons, lats, f, levels=levels, colors=colors or COLORS, transform=PC, alpha=0.85, extend="neither")
    ax.contour(lons, lats, f, levels=levels[:-1], colors="k", linewidths=0.6, transform=PC)


def smooth_prob(prob):
    land = grid.land_mask().astype(float)
    num = ndi.gaussian_filter(np.where(land > 0, prob, 0), 1.0)
    return np.where(land > 0, num / np.maximum(ndi.gaussian_filter(land, 1.0), 1e-6), prob)


def ero_map(prob, title, path, reports=None, wpc_cat=None, obs_boxes=None, wpc_label="WPC issued (08Z)",
            obs_label="MRMS ARI/FFG exceedance", obs_size=2, internal=False, hatch=None, hatch_label=None,
            panel_label="ML outlook", categorical=False):
    """prob: (NY, NX) probability grid (already smoothed). wpc_cat: optional (NY, NX) WPC category grid.
    obs_boxes: optional (lats, lons) of MRMS ARI/FFG exceedance boxes to overlay.
    hatch: optional (NY, NX) bool mask hatched on the ML panel (e.g. first-guess areas that are new this run)."""
    proj = ccrs.LambertConformal(central_longitude=-96, standard_parallels=(33, 45))
    n = 2 if wpc_cat is not None else 1
    fig = plt.figure(figsize=(9.5 * n, 6.4))
    ml_levels, ml_colors = (INTERNAL_LEVELS, INTERNAL_COLORS) if internal else ([0.05, 0.15, 0.40, 0.70, 1.01], COLORS)
    cat_colors = [INTERNAL_COLORS[i] for i in (0, 1, 3, 5)]  # MRGL/SLGT/MDT/HIGH in the internal palette's colours
    if categorical:  # prob holds categories 0-4: contour between whole categories (no false 25%/55% bands)
        ml_levels, ml_colors = [0.5, 1.5, 2.5, 3.5, 4.5], cat_colors
    panels = [(panel_label, prob, ml_levels)]
    if wpc_cat is not None:
        panels.append((wpc_label, wpc_cat.astype(float), [0.5, 1.5, 2.5, 3.5, 4.5]))
    has_boxes = obs_boxes is not None and len(obs_boxes[0])
    for k, (name, field, levels) in enumerate(panels):
        ax = fig.add_subplot(1, n, k + 1, projection=proj)
        _base(ax, f"{name}\n{title}")
        _draw_categories(ax, field, levels, ml_colors if k == 0 else None)
        if k == 0 and hatch is not None and hatch.any():
            lons, lats, f = _upsample(hatch.astype(float))
            ax.contourf(lons, lats, f, levels=[0.5, 1.5], colors="none", hatches=["////"], transform=PC, zorder=3)
        if has_boxes:
            ax.scatter(obs_boxes[1], obs_boxes[0], s=obs_size, marker="s", c="#333333", alpha=0.7, transform=PC, zorder=4,
                       linewidths=0)
        if reports is not None and len(reports):
            ax.scatter(reports.lon, reports.lat, s=7, c="#1f3fbf", transform=PC, zorder=5, label="flash flood reports")
    handles = [Patch(color=c, label=l) for c, l in (zip(cat_colors, ["MRGL", "SLGT", "MDT", "HIGH"]) if categorical else
                                                      zip(INTERNAL_COLORS, INTERNAL_NAMES) if internal else zip(COLORS, NAMES))]
    if hatch is not None and hatch.any():
        handles.append(Patch(facecolor="white", edgecolor="k", hatch="////", label=hatch_label or "hatched"))
    if has_boxes:
        handles.append(plt.Line2D([], [], ls="", marker="s", ms=4, color="#333333", label=obs_label))
    if reports is not None and len(reports):
        handles.append(plt.Line2D([], [], ls="", marker="o", ms=4, color="#1f3fbf", label="flash flood reports"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
