"""Section 135 map review: Days 4-5 MDT confidence rule (VALIDATION.md 135; display only, nothing live).
    python -m scripts.s135_d45_mdt SITE_MAP_DIR   -> output/s135/s135_d45_mdt_review.pdf + output/s135_d45_mdt.txt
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
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage as ndi

from ero import config as C, grid, plot
from scripts import s114_scorecard as S
from scripts.compare4 import COL, _draw_cat, _draw_prob
from scripts.s115_overlay import rows as srows, to_grids
from scripts.s124_pp import L, catgrid, pp_v5, reports, tags_v5, truth_v5
from scripts.s133_d45 import shadow

OUT = C.OUTPUT / "s135"
lines = []
K3 = np.ones((3, 3), bool)


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def rule(g, prev, day):
    """(proposed grid, higher-end-potential mask) for a Day 4 / 5 shadow grid g; prev = the previous run's Day 5 grid
    for the same valid date (Day 4 only; None = not available)."""
    g = np.array(g, float)
    m = np.nan_to_num(g) >= 0.40
    keep = np.zeros_like(m)
    if day == 4 and prev is not None:
        keep = m & ndi.binary_dilation(np.nan_to_num(prev) >= 0.40, K3)
    hp = m & ~keep
    out = np.where(hp, 0.399, g)
    out = np.where(keep & (np.nan_to_num(out) >= 0.70), 0.69, out)     # no HIGH at Days 4-5
    return out, hp & L


def _hatch(ax, mask):
    from shapely.geometry import box
    from shapely.ops import unary_union
    iy, ix = np.where(mask)
    if not len(iy):
        return
    geo = unary_union([box(grid.LONS[j] - .25, grid.LATS[i] - .25, grid.LONS[j] + .25, grid.LATS[i] + .25) for i, j in zip(iy, ix)])
    geo = geo.buffer(0.15).buffer(-0.05)
    ax.add_geometries([geo], crs=plot.PC, facecolor="none", edgecolor="#5a1a5a", hatch="////", linewidth=1.4, zorder=6)


def page(pdf, title, cur, prop, hp, wpc, pp, marks, prev_txt):
    fig, axs = plt.subplots(2, 2, figsize=(17, 11), subplot_kw=dict(projection=plot.PC))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    m = np.nan_to_num(cur) >= .40
    if m.any():
        iy, ix = np.where(m)
        ext = [grid.LONS[ix].min() - 9, grid.LONS[ix].max() + 9, grid.LATS[iy].min() - 6, grid.LATS[iy].max() + 6]
    else:
        ext = [-121, -70, 23.5, 50]
    for ax, (t, a, cat) in zip(axs.ravel(), [("Current impact-scale map", cur, False),
                                              ("Proposed (135): hatched = higher-end potential", prop, False),
                                              ("WPC (08Z)", wpc, True), ("Practically perfect (PP-IS v5)", pp, True)]):
        plot._base(ax, t)
        ax.set_extent(ext, plot.PC)
        if a is None:
            ax.text(0.5, 0.5, "not available", transform=ax.transAxes, ha="center")
            continue
        (_draw_cat if cat else _draw_prob)(ax, a)
    _hatch(axs[0, 1], hp)
    if marks:
        ax = axs[1, 1]
        for key, kw in (("imp", dict(s=6, c="k")), ("rep", dict(s=14, c="#7a3db8")),
                        ("con", dict(s=28, marker="s", facecolors="none", edgecolors="#d96f00", linewidths=1)),
                        ("cat", dict(s=40, marker="x", c="k", linewidths=1.4))):
            if marks.get(key) is not None and marks[key].any():
                iy, ix = np.where(marks[key])
                ax.scatter(grid.LONS[ix], grid.LATS[iy], transform=plot.PC, zorder=8, **kw)
        if marks.get("s2") is not None and len(marks["s2"]):
            ax.scatter(marks["s2"][:, 0], marks["s2"][:, 1], s=36, marker="^", c="#1f5fd1", edgecolors="w", linewidths=.5, transform=plot.PC, zorder=9)
    fig.text(0.5, 0.06, prev_txt, ha="center", fontsize=11)
    hd = [Patch(color=c, label=l) for c, l in zip(COL, ["5% MRGL", "15% SLGT", "25%", "40% MDT", "55%", "70% HIGH"])]
    hd += [Patch(facecolor="none", edgecolor="#5a1a5a", hatch="////", label="higher-end potential"),
           Line2D([], [], ls="", marker="o", ms=3, c="k", label="warning impact"),
           Line2D([], [], ls="", marker="o", ms=4, c="#7a3db8", label="report only"),
           Line2D([], [], ls="", marker="s", ms=6, mfc="none", mec="#d96f00", label="CONSIDERABLE"),
           Line2D([], [], ls="", marker="x", ms=7, c="k", label="CATASTROPHIC"),
           Line2D([], [], ls="", marker="^", ms=7, c="#1f5fd1", label="serious report")]
    fig.legend(handles=hd, loc="lower center", ncol=12, fontsize=9.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    pdf.savefig(fig)
    plt.close(fig)


def main(site):
    site = Path(site)
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, W, REG = S.ml_grids(), S.wpc_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids(R, zc["p"], ML)
    d5, T5, _ = truth_v5()
    di5 = {v: i for i, v in enumerate(d5)}
    TG, RP = tags_v5(), reports()
    rp = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    rp = rp[rp.cause.isin(["flash_rain", "flood_rain"]) & (rp.sev >= 2)]
    z0 = np.zeros_like(L)
    SH = {k: shadow(GC[k], ML[k], None, None, k[1], model) for k in GC if k[1] >= 4 and k[0] <= 20260930}
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = PdfPages(OUT / "s135_d45_mdt_review.pdf")
    log("Section 135 map review (descriptive): Days 4-5 MDT confidence rule. Kept = MDT+ that the rule keeps.")
    log("valid    day | MDT cells | prev run Day 5 MDT nearby | kept / demoted cells | PP v5 max on kept / on demoted / within ~200 km")
    tally = {"kept": [], "demoted": []}
    for k in sorted(SH):
        v, d = k
        g = SH[k]
        if not (np.nan_to_num(g)[L] >= .40).any() or v not in di5 or v not in TG:
            continue
        prev = SH.get((v, 5)) if d == 4 else None
        prop, hp = rule(g, prev, d)
        keep = (np.nan_to_num(prop) >= .40) & L
        i = di5[v]
        con, cat = TG[v]
        rep, s2 = RP.get(v, (z0, z0))
        pp = pp_v5(T5["I"][i].astype(bool) & L, T5["I-strict"][i].astype(bool) & L, con, cat, rep, s2)[1]
        m = (np.nan_to_num(g) >= .40) & L
        near = ndi.binary_dilation(m, K3, iterations=4) & L
        mk = lambda x: int(pp[x].max()) if x.any() else None
        log(f"{v} D{d} | {int(m.sum()):3d} | {'yes' if keep.any() else ('no' if d == 4 else 'n/a (Day 5)')} | {int(keep.sum())} / {int(hp.sum())} | "
            f"{mk(keep)} / {mk(hp)} / {int(pp[near].max())}")
        if keep.any():
            tally["kept"].append(mk(keep))
        if hp.any():
            tally["demoted"].append(mk(hp))
        s2p = rp[rp.eroday == v][["lon", "lat"]].values.astype(float)
        marks = dict(imp=T5["I-strict"][i].astype(bool) & L, rep=(T5["I"][i].astype(bool) | rep) & L & ~T5["I-strict"][i].astype(bool),
                     con=con & ~cat & L, cat=cat & L, s2=s2p)
        w = catgrid(W[k]) if k in W else None
        pt = f"Previous run's Day 5 for this date: {'MDT nearby -> confirmed' if keep.any() else 'no MDT nearby -> not confirmed'}" if d == 4 \
            else "Day 5: no earlier run to confirm -> shown as higher-end potential"
        page(pdf, f"Backtest  |  Day {d}  |  valid {v}  (init {dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y-%m-%d} 00Z)",
             g, prop, hp, w, pp, marks, pt)
    for key, vals in tally.items():
        a = np.array(vals)
        log(f"  PP v5 on the {key} MDT cells: MDT+ {int((a >= 3).sum())}, SLGT {int((a == 2).sum())}, below {int((a < 2).sum())} (of {len(a)} cases)")
    # live cases since 10/14 (published shadow; previous run from the published archive)
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX).astype(float)
    pv = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]))
    log("\nLive Days 4-5 MDT since 10/14:")
    for f in sorted(site.glob("2026*.json")):
        r = json.loads(f.read_text())
        for d in (4, 5):
            x = r["days"].get(str(d))
            if not x or "fg_imp" not in x.get("fields", {}):
                continue
            g = pv(x["fields"]["fg_imp"])
            if not (np.nan_to_num(g)[L] >= .40).any():
                continue
            v = x["valid"].replace("-", "")
            prev = None
            if d == 4:
                pinit = f"{dt.datetime.strptime(f.stem, '%Y%m%d') - dt.timedelta(days=1):%Y%m%d}"
                pf = site / f"{pinit}.json"
                if pf.exists():
                    y = json.loads(pf.read_text())["days"].get("5")
                    prev = pv(y["fields"]["fg_imp"]) if y and "fg_imp" in y.get("fields", {}) else None
            prop, hp = rule(g, prev, d)
            keep = (np.nan_to_num(prop) >= .40) & L
            ppf = C.PROCESSED / "pp_live" / f"{v}.npz"
            pp = np.load(ppf)["cat"] if ppf.exists() else None
            log(f"  run {f.stem} Day {d} valid {v}: {int((np.nan_to_num(g) >= .4)[L].sum())} MDT cells -> kept {int(keep.sum())}, demoted {int(hp.sum())}; "
                f"PP v5 {'not built yet' if pp is None else int(pp[ndi.binary_dilation((np.nan_to_num(g) >= .4) & L, K3, iterations=4) & L].max())}")
            w = _dec_wpc(x)
            page(pdf, f"Live  |  Day {d}  |  valid {v}  (run {f.stem} 00Z)", g, prop, hp, w, pp, None,
                 ("Previous run's Day 5: " + ("MDT nearby -> confirmed" if keep.any() else "no MDT nearby -> not confirmed")) if d == 4
                 else "Day 5: no earlier run to confirm -> shown as higher-end potential")
    pdf.close()
    (C.OUTPUT / "s135_d45_mdt.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dec_wpc(x):
    w = x.get("wpc", {}).get("08Z")
    return None if not w else np.frombuffer(base64.b64decode(w["grid"]), np.uint8).reshape(grid.NY, grid.NX).astype(float)


if __name__ == "__main__":
    main(sys.argv[1])
