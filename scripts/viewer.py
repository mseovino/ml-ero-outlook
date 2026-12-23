"""Local viewer: the FIRST GUESS (v2.0 HFA + maps/gates + Model B HIGH gate) on top, then observations, the Model B severity behind the
HIGH decisions, and the challengers in shadow; older/experimental versions behind "show other versions".
    python -m scripts.viewer            -> output/viewer/classic.html + map/scores.json
Since 2026-12-23 this is the site's older viewer (linked from About); the site itself is scripts/map_page.html.
Maps are re-rendered from the saved probability grids into output/viewer/<init>/ (cached; source files untouched).
Once a day's 12Z-12Z window is over, observations are overlaid and each version gets a Brier score vs WPC's 08Z:
provisional (latest UFVS posting, or an MRMS stand-in before it's posted; ero/provisional.py) until the official
final score exists in output/live/scores_v2.csv, which then replaces it.
"""
import datetime as dt
import hashlib
import json
import re
import traceback

import numpy as np
import pandas as pd

from ero import config as C, grid, plot, provisional, wpc
from ero.verify import WPC_NOMINAL
from scripts.fit_v12r import group_of

OUT = C.OUTPUT / "viewer"
LIVE, RERUN, V14P = C.OUTPUT / "live", C.OUTPUT / "v12_rerun", C.OUTPUT / "v14_preview"
V20B = "v2.0 base (before maps / gates)"
FINAL_COL = {"v1.0 (Days 4-5: d15 model)": "bs_v10_full", "v1.2 (live)": "bs_v12_full", V20B: "bs_v20_full",
             "First guess (v2.0 base + Model B HIGH gate)": "bs_modelb20_full"}
# retired 2026-10-23 (user OK; models/retired/): old first guess (v1.2 base), v1.2L, v2.0L, v1.4c, dryness (40b),
# F-ec / F-ens (48); also no longer shown: v1.1, v1.2 12Z (informal). Their archived grids are kept.
FG = "Old first guess (v1.2 base)"
FG20 = "First guess (v2.0 base + Model B HIGH gate)"  # THE first guess since 2026-10-13 (VALIDATION.md section 33)
SEV = "Why / why not HIGH: Model B severity (Days 1-3)"
FGD = "First guess + dryness (shadow, section 40b)"  # live from 2026-10-16; enters the first guess only after 21 live days
U16 = "First guess, Day 1 16Z update (informal: 06Z + 12Z HRRR)"  # scripts/live_update.py, from 2026-10-22; not validated
FGEC = "First guess + ECMWF HRES instability (shadow, section 48 F-ec)"  # live from 2026-10-21; decision after >= 21 live nights
FGENS = "First guess + ECMWF ENS instability (shadow, section 48 F-ens)"  # same; Days 4-5 rows equal the first guess
IMPACT = "Impact layer (display only): chance of an FFW or flash flood report, culture-neutral"  # scripts/impact_layer.py
OTHERS = [V20B, "v1.2 (live)", "v1.0 (Days 4-5: d15 model)"]
_OBS = {}
AM_LABEL = "v1.2 area-matched categories (experimental view)"
HY_LABEL = "v1.2 hybrid: area-matched MRGL/SLGT, then 25/40/55/70% as is (experimental view)"
AUX = C.MODELS / "viewer_aux_v12.json"
AM_NAMES = ["MRGL", "SLGT", "MDT", "HIGH"]
HY_NAMES = ["MRGL", "SLGT", "25%", "MDT 40%", "55%", "HIGH 70%"]


MIN_CELLS = 3  # smallest MDT/55%/HIGH patch drawn (WPC 2021-2026: 10th percentile ~4 cells; Isaias High 3 cells)


def categories(prob, day, L, hybrid=False):
    """Category grid at the view's cut-offs; MDT-and-above patches smaller than MIN_CELLS connected land cells are
    drawn one level lower (WPC issues Moderate/High as areas, not single points)."""
    from scipy import ndimage as ndi
    th = cutoffs(day, hybrid)
    cat = np.zeros(prob.shape, int)
    for t in th:
        cat += (prob >= t) & L
    mdt = 4 if hybrid else 3
    for k in range(len(th), mdt - 1, -1):
        lab, n = ndi.label(cat >= k, structure=np.ones((3, 3)))
        if n:
            small = np.isin(lab, np.flatnonzero(np.bincount(lab.ravel())[1:] < MIN_CELLS) + 1)
            cat[small & (cat >= k)] = k - 1
    return cat


def cutoffs(day, hybrid=False):
    """Area-matched cut-offs; hybrid = area-matched MRGL/SLGT, then the internal levels at face value (the ML
    probability has the same meaning as WPC's percent levels)."""
    th = json.loads(AUX.read_text())["thresholds"][str(day)]
    return [th[0], min(th[1], 0.249), 0.25, 0.40, 0.55, 0.70] if hybrid else th


def area_matched_map(prob, day, title, path, L, boxes=None, hybrid=False):
    """Categories at cut-offs that match WPC's historical category areas; hatching = low-support cells (>= 40% with
    < min_days fit-period days in that region group and bin). Probabilities themselves are unchanged."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    aux = json.loads(AUX.read_text())
    th = cutoffs(day, hybrid)
    cat = categories(prob, day, L, hybrid).astype(float)
    grp = group_of(grid.LAT2D, grid.LON2D)
    low = np.zeros(prob.shape, bool)
    for b, (lo, hi) in enumerate(aux["bins"]):
        for g, counts in aux["support"][str(day)].items():
            low |= L & (grp == g) & (prob >= lo) & (prob < hi) & (counts[b] < aux["min_days"])
    proj = ccrs.LambertConformal(central_longitude=-96, standard_parallels=(33, 45))
    fig = plt.figure(figsize=(9.5, 6.4))
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    plot._base(ax, f"{'v1.2 hybrid: area-matched MRGL/SLGT, then 25/40/55/70% as is' if hybrid else AM_LABEL}\n{title}")
    levels = [k + 0.5 for k in range(len(th) + 1)]
    plot._draw_categories(ax, cat, levels, plot.INTERNAL_COLORS if hybrid else plot.COLORS)
    if low.any():
        lons, lats, f = plot._upsample(low.astype(float))
        ax.contourf(lons, lats, f, levels=[0.5, 1.5], colors="none", hatches=["////"], transform=plot.PC)
    if boxes is not None and len(boxes[0]):
        ax.scatter(boxes[1], boxes[0], s=2, marker="s", c="#333333", alpha=0.7, transform=plot.PC, zorder=4, linewidths=0)
    handles = [Patch(color=c, label=f"{n} (ML >= {t * 100:.0f}%)" if t <= 1 else f"{n} (not reachable)")
               for c, n, t in zip(plot.INTERNAL_COLORS if hybrid else plot.COLORS, HY_NAMES if hybrid else AM_NAMES, th)]
    handles.append(Patch(facecolor="white", edgecolor="k", hatch="////", label="low support"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return int(cat.max()), int(low.sum())


def sources(s, day):
    """(version label, npz path, key) candidates for one init/day, first existing path wins per version."""
    return [
        # *_fixed = corrected rerun (scripts/live_fixes.py), shown instead of the issued grid; scoring uses the issued one
        (FG20, [LIVE / s / f"day{day}_modelb20_fixed.npz", LIVE / s / f"day{day}_modelb20.npz", C.OUTPUT / "modelb_shadow" / s / f"day{day}_modelb20.npz"], "prob"),
        (U16, [C.OUTPUT / "updates" / f"{s}_16z" / f"day{day}_modelb20.npz"] if day == 1 else [], "prob"),
        (IMPACT, [LIVE / s / f"day{day}_impact.npz", C.OUTPUT / "impact_shadow" / s / f"day{day}_impact.npz"], "prob"),
        (V20B, [LIVE / s / f"day{day}_v20.npz", C.OUTPUT / "v20_shadow" / s / f"day{day}_v20.npz"], "prob"),
        ("v1.2 (live)", [LIVE / s / f"day{day}_v12.npz", RERUN / s / f"day{day}_v12.npz"], "prob"),
        ("v1.0 (Days 4-5: d15 model)", [LIVE / s / f"day{day}.npz"], "prob"),
    ]


def new_areas(s, day, prob, L):
    """First-guess cells >= 25% (or >= 40%) with no >= 25% (>= 40%) within 100 km in the previous day's run for the
    same valid day (lead day + 1). None when there is no previous run to compare (Day 5, or file missing)."""
    if day >= 5:
        return None, None
    prev_s = (dt.datetime.strptime(s, "%Y%m%d") - dt.timedelta(days=1)).strftime("%Y%m%d")
    paths = next(pp for lab, pp, _ in sources(prev_s, day + 1) if lab == FG20)
    src = next((p for p in paths if p.exists()), None)
    if src is None:
        return None, None
    with np.load(src) as z:
        prev = z["prob"]
    new = np.zeros(prob.shape, bool)
    for lv in (0.25, 0.40):
        sup = prev >= lv
        near = grid.points_within(grid.LAT2D[sup], grid.LON2D[sup], km=100) if sup.any() else np.zeros(prob.shape, bool)
        new |= L & (prob >= lv) & ~near
    return new, src


def modelb_meta(src, sfx=""):
    f = src.parent / f"meta_modelb{sfx}.json"
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except Exception:
        return None


def inits():
    names = set()
    for base in (LIVE, RERUN, V14P):
        if base.exists():
            names |= {p.name[:8] for p in base.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}(_12z)?", p.name)}
    return sorted(names, reverse=True)


def obs_for(valid):
    if valid not in _OBS:
        try:
            _OBS[valid] = provisional.truth(valid)
        except Exception:
            traceback.print_exc()
            _OBS[valid] = None
    return _OBS[valid]


def wpc_for(s):
    """WPC 08Z categories for init s (cached). Nothing is cached before 09Z on s; a cache written before then (e.g. by
    the 03:15 EDT run, when the 08Z issuance did not exist yet) is ignored and refetched."""
    f = OUT / s / "wpc08z.npz"
    ready = dt.datetime.strptime(s, "%Y%m%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(hours=9)
    if dt.datetime.now(dt.timezone.utc) < ready:
        return None
    if f.exists() and dt.datetime.fromtimestamp(f.stat().st_mtime, dt.timezone.utc) < ready:
        f.unlink()
    if f.exists():
        with np.load(f) as z:
            return {int(k): z[k] for k in z.files}
    try:
        cats = wpc.issued_for(dt.datetime.strptime(s, "%Y%m%d").date())
    except Exception:
        traceback.print_exc()
        return None
    if cats is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **{str(k): v for k, v in cats.items()})
    return cats


def health_banner():
    """Run-health banner (2026-10-24): status of the latest nightly attempt (scripts/run_health.py) and a STALE warning
    when the newest archived run is not today's 00Z after 09Z."""
    try:
        h = json.loads((LIVE / "run_health.json").read_text())
    except Exception:
        h = None
    runs = sorted(p.name for p in LIVE.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name)) if LIVE.exists() else []
    newest = runs[-1] if runs else None  # newest archived live run
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    parts, colour = [], "#d1e7dd"
    if newest:
        age = (now - dt.datetime.strptime(newest, "%Y%m%d")).total_seconds() / 3600
        if newest < f"{now:%Y%m%d}" and now.hour >= 9:
            colour = "#f8d7da"
            parts.append(f"<b>STALE:</b> today's run is missing; showing the {newest} 00Z run ({age:.0f} h old)")
    if h:
        st = h.get("status", "?")
        if st != "COMPLETE":
            colour = "#f8d7da" if st == "INVALID" else ("#fff3cd" if colour == "#d1e7dd" else colour)
        bad = [f"{k}: {v}" for k, v in h.get("components", {}).items() if v != "ok" and not str(v).startswith("skipped")]
        detail = "; ".join(bad + h.get("warnings", []) + h.get("manifest_problems", [])[:3] + ([h["reason"]] if h.get("reason") else []))
        parts.append(f"Latest nightly run {h.get('init')} 00Z: <b>{st}</b>" + (f" &mdash; {detail[:600]}" if detail else ""))
    if not parts:
        return ""
    return f'<div style="background:{colour};color:#1f2328;padding:4px 10px;font:13px sans-serif">{" &middot; ".join(parts)}</div>'


def final_scores():
    f = LIVE / "scores_v2.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    return {(int(r.init), int(r.day)): r for r in d.itertuples(index=False)} if len(d) else {}


def _num(row, col):
    v = getattr(row, col, np.nan) if row is not None else np.nan
    return None if pd.isna(v) else round(float(v), 5)


def render(s, L, finals):
    init = dt.datetime.strptime(s, "%Y%m%d")
    rows, obsrow = {}, {}
    wcats = None
    for day in (1, 2, 3, 4, 5):
        v = init + dt.timedelta(days=day - 1)
        when = f"Day {day}: 12Z {v:%a %b %d} - 12Z {v + dt.timedelta(days=1):%a %b %d}"
        t = obs_for(v.date())
        fin = finals.get((int(s), day))
        boxes, otag, y, bs_wpc = None, "", None, None
        if t is not None:
            obs = t["obs"]
            y = obs[L].astype(float)
            boxes = (grid.LAT2D[obs & L], grid.LON2D[obs & L])
            otag = "_o" + hashlib.md5(obs.tobytes()).hexdigest()[:6]
            wcats = wcats if wcats is not None else wpc_for(s)
            if wcats is not None:
                bs_wpc = float(np.mean((WPC_NOMINAL[wcats[day][L]] - y) ** 2))
            png = OUT / s / f"observed_day{day}{otag}.png"
            if not png.exists():
                png.parent.mkdir(parents=True, exist_ok=True)
                plot.ero_map(np.zeros(L.shape, np.float32), f"Observed ({t['source']}) {when}", png, internal=True,
                             obs_boxes=boxes, obs_label=t["source"].split(" (")[0])
            status = "final" if fin is not None else ("provisional" if not t["final"] else "final UFVS, not yet scored")
            obsrow[day] = dict(png=f"{s}/{png.name}", src=t["source"], status=status,
                               rate=round(100 * float(y.mean()), 1),
                               wpc=None if bs_wpc is None else round(bs_wpc, 5), wpc_final=_num(fin, "bs_wpc_full"))
        for label, paths, key in sources(s, day):
            src = next((p for p in paths if p.exists()), None)
            if src is None:
                continue
            with np.load(src) as z:
                if key not in z:
                    continue
                prob = z[key]
            tag = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
            hatch, prev_src = new_areas(s, day, np.where(L, prob, 0), L) if label == FG20 else (None, None)
            png = OUT / s / f"{tag}_day{day}{otag}{'_h' if label == FG20 else ''}{'_fx' if src.stem.endswith('_fixed') else ''}.png"
            newest = max(src.stat().st_mtime, prev_src.stat().st_mtime if prev_src is not None else 0)
            if not png.exists() or png.stat().st_mtime < newest:
                png.parent.mkdir(parents=True, exist_ok=True)
                note = (" [corrected rerun]" if src.stem.endswith("_fixed") else "") if src.parent.parent == LIVE else " [re-run]"
                plot.ero_map(np.where(L, prob, 0), f"{label}{note} {when}", png, internal=True, obs_boxes=boxes,
                             obs_label="observed", hatch=hatch,
                             hatch_label="new this run (no 25%/MDT nearby in yesterday's run)")
            cell = dict(png=f"{s}/{png.name}", max=int(np.floor(float(prob[L].max()) * 100 + 1e-6)))
            if hatch is not None:
                cell["newcells"] = int(hatch.sum())
            if src.stem.endswith("_fixed"):
                fm = src.parent / ("meta_" + src.stem.split("_", 1)[1].replace(f"day{day}_", "") + ".json")
                try:
                    reason = json.loads(fm.read_text())["fix_reason"]
                except Exception:
                    reason = "corrected rerun"
                cell["fix"] = reason
            if label == IMPACT:  # a different quantity: no Brier vs the coverage truth
                cell["note"] = "shown where the first guess is >= 15%; out of sample the top end runs ~10 points hot at Days 2-3"
            elif y is not None:
                cell["bs"] = round(float(np.mean((np.where(L, prob, 0)[L] - y) ** 2)), 5)
                cell["wpc"] = None if bs_wpc is None else round(bs_wpc, 5)
            col = FINAL_COL.get(label)
            if col:
                cell["bs_final"] = _num(fin, col)
            if label in (FG, FG20):
                mm = modelb_meta(src, "20" if label == FG20 else "")
                info = (mm or {}).get("days", {}).get(str(day))
                if isinstance(info, dict):
                    bits = []
                    if info.get("gated_down"):
                        bits.append(f"HIGH removed on {info['gated_down']} cells (below the bar)")
                    if info.get("upgraded"):
                        bits.append(f"HIGH added on {info['upgraded']} cells (severity over the bar)")
                    cell["note"] = "; ".join(bits) if bits else ("no HIGH change by Model B" if info.get("high_eligible")
                                                              else "HIGH not decided by Model B at this lead (capped at MDT)")
                    try:  # input-health warnings of the v2.0 run behind this day (scripts/live_v20.py, 2026-10-24)
                        mv = json.loads((src.parent / "meta_v20.json").read_text())
                        warn = [w.split(": ", 1)[1] for w in mv.get("input_warnings", []) if w.startswith(f"Day {day}:")]
                        if warn:
                            cell["note"] += " · INPUT WARNING: " + "; ".join(warn)
                    except Exception:
                        pass
                    sevpng = src.parent / f"day{day}_modelb_sev.png"
                    if sevpng.exists():
                        dst = OUT / s / f"modelb_sev_day{day}.png"
                        if not dst.exists() or dst.stat().st_mtime < sevpng.stat().st_mtime:
                            dst.write_bytes(sevpng.read_bytes())
                        tau = info.get("tau")
                        rows.setdefault(SEV, {})[day] = dict(png=f"{s}/{dst.name}", sev=dict(
                            max=info.get("max_severity"), tau=tau if info.get("high_eligible") else None,
                            n=info.get("cells_sev_ge_tau")))
            rows.setdefault(label, {})[day] = cell
            if label == "v1.2 (live)" and AUX.exists():
                for hybrid, lab, stem in ((False, AM_LABEL, "v12_area_matched"), (True, HY_LABEL, "v12_hybrid")):
                    png = OUT / s / f"{stem}_day{day}{otag}.png"
                    if not png.exists() or png.stat().st_mtime < max(src.stat().st_mtime, AUX.stat().st_mtime):
                        note = "" if src.parent.parent == LIVE else " [re-run]"
                        area_matched_map(np.where(L, prob, 0), day, f"{note.strip()} {when}".strip(), png, L, boxes,
                                         hybrid=hybrid)
                    th = cutoffs(day, hybrid)
                    top = int(categories(np.where(L, prob, 0), day, L, hybrid).max())
                    rows.setdefault(lab, {})[day] = dict(png=f"{s}/{png.name}", cat=(["none"] + (HY_NAMES if hybrid else AM_NAMES))[top],
                                                         cuts=[round(t * 100) for t in th])
    # weather systems per day (scripts/systems.py): first guess vs WPC 08Z vs verification (when the day is over)
    sysrows = {}
    try:
        from scripts import systems as SY
        wc = wcats if wcats is not None else wpc_for(s)
        for day in (1, 2, 3, 4, 5):
            paths = next(pp for lab, pp, _ in sources(s, day) if lab == FG20)
            src = next((p for p in paths if p.exists()), None)
            fg = np.load(src)["prob"] if src is not None else None
            t = obs_for((init + dt.timedelta(days=day - 1)).date())
            ob = (t["obs"] & L) if t is not None else None
            pp = SY.practically_perfect(ob) if ob is not None else None
            rows_d = SY.describe(fg=fg, wpc=wc[day] if wc is not None else None, pp=pp, obs=ob)
            if t is not None and "MRMS" in t["source"]:
                for r in rows_d:  # stand-in under-counts (West ~0.1x Oct-May): verdicts are not meaningful yet
                    r["obs"] += " &mdash; <b>MRMS stand-in, runs low; wait for UFVS</b>"
                    r["fg_v"] = r["wpc_v"] = ""
            elif t is not None and not t["final"]:
                for r in rows_d:
                    r["obs"] += " (provisional UFVS)"
            sysrows[day] = rows_d
    except Exception:
        traceback.print_exc()
    return dict(rows=rows, obs=obsrow, sys=sysrows)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>ML ERO viewer</title>
<style>
body{font:14px system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;background:#f6f7f9;color:#1f2328}
#bar{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:8px 16px;background:#fff;border-bottom:1px solid #d8dee4;box-shadow:0 1px 3px rgba(0,0,0,.04)}
#bar b{font-size:15px;margin-right:6px}#bar select,#bar button{font:inherit;padding:3px 8px;border:1px solid #d0d7de;border-radius:6px;background:#fff}
#bar button{cursor:pointer;min-width:30px}#bar button:hover{background:#f3f4f6}#slider{width:180px}
#bar .k{color:#6e7781;font-size:12px}main{padding:8px 16px 24px}
details{background:#fff;border:1px solid #d8dee4;border-radius:8px;margin:10px 0;padding:6px 10px}
details>summary{cursor:pointer;font-weight:600;padding:2px 0}
table{border-collapse:collapse;width:100%;table-layout:fixed}
table.rel td{font-size:13px;border-top:1px solid #eee}td,th{padding:4px;vertical-align:top;text-align:center}
th.v{text-align:left;white-space:normal;width:130px;font-size:13px;overflow-wrap:anywhere}
#grid table{background:#fff;border:1px solid #d8dee4;border-radius:8px}
img{width:100%;max-width:360px;cursor:zoom-in;border:1px solid #e1e4e8;border-radius:4px;background:#fff}
#big{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:9}
#big img{width:auto;max-width:95vw;max-height:95vh;cursor:zoom-out}.m{color:#6e7781;font-size:12px;margin:auto}
</style></head><body>
<div style="background:#fff3cd;color:#664d03;padding:4px 10px;font:13px sans-serif">Experimental machine-learning first guess for the Excessive Rainfall Outlook. Not an official NWS/WPC product; see <a href="https://www.wpc.ncep.noaa.gov/qpf/excessive_rainfall_outlook_ero.php">WPC's official ERO</a>.</div>
HEALTHBANNER
<div id="bar"><b>Older viewer: coverage-scale model and earlier versions</b> <a href="map/index.html">Back to the main site</a>
<select id="mode" title="M toggles"><option value="run">by run (init 00Z)</option><option value="valid">by valid day (Day 5 &rarr; Day 1)</option></select>
<button id="prev" title="older (&larr;)">&#9664;</button><select id="sel"></select><button id="next" title="newer (&rarr;)">&#9654;</button>
<input type="range" id="slider" min="0" max="0" value="0" title="date">
<label><input type="checkbox" id="exp"> other versions</label>
<span class="k">&larr; &rarr; step &middot; M switch view &middot; built BUILT</span></div>
<main>
<details><summary>About / verification notes</summary><div class="m" style="max-width:none;margin:6px 0">
Internal levels 5/15/25/40/55/70%. <b>First guess</b> = v2.0 (FFG/HRRR-aware; Days 4-5 from v1.2) + low-rate regional maps
+ doctrine gate + Model B deciding HIGH (Day 1 only; Days 2-5 capped at MDT).
<b>Model changes:</b> from the Oct 24 run the v2.0 base is <b>v2.0 HFA</b> (adds HRRR placement, low-end FFG within each
cell, and the previous day's forecast rain; backtest impact skill +7% Days 1-3); from the Oct 25 run it also uses an <b>urban fraction</b> (Census urban areas; a further +2.5%); Day 3 HIGH off from the Oct 23 run;
shadow versions (dryness, ECMWF instability, LightGBM stacks, v1.4c, old first guess) retired Oct 23. The impact layer is display only. Dots = observed (UFVS: Stage IV over FFG/ARI, LSRs, USGS; 40 km).
Provisional scores use the latest posting (no frozen mask) and are for looking only. Official scores wait for final
UFVS (valid + 5 days) and replace them. <b>MRMS stand-in caution:</b> it catches only part of WPC's verified cells (Plains ~0.8x, SE ~0.7x, Midwest ~0.6x, Northeast 0.3-0.5x, <b>West 0.4x in summer and ~0.1x Oct-May</b>), so first looks run low &mdash; in the West they are not meaningful; wait for WPC's posting. Brier over all CONUS land cells; WPC at nominal category probabilities. <b>Not a head-to-head:</b> this truth (UFVS coverage) is what the first guess is calibrated to, while WPC issues EROs in impact terms; the category comparison against a forecaster-reviewed practically perfect ERO is in VALIDATION.md (sections 125, 128).</div></details>
<div id="grid"></div>
<details open id="sysbox"><summary>Weather systems</summary><div id="sys"></div></details>
<details open><summary>Live scores</summary>RELTABLE</details>
</main>
<div id="big" onclick="this.style.display='none'"><img id="bigimg"></div>
<script>
const D = DATA;
const V = VERS;
const HIDDEN = OTHERS;
const exp = document.getElementById('exp');
try { exp.checked = localStorage.getItem('ero_show_exp') === '1'; } catch (e) {}
const sel = document.getElementById('sel');
Object.keys(D).sort().reverse().forEach(s => sel.add(new Option(s.slice(0,4)+'-'+s.slice(4,6)+'-'+s.slice(6), s)));
function vs(b, w, tag){
  if (w == null) return tag+' Brier '+b.toFixed(4);
  // 2026-12-01 (forecaster): neutral wording. This Brier is against UFVS coverage, the truth the first guess is
  // calibrated to, with WPC at nominal category probabilities - not a fair head-to-head (VALIDATION 131)
  return tag+' Brier '+b.toFixed(4)+' &middot; WPC '+w.toFixed(4)+' <span style="color:#666">(coverage truth)</span>';
}
function sc(c, o){
  if (c.bs_final != null) return vs(c.bs_final, o ? o.wpc_final : null, 'final');
  if (c.bs != null) return vs(c.bs, c.wpc, 'prov.');
  return '';
}
function show(s){
  const R = D[s].rows, O = D[s].obs;
  let h = '<table><tr><th class="v"></th>' + [1,2,3,4,5].map(d => '<th>Day '+d+'</th>').join('') + '</tr>';
  const FIRST = V[0];  // the first guess always on top, then observations
  h += vrow(FIRST, R, O);
  if (Object.keys(O).length) {
    h += '<tr><th class="v">Observed</th>';
    for (const d of [1,2,3,4,5]) { const o = O[d];
      h += o ? '<td><img src="'+o.png+'" onclick="big(this.src)"><div class="m"><b>'+o.status+'</b> &middot; '+o.src+
               '<br>'+o.rate+'% of land cells &middot; WPC 08Z Brier '+(o.wpc_final ?? o.wpc ?? '-')+'</div></td>'
             : '<td class="m">window not over</td>'; }
    h += '</tr>';
  }
  for (const v of V.slice(1)) h += vrow(v, R, O);
  document.getElementById('grid').innerHTML = h + '</table>';
  showSys(s);
}
function vd(t){ if (!t) return ''; const c = t == 'right' ? '#1a7f37' : (t.includes('high') || t == 'nothing verified' ? '#b42318' : '#1f4fbf');
  return ' <span style="color:'+c+';font-size:12px">'+t+'</span>'; }
function showSys(s){
  const S = D[s].sys || {}; let h = '<div class="m" style="margin:0 0 6px;max-width:none">Each day split into systems (connected areas of the first guess, WPC 08Z or verification). Verdicts compare each peak category with the verified peak (practically perfect). Red = too high or nothing verified, blue = too low or missed.</div>';
  h += '<table class="rel"><tr><th class="v">Day</th><th>Where</th><th>First guess peak</th><th>WPC 08Z peak</th><th>Verified</th></tr>';
  for (const d of [1,2,3,4,5]) { const L = S[d] || [];
    L.forEach((r, i) => { h += '<tr><th class="v">'+(i ? '' : 'Day '+d)+'</th><td style="text-align:left">'+r.where+' <span class="m">('+r.cells+' cells)</span></td><td>'+(r.fg||'-')+vd(r.fg_v)+'</td><td>'+(r.wpc||'-')+vd(r.wpc_v)+'</td><td style="text-align:left">'+(r.obs||'<span class="m">pending</span>')+'</td></tr>'; });
  }
  document.getElementById('sys').innerHTML = h + '</table>';
}
function vrow(v, R, O){
  let h = ''; const days = R[v]; if (!days || (!exp.checked && HIDDEN.includes(v))) return '';
    h += '<tr><th class="v">'+(v == V[0] ? '<span style="font-size:15px">'+v+'</span>' : v)+'</th>';
    for (const d of [1,2,3,4,5]) { const c = days[d];
      h += c && c.sev ? '<td><img src="'+c.png+'" onclick="big(this.src)"><div class="m">chance of 100-yr rain within 100 km: max '+(c.sev.max == null ? '-' : Math.round(100*c.sev.max)+'%')+'<br>'+(c.sev.tau == null ? 'no HIGH decision at this lead' : 'HIGH bar '+Math.round(100*c.sev.tau)+'% &middot; '+c.sev.n+' cells over it')+'</div></td>'
         : c ? '<td><img src="'+c.png+'" onclick="big(this.src)"><div class="m">'+(c.fix ? '<b style="color:#9a6700">'+c.fix+'</b><br>' : '')+(c.note ? '<b>'+c.note+'</b><br>' : '')+(c.newcells != null ? (c.newcells ? 'hatched: '+c.newcells+' cells new this run<br>' : 'no new 25%/MDT areas vs yesterday<br>') : '')+(c.cat ? 'highest: '+c.cat+' &middot; cut-offs '+c.cuts.map(x => x > 100 ? '-' : x+'%').join('/')+'<br>view only: same v1.2 probabilities, re-drawn; hatching = low support' : 'max '+c.max+'%<br>'+sc(c, O[d]))+'</div></td>'
             : '<td class="m">-</td>'; }
    h += '</tr>';
  return h;
}
function big(src){ document.getElementById('bigimg').src = src; document.getElementById('big').style.display = 'flex'; }
const P = PROGDATA;
const mode = document.getElementById('mode');
function fmt(s){ return s.slice(0,4)+'-'+s.slice(4,6)+'-'+s.slice(6); }
function fill(){
  sel.innerHTML = '';
  const keys = mode.value == 'valid' ? Object.keys(P) : Object.keys(D);
  keys.sort().reverse().forEach(s => sel.add(new Option((mode.value == 'valid' ? 'valid ' : '')+fmt(s), s)));
}
function showValid(v){
  const R = P[v]; const L = [5,4,3,2,1];
  let h = '<table><tr><th class="v">valid 12Z '+fmt(v)+'</th>' + L.map(d => '<th>Day '+d+'</th>').join('') + '<th>Verification</th></tr>';
  h += '<tr><th class="v"><span style="font-size:15px">First guess</span></th>';
  for (const d of L) { const c = R.fg[d];
    h += c ? '<td><img src="'+c.png+'" onclick="big(this.src)"><div class="m">run '+fmt(c.run)+'<br>max '+c.max+'% &middot; cells &ge;15/40/55%: '+c.n15+' / '+c.n40+' / '+c.n55+'</div></td>' : '<td class="m">-</td>'; }
  const o = R.obs;
  h += o ? '<td rowspan="2"><img src="'+o.png+'" onclick="big(this.src)"><div class="m"><b>'+o.status+'</b> &middot; '+o.src+'<br>'+o.rate+'% of land cells</div></td>' : '<td rowspan="2" class="m">window not over</td>';
  h += '</tr><tr><th class="v">WPC 08Z (categories)</th>';
  for (const d of L) { const c = R.wpc[d];
    h += c ? '<td><img src="'+c.png+'" onclick="big(this.src)"><div class="m">highest '+c.top+' &middot; cells SLGT+/MDT+: '+c.n15+' / '+c.n40+'</div></td>' : '<td class="m">-</td>'; }
  h += '</tr></table><div class="m" style="max-width:none;margin:6px 0">Same valid day at every lead. First-guess cells counted at 15/40/55%; WPC drawn at category lower bounds (MRGL 5, SLGT 15, MDT 40, HIGH 70%) in the same colours; the 25% contour of WPC\'s internal graphic is not in the archive.</div>';
  document.getElementById('grid').innerHTML = h;
  document.getElementById('sys').innerHTML = '';
}
const slider = document.getElementById('slider');
function syncSlider(){ const n = sel.options.length; slider.max = Math.max(n - 1, 0); slider.value = n - 1 - sel.selectedIndex; }
function go(){
  if (!sel.value) return;
  mode.value == 'valid' ? showValid(sel.value) : show(sel.value);
  document.getElementById('sysbox').style.display = mode.value == 'valid' ? 'none' : '';
  syncSlider();
}
function step(k){ const i = sel.selectedIndex - k; if (i >= 0 && i < sel.options.length) { sel.selectedIndex = i; go(); } }
try { mode.value = localStorage.getItem('ero_mode') || 'run'; } catch (e) {}
fill();
mode.onchange = () => { try { localStorage.setItem('ero_mode', mode.value); } catch (e) {} fill(); go(); };
sel.onchange = go;
slider.oninput = () => { sel.selectedIndex = sel.options.length - 1 - (+slider.value); go(); };
document.getElementById('prev').onclick = () => step(-1);   /* options are newest first: -1 = older */
document.getElementById('next').onclick = () => step(1);
document.addEventListener('keydown', e => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName) && e.target.type != 'range' && e.target.type != 'checkbox') return;
  if (e.key == 'Escape') { document.getElementById('big').style.display = 'none'; return; }
  if (e.key == 'ArrowLeft') { step(-1); e.preventDefault(); }
  else if (e.key == 'ArrowRight') { step(1); e.preventDefault(); }
  else if (e.key == 'm' || e.key == 'M') { mode.value = mode.value == 'valid' ? 'run' : 'valid'; mode.onchange(); }
});
go();
exp.onchange = () => { try { localStorage.setItem('ero_show_exp', exp.checked ? '1' : '0'); } catch (e) {} go(); };
</script></body></html>"""


REL_BINS = [(0.25, 0.40), (0.40, 0.55), (0.55, 0.70), (0.70, 1.01)]
REL_VERS = [FG20, V20B, "v1.2 (live)"]


def live_reliability(L, data=None):
    """Running reliability of live runs only (no re-runs): forecast bins vs observed frequency, by region.
    Truth = final UFVS where available, else the latest provisional posting / MRMS stand-in.
    data: a dict to fill with the first guess's numbers for the site's Scores tab."""
    grp = group_of(grid.LAT2D, grid.LON2D)
    reg = np.where(grp == "WEST", "West", np.where(grp == "SE", "Southeast", "Rest"))
    acc = {}
    n_final = n_prov = 0
    for s in inits():
        init = dt.datetime.strptime(s, "%Y%m%d")
        for day in (1, 2, 3, 4, 5):
            v = (init + dt.timedelta(days=day - 1)).date()
            t = obs_for(v)
            if t is None or "MRMS" in t["source"]:  # MRMS stand-in under-counts badly (West ~0.1x Oct-May): wait for UFVS
                continue
            counted = False
            for label, paths, key in sources(s, day):
                # the issued live grid (not a corrected rerun "_fixed": scores use what was issued; fixed 2026-10-23 -
                # before, the first guess's slot 0 was the _fixed file, so only rerun days were counted)
                live = [q for q in paths if q.parent.parent == LIVE and "_fixed" not in q.name]
                if label not in REL_VERS or not live or not live[0].exists():
                    continue
                with np.load(live[0]) as z:
                    if key not in z.files:
                        continue
                    p = z[key]
                counted = True
                for r in ("West", "Southeast", "Rest", "All"):
                    R = L if r == "All" else L & (reg == r)
                    for b, (lo, hi) in enumerate(REL_BINS):
                        k = R & (p >= lo) & (p < hi)
                        if k.any():
                            a = acc.setdefault((label, r, b), [0, 0.0, 0, set()])
                            a[0] += int(k.sum()); a[1] += float(p[k].sum()); a[2] += int(t["obs"][k].sum())
                            a[3].add((s, day))
            if counted:
                n_final += t["final"]
                n_prov += not t["final"]
    if data is not None:
        data.update(final=n_final, provisional=n_prov, bins=[[int(lo * 100), int(min(hi, 1) * 100)] for lo, hi in REL_BINS], rows=[
            [r, [None if a is None else [round(100 * a[1] / a[0], 1), round(100 * a[2] / a[0], 1), a[0], len(a[3])]
                 for a in (acc.get((FG20, r, b)) for b in range(len(REL_BINS)))]] for r in ("All", "West", "Southeast", "Rest")])
    head = "".join(f"<th>{int(lo*100)}-{int(min(hi,1)*100)}%</th>" for lo, hi in REL_BINS)
    rows = []
    for label in REL_VERS:
        for r in ("All", "West", "Southeast", "Rest"):
            cells = []
            for b in range(len(REL_BINS)):
                a = acc.get((label, r, b))
                if not a:
                    cells.append("<td class='m'>-</td>")
                    continue
                fc, ob = 100 * a[1] / a[0], 100 * a[2] / a[0]
                col = "#b42318" if ob < fc - 10 else ("#1a7f37" if abs(ob - fc) <= 10 else "#1f4fbf")
                cells.append(f"<td>fc {fc:.0f}% &middot; <b style='color:{col}'>obs {ob:.0f}%</b>"
                             f"<div class='m'>{a[0]} cells, {len(a[3])} run-days</div></td>")
            rows.append(f"<tr><th class='v'>{label.split(' (')[0]} &middot; {r}</th>{''.join(cells)}</tr>")
    return (f"<h3 style='margin:18px 0 4px'>Live reliability (live runs only, all leads)</h3><div class='m' "
            f"style='margin:0 0 6px'>Run-days scored: {n_final} on final UFVS, {n_prov} on provisional UFVS (latest "
            f"posting, no frozen mask); days with only the MRMS stand-in are left out (it under-counts, badly in the West). Red = verified more than 10 points below forecast "
            f"(too hot), blue = more than 10 above (too cool), green = within 10. Few cells = noise.</div>"
            f"<table class='rel'><tr><th class='v'></th>{head}</tr>{''.join(rows)}</table>")


WPC_LOW = np.array([0.0, 0.05, 0.15, 0.40, 0.70], np.float32)  # category lower bounds -> same colours as our maps


def _stats(prob, L):
    p = np.where(L, prob, 0)
    return dict(max=int(np.floor(float(p.max()) * 100 + 1e-6)), n15=int((p >= 0.15).sum()), n40=int((p >= 0.40).sum()),
                n55=int((p >= 0.55).sum()))


def progression(data, L):
    """By valid day: first guess and WPC 08Z at Days 5..1 for the same valid day, plus verification (2026-10-14)."""
    out = {}
    valids = sorted({(dt.datetime.strptime(s, "%Y%m%d") + dt.timedelta(days=d - 1)).strftime("%Y%m%d")
                     for s in data for d in (1, 2, 3, 4, 5)}, reverse=True)
    for v in valids:
        vd = dt.datetime.strptime(v, "%Y%m%d")
        rec = {"fg": {}, "wpc": {}, "obs": None}
        for d in (5, 4, 3, 2, 1):
            s = (vd - dt.timedelta(days=d - 1)).strftime("%Y%m%d")
            paths = next(pp for lab, pp, _ in sources(s, d) if lab == FG20)
            src = next((p for p in paths if p.exists()), None)
            if src is not None:
                with np.load(src) as z:
                    prob = z["prob"]
                cell = data.get(s, {}).get("rows", {}).get(FG20, {}).get(d)
                png = cell["png"] if cell else None
                if png is None:  # run outside the main window: draw it once
                    f = OUT / s / f"first_guess_day{d}_prog.png"
                    if not f.exists() or f.stat().st_mtime < src.stat().st_mtime:
                        f.parent.mkdir(parents=True, exist_ok=True)
                        plot.ero_map(np.where(L, prob, 0), f"{FG20} Day {d} (run {s}) valid 12Z {vd:%a %b %d}", f, internal=True,
                                     panel_label="First guess")
                    png = f"{s}/{f.name}"
                rec["fg"][d] = dict(png=png, run=s, **_stats(prob, L))
            now = dt.datetime.now(dt.timezone.utc)
            issued = s < f"{now:%Y%m%d}" or (s == f"{now:%Y%m%d}" and now.hour >= 9)  # never cache a not-yet-issued 08Z
            wc = wpc_for(s) if (OUT / s / "wpc08z.npz").exists() or issued else None
            if wc is not None and d in wc and wc[d] is not None:
                cat = wc[d]
                c = cat * L
                f = OUT / s / f"wpc08z_cat_day{d}_{hashlib.md5(np.ascontiguousarray(c).tobytes()).hexdigest()[:6]}.png"
                if not f.exists():  # name carries the grid's fingerprint: a changed outlook is always redrawn
                    f.parent.mkdir(parents=True, exist_ok=True)
                    plot.ero_map(np.where(L, np.clip(cat, 0, 4), 0).astype(np.float32), f"WPC 08Z Day {d} (categories) valid 12Z {vd:%a %b %d}",
                                 f, internal=True, panel_label="WPC 08Z", categorical=True)
                rec["wpc"][d] = dict(png=f"{s}/{f.name}", top=["none", "MRGL", "SLGT", "MDT", "HIGH"][int(c.max())],
                                     n15=int((c >= 2).sum()), n40=int((c >= 3).sum()))
        o = data.get(v, {}).get("obs", {}).get(1)
        if o:
            rec["obs"] = o
        if rec["fg"] or rec["wpc"]:
            out[v] = rec
    return out


def main(n=7):
    L = grid.land_mask()
    finals = final_scores()
    data = {}
    for s in inits()[:n]:
        r = render(s, L, finals)
        if r["rows"]:
            data[s] = r
    try:
        prog = progression(data, L)
    except Exception:
        traceback.print_exc()
        prog = {}
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    sc = {"built": stamp, "reliability": {}, "catch": []}   # numbers of the two score tables, for the site's Scores tab
    try:
        rel = live_reliability(L, sc["reliability"])
    except Exception:
        traceback.print_exc()
        rel = "<p class='m'>live reliability table failed to build (see log)</p>"
    try:  # two-truth scorecard (scripts/live_twotruth.py): coverage vs impacts, first guess / impact layer / WPC
        from scripts.live_twotruth import table as twotruth
        rel += twotruth(obs_for, wpc_for, data=sc["catch"])
    except Exception:
        traceback.print_exc()
        rel += "<p class='m'>two-truth scorecard failed to build (see log)</p>"
    names = [v for v, _, _ in sources("", 1)]
    names.insert(names.index("v1.2 (live)") + 1, AM_LABEL)
    names.insert(names.index(AM_LABEL) + 1, HY_LABEL)
    names.insert(names.index(FG20) + 1, SEV)
    vers = json.dumps(names)
    (OUT / "classic.html").write_text(PAGE.replace("HEALTHBANNER", health_banner()).replace("RELTABLE", rel).replace("PROGDATA", json.dumps(prog)).replace("DATA", json.dumps(data)).replace("VERS", vers).replace("OTHERS", json.dumps(OTHERS + [AM_LABEL, HY_LABEL])).replace("BUILT", stamp),
                                    encoding="utf-8")
    # the same score numbers for the Scores tab of the interactive map (scripts/map_page.html, 2026-12-23)
    (OUT / "map").mkdir(exist_ok=True)
    (OUT / "map" / "scores.json").write_text(json.dumps(sc), encoding="utf-8")
    print(f"viewer: {len(data)} inits -> {OUT / 'classic.html'}")
    return data


if __name__ == "__main__":
    main()
