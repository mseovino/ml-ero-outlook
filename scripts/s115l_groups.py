"""Section 115l diagnosis: every MDT group the D20 small-area rule removes, with candidate features and its impact
outcome. Backtest = the 115 C grids (leave-one-month-out), valid 2025-07-02..2026-10-04, Days 1-5. Out of sample =
the published hindcast / corrected shadows (map files) for valid 10/14..11/24 (final UFVS-era truth rebuilt as in
115k.1). Look-only: writes data/processed/s115l_groups.parquet and output/s115l_groups.txt.
    python -m scripts.s115l_groups SITE_DIR
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

L = grid.land_mask()
OUT = C.PROCESSED / "s115l_groups.parquet"
TXT = C.OUTPUT / "s115l_groups.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def groups(c, lo, buf=60.0):
    """(labels over buffered >= lo cells, mask of >= lo cells)."""
    q = np.where(np.isfinite(c), c, 0.0)
    m = (q >= lo) & L
    if not m.any():
        return np.zeros(c.shape, int), m, 0
    b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=buf) & L
    lab, n = ndi.label(b, structure=np.ones((3, 3)))
    return lab, m, n


def group_rows(c, raw, sev, aifs, truth, meta, prev=None):
    """One row per MDT group (cells >= .40, 60-km buffer) in the pre-rule grid c after S15; flags D20 removal."""
    from scripts.impact_overlay import _small
    c1 = _small(c, 0.15, 0.40, 0.149, 15, 60.0)
    q = np.where(np.isfinite(c1), c1, 0.0)
    lab, m, n = groups(c1, 0.40)
    if not n:
        return []
    slab, sm, _ = groups(c1, 0.15)
    rows = []
    reg = grid.region_of(grid.LAT2D, grid.LON2D)
    for k in range(1, n + 1):
        g = (lab == k) & m
        if not g.any():
            continue
        ns, pk = int(g.sum()), float(q[g].max())
        removed = ns < 20 and pk < 0.70
        sl = np.unique(slab[g]); sl = sl[sl > 0]
        near = grid.points_within(grid.LAT2D[g], grid.LON2D[g], km=60.0) & L
        env = {}
        for t in (0.25, 0.30, 0.35):  # connected support around the core (cells >= t touching the group)
            elab, en = ndi.label((q >= t) & L, structure=np.ones((3, 3)))
            ids = np.unique(elab[g]); ids = ids[ids > 0]
            env[f"env{int(t * 100)}"] = int(np.isin(elab, ids).sum())
        if prev is not None:
            pq = np.nan_to_num(prev, nan=0.0)
            env["prev_peak"] = float(pq[near].max())
            env["prev_mdt"] = bool((pq[near] >= 0.40).any())
        else:
            env["prev_peak"], env["prev_mdt"] = np.nan, None
        sarea = int((np.isin(slab, sl) & sm).sum())
        r = dict(meta, n=ns, peak=pk, mean=float(q[g].mean()), slgt_area=sarea, removed=removed,
                 raw_peak=float(np.nanmax(raw[g])) if raw is not None else np.nan,
                 raw_mean=float(np.nanmean(raw[g])) if raw is not None else np.nan,
                 sev_max=float(np.nanmax(sev[g])) if sev is not None else np.nan,
                 aifs_max=float(np.nanmax(aifs[g])) if aifs is not None else np.nan,
                 region=pd.Series(reg[g]).mode().iloc[0] if g.any() else "",
                 lat=float(grid.LAT2D[g].mean()), lon=float(grid.LON2D[g].mean()), **env)
        if truth is not None:
            r["imp_freq"] = float(truth[g].mean())
            r["imp_any"] = bool(truth[g].any())
            # impact frequency in the surrounding SLGT+ area (context: an organized event?)
            ring = np.isin(slab, sl) & sm & ~g
            r["ring_freq"] = float(truth[ring].mean()) if ring.any() else np.nan
        rows.append(r)
    return rows


def backtest():
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import rows as srows, to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    dates, T, _ = S.load_truth()
    ML = S.ml_grids()
    REG = S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids(R, zc["p"], ML)
    AI = aifs_grids(list(GC))
    SV = sev_grids()
    W = S.wpc_grids()
    di = {v: i for i, v in enumerate(dates)}
    out = []
    for (v, d), a in GC.items():
        if v not in di:
            continue
        w = W.get((v, d))
        meta = dict(sample="backtest", valid=int(v), day=int(d), cool=(v // 100 % 100) in COOL,
                    wpc_mdt=bool(w is not None and ((w >= 3) & L).any()))
        rs = group_rows(a, ML[(v, d)], SV.get((v, d)), AI.get((v, d)), T["I"][di[v]], meta, prev=GC.get((v, d + 1)))
        out += rs
    return out


def oos(site):
    from scripts.s115l_truth import truth
    runs = [r["init"] for r in json.loads((site / "inits.json").read_text())["runs"]]
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
    out = []
    PRE = {}
    for s in sorted(runs):
        rec = json.loads((site / f"{s}.json").read_text())
        for d, dd in rec["days"].items():
            if "fg_imp_pre" in dd["fields"]:
                v = dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=int(d) - 1)
                PRE[(v, int(d))] = prob(dd["fields"]["fg_imp_pre"])
    for s in sorted(runs):
        rec = json.loads((site / f"{s}.json").read_text())
        for d, dd in rec["days"].items():
            d = int(d)
            f = dd["fields"]
            if "fg_imp_pre" not in f:
                continue
            v = dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=d - 1)
            if v > dt.date(2026, 11, 24):
                continue
            pre = prob(f["fg_imp_pre"])
            raw = prob(dd["fg"]) if isinstance(dd.get("fg"), dict) and "grid" in dd["fg"] else None
            sev = None
            mb = C.OUTPUT / "live" / s / f"day{d}_modelb20.npz"
            if mb.exists() and d <= 3:
                with np.load(mb) as z:
                    sev = z["severity"].astype(float) if "severity" in z.files else None
            I, tag = truth(v)
            w = dd.get("wpc", {}).get("08Z")
            wc = dec(w["grid"]) if w else None
            meta = dict(sample="oos", valid=int(f"{v:%Y%m%d}"), day=d, cool=v.month in COOL, init=s,
                        wpc_mdt=bool(wc is not None and ((wc >= 3) & L).any()))
            out += group_rows(pre, raw, sev, None, I if tag.startswith("final") else None, meta, prev=PRE.get((v, d + 1)))
    return out


def main():
    site = Path(sys.argv[1])
    rows = backtest() + oos(site)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT)
    lines = [f"Section 115l groups, {dt.datetime.now():%Y-%m-%d %H:%M}: {len(df)} MDT groups, "
             f"{int(df.removed.sum())} removed by D20"]
    rm = df[df.removed & df.imp_freq.notna()]
    for smp in ("backtest", "oos"):
        x = rm[rm["sample"] == smp]
        lines.append(f"\n{smp}: removed groups {len(x)}; impact freq mean {x.imp_freq.mean():.2f}; "
                     f"busts (<.15) {(x.imp_freq < .15).mean():.0%}; MDT-level (>=.40) {(x.imp_freq >= .40).mean():.0%}")
        for col in ("n", "peak", "mean", "slgt_area", "env25", "env30", "env35", "prev_peak", "raw_peak", "raw_mean", "sev_max", "aifs_max"):
            if x[col].notna().sum() < 5:
                continue
            qs = x[col].quantile([0, .25, .5, .75, 1]).round(3).tolist()
            try:
                bins = pd.qcut(x[col], 4, duplicates="drop")
                t = x.groupby(bins, observed=True).imp_freq.agg(["mean", "size"])
                lines.append(f"  {col}: quartile impact freq " + "; ".join(f"{i}: {r['mean']:.2f} (n {int(r['size'])})" for i, r in t.iterrows()))
            except ValueError:
                pass
        for col in ("cool", "wpc_mdt", "prev_mdt", "day", "region"):
            t = x.groupby(col).imp_freq.agg(["mean", "size"])
            lines.append(f"  by {col}: " + "; ".join(f"{i}: {r['mean']:.2f} (n {int(r['size'])})" for i, r in t.iterrows()))
    TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
