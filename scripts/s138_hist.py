"""Section 138: historical high-end truth "v5-hist" (VALIDATION.md 138).
    python -m scripts.s138_hist ffw      -> data/processed/ffw_hist_maj.npz   (FFW cells, majority timing, 2007-2019)
    python -m scripts.s138_hist events   -> data/processed/stormevents_ff_cells.npz (severity / CAT-substitute cells)
    python -m scripts.s138_hist build    -> data/processed/pp_v5hist.npz + output/s138_v5hist.txt (incl. agreement check)
"""
import datetime as dt
import glob
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from ero import config as C, grid

HIST_SRC = C.RAW / "ffw_iem_hist"
FFW_H = C.PROCESSED / "ffw_hist_maj.npz"
SE = C.PROCESSED / "stormevents_ff_cells.npz"
OUT = C.PROCESSED / "pp_v5hist.npz"
L = grid.land_mask()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def ffw():
    """FFW cells per ERO day on the majority-of-duration timing (as s124_pp.build_timing), 2007-2019."""
    from shapely import STRtree, box
    from shapely.geometry import shape
    from shapely.validation import make_valid
    from scripts.build_ffw_truth import records
    t = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M")
    tree = STRtree([box(lo - .25, la - .25, lo + .25, la + .25) for la, lo in zip(grid.LAT2D.ravel(), grid.LON2D.ravel())])
    maj = defaultdict(set)
    n = 0
    for rec, shp in records(HIST_SRC):
        try:
            b, e = t(rec["POLY_BEG"]), t(rec["POLY_END"])
        except Exception:
            continue
        d, ov = (b - dt.timedelta(hours=12)).date(), {}
        while dt.datetime.combine(d, dt.time(12)) < e:
            w0 = dt.datetime.combine(d, dt.time(12))
            h = (min(e, w0 + dt.timedelta(days=1)) - max(b, w0)).total_seconds() / 3600
            if h > 0:
                ov[int(f"{d:%Y%m%d}")] = h
            d += dt.timedelta(days=1)
        if not ov:
            continue
        best = max(ov, key=ov.get)
        if not (20070101 <= best <= 20191231):
            continue
        try:
            cells = tree.query(make_valid(shape(shp.__geo_interface__)), predicate="intersects")
        except Exception:
            continue
        maj[best] |= set(cells.tolist())
        n += 1
    ks = sorted(maj)
    obs = np.zeros((len(ks), grid.NY * grid.NX), np.uint8)
    for i, k in enumerate(ks):
        obs[i, sorted(maj[k])] = 1
    np.savez_compressed(FFW_H, dates=np.array(ks), obs=obs.reshape(len(ks), grid.NY, grid.NX))
    print(f"wrote {FFW_H}: {n} warnings, {len(ks)} ERO days with FFW, {int(obs.sum())} cell-days", flush=True)


def _dmg(x):
    m = re.match(r"^\s*([\d.]+)\s*([KMB]?)\s*$", str(x or ""))
    if not m:
        return 0.0
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m.group(2)]


def events():
    """NCEI Storm Events flash floods 2007-2025: severity cells (>= 1 direct death or injury, or damage >= $1M) and
    CATASTROPHIC-substitute cells (>= 1 direct death or damage >= $10M), within 40 km, by ERO day (UTC 12Z-12Z)."""
    files = sorted(glob.glob(str(C.RAW / "StormEvents_details-ftp_v1.0_d*_c*.csv.gz")))
    by_year = {}
    for f in files:
        y = int(re.search(r"_d(\d{4})_", f).group(1))
        by_year[y] = f                                              # latest creation date wins (sorted)
    rows = []
    for y, f in sorted(by_year.items()):
        if not (2007 <= y <= 2025):
            continue
        df = pd.read_csv(f, usecols=["EVENT_TYPE", "BEGIN_DATE_TIME", "CZ_TIMEZONE", "BEGIN_LAT", "BEGIN_LON", "DEATHS_DIRECT",
                                     "INJURIES_DIRECT", "DAMAGE_PROPERTY"], low_memory=False)
        df = df[(df.EVENT_TYPE == "Flash Flood") & df.BEGIN_LAT.notna()]
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    off = df.CZ_TIMEZONE.astype(str).str.extract(r"([+-]\d+)")[0].astype(float).fillna(-6)
    loc = pd.to_datetime(df.BEGIN_DATE_TIME, format="%d-%b-%y %H:%M:%S", errors="coerce")
    utc = loc - pd.to_timedelta(off, unit="h")
    df["eroday"] = (utc - pd.Timedelta(hours=12)).dt.strftime("%Y%m%d")
    df = df[df.eroday.notna()]
    df["dmg"] = df.DAMAGE_PROPERTY.map(_dmg)
    sev = df[(df.DEATHS_DIRECT >= 1) | (df.INJURIES_DIRECT >= 1) | (df.dmg >= 1e6)]
    cat = df[(df.DEATHS_DIRECT >= 1) | (df.dmg >= 1e7)]
    days = sorted(set(sev.eroday.astype(int)))
    S = np.zeros((len(days), grid.NY, grid.NX), np.uint8)
    K = np.zeros_like(S)
    di = {d: i for i, d in enumerate(days)}
    for d, g in sev.groupby(sev.eroday.astype(int)):
        S[di[d]] = grid.points_within(g.BEGIN_LAT.values.astype(float), g.BEGIN_LON.values.astype(float))
    for d, g in cat.groupby(cat.eroday.astype(int)):
        K[di[d]] = grid.points_within(g.BEGIN_LAT.values.astype(float), g.BEGIN_LON.values.astype(float))
    np.savez_compressed(SE, dates=np.array(days), sev=S, cat=K)
    print(f"wrote {SE}: {len(df)} flash floods 2007-2025; severity days {len(days)}, events sev {len(sev)} / cat {len(cat)}", flush=True)


def lsr_cells(d0, d1):
    """{ERO day: (rain-driven cells, flash-flood cells, S2 cells)} from the per-day IEM pull (section 124.7 classifier)."""
    from scripts.s124_lsr import classify, daily_rows
    df = classify(daily_rows(d0, d1), d0, d1)
    out = {}
    rd = df[df.cause.isin(["flash_rain", "flood_rain"])]
    for d, g in rd.groupby("eroday"):
        pw = lambda x: grid.points_within(x.lat.values.astype(float), x.lon.values.astype(float)) if len(x) else np.zeros_like(L)
        out[int(d)] = (pw(g), pw(g[g.cause == "flash_rain"]), pw(g[g.sev >= 2]))
    return out


def build():
    from scripts import s124_pp as Q
    z0 = np.zeros_like(L)
    zs = np.load(SE)
    SEV = {int(v): (a.astype(bool), b.astype(bool)) for v, a, b in zip(zs["dates"], zs["sev"], zs["cat"])}

    def make(dates, ffw_of, rep_of):
        out = {}
        for v in dates:
            ffw = ffw_of(v)
            if ffw is None:
                continue
            rep, fl, s2 = rep_of.get(v, (z0, z0, z0))
            sv, ct = SEV.get(v, (z0, z0))
            strict = (ffw | fl) & L
            _, c = Q.pp_v5((strict | rep) & L, strict, z0, ct & L, rep & L, (s2 | sv) & L, wcon=1.0,
                           high_sev=None, west_full=False)   # v5.1/v5.2 West-HIGH rules off: no damage tags before ~2014
            out[v] = c.astype(np.uint8)
        return out

    # 2007-2019
    zf = np.load(FFW_H)
    FH = {int(v): o.astype(bool) for v, o in zip(zf["dates"], zf["obs"])}
    allh = [int(f"{dt.date(2007, 1, 1) + dt.timedelta(days=k):%Y%m%d}") for k in range((dt.date(2019, 12, 31) - dt.date(2007, 1, 1)).days + 1)]
    H = make(allh, lambda v: FH.get(v, z0), lsr_cells(dt.date(2007, 1, 1), dt.date(2019, 12, 31)))
    # 2021-09..2024-12 for the agreement check, FFW as v5-ext (ffw_truth any-overlap minus the ext timing loss)
    F = np.load(C.PROCESSED / "ffw_truth.npz")
    fi = {int(v): i for i, v in enumerate(F["dates"])}
    zt = np.load(C.PROCESSED / "ffw_timing_lost_ext.npz")
    LO = {int(v): a.astype(bool) for v, a in zip(zt["dates"], zt["lost"])}
    chk = [v for v in sorted(fi) if 20210901 <= v <= 20241231]
    X = make(chk, lambda v: F["obs"][fi[v]].astype(bool) & ~LO.get(v, z0), lsr_cells(dt.date(2021, 9, 1), dt.date(2024, 12, 31)))
    ks = sorted(H)
    np.savez_compressed(OUT, dates=np.array(ks), cat=np.array([H[k] for k in ks]))
    ze = np.load(C.PROCESSED / "pp_v5ext.npz")
    E = {int(v): c for v, c in zip(ze["dates"], ze["cat"])}
    com = [v for v in X if v in E]
    mdt = np.mean([(X[v] >= 3).any() == (E[v] >= 3).any() for v in com])
    hx = np.array([(X[v] >= 4).any() for v in com])
    he = np.array([(E[v] >= 4).any() for v in com])
    rec = (hx & he).sum() / max(he.sum(), 1)
    prec = (hx & he).sum() / max(hx.sum(), 1)
    log(f"v5-hist 2007-2019: {len(ks)} days; MDT+ days {sum((H[k] >= 3).any() for k in ks)}, HIGH days {sum((H[k] >= 4).any() for k in ks)}")
    log(f"agreement check 2021-09..2024-12 vs v5-ext ({len(com)} days): MDT+ day agreement {mdt:.1%} (>= 85%); HIGH days v5-hist "
        f"{int(hx.sum())}, v5-ext {int(he.sum())}, both {int((hx & he).sum())}: recall {rec:.0%}, precision {prec:.0%} (>= 60% each)")
    ok = mdt >= 0.85 and rec >= 0.6 and prec >= 0.6
    log(f"=> v5-hist {'USABLE' if ok else 'NOT usable'}")
    for y in range(2007, 2020):
        kk = [k for k in ks if k // 10000 == y]
        log(f"  {y}: MDT+ days {sum((H[k] >= 3).any() for k in kk)}, HIGH days {sum((H[k] >= 4).any() for k in kk)}")
    (C.OUTPUT / "s138_v5hist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"ffw": ffw, "events": events, "build": build}[sys.argv[1]]()
