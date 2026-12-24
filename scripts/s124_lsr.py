"""Section 124.7: IEM flood LSRs as impact evidence (VALIDATION.md 124.7).
    python -m scripts.s124_lsr pull     -> data/raw/iem_lsr/<YYYYMM>.json  (resumable, monthly)
    python -m scripts.s124_lsr build    -> data/processed/iem_lsr_cells.npz + data/processed/iem_lsr_reports.parquet
"""
import datetime as dt
import json
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

from ero import config as C, grid

RAW = C.RAW / "iem_lsr"
CELLS = C.PROCESSED / "iem_lsr_cells.npz"
REPS = C.PROCESSED / "iem_lsr_reports.parquet"
D0, D1 = dt.date(2021, 9, 1), dt.date(2026, 11, 29)
KEEP = ("FLASH FLOOD", "FLOOD", "DEBRIS FLOW", "RAIN", "HEAVY RAIN", "COASTAL FLOOD", "TIDAL FLOOD")

NONRAIN = re.compile(r"snow ?melt|ice jam|ice-jam|dam (break|fail|breach)|levee (break|fail|breach)|\bbreach|tidal|high tide|"
                     r"storm surge|king tide|glacial", re.I)
RIVER = re.compile(r"\briver\b(?!\s*/\s*creek)(?!\s+(rd|road|st|street|dr|drive|ave|avenue|blvd|ln|lane|way|pkwy|hwy)\b)|\bgauge\b|\bgage\b|flood stage|\bcrest|\bstage of\b|minor flood|moderate flood|major flood|"
                   r"lowland|backwater|lake level|reservoir|mainstem|snow ?melt|ice jam|tidal|\btide|surge", re.I)
S2 = re.compile(r"rescu|evacuat|trapped|fatal|\bdied\b|death|\bdead\b|drown|\bbody\b|injur|missing|"
                r"(water|flood\w*) (entered|entering|in|into|inside) (a |the |several |multiple |numerous |\d+ )?(home|house|resid|"
                r"business|building|structure|apartment)|homes? (were |was )?flooded|flooded (home|house|business|building)", re.I)
S1 = re.compile(r"stranded|washed out|wash(ed)? away|washout|collaps|swept|stalled|vehicles? (stuck|float|caught|submerged)|"
                r"cars? (stuck|float|submerged)|bridge (out|damag|wash)|road damage|sinkhole|debris flow|mudslide|landslide", re.I)
ESTIM = re.compile(r"time estimated|estimated time|time is estimated|time approximate|approximate time|time based on", re.I)


def pull():
    RAW.mkdir(parents=True, exist_ok=True)
    m = dt.date(D0.year, D0.month, 1)
    while m <= D1:
        nxt = dt.date(m.year + m.month // 12, m.month % 12 + 1, 1)
        out = RAW / f"{m:%Y%m}.json"
        if not out.exists():
            s = dt.datetime.combine(m, dt.time(0)) - dt.timedelta(hours=12)
            e = dt.datetime.combine(min(nxt, D1 + dt.timedelta(days=1)), dt.time(12))
            for k in range(4):
                try:
                    r = requests.get("https://mesonet.agron.iastate.edu/geojson/lsr.geojson",
                                     params=dict(sts=f"{s:%Y%m%d%H%M}", ets=f"{e:%Y%m%d%H%M}"), timeout=600)
                    r.raise_for_status()
                    F = [f["properties"] for f in r.json()["features"]]
                    break
                except Exception as ex:
                    print(f"{m:%Y%m} attempt {k}: {ex}", flush=True)
                    time.sleep(30 * (k + 1))
            else:
                raise SystemExit(f"{m:%Y%m}: failed")
            F = [x for x in F if str(x.get("typetext", "")).upper() in KEEP]
            out.write_text(json.dumps(F), encoding="utf-8")
            print(f"{m:%Y%m}: {len(F)} flood/rain reports", flush=True)
            time.sleep(3)
        m = nxt


RAW_DAILY = C.RAW / "iem_lsr_daily"   # one request per ERO day (2026-12-02: month-long requests are silently truncated)


def _pull_one(d):
    out = RAW_DAILY / f"{d:%Y%m%d}.json"
    if out.exists():
        return 0
    s = dt.datetime.combine(d, dt.time(12))
    for k in range(4):
        try:
            r = requests.get("https://mesonet.agron.iastate.edu/geojson/lsr.geojson",
                             params=dict(sts=f"{s:%Y%m%d%H%M}", ets=f"{s + dt.timedelta(days=1):%Y%m%d%H%M}"), timeout=180)
            r.raise_for_status()
            F = [f["properties"] for f in r.json()["features"] if str(f["properties"].get("typetext", "")).upper() in KEEP]
            tmp = out.with_suffix(".part")
            tmp.write_text(json.dumps(F), encoding="utf-8")
            tmp.replace(out)
            return 1
        except Exception as ex:
            print(f"{d}: attempt {k}: {ex}", flush=True)
            time.sleep(20 * (k + 1))
    print(f"{d}: FAILED, skipped", flush=True)
    return -1


def pull_daily(d0, d1, workers=4):
    """Flood / rain LSRs per ERO day (12Z-12Z) d0..d1, one request each (4 in parallel), resumable:
    data/raw/iem_lsr_daily/<YYYYMMDD>.json."""
    from concurrent.futures import ThreadPoolExecutor
    RAW_DAILY.mkdir(parents=True, exist_ok=True)
    days = [d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1)]
    days = [d for d in days if not (RAW_DAILY / f"{d:%Y%m%d}.json").exists()]
    done = fail = 0
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(_pull_one, days), 1):
            done += r == 1
            fail += r == -1
            if i % 250 == 0:
                print(f"{d0}..{d1}: {i} of {len(days)} requested, {fail} failed", flush=True)
    print(f"pull_daily {d0}..{d1}: {done} new, {fail} failed", flush=True)


def daily_rows(d0=None, d1=None):
    rows = []
    for p in sorted(RAW_DAILY.glob("*.json")):
        k = int(p.stem)
        if (d0 is None or k >= int(f"{d0:%Y%m%d}")) and (d1 is None or k <= int(f"{d1:%Y%m%d}")):
            rows += json.loads(p.read_text(encoding="utf-8"))
    return rows


KEEP_SERIOUS = {   # forecaster decisions on single events: {ERO day: (remark pattern, why)}
    20220805: (r"every road in death valley national park is closed", "hundreds stranded, ~60 cars half buried; no rescue in the reports (2026-12-24)")}


def severity(df):
    """0 / 1 / 2 (serious) for reports with remark, typetext, eroday. PP v5.4 (VALIDATION 250): scripts/lsr_serious.py instead
    of the bare keyword search S2, which also matched "no injuries", Death Valley and Fire Rescue."""
    from scripts.lsr_serious import serious
    s2 = np.array([serious(t) for t in df.remark], bool)
    for d, (pat, _) in KEEP_SERIOUS.items():
        s2 |= (df.eroday == d).values & df.remark.str.contains(pat, case=False).values
    return np.where(s2, 2, np.where(df.remark.str.contains(S1) | df.typetext.eq("DEBRIS FLOW"), 1, 0))


def classify(rows=None, d0=None, d1=None):
    """Classify IEM flood / rain LSRs (cause, severity). rows / d0 / d1 default to the monthly archive and D0..D1;
    scripts/pp_live.py passes a live fetch."""
    d0, d1 = d0 or D0, d1 or D1
    if rows is None:
        rows = []
        for p in sorted(RAW.glob("*.json")):
            rows += json.loads(p.read_text(encoding="utf-8"))
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["lat", "lon", "eroday", "cause", "sev", "typetext", "remark"])
    df["remark"] = df.remark.fillna("").astype(str)
    df["typetext"] = df.typetext.astype(str).str.upper()
    df = df.drop_duplicates(subset=["valid", "lat", "lon", "typetext", "remark"]).reset_index(drop=True)
    df["vt"] = pd.to_datetime(df.valid, utc=True).dt.tz_localize(None)
    df["issued"] = pd.to_datetime(df.product_id.astype(str).str[:12], format="%Y%m%d%H%M", errors="coerce")
    df["lag_h"] = (df.issued - df.vt).dt.total_seconds() / 3600
    df["late"] = df.lag_h > 72
    df["estimated"] = df.remark.str.contains(ESTIM)
    df["eroday"] = (df.vt - pd.Timedelta(hours=12)).dt.strftime("%Y%m%d").astype(int)
    t = df.typetext
    cause = np.full(len(df), "other", object)
    cause[t.isin(["RAIN", "HEAVY RAIN"]).values] = "rain_only"
    cause[t.isin(["COASTAL FLOOD", "TIDAL FLOOD"]).values] = "coastal"
    ff = t.isin(["FLASH FLOOD", "DEBRIS FLOW"]).values
    cause[ff] = np.where(df.remark[ff].str.contains(NONRAIN), "flash_nonrain", "flash_rain")
    fl = t.eq("FLOOD").values
    cause[fl] = np.where(df.remark[fl].str.contains(RIVER), "river", "flood_check")
    df["cause"] = cause
    df["sev"] = np.where(df.cause.isin(["rain_only", "coastal"]), -1, severity(df))
    df = df[(df.eroday >= int(f"{d0:%Y%m%d}")) & (df.eroday <= int(f"{d1:%Y%m%d}"))].reset_index(drop=True)
    from scipy.spatial import cKDTree
    from ero import stage4
    geo = np.load(stage4.GEO_PATH)
    glat, glon = geo["lat"].ravel(), geo["lon"].ravel()
    glon = np.where(glon > 180, glon - 360, glon)
    tree = cKDTree(grid.to_xyz(glat, glon))
    df["st4_mm"] = np.nan
    for d, g in df[df.cause == "flood_check"].groupby("eroday"):
        sp = C.PROCESSED / "stage4" / f"st4_{d}.npz"
        if not sp.exists():
            continue
        q = np.load(sp)["q24"].astype(np.float32).ravel()
        nb = tree.query_ball_point(grid.to_xyz(g.lat.values, g.lon.values), 25 / 6371.0)
        df.loc[g.index, "st4_mm"] = [float(np.nanmax(q[j])) if len(j) else np.nan for j in nb]
    fc = df.cause == "flood_check"
    df.loc[fc & (df.st4_mm >= 25.4), "cause"] = "flood_rain"
    df.loc[fc & (df.st4_mm < 25.4), "cause"] = "flood_lowrain"
    df.loc[fc & df.st4_mm.isna(), "cause"] = "flood_unclear"
    return df


def reclassify():
    """Rewrite only the severity in the saved reports and the s1 / s2 cells (no re-download; causes and rain checks kept)."""
    df = pd.read_parquet(REPS)
    old = df.sev.values.copy()
    df["sev"] = np.where(df.cause.isin(["rain_only", "coastal"]), -1, severity(df))
    with np.load(CELLS) as z:
        G = {k: z[k].copy() for k in z.files}
    di = {int(d): i for i, d in enumerate(G["dates"])}
    rd = df[df.cause.isin(["flash_rain", "flood_rain"])]
    for k, m in (("s1", 1), ("s2", 2)):
        G[k][:] = 0
        for d, g in rd[rd.sev >= m].groupby("eroday"):
            G[k][di[int(d)]] = grid.points_within(g.lat.values.astype(float), g.lon.values.astype(float))
    df.to_parquet(REPS)
    np.savez_compressed(CELLS, **G)
    print(f"serious reports {int((old == 2).sum())} -> {int((df.sev == 2).sum())}; dropped {int(((old == 2) & (df.sev != 2)).sum())}, "
          f"added {int(((old != 2) & (df.sev == 2)).sum())}", flush=True)


def build(df=None):
    df = classify() if df is None else df
    df.drop(columns=["vt", "issued"]).to_parquet(REPS)
    dates = sorted(df.eroday.unique())
    keys = ("rain_driven", "river", "s1", "s2")
    G = {k: np.zeros((len(dates), grid.NY, grid.NX), np.uint8) for k in keys}
    di = {d: i for i, d in enumerate(dates)}
    for d, g in df.groupby("eroday"):
        i = di[d]
        rd = g[g.cause.isin(["flash_rain", "flood_rain"])]
        for k, sub in (("rain_driven", rd), ("river", g[g.cause == "river"]), ("s1", rd[rd.sev >= 1]), ("s2", rd[rd.sev >= 2])):
            if len(sub):
                G[k][i] = grid.points_within(sub.lat.values.astype(float), sub.lon.values.astype(float))
    np.savez_compressed(CELLS, dates=np.array(dates), **G)
    print(f"wrote {CELLS}: {len(dates)} days; reports {len(df)}; causes {df.cause.value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "pull_daily":   # python -m scripts.s124_lsr pull_daily YYYYMMDD YYYYMMDD
        pull_daily(dt.datetime.strptime(sys.argv[2], "%Y%m%d").date(), dt.datetime.strptime(sys.argv[3], "%Y%m%d").date())
    else:
        {"pull": pull, "build": build, "reclassify": reclassify}[sys.argv[1]]()
