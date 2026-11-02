"""Section 88: severity-blind placement of NCEI Flash Flood records on the exposure grid (step 2 / 2a / 2b rules).
Reads ONLY identifier, type, time, time-zone, location, state, WFO and flood-cause columns - never a damage, injury
or death column (usecols below). Writes per record and d: A1 spatial / temporal coverage, valid flag, max R_d >= 1
(from the exceedance windows), the run / daily object / event cluster of the max window.
    python -m scripts.s88.records      -> data/processed/s88/records_place.parquet, output/s88_records_place.txt
"""
import datetime as dt
import glob

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ero import config as C

S88 = C.PROCESSED / "s88"
USECOLS = ["EVENT_ID", "EPISODE_ID", "EVENT_TYPE", "STATE", "WFO", "CZ_TIMEZONE", "BEGIN_DATE_TIME", "END_DATE_TIME",
           "BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON", "FLOOD_CAUSE"]  # no DAMAGE_* / INJURIES_* / DEATHS_*
NOT_CONUS = {"ALASKA", "HAWAII", "PUERTO RICO", "GUAM", "VIRGIN ISLANDS", "AMERICAN SAMOA", "GULF OF MEXICO",
             "ATLANTIC NORTH", "ATLANTIC SOUTH", "LAKE MICHIGAN", "LAKE SUPERIOR", "LAKE HURON", "LAKE ERIE",
             "LAKE ONTARIO", "HAWAII WATERS", "E PACIFIC", "LAKE ST CLAIR", "ST LAWRENCE R"}
FOOT_KM, SPATIAL_MIN, SPATIAL_SENS, TEMPORAL_MIN = 40.0, 0.80, 0.95, 0.75
DURS = (1, 3, 6)
R_EARTH = 6371.0


def load_records():
    frames = []
    for y in (2024, 2025):
        f = sorted(glob.glob(str(C.ROOT / "data" / "raw" / f"StormEvents_details-ftp_v1.0_d{y}_*.csv.gz")))[-1]
        frames.append(pd.read_csv(f, usecols=USECOLS, dtype=str))
    d = pd.concat(frames)
    d = d[d.EVENT_TYPE == "Flash Flood"].copy()
    off = d.CZ_TIMEZONE.str.extract(r"([+-]?\d+)$")[0].astype(float)  # e.g. CST-6 -> -6
    loc = pd.to_datetime(d.BEGIN_DATE_TIME, format="%d-%b-%y %H:%M:%S")
    d["begin_utc"] = loc - pd.to_timedelta(off, unit="h")
    d["end_utc"] = pd.to_datetime(d.END_DATE_TIME, format="%d-%b-%y %H:%M:%S") - pd.to_timedelta(off, unit="h")
    n0 = len(d)
    d = d[(d.begin_utc >= pd.Timestamp("2024-10-11")) & (d.begin_utc < pd.Timestamp("2026-01-01"))]
    n1 = len(d)
    d = d[~d.STATE.isin(NOT_CONUS) & d.CZ_TIMEZONE.str[:3].isin(["EST", "CST", "MST", "PST"])]
    n2 = len(d)
    d = d[d.FLOOD_CAUSE != "Dam / Levee Break"]
    for c in ("BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON"):
        d[c] = d[c].astype(float)
    log = [f"NCEI Flash Flood rows 2024-2025 files: {n0}; begin (UTC) 2024-10-11 .. 2025-12-31: {n1}; CONUS: {n2}; "
           f"without dam / levee breaks: {len(d)} (snowmelt {int((d.FLOOD_CAUSE.fillna('').str.contains('Snow')).sum())}, "
           f"burn area {int((d.FLOOD_CAUSE.fillna('').str.contains('Burn')).sum())} flagged)"]
    return d.reset_index(drop=True), log


def main():
    g = np.load(S88 / "hrap_ffg_nn.npz")
    lat, lon = g["lat"].astype(float), g["lon"].astype(float)
    domain = (g["km"] <= 5.0).ravel()
    la, lo = np.radians(lat.ravel()), np.radians(lon.ravel())
    tree = cKDTree(np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]))
    chord = 2 * np.sin(FOOT_KM / (2 * R_EARTH))
    rec, log = load_records()
    t12 = dt.datetime(2024, 10, 11, 12)
    # exceedance windows -> (pixel, t) lookup of R and of run index, per d
    exc, runlook = {}, {}
    for d in DURS:
        z = np.load(S88 / f"objects_40km_d{d}.npz")
        rp, r0, r1 = z["run_pix"], z["run_t0"], z["run_t1"]
        # expand runs to (pix, t) -> run
        lens = (r1 - r0 + 1).astype(int)
        rid = np.repeat(np.arange(len(rp)), lens)
        tt = np.concatenate([np.arange(a, b + 1) for a, b in zip(r0, r1)])
        key = rp[rid].astype(np.int64) * 100000 + tt.astype(np.int64)
        o = np.argsort(key)
        runlook[d] = (key[o], rid[o], z["run_obj"], z["run_cluster"], z["run_keep"])
    rows = []
    valid_cache = {}

    def valid_masks(di, d):
        k = (di, d)
        if k not in valid_cache:
            if len(valid_cache) > 20:
                valid_cache.clear()
            f = S88 / "expo" / f"expo_{(t12 + dt.timedelta(days=di)):%Y%m%d}.npz"
            z = np.load(f)
            valid_cache[k] = (np.unpackbits(z[f"valid{d}"], axis=1)[:, :lat.size].astype(bool), z[f"exc{d}"])
        return valid_cache[k]

    rec = rec.sort_values("begin_utc").reset_index(drop=True)
    for _, r in rec.iterrows():
        p = np.radians([r.BEGIN_LAT, r.BEGIN_LON])
        foot = np.asarray(tree.query_ball_point([np.cos(p[0]) * np.cos(p[1]), np.cos(p[0]) * np.sin(p[1]), np.sin(p[0])], chord), int)
        fd = foot[domain[foot]]
        b = r.begin_utc.to_pydatetime()
        h0 = int(np.ceil(((b - dt.timedelta(hours=3)) - t12).total_seconds() / 3600))
        h1 = int(np.floor(((b + dt.timedelta(hours=3)) - t12).total_seconds() / 3600))
        out = {"EVENT_ID": r.EVENT_ID, "EPISODE_ID": r.EPISODE_ID, "WFO": r.WFO, "STATE": r.STATE,
               "begin_utc": r.begin_utc, "footprint_px": len(foot), "domain_px": len(fd),
               "eligible_windows": h1 - h0 + 1}
        for d in DURS:
            ok_t, rbest, tbest, pbest = 0, -1.0, -1, -1
            for t in range(h0, h1 + 1):
                if t < 1:
                    continue
                di, k = (t - 1) // 24, (t - 1) % 24 + 1
                try:
                    vm, ex = valid_masks(di, d)
                except FileNotFoundError:
                    continue
                cov = vm[k - 1][fd].mean() if len(fd) else 0.0
                out.setdefault(f"cov_sp{d}", []).append(cov)
                if cov < SPATIAL_MIN:
                    continue
                ok_t += 1
                sel = ex[ex[:, 2] == k]
                if len(sel):
                    pix = sel[:, 0].astype(np.int64) * lat.shape[1] + sel[:, 1].astype(np.int64)
                    inf = np.isin(pix, fd)
                    if inf.any():
                        j = np.argmax(np.where(inf, sel[:, 3], -1))
                        if sel[j, 3] > rbest:
                            rbest, tbest = float(sel[j, 3]), t
                            pbest = int(sel[j, 0]) * 2000 + int(sel[j, 1])
            covs = out.pop(f"cov_sp{d}", [])
            out[f"min_cov{d}"] = min(covs) if covs else 0.0
            out[f"temporal_cov{d}"] = ok_t / max(out["eligible_windows"], 1)
            out[f"temporal_cov95_{d}"] = float((np.array(covs) >= SPATIAL_SENS).sum()) / max(out["eligible_windows"], 1)
            out[f"valid{d}"] = out[f"temporal_cov{d}"] >= TEMPORAL_MIN
            out[f"rmax{d}"] = rbest if rbest >= 1 else np.nan  # < 1 not resolved here (exceedance windows only)
            out[f"exceed{d}"] = bool(out[f"valid{d}"] and rbest >= 1)
            obj = cl = -1
            if rbest >= 1:
                key, rid, robj, rcl, rkeep = runlook[d]
                i = np.searchsorted(key, np.int64(pbest) * 100000 + tbest)
                if i < len(key) and key[i] == np.int64(pbest) * 100000 + tbest:
                    run = rid[i]
                    obj, cl = (int(robj[run]), int(rcl[run])) if rkeep[run] else (-2, int(rcl[run]))
            out[f"obj{d}"], out[f"cluster{d}"] = obj, cl
        rows.append(out)
    df = pd.DataFrame(rows)
    df.to_parquet(S88 / "records_place.parquet")
    for d in DURS:
        v, e = df[f"valid{d}"], df[f"exceed{d}"]
        inobj = e & (df[f"obj{d}"] >= 0)
        cl = df.loc[e, f"cluster{d}"]
        top = cl.value_counts()
        log.append(f"d = {d} h: records {len(df)}; A1-valid (temporal coverage >= {TEMPORAL_MIN}) {int(v.sum())}, excluded by A1 "
                   f"{int((~v).sum())} (of which no FFG-domain pixels in the footprint: {int((df.domain_px == 0).sum())}); "
                   f"**primary (valid, max R_d >= 1) {int(e.sum())}** ({e.mean():.1%}); in a kept daily object "
                   f"{int(inobj.sum())}, max window in a < 3-px fragment {int((e & (df[f'obj{d}'] == -2)).sum())}; "
                   f"valid with R_d < 1: {int((v & ~e).sum())}")
        if len(top):
            log.append(f"  event clusters holding primary records: {len(top)}; largest cluster holds {top.iloc[0]} "
                       f"primary records = {top.iloc[0] / e.sum():.1%} (cluster {top.index[0]}); top 5 share "
                       f"{top.iloc[:5].sum() / e.sum():.1%}; clusters with >= 2 primary records: {int((top >= 2).sum())}")
    (C.OUTPUT / "s88_records_place.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
