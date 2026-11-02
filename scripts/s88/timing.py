"""Section 88 step 2b BEGIN-timing diagnostic (severity-blind): for each placed NCEI record and d = 1, 3, 6 h, the window
end of the footprint's maximum R_d over [BEGIN - 24 h, END + 6 h] (all valid windows, R_d < 1 included; windows
evaluated only at >= 0.80 spatial coverage, as A1), relative to BEGIN; share of peaks before / within / after the
fixed primary window [BEGIN - 3 h, BEGIN + 3 h], by duration and region; search opportunity reported. Never used to
move windows or redefine exposure. Reads rainfall, FFG and record id / time / location only.
    python -m scripts.s88.timing    -> data/processed/s88/timing.parquet, output/s88_timing.txt
"""
import datetime as dt
import glob
from collections import OrderedDict

import eccodes
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ero import config as C, grid
from scripts.s88 import exposure as E

S88 = C.PROCESSED / "s88"
DURS, FOOT_KM, SPATIAL_MIN, R_EARTH = (1, 3, 6), 40.0, 0.80, 6371.0
GROUPS = {"PCST": "WEST", "ROCK": "WEST", "SW": "WEST", "NGP": "PLAINS", "SGP": "PLAINS", "MDWST": "MDWST", "SE": "SE",
          "NE": "NE"}
LAST_HOUR = dt.datetime(2026, 11, 2, 20)


class Hours:
    """LRU cache of hourly fields at a set of pixels (NaN invalid / missing file)."""

    def __init__(self, n=150):
        self.c, self.n = OrderedDict(), n

    def get(self, t):
        if t in self.c:
            self.c.move_to_end(t)
            return self.c[t]
        p = E.hour_path(t)
        v = None
        if p.exists():
            with open(p, "rb") as fh:
                m = eccodes.codes_grib_new_from_file(fh)
                v = eccodes.codes_get_values(m).astype(np.float32)
                eccodes.codes_release(m)
            v[(v == 9999) | (v < 0)] = np.nan
        self.c[t] = v
        if len(self.c) > self.n:
            self.c.popitem(last=False)
        return v


def main():
    g = np.load(S88 / "hrap_ffg_nn.npz")
    lat, lon = g["lat"].astype(float), g["lon"].astype(float)
    domain = (g["km"] <= 5.0).ravel()
    la, lo = np.radians(lat.ravel()), np.radians(lon.ravel())
    tree = cKDTree(np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]))
    chord = 2 * np.sin(FOOT_KM / (2 * R_EARTH))
    place = pd.read_parquet(S88 / "records_place.parquet")
    se = pd.concat([pd.read_csv(sorted(glob.glob(str(C.ROOT / "data" / "raw" / f"StormEvents_details-ftp_v1.0_d{y}_*.csv.gz")))[-1],
                                usecols=["EVENT_ID", "BEGIN_LAT", "BEGIN_LON", "END_DATE_TIME", "CZ_TIMEZONE"], dtype=str)
                    for y in (2024, 2025)])  # location / time only
    se = se.drop_duplicates("EVENT_ID").set_index("EVENT_ID")
    off = se.CZ_TIMEZONE.str.extract(r"([+-]?\d+)$")[0].astype(float)
    se["end_utc"] = pd.to_datetime(se.END_DATE_TIME, format="%d-%b-%y %H:%M:%S") - pd.to_timedelta(off, unit="h")
    rec = place.join(se[["BEGIN_LAT", "BEGIN_LON", "end_utc"]], on="EVENT_ID").sort_values("begin_utc")
    H, ffgc, rows = Hours(), {}, []
    for _, r in rec.iterrows():
        b, e = r.begin_utc.to_pydatetime(), r.end_utc.to_pydatetime()
        p = np.radians([float(r.BEGIN_LAT), float(r.BEGIN_LON)])
        foot = np.asarray(tree.query_ball_point([np.cos(p[0]) * np.cos(p[1]), np.cos(p[0]) * np.sin(p[1]), np.sin(p[0])], chord), int)
        fd = foot[domain[foot]]
        reg = GROUPS[grid.region_of(np.array([float(r.BEGIN_LAT)]), np.array([float(r.BEGIN_LON)]))[0]]
        t_lo = pd.Timestamp(b - dt.timedelta(hours=24)).ceil("h").to_pydatetime()
        t_hi = min(pd.Timestamp(e + dt.timedelta(hours=6)).floor("h").to_pydatetime(), LAST_HOUR)
        ends = [t_lo + dt.timedelta(hours=k) for k in range(int((t_hi - t_lo).total_seconds() // 3600) + 1)]
        out = {"EVENT_ID": r.EVENT_ID, "region": reg, "search_h": len(ends),
               "before_opportunity_h": 21, "after_opportunity_h": max(0, int((t_hi - b).total_seconds() // 3600) - 3)}
        for d in DURS:
            best, tbest, n_eval = -1.0, None, 0
            for t in ends:
                hrs = [H.get(t - dt.timedelta(hours=j)) for j in range(d)]
                if any(h is None for h in hrs):
                    continue
                q = sum(h[fd] for h in hrs)
                iss = (t - dt.timedelta(hours=d)).date()
                if iss not in ffgc:
                    f = E.ffg_hrap(iss)
                    ffgc[iss] = None if f is None else {k: v.ravel() for k, v in f.items()}
                if ffgc[iss] is None:
                    continue
                rr = q / ffgc[iss][d][fd]
                ok = np.isfinite(rr)
                if not len(fd) or ok.mean() < SPATIAL_MIN:
                    continue
                n_eval += 1
                m = float(np.nanmax(rr))
                if m > best:
                    best, tbest = m, t
            rel = (tbest - b).total_seconds() / 3600 if tbest is not None else np.nan
            out[f"peak_rel_h{d}"], out[f"peak_R{d}"], out[f"n_eval{d}"] = rel, best if tbest else np.nan, n_eval
            out[f"pos{d}"] = ("none" if tbest is None else "before" if rel < -3 else "after" if rel > 3 else "within")
        rows.append(out)
        if len(rows) % 500 == 0:
            print(f"[{len(rows)}/{len(rec)}]", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(S88 / "timing.parquet")
    lines = [f"BEGIN-timing diagnostic (severity-blind), {len(df)} placed records; search [BEGIN - 24 h, END + 6 h]; "
             f"peak = window end of the footprint's max R_d; fixed primary window = BEGIN +- 3 h.",
             f"Search opportunity: 21 h before the fixed window for every record; after it, median "
             f"{df.after_opportunity_h.median():.0f} h (p90 {df.after_opportunity_h.quantile(.9):.0f} h), longer for longer "
             f"records - so 'after' shares are not comparable across record durations without this."]
    for d in DURS:
        c = df[f"pos{d}"].value_counts(normalize=True)
        rel = df[f"peak_rel_h{d}"]
        lines.append(f"d = {d} h: before {c.get('before', 0):.1%}, within {c.get('within', 0):.1%}, after {c.get('after', 0):.1%}, "
                     f"none {c.get('none', 0):.1%}; peak - BEGIN median {rel.median():+.1f} h (IQR {rel.quantile(.25):+.1f} to "
                     f"{rel.quantile(.75):+.1f})")
        for reg, x in df.groupby("region"):
            cc = x[f"pos{d}"].value_counts(normalize=True)
            lines.append(f"    {reg:6s} n={len(x):5d}: before {cc.get('before', 0):.1%}, within {cc.get('within', 0):.1%}, "
                         f"after {cc.get('after', 0):.1%}; median {x[f'peak_rel_h{d}'].median():+.1f} h")
        short = df[df.after_opportunity_h <= 6]
        cs = short[f"pos{d}"].value_counts(normalize=True)
        lines.append(f"    records with <= 6 h after-window search (n={len(short)}): before {cs.get('before', 0):.1%}, "
                     f"within {cs.get('within', 0):.1%}, after {cs.get('after', 0):.1%}")
    (C.OUTPUT / "s88_timing.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
