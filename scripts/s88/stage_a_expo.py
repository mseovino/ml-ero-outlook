"""Section 88 Stage A, part 1 (severity-blind): per-record exposure from the raw hourly Stage IV and FFG (rules: step 2 /
2a / 2b / 3, frozen). Reads record id / time / location / WFO / episode only.

For each record and d = 1, 3, 6 h and each exposure variant:
    fix40   primary: 40-km footprint around BEGIN point, window ends in [BEGIN - 3 h, BEGIN + 3 h], spatial >= 0.80
    fix20   20-km footprint                         end40  window ends in [BEGIN - 3 h, END]
    endpt   footprint around the END point          cov95  spatial coverage >= 0.95
per variant: valid (temporal coverage >= 0.75), rmax / qmax (max over evaluated windows and footprint pixels), the
max's pixel / window end / FFG / footprint-median FFG; for fix40 also p90 (90th percentile over footprint pixels of
the pixel time-max R), frac15 (share of footprint pixels with time-max R >= 1.5), rmax without isolated-spike
windows, rmax without FFG < 2.5 mm pixels, rmax with the end-of-window FFG issuance for windows crossing 00Z.
Plus: population within 40 km (2020 block-group centres), region, season, object / fragment area and event cluster
(40 km; and 20-km link) of the max window.
    python -m scripts.s88.stage_a_expo     -> data/processed/s88/stage_a_expo.parquet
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
DURS, R_EARTH = (1, 3, 6), 6371.0
GROUPS = {"PCST": "WEST", "ROCK": "WEST", "SW": "WEST", "NGP": "PLAINS", "SGP": "PLAINS", "MDWST": "MDWST", "SE": "SE",
          "NE": "NE"}


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def chord(km):
    return 2 * np.sin(km / (2 * R_EARTH))


class Hours:
    def __init__(self, n=120):
        self.c, self.n = OrderedDict(), n

    def get(self, t):
        """(values flat float32 with NaN, isolated-spike mask flat) or None if the file is missing."""
        if t in self.c:
            self.c.move_to_end(t)
            return self.c[t]
        p = E.hour_path(t)
        out = None
        if p.exists():
            with open(p, "rb") as fh:
                m = eccodes.codes_grib_new_from_file(fh)
                v = eccodes.codes_get_values(m).astype(np.float32).reshape(E.NY, E.NX)
                eccodes.codes_release(m)
            v[(v == 9999) | (v < 0)] = np.nan
            out = (v.ravel(), E.spike_mask(v).ravel())
        self.c[t] = out
        if len(self.c) > self.n:
            self.c.popitem(last=False)
        return out


def run_lookup(km, d):
    z = np.load(S88 / f"objects_{km:g}km_d{d}.npz")
    rp, r0, r1 = z["run_pix"], z["run_t0"], z["run_t1"]
    lens = (r1 - r0 + 1).astype(int)
    rid = np.repeat(np.arange(len(rp)), lens)
    tt = np.concatenate([np.arange(a, b + 1) for a, b in zip(r0, r1)])
    key = rp[rid].astype(np.int64) * 100000 + tt.astype(np.int64)
    o = np.argsort(key)
    return key[o], rid[o], z["run_obj"], z["run_cluster"], z["run_keep"], z["obj_npix"]


def main():
    g = np.load(S88 / "hrap_ffg_nn.npz")
    lat, lon = g["lat"].astype(float).ravel(), g["lon"].astype(float).ravel()
    domain = (g["km"] <= 5.0).ravel()
    tree = cKDTree(xyz(lat, lon))
    pop = pd.read_csv(C.ROOT / "data" / "raw" / "census_cenpop" / "CenPop2020_Mean_BG.txt", encoding="utf-8-sig")
    ptree, pval = cKDTree(xyz(pop.LATITUDE.values, pop.LONGITUDE.values)), pop.POPULATION.values
    place = pd.read_parquet(S88 / "records_place.parquet")
    se = pd.concat([pd.read_csv(sorted(glob.glob(str(C.ROOT / "data" / "raw" / f"StormEvents_details-ftp_v1.0_d{y}_*.csv.gz")))[-1],
                                usecols=["EVENT_ID", "BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON", "END_DATE_TIME", "CZ_TIMEZONE"],
                                dtype=str) for y in (2024, 2025)]).drop_duplicates("EVENT_ID").set_index("EVENT_ID")
    off = se.CZ_TIMEZONE.str.extract(r"([+-]?\d+)$")[0].astype(float)
    se["end_utc"] = pd.to_datetime(se.END_DATE_TIME, format="%d-%b-%y %H:%M:%S") - pd.to_timedelta(off, unit="h")
    rec = place[["EVENT_ID", "EPISODE_ID", "WFO", "STATE", "begin_utc"]].join(
        se[["BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON", "end_utc"]], on="EVENT_ID").sort_values("begin_utc")
    looks = {(km, d): run_lookup(km, d) for km in (40, 20) for d in DURS}
    t12 = dt.datetime(2024, 10, 11, 12)
    H, ffgc, rows = Hours(), {}, []

    def ffg(day):
        if day not in ffgc:
            f = E.ffg_hrap(day)
            ffgc[day] = None if f is None else {k: v.ravel() for k, v in f.items()}
        return ffgc[day]

    def footprint(la_, lo_, km):
        f = np.asarray(tree.query_ball_point(xyz(np.array([la_]), np.array([lo_]))[0], chord(km)), int)
        return f[domain[f]]

    def exposure(fd, t0, t1, d, smin, full=False):
        """Max R_d etc. over window ends t0..t1 (datetimes, inclusive) and footprint pixels fd."""
        ends = [t0 + dt.timedelta(hours=k) for k in range(int((t1 - t0).total_seconds() // 3600) + 1)] if t1 >= t0 else []
        res = {"n_elig": len(ends), "n_eval": 0, "rmax": np.nan, "qmax": np.nan}
        if not len(fd) or not ends:
            return res
        tmax = np.full(len(fd), -np.inf)
        best = (-np.inf, None, None)
        extra = {"rns": -np.inf, "r25": -np.inf, "rx00": -np.inf}
        for t in ends:
            hrs = [H.get(t - dt.timedelta(hours=j)) for j in range(d)]
            if any(h is None for h in hrs):
                continue
            q = sum(h[0][fd] for h in hrs)
            start = t - dt.timedelta(hours=d)
            f = ffg(start.date())
            if f is None:
                continue
            ff = f[d][fd]
            r = q / ff
            ok = np.isfinite(r)
            if ok.mean() < smin:
                continue
            res["n_eval"] += 1
            rr = np.where(ok, r, -np.inf)
            j = int(np.argmax(rr))
            if rr[j] > best[0]:
                best = (rr[j], t, j)
                res.update(qmax_at=float(q[j]), ffg_at=float(ff[j]), ffg_med=float(np.nanmedian(ff[ok])))
            res["qmax"] = np.nanmax([res["qmax"], np.nanmax(np.where(ok, q, np.nan))])
            if full:
                tmax = np.maximum(tmax, rr)
                spk = np.zeros(len(fd), bool)
                for h in hrs:
                    spk |= h[1][fd]
                extra["rns"] = max(extra["rns"], float(np.max(np.where(spk, -np.inf, rr))))
                extra["r25"] = max(extra["r25"], float(np.max(np.where(ff >= 2.5, rr, -np.inf))))
                cross = dt.datetime.combine(start.date() + dt.timedelta(days=1), dt.time(0)) < t
                if cross:
                    f2 = ffg(t.date())
                    if f2 is not None:
                        r2 = q / f2[d][fd]
                        extra["rx00"] = max(extra["rx00"], float(np.nanmax(np.where(np.isfinite(r2), r2, -np.inf))))
                else:
                    extra["rx00"] = max(extra["rx00"], float(rr[j]))
        if best[1] is not None:
            res["rmax"], res["t_at"], res["pix_at"] = float(best[0]), best[1], int(fd[best[2]])
        if full and res["n_eval"]:
            v = tmax[np.isfinite(tmax)]
            res["p90"] = float(np.percentile(v, 90)) if len(v) else np.nan
            res["frac15"] = float((v >= 1.5).mean()) if len(v) else np.nan
            res.update({k: (x if np.isfinite(x) else np.nan) for k, x in extra.items()})
        return res

    for n, (_, r) in enumerate(rec.iterrows(), 1):
        b, e = r.begin_utc.to_pydatetime(), r.end_utc.to_pydatetime()
        la_, lo_ = float(r.BEGIN_LAT), float(r.BEGIN_LON)
        f40, f20 = footprint(la_, lo_, 40), footprint(la_, lo_, 20)
        fend = footprint(float(r.END_LAT), float(r.END_LON), 40)
        w0 = pd.Timestamp(b - dt.timedelta(hours=3)).ceil("h").to_pydatetime()
        w1 = pd.Timestamp(b + dt.timedelta(hours=3)).floor("h").to_pydatetime()
        we = max(pd.Timestamp(e).floor("h").to_pydatetime(), w0)  # sensitivity window ends in [BEGIN - 3 h, END]
        out = {"EVENT_ID": r.EVENT_ID, "EPISODE_ID": r.EPISODE_ID, "WFO": r.WFO, "begin_utc": r.begin_utc,
               "region": GROUPS[grid.region_of(np.array([la_]), np.array([lo_]))[0]],
               "warm": int(b.month in (6, 7, 8, 9)),
               "population": int(pval[ptree.query_ball_point(xyz(np.array([la_]), np.array([lo_]))[0], chord(40))].sum())}
        for d in DURS:
            for name, fd, t0, t1, smin, full in (("fix40", f40, w0, w1, 0.80, True), ("fix20", f20, w0, w1, 0.80, False),
                                                 ("end40", f40, w0, we, 0.80, False), ("endpt", fend, w0, w1, 0.80, False),
                                                 ("cov95", f40, w0, w1, 0.95, False)):
                x = exposure(fd, t0, t1, d, smin, full)
                pre = f"{name}_{d}_"
                out[pre + "valid"] = x["n_elig"] > 0 and x["n_eval"] / x["n_elig"] >= 0.75
                for k in ("rmax", "qmax", "ffg_at", "ffg_med", "p90", "frac15", "rns", "r25", "rx00", "n_elig", "n_eval"):
                    if k in x:
                        out[pre + k] = x[k]
                if np.isfinite(x["rmax"]) and x["rmax"] >= 1:
                    t = int((x["t_at"] - t12).total_seconds() // 3600)
                    pix = (x["pix_at"] // E.NX) * 2000 + x["pix_at"] % E.NX
                    out[pre + "t"], out[pre + "pix"] = t, pix
                    for km in (40, 20):
                        key, rid, robj, rcl, rkeep, npix = looks[(km, d)]
                        i = np.searchsorted(key, np.int64(pix) * 100000 + t)
                        if i < len(key) and key[i] == np.int64(pix) * 100000 + t:
                            run = rid[i]
                            out[pre + f"cl{km}"] = int(rcl[run])
                            out[pre + f"area{km}"] = int(npix[robj[run]])
                            out[pre + f"src{km}"] = "object" if rkeep[run] else "fragment"
        rows.append(out)
        if n % 500 == 0:
            print(f"[{n}/{len(rec)}]", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(S88 / "stage_a_expo.parquet")
    chk = df.merge(place[["EVENT_ID", "rmax1", "rmax3", "rmax6"]], on="EVENT_ID")
    for d in DURS:
        a, b2 = chk[f"fix40_{d}_rmax"], chk[f"rmax{d}"]
        m = b2.notna()
        print(f"d={d}: primary-candidate consistency with placement: {int(np.isclose(a[m], b2[m], rtol=1e-4).sum())} of {int(m.sum())} "
              f"equal; missing cluster ids among R >= 1: {int((a >= 1).sum() - df[f'fix40_{d}_cl40'].notna().sum())}", flush=True)


if __name__ == "__main__":
    main()
