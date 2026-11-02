"""Section 88 step 2: gridded exposure fields per ERO day (12Z D -> 12Z D+1), rainfall and FFG only - no impact data
is read here (rules: VALIDATION.md section 88 step 2, frozen in ac27415).

Per day and d = 1, 3, 6 h, over the 24 windows ending 13Z D .. 12Z D+1 (hourly Stage IV, rolling sums, no fill):
    rmax{d}    time-max R_d = Q_d / FFG_d over valid windows (NaN where no valid window)        [rules 1, 2, 6-8]
    qmax{d}    Q_d at that window; kmax{d} its window end (hours after 12Z D, 1..24); age{d} FFG age (h) there
    nwin{d}    number of valid windows at the pixel (0..24)
    rns{d}     time-max R_d over windows with no isolated spike at the pixel (rule 5 sensitivity)
    rx00{d}    time-max R_d with windows crossing 00Z using the issuance at the window end (rule 6 sensitivity)
    spikes     pixel count of isolated spikes per hour used; hours_present / hours_needed
    valid{d}   per window (24), packed bits: pixel valid for rain and FFG (amendment 1, spatiotemporal coverage)
    exc{d}     every valid window with R_d >= 1 (columns exc_columns) - the input for time-coherent objects
               (amendment 2); float32, so iy / ix / k are exact integers
FFG on the HRAP grid per issuance (rule 7): data/processed/s88/ffg_hrap/ffg_<YYYYMMDD>.npz (ffg1/3/6, NaN invalid).
6-h QC (rule 3): per day, max over the four synoptic blocks of hourly Q_6 vs stage4/st4_<D>.npz q6 -> qc6.csv.
    python -m scripts.s88.exposure grid                  -> HRAP / FFG nearest-neighbour map (once)
    python -m scripts.s88.exposure days [START END]      -> data/processed/s88/expo/expo_<D>.npz, qc6.csv
"""
import csv
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import eccodes
import numpy as np

from ero import config as C

ST4H = C.ROOT / "data" / "raw" / "stage4_01h"
FFG_RAW = C.ROOT / "data" / "raw" / "ffg"
OUT = C.PROCESSED / "s88"
NN = OUT / "hrap_ffg_nn.npz"
DURS = (1, 3, 6)
SPIKE_MM, SPIKE_FRAC = 75.0, 0.25  # rule 5
MAX_NN_KM = 5.0  # rule 7
NY, NX = 881, 1121


def _read(path, want_geo=False):
    """All messages of a GRIB file: list of (lengthOfTimeRange, values (Ny, Nx) float32 with NaN where masked)."""
    out, geo = [], None
    with open(path, "rb") as fh:
        while (m := eccodes.codes_grib_new_from_file(fh)) is not None:
            try:
                nx, ny = eccodes.codes_get(m, "Nx"), eccodes.codes_get(m, "Ny")
                v = eccodes.codes_get_values(m).astype(np.float32)
                v[v == eccodes.codes_get(m, "missingValue")] = np.nan
                out.append((eccodes.codes_get(m, "lengthOfTimeRange"), v.reshape(ny, nx)))
                if want_geo and geo is None:
                    geo = (eccodes.codes_get_array(m, "latitudes").reshape(ny, nx),
                           eccodes.codes_get_array(m, "longitudes").reshape(ny, nx))
            finally:
                eccodes.codes_release(m)
    return out, geo


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)


def build_grid():
    from scipy.spatial import cKDTree
    h = sorted(ST4H.rglob("ST4.*.01h.grib"))[0]
    _, (hlat, hlon) = _read(h, want_geo=True)
    old = np.load(C.PROCESSED / "stage4" / "hrap_latlon.npz")
    print(f"HRAP from {h.name}: {hlat.shape}; vs stage4/hrap_latlon.npz max |dlat| {np.abs(hlat - old['lat']).max():.2e}, "
          f"|dlon| {np.abs(((hlon - old['lon']) + 180) % 360 - 180).max():.2e}")
    f = sorted(FFG_RAW.glob("5kmffg_*.grb2"))[-1]
    _, (flat, flon) = _read(f, want_geo=True)
    tree = cKDTree(_xyz(flat, flon))
    d, idx = tree.query(_xyz(hlat, hlon))
    km = (2 * np.arcsin(np.clip(d / 2, 0, 1)) * 6371.0).reshape(NY, NX)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NN, idx=idx.reshape(NY, NX).astype(np.int32), km=km.astype(np.float32), lat=hlat.astype(np.float32),
                        lon=hlon.astype(np.float32), ffg_shape=np.array(flat.shape))
    print(f"FFG grid {flat.shape} from {f.name}; HRAP pixels within {MAX_NN_KM} km of an FFG pixel: "
          f"{int((km <= MAX_NN_KM).sum())} of {km.size}; median nn distance (those) {np.median(km[km <= MAX_NN_KM]):.2f} km")


def ffg_hrap(day):
    """Rule 7: FFG_1/3/6 of the 00Z issuance of `day` on the HRAP grid (NaN invalid), cached; None if no issuance."""
    out = OUT / "ffg_hrap" / f"ffg_{day:%Y%m%d}.npz"
    if out.exists():
        z = np.load(out)
        return {d: z[f"ffg{d}"] for d in DURS}
    src = FFG_RAW / f"5kmffg_{day:%Y%m%d}00.grb2"
    if not src.exists():
        return None
    g = np.load(NN)
    ok_nn = g["km"] <= MAX_NN_KM
    msgs = dict(_read(src)[0])
    res = {}
    for d in DURS:
        v = msgs[d].reshape(-1)[g["idx"]]
        res[d] = np.where(ok_nn & np.isfinite(v) & (v > 0), v, np.nan).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{f"ffg{d}": res[d] for d in DURS})
    return res


def hour_path(t):
    return ST4H / f"{t:%Y}" / f"{t:%m}" / f"ST4.{t:%Y%m%d%H}.01h.grib"


def spike_mask(q):
    """Rule 5: valid value >= SPIKE_MM with all 8 neighbours valid and < SPIKE_FRAC of it (edge / invalid -> no)."""
    p = np.pad(q, 1, constant_values=np.nan)
    ok = np.isfinite(q) & (q >= SPIKE_MM)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                nb = p[1 + dy:1 + dy + NY, 1 + dx:1 + dx + NX]
                ok &= np.isfinite(nb) & (nb < SPIKE_FRAC * np.nan_to_num(q))
    return ok


def one_day(day):
    t12 = dt.datetime.combine(day, dt.time(12))
    hours = [t12 + dt.timedelta(hours=h) for h in range(-max(DURS) + 2, 25)]  # hour-ending stamps 08Z D .. 12Z D+1
    H = np.full((len(hours), NY, NX), np.nan, np.float32)
    present = np.zeros(len(hours), bool)
    spk = np.zeros((len(hours), NY, NX), bool)
    for i, t in enumerate(hours):
        p = hour_path(t)
        if p.exists():
            msgs = _read(p)[0]
            v = msgs[0][1]
            v[v < 0] = np.nan  # rule 1 (none seen in the archive)
            H[i], present[i] = v, True
            spk[i] = spike_mask(v)
    valid = np.isfinite(H)
    csum = np.concatenate([np.zeros((1, NY, NX)), np.cumsum(np.nan_to_num(H), 0, dtype=np.float64)])
    cinv = np.concatenate([np.zeros((1, NY, NX), np.int16), np.cumsum(~valid, 0, dtype=np.int16)])
    cspk = np.concatenate([np.zeros((1, NY, NX), np.int16), np.cumsum(spk, 0, dtype=np.int16)])
    ffg = {day + dt.timedelta(days=k): ffg_hrap(day + dt.timedelta(days=k)) for k in (0, 1)}
    res = {"hours_present": int(present.sum()), "hours_needed": len(hours),
           "spikes": np.array([int(s.sum()) for s in spk], np.int32)}
    for d in DURS:
        rmax = np.full((NY, NX), np.nan, np.float32); qmax = rmax.copy(); rns = rmax.copy(); rx = rmax.copy()
        kmax = np.zeros((NY, NX), np.uint8); age = np.zeros((NY, NX), np.uint8); nwin = np.zeros((NY, NX), np.uint8)
        vmask = np.zeros((24, (NY * NX + 7) // 8), np.uint8)  # per window: pixel valid for rain and FFG (packed bits)
        exc = []  # every valid window with R_d >= 1: (iy, ix, k, R, Q, FFG, age, spike, R with end issuance)
        for k in range(1, 25):
            e = hours.index(t12 + dt.timedelta(hours=k)) + 1  # exclusive end index into H
            b = e - d
            start = t12 + dt.timedelta(hours=k - d)  # window [start, end]
            q = (csum[e] - csum[b]).astype(np.float32)
            win_ok = present[b:e].all() & (cinv[e] - cinv[b] == 0)
            iss = start.date()  # latest 00Z issuance at or before the window start
            f = ffg.get(iss)
            if f is None or not present[b:e].all():
                continue
            r = np.where(win_ok & np.isfinite(f[d]), q / f[d], np.nan)
            ok = np.isfinite(r)
            vmask[k - 1] = np.packbits(ok.ravel())
            nwin += ok
            better = ok & ~(rmax >= r)
            rmax[better], qmax[better], kmax[better] = r[better], q[better], k
            age[better] = int((start - dt.datetime.combine(iss, dt.time(0))).total_seconds() // 3600)
            nospk = ok & (cspk[e] - cspk[b] == 0)
            b2 = nospk & ~(rns >= r)
            rns[b2] = r[b2]
            end = start + dt.timedelta(hours=d)
            crosses = dt.datetime.combine(iss + dt.timedelta(days=1), dt.time(0)) < end
            if crosses:
                f2 = ffg.get(end.date())
                r2 = np.where(win_ok & np.isfinite(f2[d]), q / f2[d], np.nan) if f2 is not None else np.full_like(r, np.nan)
            else:
                r2 = r
            b3 = np.isfinite(r2) & ~(rx >= r2)
            rx[b3] = r2[b3]
            iy, ix = np.nonzero(ok & (r >= 1))
            if iy.size:
                a = int((start - dt.datetime.combine(iss, dt.time(0))).total_seconds() // 3600)
                exc.append(np.stack([iy, ix, np.full(iy.size, k), r[iy, ix], q[iy, ix], f[d][iy, ix], np.full(iy.size, a),
                                     (cspk[e] - cspk[b] > 0)[iy, ix], r2[iy, ix]], 1).astype(np.float32))
        res.update({f"rmax{d}": rmax, f"qmax{d}": qmax, f"kmax{d}": kmax, f"age{d}": age, f"nwin{d}": nwin,
                    f"rns{d}": rns, f"rx00{d}": rx, f"valid{d}": vmask,
                    f"exc{d}": np.concatenate(exc) if exc else np.zeros((0, 9), np.float32)})
    res["exc_columns"] = np.array(["iy", "ix", "k", "R", "Q", "FFG", "age", "spike", "R_end_issuance"])
    out = OUT / "expo" / f"expo_{day:%Y%m%d}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **res)
    # rule 3: 6-h QC vs the local fixed-block q6 (blocks ending 18Z, 00Z, 06Z, 12Z)
    qc = {"day": f"{day:%Y-%m-%d}", "hours_present": res["hours_present"]}
    st4 = C.PROCESSED / "stage4" / f"st4_{day:%Y%m%d}.npz"
    ends = [hours.index(t12 + dt.timedelta(hours=h)) + 1 for h in (6, 12, 18, 24)]
    if st4.exists() and all(present[e - 6:e].all() for e in ends):
        z = np.load(st4)
        if int(z["n6"]) == 4:
            blocks = [np.where(cinv[e] - cinv[e - 6] == 0, csum[e] - csum[e - 6], np.nan) for e in ends]
            with np.errstate(all="ignore"):
                import warnings; warnings.filterwarnings("ignore", "All-NaN")
                mine = np.nanmax(np.stack(blocks), 0)
            ref = z["q6"].astype(np.float32)
            both = np.isfinite(mine) & np.isfinite(ref)
            diff = np.abs(mine - ref)[both]
            big = (np.abs(mine - ref) > np.maximum(2.0, 0.10 * np.maximum(mine, ref)))[both]
            qc.update(n_both=int(both.sum()), med_abs=float(np.median(diff)), p99_abs=float(np.percentile(diff, 99)),
                      max_abs=float(diff.max()), frac_big=float(big.mean()), flag=int(big.mean() > 0.05))
    return qc


def days(start=dt.date(2024, 10, 11), end=dt.date(2026, 11, 2), workers=4):
    ds = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]
    for dd in sorted({d for d in ds} | {d + dt.timedelta(days=1) for d in ds}):  # FFG cache first (no write races)
        ffg_hrap(dd)
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for k, qc in enumerate(ex.map(one_day, ds), 1):
            rows.append(qc)
            if k % 50 == 0 or k == len(ds):
                print(f"[{k}/{len(ds)}] {qc['day']} hours {qc['hours_present']}/29 qc {qc.get('frac_big', '-')}", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda x: (x != "day", x))
    with open(OUT / "qc6.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} days -> {OUT / 'expo'}; QC -> {OUT / 'qc6.csv'}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "grid":
        build_grid()
    else:
        a = [dt.date.fromisoformat(x) for x in sys.argv[2:4]]
        days(*a) if a else days()
