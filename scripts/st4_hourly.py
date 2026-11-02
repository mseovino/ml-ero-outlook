"""Hourly Stage IV archive for VALIDATION.md section 88 (consequence axis): download ST4.<YYYYMMDDHH>.01h.grib from IEM
for 2024-10-11 through 2026-11-02 (hour-ending 2024-10-11 01Z ... 2026-11-03 00Z) plus 6 hours of padding before,
and keep a manifest of every EXPECTED timestamp (status, bytes, sha256, retrieval time). Files are stored as
downloaded, never altered; a re-run fetches only what is missing or failed and rewrites the manifest.
    python -m scripts.st4_hourly download      -> data/raw/stage4_01h/YYYY/MM/ST4.*.01h.grib, manifest.csv
    python -m scripts.st4_hourly grib          -> data/raw/stage4_01h/grib_meta.csv (metadata of every file)
"""
import csv
import datetime as dt
import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from ero import config as C

BASE = "http://mesonet.agron.iastate.edu/archive/data"
OUT = C.ROOT / "data" / "raw" / "stage4_01h"
MANIFEST = OUT / "manifest.csv"
FIRST_DAY, LAST_DAY, PAD = dt.date(2024, 10, 11), dt.date(2026, 11, 2), 6


def expected():
    """Hour-ending valid times: PAD padding hours, then every hour of FIRST_DAY .. LAST_DAY (00Z-24Z days)."""
    t0 = dt.datetime.combine(FIRST_DAY, dt.time(1))
    t1 = dt.datetime.combine(LAST_DAY + dt.timedelta(days=1), dt.time(0))
    n = int((t1 - t0).total_seconds() // 3600) + 1
    return [(t0 + dt.timedelta(hours=k), k < 0) for k in range(-PAD, n)]


def path(t):
    return OUT / f"{t:%Y}" / f"{t:%m}" / f"ST4.{t:%Y%m%d%H}.01h.grib"


def url(t):
    return f"{BASE}/{t:%Y/%m/%d}/stage4/ST4.{t:%Y%m%d%H}.01h.grib"


def fetch(t, session):
    p = path(t)
    if p.exists() and p.stat().st_size > 0:
        return "ok (cached)", None
    for attempt in range(4):
        try:
            r = session.get(url(t), timeout=60)
            if r.status_code == 404:
                return "missing (404)", None
            r.raise_for_status()
            if not r.content.startswith(b"GRIB"):
                return f"error: not GRIB ({len(r.content)} B)", None
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".partial")
            tmp.write_bytes(r.content)
            tmp.replace(p)
            return "ok", dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        except Exception as e:  # noqa: BLE001 - recorded in the manifest
            err = f"error: {str(e)[:100]}"
            time.sleep(2 * (attempt + 1))
    return err, None


def download(workers=4):
    old = {}
    if MANIFEST.exists():
        with open(MANIFEST, newline="") as f:
            old = {r["valid_end_utc"]: r for r in csv.DictReader(f)}
    times = expected()
    print(f"expected {len(times)} hourly files ({sum(p for _, p in times)} padding) -> {OUT}", flush=True)
    rows, t_start = [], time.time()
    with ThreadPoolExecutor(workers) as ex:
        sessions = {}

        def job(item):
            import threading
            s = sessions.setdefault(threading.get_ident(), requests.Session())
            return item, fetch(item[0], s)
        for k, ((t, pad), (status, when)) in enumerate(ex.map(job, times), 1):
            p, key = path(t), f"{t:%Y-%m-%dT%H}Z"
            prev = old.get(key, {})
            if status.startswith("ok"):
                b = p.read_bytes()
                rows.append(dict(valid_end_utc=key, padding=int(pad), status="ok", bytes=len(b),
                                 sha256=hashlib.sha256(b).hexdigest(),
                                 retrieved_utc=when or prev.get("retrieved_utc") or "before manifest", file=str(p.relative_to(C.ROOT))))
            else:
                rows.append(dict(valid_end_utc=key, padding=int(pad), status=status, bytes="", sha256="",
                                 retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), file=""))
            if k % 500 == 0:
                print(f"[{k}/{len(times)}] {key} ({time.time() - t_start:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["status"] != "ok"]
    print(f"manifest {MANIFEST}: {len(rows)} expected, {len(rows) - len(bad)} ok, {len(bad)} not ok "
          f"({sum(int(r['bytes'] or 0) for r in rows) / 1e9:.2f} GB)", flush=True)
    for r in bad[:40]:
        print(f"  {r['valid_end_utc']}: {r['status']}", flush=True)


def grib():
    """Every downloaded file's GRIB metadata (no data values read beyond counts)."""
    import eccodes
    import numpy as np
    keys = ["dataDate", "dataTime", "stepType", "startStep", "endStep", "stepUnits", "lengthOfTimeRange",
            "indicatorOfUnitForTimeRange", "shortName", "name", "units", "gridType", "Nx", "Ny", "bitmapPresent",
            "missingValue", "numberOfMissing", "numberOfValues", "packingType", "centre", "subCentre",
            "generatingProcessIdentifier", "discipline", "parameterCategory", "parameterNumber", "typeOfStatisticalProcessing"]
    with open(MANIFEST, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    out = []
    for k, r in enumerate(rows, 1):
        with open(C.ROOT / r["file"], "rb") as fh:
            n = 0
            while (m := eccodes.codes_grib_new_from_file(fh)) is not None:
                n += 1
                d = {"valid_end_utc": r["valid_end_utc"], "msg": n}
                for key in keys:
                    try:
                        d[key] = eccodes.codes_get(m, key) if eccodes.codes_is_defined(m, key) else ""
                    except Exception:  # noqa: BLE001
                        d[key] = "?"
                v = eccodes.codes_get_values(m)
                mv = eccodes.codes_get(m, "missingValue")
                ok = v[v != mv]
                d["n_eq_missingValue"], d["min_valid"], d["max_valid"] = int((v == mv).sum()), float(ok.min()) if ok.size else "", float(ok.max()) if ok.size else ""
                d["n_negative"] = int((ok < 0).sum())
                out.append(d)
                eccodes.codes_release(m)
        if k % 2000 == 0:
            print(f"[{k}/{len(rows)}]", flush=True)
    with open(OUT / "grib_meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"grib metadata of {len(rows)} files ({len(out)} messages) -> {OUT / 'grib_meta.csv'}", flush=True)


if __name__ == "__main__":
    {"download": download, "grib": grib}[sys.argv[1]]()
