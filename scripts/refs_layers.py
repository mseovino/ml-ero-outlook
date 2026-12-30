"""REFS probability layers of the interactive map, every REFS run as soon as it is posted (forecaster 2026-12-23). Display only: nothing here
feeds the outlook. Runs in its own workflow (.github/workflows/refs.yml), so a slow or missing REFS can never delay or change a forecast run.
One file per 12Z-12Z valid day and REFS cycle, for every cycle that covers the whole day (up to seven, 36 h before it starts to its start),
plus the 18Z and 00Z cycles during the day ("rest of the day"):
  ffg_<h>        chance that rain tops flash flood guidance in any <h>-hour window (1, 3, 6; "any" = the highest of the three)
  rain_<h>_<in>  chance of <in> inches or more in any <h>-hour window (1, 3, 6, 12) or over the 24 hours
  ari_<h>_<yr>   chance that rain tops the <yr>-year amount (2 to 100) in any 6-hour window or over the 24 hours
  mean           plain ensemble-mean rain, the 6-hour totals added up (inches); what most other viewers show (forecaster 2026-12-26)
  qpf            local probability-matched mean rain, the 6-hour totals added up (inches); peaks run above the plain mean
  snow           share of the precipitation that falls as snow, for the overlay (forecaster 2026-12-30): members with snow among the members with any
                 precipitation, hour by hour, weighted by the hour's mean amount; shaded from half and from 90%. It changes no other layer: the
                 flash flood guidance chances count snow as rain. Left out when its fields are missing.
The chances are REFS's own neighborhood probabilities, averaged to a 0.1-degree grid (contours) and sampled every 0.2 degrees (readout). The
window with the highest chance counts at each point. For the time slider, refsw_<day>_<cycle>_<h>.json holds every single <h>-hour window (1, 3,
6 or 12; the page loads them on demand; kept WIN days). -10 means NO DATA there (often a gap in the flash flood guidance), not zero.
Source: s3://noaa-rrfs-ops-pds. Hours are posted as they finish, so each valid day is built as soon as its own last hour is there: Day 1 about 2.1
to 2.9 h after the cycle, Day 2 about 40 minutes later (posting times of 2026-12-02 to 12-23), well before hour 60 (3.2-3.7 h).
    python -m scripts.refs_layers build <outdir> [<YYYYMMDDHH> ...]     build the files of these cycles (default: newest posted)
    python -m scripts.refs_layers publish <git url> [branch]            build what the published site lacks, add it, drop old days
    python -m scripts.refs_layers watch <git url> [branch]              the same, then wait for the rest of the newest cycle
    python -m scripts.refs_layers redo <git url> [branch]               build every file on the site again (push to refs-now/redo)"""
import base64
import datetime as dt
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pyproj  # noqa: F401  (before eccodes on Linux; see ero/__init__.py)
import numpy as np
import requests

AWS = "https://noaa-rrfs-ops-pds.s3.amazonaws.com/refs.{t:%Y%m%d}/{t:%H}/ensprod/refs.t{t:%H}z.{p}.f{f:02d}.conus.grib2"
LAST = 60                                            # last REFS forecast hour
RAINS = {"mean": "mean", "lpmm": "qpf"}                 # rain amounts: product of the source file -> layer
MIN_REST = 12                                        # hours left in the day for a "rest of the day" file
IN = {12.7: "0.5", 25.4: "1", 50.8: "2", 76.2: "3", 127.0: "5", 203.2: "8"}
RAIN = {1: (12.7, 25.4, 50.8, 76.2), 3: (12.7, 25.4, 50.8, 76.2, 127.0), 6: (12.7, 25.4, 50.8, 76.2, 127.0),   # everything the prob file has
        12: tuple(IN), 24: tuple(IN)}
YEARS = (2, 5, 10, 25, 50, 100)
TYPES = ("CSNOW", "CRAIN", "CFRZR", "CICEP")           # member odds of each precipitation type at the hour (prob files)
SNOW, WET = (.5, .9, 1.01), .02                       # overlay levels; inches of mean precipitation a window needs
PROB = (.05, .10, .20, .30, .50, .70, .90, 1.01)
QPF = (.1, .25, .5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 1e9)     # as RQ in map_page.html
LAT0, LON0, FD, NY, NX = 50.0, -125.0, 0.1, 261, 591  # drawing grid, north to south; the readout grid is every 2nd point
KEEP_ALL, KEEP, WIN = 3, 7, 2                         # valid days with every cycle kept / with 00Z and 12Z kept / with the single windows kept
FILE = re.compile(r"refs(w?)_(\d{8})_(\d{10})(?:_\d+)?\.json")
_IX, _US = {}, []


def _get(ses, url, rng=None):
    for k in range(4):
        try:
            r = ses.get(url, headers={"Range": rng} if rng else None, timeout=60)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(1 + 2 * k)
    return None


def _records(ses, t, p, f, lo, hi):
    """[((key, last hour of the window), bytes)] of the messages wanted from one file; None if the file cannot be read."""
    url = AWS.format(t=t, p=p, f=f)
    x = _get(ses, url + ".idx")
    if x is None:
        return None
    ln, out = [q.split(":") for q in x.decode().strip().splitlines()], []
    for i, q in enumerate(ln):
        w, u = (q[5].split() + ["", ""])[:2]
        if p == "prob" and q[3] in TYPES and q[5] == f"{f} hour fcst":
            out.append(((q[3], f), int(q[1]), int(ln[i + 1][1]) - 1 if i + 1 < len(ln) else None))
            continue
        if q[3] not in ("APCP", "PPFFG") or "-" not in w:
            continue
        a, z = (int(v) * (24 if u == "day" else 1) for v in w.split("-"))
        n, th = z - a, float(q[6].split(">")[1]) if ">" in q[6] else None
        if a < lo or z > hi:
            continue
        if p == "ffri":
            key = f"ffg_{n}" if q[3] == "PPFFG" and n in (1, 3, 6) else f"ari_{n}_{int(th)}" if q[3] == "APCP" and n in (6, 24) and th in YEARS else None
        elif p == "prob":
            key = f"rain_{n}_{IN[th]}" if n in RAIN and th in RAIN[n] else None
        else:
            key = RAINS[p] if q[3] == "APCP" and n == 6 and (hi - z) % 6 == 0 else "hour" if p == "mean" and q[3] == "APCP" and n == 1 else None
        if key:
            out.append(((key, z), int(q[1]), int(ln[i + 1][1]) - 1 if i + 1 < len(ln) else None))
    parts, k = [], 0
    while k < len(out):                               # neighbors in the file in one request
        j = k
        while j + 1 < len(out) and out[j][2] is not None and out[j + 1][1] == out[j][2] + 1:
            j += 1
        a, z = out[k][1], out[j][2]
        b = _get(ses, url, f"bytes={a}-{'' if z is None else z}")
        if b is None:
            return None
        parts += [(key, b[s - a:None if e is None else e - a + 1]) for key, s, e in out[k:j + 1]]
        k = j + 1
    return parts


def _bin(g):
    """Drawing-grid cell of every native point."""
    import eccodes
    k = (eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj"))
    if k not in _IX:
        la, lo = eccodes.codes_get_array(g, "latitudes"), eccodes.codes_get_array(g, "longitudes")
        iy, ix = np.rint((LAT0 - la) / FD).astype(int), np.rint((np.where(lo > 180, lo - 360, lo) - LON0) / FD).astype(int)
        ok = (iy >= 0) & (iy < NY) & (ix >= 0) & (ix < NX)
        _IX[k] = np.flatnonzero(ok), (iy * NX + ix)[ok]
    return _IX[k]


def _decode(b):
    """Drawing-grid mean of one message; NaN where fewer than half the points have data (missing or below -5)."""
    import eccodes
    g = eccodes.codes_new_from_message(b)
    try:
        at, c = _bin(g)
        v = eccodes.codes_get_values(g)[at]
    finally:
        eccodes.codes_release(g)
    good = np.isfinite(v) & (v < 9e20) & (v > -5)
    n, m, s = np.bincount(c, minlength=NY * NX), np.bincount(c[good], minlength=NY * NX), np.bincount(c[good], v[good], NY * NX)
    with np.errstate(all="ignore"):
        return np.where((m > 0) & (2 * m >= n), np.maximum(s / m, 0), np.nan).reshape(NY, NX).astype(np.float32)


def fields(t, valid):
    """({key: grid (chance 0-1, qpf in inches)}, {key: hours after 12Z at which the window with the highest chance ends}, {key: {end hour: grid}}
    of the single windows, {key: {hour: grid}} of the precipitation types and the hourly mean amount) of REFS cycle t for the 12Z-12Z day `valid`, or None when it is not fully posted."""
    h0 = int((dt.datetime.combine(valid, dt.time(12)) - t).total_seconds() // 3600)
    lo, hi = max(h0, 0), h0 + 24
    ses = requests.Session()
    ses.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=8))
    must = [("ffri", f) for f in range(lo + 1, hi + 1)] + [("prob", f) for f in range(lo + 1, hi + 1)] + [(p, f) for p in RAINS for f in range(hi, lo, -6)]
    jobs = must + [("mean", f) for f in range(lo + 1, hi + 1) if ("mean", f) not in must]      # the last ones only weight the snow overlay
    X, W, Z, T, bad = {}, {}, {}, {}, 0
    with ThreadPoolExecutor(8) as ex:
        for k, rec in enumerate(ex.map(lambda j: _records(ses, t, j[0], j[1], lo, hi), jobs)):
            if rec is None:
                bad += k < len(must)
                continue
            for (key, z), b in rec:                       # decoded here, one at a time: eccodes is not used from several threads
                v = _decode(b)
                if key in TYPES or key == "hour":
                    T.setdefault(key, {})[z - h0] = v
                    continue
                if key in RAINS.values():
                    Z.setdefault(key, {})[z - h0] = v / 25.4
                    continue
                if key.split("_")[1] != "24":
                    Z.setdefault(key, {})[z - h0] = v / 100
                if key not in X:
                    X[key], W[key] = np.full_like(v, np.nan), np.zeros(v.shape, np.uint8)
                up = np.isfinite(v) & ~(v / 100 <= X[key])
                X[key][up], W[key][up] = v[up] / 100, z - h0
    if bad or not X:
        return None
    for k in RAINS.values():
        X[k] = np.sum(list(Z[k].values()), 0)
    X["ffg_any"] = np.fmax(np.fmax(X["ffg_1"], X["ffg_3"]), X["ffg_6"])
    return X, {k: w for k, w in W.items() if k.split("_")[1] != "24"}, Z, T


def snow(T, hours):
    """Share of the precipitation of these hours that falls as snow (0-1), NaN where it is nearly dry; None when an hour's fields are missing."""
    if any(h not in T.get(k, {}) for k in (*TYPES, "hour") for h in hours):
        return None
    num, den = 0.0, 0.0
    for h in hours:
        a = np.sum([np.nan_to_num(T[k][h]) for k in TYPES], 0)
        w = np.where(a >= 5, np.nan_to_num(T["hour"][h]) / 25.4, 0)          # hours with almost no member wet do not count
        num, den = num + w * np.nan_to_num(T["CSNOW"][h]) / np.maximum(a, 5), den + w
    with np.errstate(all="ignore"):
        return np.where(den >= WET, num / den, np.nan).astype(np.float32)


def _snow_layer(a, near):
    a = _smooth(a)
    return [[i, _delta(g)] for i, g in _bands(a, SNOW)], _code(_bytes(a, False, near))


def _us():
    if not _US:
        from shapely import prepare
        from shapely.geometry import shape
        _US.append(shape(json.loads(Path(__file__).with_name("map_assets").joinpath("base.json").read_text(encoding="utf-8"))["us"]).buffer(0))
        prepare(_US[0])
    return _US[0]


def _bands(a, levels):
    """[[band, GeoJSON geometry]] of the filled contours over the lower 48; no-data areas stay empty."""
    import matplotlib
    matplotlib.use("Agg")
    import contourpy
    from shapely import set_precision
    from shapely.geometry import Polygon, mapping
    from shapely.ops import unary_union
    cg = contourpy.contour_generator(LON0 + FD * np.arange(NX), LAT0 - FD * np.arange(NY), np.ma.masked_invalid(a), fill_type="OuterOffset")
    out = []
    for i in range(len(levels) - 1):
        ps = []
        for pts, off in zip(*cg.filled(levels[i], levels[i + 1])):
            r = [pts[off[k]:off[k + 1]] for k in range(len(off) - 1)]
            p = Polygon(r[0], [h for h in r[1:] if len(h) > 3])
            if p.area > .004:
                ps.append(p.buffer(0))
        if ps:
            g = set_precision(unary_union(ps).simplify(.02).buffer(0).intersection(_us()), .01)
            g = unary_union([p for p in getattr(g, "geoms", [g]) if p.geom_type in ("Polygon", "MultiPolygon")])
            if not g.is_empty:
                m = mapping(g)
                out.append([i, {"type": m["type"], "coordinates": json.loads(json.dumps(m["coordinates"]), parse_float=lambda s: round(float(s), 2))}])
    return out


def _gap_shape(m):
    """Outline of the no-data area over the lower 48."""
    b = _bands(np.where(m, 1.0, 0.0), (.5, 1.5))
    return _delta(b[0][1]) if b else None


def _smooth(a):
    from scipy import ndimage as ndi
    m = np.isfinite(a)
    with np.errstate(all="ignore"):
        return np.where(m, ndi.gaussian_filter(np.where(m, a, 0.0), .8) / ndi.gaussian_filter(m.astype(float), .8), np.nan)


def _code(a):
    """base64 of a byte grid with its runs of 0 and 255 shortened: each such run is the value and then its length (1-255)."""
    a = a.ravel()
    at = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
    out = bytearray()
    for i, j in zip(at, np.r_[at[1:], a.size]):
        v, n = int(a[i]), int(j - i)
        if v not in (0, 255):
            out += bytes([v]) * n
            continue
        while n:
            out += bytes([v, min(n, 255)])
            n -= min(n, 255)
    return base64.b64encode(bytes(out)).decode()


def _delta(g):
    """Coordinates of a (Multi)Polygon in hundredths of a degree, each ring one flat list: the first point, then the steps (about a third the size)."""
    ps = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    return [[np.diff(np.rint(np.asarray(r) * 100).astype(int), axis=0, prepend=0).ravel().tolist() for r in p] for p in ps]


def _bytes(a, q, near):
    """Readout grid: percent (or 0.05 inch), 255 = no data; it stops 0.4 degrees offshore."""
    v = a[::2, ::2]
    return np.where(np.isfinite(v) & near, np.clip(np.rint(np.nan_to_num(v) / (.05 if q else .01)), 0, 254), 255).astype(np.uint8)


def _near():
    from scipy import ndimage as ndi
    return ndi.binary_dilation(_land(), iterations=4)[::2, ::2]


def pack_windows(Z, t, valid, T=None):
    """{hours: file} with every single window: f[key] = [[end hour after 12Z, [[band, rings]...], readout grid], ...]."""
    near, out = _near(), {}
    for k, ws in Z.items():
        q = k in RAINS.values()
        for z in sorted(ws):
            a = _smooth(np.asarray(ws[z], float))
            out.setdefault("6" if q else k.split("_")[1], {}).setdefault(k, []).append([z, [[i, _delta(g)] for i, g in _bands(a, QPF if q else PROB)], _code(_bytes(a, q, near))])
    sn = {h: [[z, *_snow_layer(a, near)] for z in sorted({x[0] for ws in f.values() for x in ws}) if (a := snow(T or {}, range(z - int(h) + 1, z + 1))) is not None] for h, f in out.items()}
    return {h: {"valid": f"{valid:%Y-%m-%d}", "cycle": f"{t:%Y%m%d%H}", "grid": [LAT0, LON0, 2 * FD, (NY + 1) // 2, (NX + 1) // 2], "f": f, "snow": sn[h]} for h, f in out.items()}


def pack(X, W, Z, t, valid, T=None):
    """The site's file for one cycle and day."""
    h0 = int((dt.datetime.combine(valid, dt.time(12)) - t).total_seconds() // 3600)
    land, near = _land(), _near()
    f, gap, nd, seen = {}, {}, [], {}
    for k, a in X.items():
        q = k in RAINS.values()
        a = _smooth(np.asarray(a, float))
        n = float((~np.isfinite(a))[land].mean())
        shape = None
        if n > .005:
            gap[k] = round(n, 2)
            m = ~np.isfinite(a)
            if m.tobytes() not in seen:
                seen[m.tobytes()] = len(nd)
                nd.append(_gap_shape(m))
            shape = seen[m.tobytes()]
        e = _bytes(a, q, near)
        f[k] = {"b": [[i, _delta(g)] for i, g in _bands(a, QPF if q else PROB)], "g": _code(e)}
        f[k]["mx"] = round(float(np.nanmax(np.where(land, a, np.nan))) * (1 if q else 100), 1) if n < 1 else None
        if shape is not None:
            f[k]["nd"] = shape
        if k in W:                                     # only where there is a chance worth timing
            f[k]["w"] = _code(np.where((e >= 5) & (e < 255), W[k][::2, ::2], 0).astype(np.uint8))
    a = snow(T or {}, range(max(h0, 0) - h0 + 1, 25))
    sn = {} if a is None else {"snow": dict(zip("bg", _snow_layer(a, near)))}
    return {**sn, "valid": f"{valid:%Y-%m-%d}", "cycle": f"{t:%Y%m%d%H}", "from": max(h0, 0) - h0, "grid": [LAT0, LON0, 2 * FD, (NY + 1) // 2, (NX + 1) // 2],
            "gap": gap, "nd": nd, "win": {k: sorted(v) for k, v in Z.items()}, "f": f}


def _land():
    import shapely
    if "land" not in _IX:
        x, y = np.meshgrid(LON0 + FD * np.arange(NX), LAT0 - FD * np.arange(NY))
        _IX["land"] = shapely.contains_xy(_us(), x, y)
    return _IX["land"]


def days_of(t):
    """The valid days a cycle can show: whole days, and the day in progress while at least MIN_REST hours of it are left."""
    out = []
    for k in range(-1, 3):
        v = t.date() + dt.timedelta(days=k)
        h0 = (dt.datetime.combine(v, dt.time(12)) - t).total_seconds() / 3600
        if h0 + 24 <= LAST and h0 + 24 >= MIN_REST:
            out.append(v)
    return out


def name(t, v):
    return f"refs_{v:%Y%m%d}_{t:%Y%m%d%H}.json"


def names(t, v):
    return [f"refsw_{v:%Y%m%d}_{t:%Y%m%d%H}_{h}.json" for h in (1, 3, 6, 12)]


def posted(t, v):
    """Is the last hour that valid day v needs there? (A missing earlier hour shows up in fields().)"""
    f = int((dt.datetime.combine(v, dt.time(12)) - t).total_seconds() // 3600) + 24
    try:
        return all(requests.head(AWS.format(t=t, p=p, f=f), timeout=30).status_code == 200 for p in (*RAINS, "ffri", "prob"))
    except requests.RequestException:
        return False


def kept(n, today):
    """Is a published file still wanted?"""
    w, v, c = FILE.fullmatch(n).groups()
    v, c = dt.datetime.strptime(v, "%Y%m%d").date(), dt.datetime.strptime(c, "%Y%m%d%H")
    age = (today - v).days
    if w:
        return age < WIN
    whole = c <= dt.datetime.combine(v, dt.time(12))
    return age < KEEP_ALL or (age < KEEP and whole and c.hour in (0, 12))


def wanted(have, now=None, back=36):
    """[(cycle, day)] not yet in `have`, newest cycle first, for the cycles of the last `back` hours."""
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    t = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
    out = []
    for k in range(back // 6 + 1):
        c = t - dt.timedelta(hours=6 * k)
        todo = [v for v in days_of(c) if name(c, v) not in have and kept(name(c, v), now.date())]
        out += [(c, v) for v in todo if posted(c, v)]
    return out


def index(files):
    """refs.json: days {valid day: [cycles, newest first]}, and the same for the single windows."""
    o = {"": {}, "w": {}}
    for n in sorted(files, reverse=True):
        w, v, c = FILE.fullmatch(n).groups()
        x = o[w].setdefault(f"{v[:4]}-{v[4:6]}-{v[6:]}", [])
        if c not in x:
            x.append(c)
    return json.dumps({"built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ"), "days": o[""], "windows": o["w"]}, separators=(",", ":"))


def _one(job, out, stop):
    """Write the files of one (cycle, day); returns their names."""
    c, v = job
    if time.time() > stop:
        print(f"{name(c, v)}: time is up, follows in the next run", flush=True)
        return []
    t1 = time.monotonic()
    try:
        r = fields(c, v)
        if r is None:
            print(f"{name(c, v)}: not fully posted", flush=True)
            return []
        X, W, Z, T = r
        fs = {name(c, v): pack(X, W, Z, c, v, T)}
        if kept(names(c, v)[0], dt.datetime.now(dt.timezone.utc).date()):
            fs |= {f"refsw_{v:%Y%m%d}_{c:%Y%m%d%H}_{h}.json": d for h, d in pack_windows(Z, c, v, T).items()}
        size = 0
        for n, d in fs.items():
            size += (Path(out) / n).write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        print(f"{name(c, v)}: {len(X)} layers{'' if 'snow' in fs[name(c, v)] else ' (no snow overlay)'}, {len(fs)} files, {size / 1e6:.1f} MB, max P(FFG) {np.nanmax(X['ffg_any']):.0%}, {time.monotonic() - t1:.0f} s", flush=True)
        return list(fs)
    except Exception as e:
        print(f"{name(c, v)}: failed, {str(e)[:200]}", flush=True)
        return []


def build(jobs, out, budget=1500.0):
    """Write the files of the (cycle, day) pairs, three pairs at a time; returns the names written. Starts no new pair after `budget` seconds."""
    stop = time.time() + budget
    if len(jobs) < 2:
        return [n for j in jobs for n in _one(j, out, stop)]
    import multiprocessing as mp
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as ex:
        return [n for x in ex.map(_one, jobs, [out] * len(jobs), [stop] * len(jobs)) for n in x]


def _site(url, branch, d):
    """Git access to the published site from the empty folder d, without downloading it: (git, fetch); fetch() = (newest commit, REFS files on it)."""
    def git(*a, cwd, text=None):
        r = subprocess.run(["git", *a], cwd=cwd, input=None if text is None else text.encode(), capture_output=True)   # bytes: Windows would add \r
        if r.returncode:
            raise RuntimeError(f"git {a[0]}: {r.stderr.decode(errors='replace').strip().replace(url, '<site>')[:300]}")
        return r.stdout.decode().strip()

    def fetch():
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", branch, cwd=d)
        head = git("rev-parse", "FETCH_HEAD", cwd=d)
        ls = git("ls-tree", "--name-only", head, "map/", cwd=d).split()
        return head, {x[4:] for x in ls if FILE.fullmatch(x[4:])}
    git("init", "-q", cwd=d)
    git("remote", "add", "origin", url, cwd=d)
    git("config", "user.name", "ml-ero bot", cwd=d)
    git("config", "user.email", "actions@users.noreply.github.com", cwd=d)
    return git, fetch


def watch(url, branch="gh-pages", minutes=110):
    """Publish what is there, then stay for the rest of the newest cycle (posted 1.9 to 5 hours after its time) and publish each valid day the
    moment its last hour is up."""
    stop = time.time() + 60 * minutes
    publish(url, branch)
    with tempfile.TemporaryDirectory() as d:
        have = _site(url, branch, d)[1]()[1]
    while time.time() < stop:
        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        c = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
        left = [(c, v) for v in days_of(c) if name(c, v) not in have]
        if not left or not dt.timedelta(hours=1.9) <= now - c <= dt.timedelta(hours=5):
            break
        ready = [j for j in left if posted(*j)]
        if ready:
            have |= set(publish(url, branch, ready))
        time.sleep(20)
    print("REFS layers: done watching")


def redo(url, branch="gh-pages"):
    """Build every REFS file on the site again (after a change of the contour levels or the file format)."""
    with tempfile.TemporaryDirectory() as d:
        have = _site(url, branch, d)[1]()[1]
    js = sorted({(FILE.fullmatch(n)[3], FILE.fullmatch(n)[2]) for n in have if not FILE.fullmatch(n)[1]}, reverse=True)
    publish(url, branch, [(dt.datetime.strptime(c, "%Y%m%d%H"), dt.datetime.strptime(v, "%Y%m%d").date()) for c, v in js], again=True)


def publish(url, branch="gh-pages", jobs=None, again=False):
    """Add the missing files to the published site. Works on the newest commit without downloading the site, and starts over when another job
    published in between (a full site build carries these files along, see nightly.yml)."""
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as new:
        git, fetch = _site(url, branch, d)
        head, have = fetch()
        done = build(wanted(have) if jobs is None else [j for j in jobs if again or name(*j) not in have], new)
        if not done:
            print("REFS layers: nothing new")
            return []
        today, sha = dt.datetime.now(dt.timezone.utc).date(), {n: git("hash-object", "-w", str(Path(new) / n), cwd=d) for n in done}
        for k in range(6):
            head, have = fetch()
            keep = {n for n in have | set(done) if kept(n, today)}
            idx = Path(new) / "refs.json"
            idx.write_text(index(keep), encoding="utf-8")
            blob = git("hash-object", "-w", str(idx), cwd=d)
            git("read-tree", head, cwd=d)
            lines = [f"100644 {sha[n]}\tmap/{n}" for n in done if n in keep] + [f"100644 {blob}\tmap/refs.json"] + [f"0 {'0' * 40}\tmap/{n}" for n in have - keep]
            git("update-index", "--add", "--index-info", cwd=d, text="\n".join(lines) + "\n")
            tree = git("write-tree", "--missing-ok", cwd=d)
            c = git("commit-tree", tree, "-p", head, "-m", f"REFS layers {FILE.fullmatch(done[0])[3]}", cwd=d)
            r = subprocess.run(["git", "push", "-q", f"--force-with-lease=refs/heads/{branch}:{head}", "origin", f"{c}:refs/heads/{branch}"], cwd=d, capture_output=True, text=True)
            if r.returncode:
                print("push refused:", r.stderr.strip().replace(url, "<site>")[:400], flush=True)
            else:
                time.sleep(75 if k < 5 and url.startswith("https") else 0)   # a site build that started before this push may have replaced it
                if set(done) & keep <= fetch()[1]:
                    print(f"REFS layers: {len(done)} files published, {len(keep)} on the site")
                    return done
            print("trying again on the newest version of the site", flush=True)
            time.sleep(5 + 10 * k)
        raise SystemExit("REFS layers: could not publish")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        cs = [dt.datetime.strptime(x, "%Y%m%d%H") for x in sys.argv[3:]]
        Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
        build([(c, v) for c in cs for v in days_of(c)] if cs else wanted({p.name for p in Path(sys.argv[2]).glob("refs_*.json")}), sys.argv[2])
        (Path(sys.argv[2]) / "refs.json").write_text(index(p.name for p in Path(sys.argv[2]).glob("refs*_*.json")), encoding="utf-8")
    elif sys.argv[1] == "publish":
        publish(sys.argv[2], *sys.argv[3:4])
    elif sys.argv[1] == "watch":
        watch(sys.argv[2], *sys.argv[3:4])
    elif sys.argv[1] == "redo":
        redo(sys.argv[2], *sys.argv[3:4])
    else:
        raise SystemExit(__doc__)
