"""Section 321b data: REFS chance of rain over FFG with and without the members' rain share, per half-degree box (VALIDATION.md 321b). Streams, keeps only box values.
    python -m scripts.s321b_pull <part> <parts>      -> data/processed/s321/<YYYYMMDDHH>.npz: <lead>_raw, <lead>_rain (0-1, NaN without guidance), <lead>_snow (box mean snow share)"""
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor

import pyproj  # noqa: F401
import numpy as np
import requests

from ero import config as C
from scripts.live_refs import AWS

OUT = C.PROCESSED / "s321"
URL = AWS + "refs.{t:%Y%m%d}/{t:%H}/ensprod/refs.t{t:%H}z.{p}.f{f:02d}.conus.grib2"
TYPES = ("CSNOW", "CRAIN", "CFRZR", "CICEP")
LEADS = {0: {"d1": (12, 36), "o2": (36, 60)}, 12: {"u1": (0, 24), "m2": (24, 48)}}


def get(ses, url, rng=None):
    from scripts.refs_layers import _get
    return _get(ses, url, rng)


def pick(ses, t, p, f):
    """[(name, bytes)] of the wanted messages of one file; None if it is not there."""
    u = URL.format(t=t, p=p, f=f)
    x = get(ses, u + ".idx")
    if x is None:
        return None
    ln, o = [q.split(":") for q in x.decode().strip().splitlines()], []
    for i, q in enumerate(ln):
        w = q[5].split()[0]
        k = q[3] if p == "prob" and q[3] in TYPES and q[5] == f"{f} hour fcst" else "P" if p == "mean" and q[3] == "APCP" and w == f"{f - 3}-{f}" else \
            int(f - int(w.split("-")[0])) if p == "ffri" and q[3] == "PPFFG" and w in (f"{f - 3}-{f}", f"{f - 6}-{f}") else None
        if k is not None:
            b = get(ses, u, f"bytes={q[1]}-{int(ln[i + 1][1]) - 1 if i + 1 < len(ln) else ''}")
            if b is None:
                return None
            o.append((k, b))
    return o


def run(t):
    import eccodes
    from scripts.href_capture import _cells, _reduce
    dst = OUT / f"{t:%Y%m%d%H}.npz"
    if dst.exists():
        return "there"
    ses, box, out = requests.Session(), {}, {}
    ses.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=8))

    def dec(b):
        g = eccodes.codes_new_from_message(b)
        try:
            box.setdefault("c", _cells(g))
            v = eccodes.codes_get_values(g).astype(np.float32)
            return np.where(v > 9e20, np.nan, v)
        finally:
            eccodes.codes_release(g)

    def block(f):                                        # everything one 3-hour block needs
        a = [pick(ses, t, "prob", h) for h in (f - 2, f - 1, f)] + [pick(ses, t, "mean", f), pick(ses, t, "ffri", f)]
        return None if any(x is None for x in a) else a
    for lead, (lo, hi) in LEADS[t.hour].items():
        sh, am, pp, bad = {}, {}, {}, 0
        with ThreadPoolExecutor(3) as ex:
            for f, a in zip(range(lo + 3, hi + 1, 3), ex.map(block, range(lo + 3, hi + 1, 3))):
                if a is None:
                    bad += 1
                    continue
                s = tot = 0
                for h in a[:3]:
                    v = {k: np.nan_to_num(dec(b)) for k, b in h}
                    if len(v) == 4:
                        s, tot = s + v["CSNOW"], tot + sum(v.values())
                sh[f] = np.where(tot >= 15, s / np.maximum(tot, 1), 0) if np.ndim(tot) else None
                am[f] = np.nan_to_num(dec(a[3][0][1])) if a[3] else None
                pp[f] = {n: dec(b) for n, b in a[4]}
        if bad or any(x is None for x in (*sh.values(), *am.values())):
            return f"{lead}: incomplete"
        cells, raw, rain = box["c"], [], []
        for f, w in pp.items():
            for n, p in w.items():
                if n == 6 and f - 3 not in sh:
                    continue
                q = sh[f] if n == 3 else (sh[f] * am[f] + sh[f - 3] * am[f - 3]) / np.maximum(am[f] + am[f - 3], .01)
                p = np.where(np.isfinite(p) & (p > -5), np.clip(p, 0, 100) / 100, np.nan)
                raw.append(_reduce(p, *cells)[1])
                rain.append(_reduce(p * (1 - np.clip(q, 0, 1)), *cells)[1])
        day = sum(am.values())
        with np.errstate(all="ignore"):
            out[f"{lead}_raw"], out[f"{lead}_rain"] = np.nanmax(raw, 0).astype(np.float32), np.nanmax(rain, 0).astype(np.float32)
            out[f"{lead}_snow"] = _reduce(sum(sh[f] * am[f] for f in sh) / np.maximum(day, .01), *cells)[0]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(dst, **out)
    return "ok"


if __name__ == "__main__":
    k, n = int(sys.argv[1]), int(sys.argv[2])
    a, b = (dt.datetime.strptime(x, "%Y%m%d") for x in (sys.argv[3:5] or ("20261013", "20261230")))
    T = [a + dt.timedelta(hours=12 * i) for i in range((b - a).days * 2 + 1)]
    for t in T[k::n]:
        try:
            print(t, run(t), flush=True)
        except Exception as e:
            print(t, "failed", repr(e)[:200], flush=True)
