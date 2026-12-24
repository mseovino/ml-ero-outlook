"""Section 251g: do river levels before the storm tell the real Oregon / Washington Slights apart? (VALIDATION.md 251g). Research only.
    python -m scripts.s251g_river pull            USGS daily mean flow OR / WA / CA 2007-2026 -> data/processed/s251g/flow_<state>_<year>.npz
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s251g_river test 1    one lead -> output/s251g_1.txt"""
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ero import config as C

D = C.PROCESSED / "s251g"
UA = {"User-Agent": "ero-briefing-client", "Accept-Encoding": "gzip"}
ST = ("or", "wa", "ca")


def get(url, tries=4):
    import time

    import requests
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=240)
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                return ""
        except requests.RequestException:
            pass
        time.sleep(5 * 2 ** k)
    return None


def sites(st):
    p = D / f"sites_{st}.npz"
    if not p.exists():
        t = get(f"https://waterservices.usgs.gov/nwis/site/?format=rdb&stateCd={st}&siteType=ST&hasDataTypeCd=dv&parameterCd=00060&siteOutput=expanded&siteStatus=all")
        L = [l.split("\t") for l in t.splitlines() if l and not l.startswith("#")]
        h, r = L[0], [x for x in L[2:] if len(x) == len(L[0])]
        c = {n: h.index(n) for n in ("site_no", "dec_lat_va", "dec_long_va", "drain_area_va")}
        r = [x for x in r if all(x[c[n]].strip() for n in c)]
        r = [x for x in r if 10 <= float(x[c["drain_area_va"]]) <= 2000]
        np.savez(p, site=np.array([x[c["site_no"]] for x in r]), lat=np.array([float(x[c["dec_lat_va"]]) for x in r]), lon=np.array([float(x[c["dec_long_va"]]) for x in r]))
    return dict(np.load(p))


def one(a):
    st, y = a
    p = D / f"flow_{st}_{y}.npz"
    if p.exists():
        return st, y, "exists"
    S = {s: k for k, s in enumerate(sites(st)["site"])}
    d0, d1 = dt.date(y, 1, 1), min(dt.date(y, 12, 31), dt.date(2026, 12, 22))
    t = get(f"https://waterservices.usgs.gov/nwis/dv/?format=rdb&stateCd={st}&parameterCd=00060&statCd=00003&startDT={d0}&endDT={d1}&siteType=ST&siteStatus=all")
    if t is None:
        return st, y, "FAILED"
    q = np.full((len(S), (d1 - d0).days + 1), np.nan, np.float32)
    for l in t.splitlines():
        if l.startswith("USGS\t"):
            f = l.split("\t")
            k = S.get(f[1])
            if k is None:
                continue
            for x in f[3::2]:                      # one flow column per time series; the first number counts
                try:
                    q[k, (dt.date.fromisoformat(f[2]) - d0).days] = float(x)
                    break
                except ValueError:
                    pass
    np.savez_compressed(p, q=q, day0=d0.toordinal())
    return st, y, f"{int(np.isfinite(q).any(1).sum())} gauges, {len(t) / 1e6:.0f} MB read"


def pull():
    D.mkdir(parents=True, exist_ok=True)
    for st in ST:
        print(st, len(sites(st)["site"]), "gauges with 10-2000 square miles", flush=True)
    J = [(st, y) for y in range(2007, 2027) for st in ST]
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(one, J):
            print(*r, flush=True)
    print("== done", flush=True)


if __name__ == "__main__":
    {"pull": pull, "test": lambda d: test(int(d))}[sys.argv[1]](*sys.argv[2:])
