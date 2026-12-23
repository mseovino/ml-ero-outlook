"""Section 218 (exploratory, forecaster's question): is the REFS FFG gain in cool-season convection as large as in summer? Areas split by HRRR most-unstable CAPE on the valid day
(00Z run of that day, largest cell-mean value f12-f36 every 3 h); gain = section 215 arm P1.
    V2A_TAG=2run python -m scripts.s218_convective pull | score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pyproj  # noqa: F401
import numpy as np

from ero import config as C, grid

OUT = C.PROCESSED / "s218"


def cape(s):
    import eccodes
    import requests
    from scripts.href_capture import _cells, _reduce
    from scripts.hrrr_pull import _get
    p = OUT / f"cape_{s}.npz"
    if p.exists():
        return ""
    ses, t = requests.Session(), dt.datetime.strptime(s, "%Y%m%d")

    def get(f):
        u = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{t:%Y%m%d}/conus/hrrr.t00z.wrfsfcf{f:02d}.grib2"
        r = _get(ses, u + ".idx")
        ln = r.text.strip().splitlines() if r is not None else []
        for k, x in enumerate(ln):
            q = x.split(":")
            if q[3] == "CAPE" and q[4] == "255-0 mb above ground":
                g = _get(ses, u, {"Range": f"bytes={q[1]}-{int(ln[k + 1].split(':')[1]) - 1}"})
                return g.content if g is not None else None
    with ThreadPoolExecutor(5) as ex:
        B = [b for b in ex.map(get, range(12, 37, 3)) if b]
    if len(B) < 7:
        return f"{s}: {len(B)} hours"
    a = []
    for b in B:
        g = eccodes.codes_new_from_message(b)
        a.append(_reduce(eccodes.codes_get_values(g), *_cells(g))[0])
        eccodes.codes_release(g)
    np.savez_compressed(p, cape=np.nanmax(np.stack(a), 0).astype(np.float32))
    return ""


def score():
    from scipy.optimize import minimize_scalar
    from scripts import s212_seats as S
    from scripts.s200_score import truth
    from scripts.s201_score import equal_area
    from scripts.s215_prob import COOL, D, adjust, slight_p
    IY, IX = S.IY, S.IX
    _, UR, W = truth()
    ca, rf = np.load(C.PROCESSED / "s213" / "cand.npz"), np.load(D / "refs.npz")
    P, out = S.pp(sorted({int(k.split("_")[1]) for k in ca.files})), []
    for d in (1, 2):
        V = [v for v in sorted(int(k.split("_")[1]) for k in ca.files if k.startswith("CAND") and k.endswith(f"_{d}")) if v in P and v in UR and v in W and v <= 20261219 and f"F{d}_{v}" in rf.files and (OUT / f"cape_{v}.npz").exists()]
        p, live = (np.stack([ca[f"{n}_{v}_{d}"][IY, IX] for v in V]).astype(float) for n in ("CAND", "LIVE"))
        F, y = np.stack([rf[f"F{d}_{v}"] for v in V]).astype(float), np.stack([UR[v][IY, IX] for v in V]).astype(float)
        cat, cp = np.stack([P[v][IY, IX] for v in V]), np.stack([np.load(OUT / f"cape_{v}.npz")["cape"][IY, IX] for v in V])
        z = adjust(S.lgt(p), F[..., None], y, V, False)[0] + 1e-6 * p
        cool = (np.array(V) >= COOL)[:, None]
        for nm, k in (("summer, CAPE 1000+", ~cool & (cp >= 1000)), ("summer, CAPE < 1000", ~cool & (cp < 1000)), ("cool, CAPE 500+", cool & (cp >= 500)), ("cool, CAPE 100-500", cool & (cp >= 100) & (cp < 500)), ("cool, CAPE < 100", cool & (cp < 100))):
            off = lambda x: np.where(k, x, -99.)                  # only this regime's cells compete
            t = np.where(k, cat, 0)
            r = lambda a, b: (equal_area(np.where(k, a, 0), off(b), t, V, 7)[0], slight_p(np.where(k, a, 0), off(b), t, V))
            (c, pb), (l, pl) = r(p, z), r(live, z)
            # how much REFS says beyond the first guess: one number fitted inside the regime, and hits by REFS level at the same first-guess level
            m = k & (p >= .03) & (p < .40)
            hi, lo = m & (F >= .25), m & (F < .05)
            out.append(f"Day {d} {nm}: {int((t >= 2).any(1).sum())} days, {int((t >= 2).sum())} PP Slight cells, {int((t >= 3).sum())} Moderate | SLGT+ live {l[0, 1]:.3f}, + REFS / RRFS rain {c[0, 1]:.3f}, + REFS FFG {c[1, 1]:.3f} (P(better than live) {pl:.0%}) | MRGL+ live {l[0, 0]:.3f} -> {l[1, 0]:.3f} | "
                       f"first guess 3-40%: flooded {y[hi].mean():.1%} where REFS FFG odds are 25%+ (first guess said {p[hi].mean():.1%}, {hi.sum()} cells), {y[lo].mean():.1%} where under 5% (said {p[lo].mean():.1%}, {lo.sum()} cells)")
    print("\n".join(out))
    (C.OUTPUT / "s218.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "pull":
        with ProcessPoolExecutor(4) as ex:
            print("problems:", [x for x in ex.map(cape, [f"{dt.date(2026, 8, 14) + dt.timedelta(k):%Y%m%d}" for k in range(128)]) if x] or "none")
    else:
        score()
