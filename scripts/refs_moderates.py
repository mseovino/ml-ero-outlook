"""Section 301b: which boxes are Moderate in the overnight outlook, October-May, Days 1-3, with REFS / RRFS odds of rain above guidance (arm B of 264), areas of 4 boxes or more.
Called at the end of the REFS step (scripts/live_refs.py). Marginals and Slights stay as that step leaves them; Highs stay; a Moderate that goes is shown as a Slight (.399).
Switch: ON below. Off = the map of the live step, unchanged.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.refs_moderates build        -> scripts/refs_moderates.npz (tables from all days up to valid 2026-12-19)
    S251_DIR=s251d V2A_TAG=2run python -m scripts.refs_moderates parity       the same boxes as the test of 301"""
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import refs_last as R

ON = True                                                     # since 2026-12-27, forecaster's decision (VALIDATION 302); False = the map of the live step
TABLES, LEAST, KM, E6 = C.ROOT / "scripts" / "refs_moderates.npz", 4, 60.0, 1e-6
RUN = {1: "d1", 2: "o2", 3: "o3"}
L = R.L


def small(g, n=LEAST):
    """Boxes of Moderate areas (grouped within 60 km) with fewer than n boxes and no High."""
    m = (g >= .40 - E6) & L
    if not m.any():
        return m
    lab, k = ndi.label(grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=KM) & L, structure=np.ones((3, 3)))
    o = np.zeros_like(m)
    for i in range(1, k + 1):
        a = (lab == i) & m
        if a.sum() < n and g[a].max() < .70 - E6:
            o |= a
    return o


def step(d, valid, before, after, signal, source, fill=None, model=None):
    """New map from the maps before and after the live REFS step, or None out of season / without the odds."""
    if d not in RUN or R.season(valid) != "c" or source not in ("refs", "rrfs"):
        return None
    if model is None:
        with np.load(TABLES) as z:
            model = {k: z[k] for k in z.files}
    b, g = np.nan_to_num(before).astype(float), np.nan_to_num(after).astype(float)
    x = np.nan_to_num(R.apply(RUN[d], before, signal, valid, moderates=True, source=source, model=model, fill=fill)).astype(float)
    x = np.where(b >= .70 - E6, b, np.minimum(x, .69))
    m = (x >= .40 - E6) & L
    m &= ~small(np.where(m, x, 0))
    o = np.where(m, x, np.minimum(g, .399))
    return np.where(np.isfinite(after), o, np.nan).astype(np.float32)


def _base(d):
    """(days, maps before the REFS step with the West Coast step in it, REFS odds, RRFS ratio) of 264."""
    z, N = np.load(R.PART / f"part_{RUN[d]}.npz"), np.load(C.PROCESSED / "s251g" / "maps_N.npz")
    V = [int(v) for v in z["V"]]
    p = np.stack([np.nan_to_num(N[k])[L].astype(float) if (k := f"N_{v}_{d}") in N.files and v >= 20261001 else x for v, x in zip(V, z["P"].astype(float))])
    return V, p, z["F"].astype(float), z["R"].astype(float) if "R" in z.files else None


def build():
    o = {}
    for d, r in RUN.items():
        V, p, F, X = _base(d)
        k = np.array([R.season(v) == "c" for v in V])
        o.update({f"{r}_{n}": x.astype(np.float64) for n, x in R.tables(p[k], F[k], [v for v, t in zip(V, k) if t], None if X is None else X[k]).items()})
        print(r, k.sum(), "cool-season days", min(v for v, t in zip(V, k) if t), max(V))
    np.savez_compressed(TABLES, **o)
    print(TABLES.name, round(TABLES.stat().st_size / 1e6, 2), "MB")


def parity():
    """With the week-out tables of 264b the module must give the boxes of B + S(4) (areas with a High kept) on every cool-season day, and never touch a box below Moderate."""
    import datetime as dt
    from scripts.s301_trust import trim
    z, n, bad, low = np.load(C.PROCESSED / "s264" / "maps_w.npz"), 0, 0, 0
    full = lambda x: (lambda g: (g.__setitem__(L, x), g)[1])(np.zeros(L.shape))
    for d, r in RUN.items():
        V, p, F, X = _base(d)
        w = np.array([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v in V])
        for i, v in enumerate(V):
            if R.season(v) != "c" or f"B_{v}_{d}" not in z.files:
                continue
            k = np.abs(w - w[i]) > 1
            T = {f"{r}_{a}": x for a, x in R.tables(p[k], F[k], [q for q, t in zip(V, k) if t], None if X is None else X[k]).items()}
            a = np.nan_to_num(z[f"A_{v}_{d}"]).astype(float)
            o = step(d, v, full(p[i]), a, full(X[i] if d == 3 else F[i]), "rrfs" if d == 3 else "refs", model=T)
            want = trim(np.nan_to_num(z[f"B_{v}_{d}"]).astype(float), LEAST, high=True)[0] >= .40 - E6
            n, bad = n + 1, bad + int((((o >= .40 - E6) != want) & L).sum())
            same = L & (a < .40 - E6) & (o < .40 - E6)
            low += int((np.abs(o - a)[same] > 1e-6).sum())
    print(f"{n} maps, boxes that differ from the test: {bad}; Marginal / Slight boxes changed: {low}")


if __name__ == "__main__":
    {"build": build, "parity": parity}[sys.argv[1]]()
