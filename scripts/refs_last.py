"""REFS odds of rain above flash flood guidance, added after the final steps (VALIDATION.md 227 / 228 / 230). Used live by scripts/live_refs.py.
The recipe is frozen: signal smoothed (sigma 2 cells), centred on the mean signal at the same outlook level, strength 2.3, mapped back onto the live distribution.
    apply(run, prob, signal, valid, moderates=False) -> new prob (same grid)      run: d1, u1, o2, m2, o3, m3
    V2A_TAG=2run python -m scripts.refs_last build <run>, then merge      -> models/refs_last.npz, from the REFS days up to valid 2026-12-19
signal: grid of the day's largest REFS P(rain > FFG) (0-1; 3-h and 6-h windows, cell maximum); with source="rrfs" the RRFS rain / FFG ratio (scripts.s226_hrrr_last.ratio); "refs00" = the 00Z REFS in the Day 1 update."""
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

L = grid.land_mask()
MODEL, SIGMA, B = C.MODELS / "refs_last.npz", 2.0, 2.3
RUNS = ("d1", "u1", "o2", "m2", "o3", "m3")
Q = np.concatenate([np.linspace(0, .98, 500, endpoint=False), np.linspace(.98, 1, 4001)])   # dense where the outlook is
EDGE = np.log(np.array([.005, .01, .02, .05, .10, .15, .25, .40]) / (1 - np.array([.005, .01, .02, .05, .10, .15, .25, .40])))
season = lambda v: "c" if int(v) // 100 % 100 >= 10 or int(v) // 100 % 100 <= 5 else "w"
lgt = lambda p: np.log(p / (1 - p))
_w = ndi.gaussian_filter(L.astype(float), SIGMA, mode="constant")


def refs_signal(path, lo, hi, need):
    """Largest REFS P(rain > FFG) of the cell over forecast hours lo-hi (3-h and 6-h windows), 0-1; None with fewer than `need` windows.
    NaN where the run has no guidance (coded -10; about one 00Z run in ten lacks it over most of the South, East and Midwest, VALIDATION 235)."""
    with np.load(path, allow_pickle=True) as z:
        K = set(z.files)
        x = [z[k] for n in (3, 6) for h in range(lo, hi - n + 1, 3) if (k := f"ffri|ppffg|{h}-{h + n}|{n * 1000}|max") in K]
    if len(x) < need:
        return None
    x = np.stack(x).astype(float)
    m = ~(np.isfinite(x) & (x > -5)).any(0)
    return np.where(m, np.nan, np.clip(np.max(np.where(np.isfinite(x), x, -10), 0), 0, 100) / 100)


HOURS = {"d1": (12, 36, 12), "o2": (36, 60, 12), "u1": (0, 24, 12), "m2": (24, 48, 12), "m3": (48, 60, 5)}     # REFS forecast hours and windows needed


def _smooth(g):
    return ndi.gaussian_filter(np.where(L, np.nan_to_num(g), 0.0), SIGMA, mode="constant")[L] / _w[L]


def _rank(x, src, dst):
    """x by rank in the quantile table src onto the table dst (ties take the lower rank, as in the test)."""
    return np.interp(np.interp(x, *_table(src)), Q, dst)


def _table(q):
    u, i = np.unique(q, return_index=True)
    return u, Q[i]


def _score(p, f, t):
    """logit + strength x (signal - mean signal at that level)."""
    z = lgt(np.clip(p, .002, .995))
    return z + B * (f - t["mean"][np.searchsorted(EDGE, z)]) + 1e-6 * p


def apply(run, prob, signal, valid, moderates=False, source="refs", model=None, fill=None):
    """fill: RRFS rain / FFG ratio grid for cells where REFS has no guidance (NaN in signal); without it those cells keep their level (no push)."""
    z = model if model is not None else np.load(MODEL)
    k = f"{run}_{season(valid)}"
    t = {n: z[f"{k}_{n}"] for n in ("mean", "raw", "smooth", "all", "low", "live", "live_low")}
    p, gap = np.nan_to_num(prob)[L].astype(float), np.isnan(np.asarray(signal, float)) & L
    s = np.where(L, np.nan_to_num(signal), 0.0).astype(float)
    if source == "rrfs":
        s[L] = _rank(s[L], z[f"{k}_rrfs"], t["raw"])
    if fill is not None and source == "refs" and gap.any():
        s[gap] = _rank(np.nan_to_num(fill)[gap], z[f"{k}_rrfs"], t["raw"])
        gap = gap & ~np.isfinite(fill)
    if source == "refs00":                                   # Day 1 update on the 00Z run (231): its own distribution onto the 12Z one
        if fill is not None and gap.any():
            s[gap] = _rank(np.nan_to_num(fill)[gap], z[f"d1_{season(valid)}_rrfs"], z[f"d1_{season(valid)}_raw"])
            gap = gap & ~np.isfinite(fill)
        s[L] = _rank(s[L], z[f"d1_{season(valid)}_raw"], t["raw"])
    f = _rank(_smooth(s), t["smooth"], t["raw"])
    f = np.where(gap[L], t["mean"][np.searchsorted(EDGE, lgt(np.clip(p, .002, .995)))], f)
    e = _score(p, f, t)
    if moderates:
        q = _rank(e, t["all"], t["live"])
    else:                                                    # Moderate and High keep their values; the rest stays below
        q = np.where(p < .40, np.minimum(_rank(e, t["low"], t["live_low"]), .399), p)
    out = np.array(prob, dtype=np.float32)
    out[L] = np.where(np.isfinite(np.asarray(prob)[L]), q, np.nan)
    return out


def tables(p, F, V, R=None):
    """Quantile tables per season from days x land cells (land cells in grid order)."""
    o, se = {}, np.array([season(v) for v in V])
    for h in np.unique(se):
        k, f = se == h, F[se == h]
        g = np.zeros((k.sum(), *L.shape))
        g[:, L] = f
        sm = np.stack([_smooth(x) for x in g])
        t = {"raw": np.quantile(f, Q), "smooth": np.quantile(sm, Q)}
        r, a = _rank(sm.ravel(), t["smooth"], t["raw"]), p[k].ravel()
        lev = np.searchsorted(EDGE, lgt(np.clip(a, .002, .995)))
        t["mean"] = np.array([r[lev == i].mean() if (lev == i).sum() > 30 else 0.0 for i in range(9)])
        e = _score(a, r, t)
        low = np.where(a < .40, e, 50 + a)                   # as in the test: Moderates rank above everything else
        t.update(all=np.quantile(e, Q), live=np.quantile(a, Q), low=np.quantile(low, Q), live_low=np.quantile(a, Q))
        if R is not None:
            t["rrfs"] = np.quantile(R[k], Q)
        o.update({f"{h}_{n}": x for n, x in t.items()})
    return o


PART = C.PROCESSED / "s226"


def build(run):
    """Tables of one run -> data/processed/s226/part_<run>.npz (with its days, for the parity check)."""
    from scripts.s226_hrrr_last import IX, IY
    from scripts.s228_rest import data, rrfs
    order = np.argsort(np.ravel_multi_index((IY, IX), L.shape))
    assert L.sum() == len(IY)
    p, arms, V, *_ = data(run)
    F, R = next(iter(arms.values())), None
    if run in ("d1", "o2"):                                  # 00Z runs: gaps in the guidance filled from RRFS (235)
        from scripts.s235_score import Z, filled
        F = filled(run, V, np.stack([Z[f"F_{run}_{v}"] for v in V]).astype(float))
    F = F[:, order]
    if run != "u1":                                          # the Day 1 update falls back on the 00Z REFS, not on RRFS
        X = rrfs(int(run[1]), run[0] == "m")
        R = np.stack([X[v] for v in V]).astype(float)[:, order]
    o = {f"{run}_{k}": x.astype(np.float32 if "rrfs" in k else np.float64) for k, x in tables(p[:, order], F, V, R).items()}
    np.savez_compressed(PART / f"part_{run}.npz", **o, P=p[:, order].astype(np.float32), F=F.astype(np.float32), V=np.array(V), **({"R": R.astype(np.float32)} if R is not None else {}))
    print(run, len(V), "days", V[0], V[-1])


def merge():
    o = {}
    for r in RUNS:
        with np.load(PART / f"part_{r}.npz") as z:
            o.update({k: z[k] for k in z.files if k not in "PFVR"})
    np.savez_compressed(MODEL, **o)
    print("saved", MODEL.name, len(o), "tables,", round(MODEL.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__" and len(sys.argv) > 1:
    build(sys.argv[2]) if sys.argv[1] == "build" else merge()
