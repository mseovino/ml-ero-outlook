"""Section 321: does the REFS step raise boxes where it snows? Observed frozen share (radar), October 1 - December 19 2026 (VALIDATION.md 321; a reading).
    V2A_TAG=2run python -m scripts.s321_refs_snow      -> output/s321.txt"""
import datetime as dt
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C, grid
from scripts import refs_last as R
from scripts.frozen_mask import cell_frozen
from scripts.s200_score import truth
from scripts.s253_ne_moderates import full_truth

L, E6 = grid.land_mask(), 1e-6
RUNS = {"d1": "overnight Day 1", "o2": "overnight Day 2", "u1": "Day 1 update", "m2": "Day 2 update"}
BINS = ((0, .25), (.25, .5), (.5, .9), (.9, 1.01))


def main():
    out, (_, UR, W), P = [], truth(), full_truth()
    days, tab = {}, {}
    for r in RUNS:
        with np.load(R.PART / f"part_{r}.npz") as z:
            days[r] = {int(v): (p, f) for v, p, f in zip(z["V"], z["P"], z["F"]) if v >= 20261001}
    fz = {v: cell_frozen(dt.datetime.strptime(str(v), "%Y%m%d").date()) for v in sorted(set().union(*days.values()))}
    M, up_all = np.load(R.MODEL), []
    for r, lab in RUNS.items():
        T, N, ks = np.zeros((2, 2, 4, 3)), np.zeros((len(BINS), 5)), [v for v in days[r] if fz[v] is not None and v in UR and v in W and v in P]
        for v in ks:
            p, f = (np.zeros(L.shape) for _ in range(2))
            p[L], f[L] = days[r][v]
            s, u, w, q = np.nan_to_num(fz[v]), UR[v].astype(bool), W[v].astype(bool), P[v]
            a, b = R.apply(r, p, f, v, model=M), R.apply(r, p, f * (1 - s), v, model=M)
            cat = lambda x: (x >= .05 - E6).astype(int) + (x >= .15 - E6)
            up, un = (cat(a) > cat(p)) & L, (cat(b) < cat(a)) & L
            for i, (lo, hi) in enumerate(BINS):
                k = up & (s >= lo) & (s < hi)
                N[i] += k.sum(), (k & u).sum(), (k & w).sum(), (k & (q >= 1)).sum(), (k & un).sum()
            for j, x in enumerate((a, b)):
                for c, t in enumerate((.05, .15)):
                    m = (x >= t - E6) & L
                    for i, o in enumerate((u, w, q >= c + 1)):
                        T[j, c, i] += (m & o).sum(), (m & ~o).sum(), (~m & o & L).sum()
        c = lambda t: t[0] / max(t.sum(), 1)
        out += [f"{lab}: {len(ks)} days {ks[0]}-{ks[-1]}", "   boxes lifted by the step, by observed frozen share: boxes | flooded or reported | warned | in PP Marginal+ | put back by the arm"]
        out += [f"     {lo:.0%}-{min(hi, 1):.0%}: {n[0]:.0f} | {n[1] / max(n[0], 1):.0%} | {n[2] / max(n[0], 1):.0%} | {n[3] / max(n[0], 1):.0%} | {n[4]:.0f}" for (lo, hi), n in zip(BINS, N)]
        for i, o in enumerate(("UFVS + reports", "warnings", "PP")):
            out.append(f"   threat score against {o}, live -> arm: MRGL+ {c(T[0, 0, i]):.3f} -> {c(T[1, 0, i]):.3f}, SLGT+ {c(T[0, 1, i]):.3f} -> {c(T[1, 1, i]):.3f}")
    (C.OUTPUT / "s321.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


def whole():
    """Added after the first result (exploratory): the whole map after the step, not only the boxes it lifted."""
    out, (_, UR, W), M = [], truth(), np.load(R.MODEL)
    for r, lab in RUNS.items():
        N, D = np.zeros((2, 2, 3)), set()
        with np.load(R.PART / f"part_{r}.npz") as z:
            rows = [(int(v), p, f) for v, p, f in zip(z["V"], z["P"], z["F"]) if v >= 20261001 and int(v) in UR and int(v) in W]
        for v, x, y in rows:
            p, f = (np.zeros(L.shape) for _ in range(2))
            p[L], f[L] = x, y
            s = cell_frozen(dt.datetime.strptime(str(v), "%Y%m%d").date())
            if s is None:
                continue
            a = R.apply(r, p, f, v, model=M)
            for i, t in enumerate((.05, .15)):
                for j, k in enumerate((s < .5, s >= .5)):
                    k = k & (a >= t - E6) & L
                    N[i, j] += k.sum(), (k & UR[v].astype(bool)).sum(), (k & W[v].astype(bool)).sum()
                    if i and j and k.any():
                        D.add(v)
        for i, t in enumerate(("Marginal+", "Slight+")):
            (n0, u0, w0), (n1, u1, w1) = N[i]
            out.append(f"{lab}, {t}: mostly rain {n0:.0f} boxes, flooded {u0 / max(n0, 1):.0%}, warned {w0 / max(n0, 1):.0%} | mostly snow {n1:.0f} ({n1 / max(n0 + n1, 1):.1%}), flooded {u1 / max(n1, 1):.0%}, warned {w1 / max(n1, 1):.0%}" + (f" | days with a snowy Slight: {len(D)}" if i else ""))
    with open(C.OUTPUT / "s321.txt", "a", encoding="utf-8") as h:
        h.write("\n\nWhole map after the step (exploratory)\n" + "\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
    whole()
