"""Section 319, reading: where in the chain do the West Coast outlooks gain or lose area? October 2025 to May 2026, winter backtest of the live chain.
raw = the base model (learned from rain above a 5-year amount or a report), cal = after the impact step (learned from PP), fin = finished map.
    V2A_TAG=2run python -m scripts.s319_steps        -> output/s319.txt"""
import numpy as np

from ero import config as C
from scripts import score_record as R
from scripts.s200_score import truth
from scripts.s253_ne_moderates import full_truth

L, E6 = R.L, 1e-6


def main():
    S, P, U, a = np.load(C.PROCESSED / "s251d" / "stages.npz"), full_truth(), truth()[0], R.pieces()
    V = sorted({int(k.split("_")[1]) for k in S.files if k.startswith("fin_") and k.split("_")[1][4:6] not in ("06", "07", "08", "09")})
    V = [v for v in V if v in P and v in U and v <= 20260531]
    out = []
    say = lambda *x: (print(*x), out.append(" ".join(str(q) for q in x)))
    say(f"{len(V)} days {V[0]} to {V[-1]}. Boxes drawn over PP boxes, threat score against PP; then the threat score when the same step draws exactly as many boxes as PP")
    for n, m in (("California", a == 0), ("Oregon and Washington", a == 1), ("rest of the country", (a > 1) & L)):
        for dn, ds in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
            k = [(v, d) for v in V for d in ds if f"fin_{v}_{d}" in S.files]
            T = np.stack([P[v][m] for v, _ in k])
            F = np.stack([U[v][m] for v, _ in k]) > 0
            for c, t, cn in ((1, .05, "Marginal+"), (2, .15, "Slight+"), (3, .40, "Moderate+")):
                p, r = T >= c, []
                for s in ("raw", "cal", "fin"):
                    x = np.nan_to_num(np.stack([S[f"{s}_{v}_{d}"][m] for v, d in k]))
                    f, ln = x >= t - E6, np.partition(x.ravel(), -max(int(p.sum()), 1))[-max(int(p.sum()), 1)]
                    b = x >= ln
                    r.append(f"{s} {f.sum() / max(p.sum(), 1):5.2f}x {(f & p).sum() / max((f | p).sum(), 1):.3f} (even {(b & p).sum() / max((b | p).sum(), 1):.3f})")
                say(f"{n:22s} {dn} {cn:10s} PP {p.sum():6d} flooded {F.sum():6d} | " + " | ".join(r))
    (C.OUTPUT / "s319.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
