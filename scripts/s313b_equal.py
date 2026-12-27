"""Section 313, added after its result (reading only): the arms again at the same number of BOXES, because the area threat rewards bigger drawing (303).
    V2A_TAG=2run python -m scripts.s313b_equal          -> output/s313b.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import pickle

import numpy as np

from ero import config as C
from scripts import s303_score as S
from scripts.s303_score import HALF, count, lgt, mon, put, txt, warm, weeks
from scripts.s313_days45 import COAST, SEAS, draw


def main():
    from scripts.s253_ne_moderates import full_truth
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s313b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P = dict(full_truth())
    R = pickle.load(open(S.D / "s313_maps.pkl", "rb"))
    M = {k: g.astype(float) for k, g in pickle.load(open(S.D / "base.pkl", "rb"))[0].items()}
    split = (("all", lambda k: True), ("Oct-May", lambda k: not warm(k[0])), ("Jun-Sep", lambda k: warm(k[0])), ("Jul-Sep 2025", lambda k: k[0] < 20251001), ("Jun-Sep 2026", lambda k: warm(k[0]) and k[0] > 20260101),
             ("Oct 2025-May 2026", lambda k: 20251001 <= k[0] < 20260601), ("Oct-Nov 2026", lambda k: k[0] >= 20261001), ("Day 4", lambda k: k[1] == 4), ("Day 5", lambda k: k[1] == 5))
    for g in ("10% of PP", "20% of PP", "30% of PP", "halfway"):
        say(f"\n{g}")
        for name in ("B half AIFS-ENS 2 in", "C half AIFS-ENS odds sum"):
            X = R[name, g]
            K = sorted(X)
            A = {}
            for w, _ in SEAS:                      # our own map with a line that gives as many Moderate boxes, by season, line from the other months
                q = [k for k in K if warm(k[0]) == w]
                n = {k: int(((X[k] >= .40 - 1e-6) & ~COAST).sum()) for k in q}
                for m in {mon(k[0]) for k in q}:
                    h = [k for k in q if abs(mon(k[0]) - m) > 1]
                    x = np.sort(np.concatenate([M[k][~COAST & (M[k] >= .15)] for k in h]))[::-1]
                    lo, hi = .16, .70
                    goal = sum(n[k] for k in h)
                    for _ in range(10):
                        c = (lo + hi) / 2
                        y = sum(int(((draw(M[k], M[k], c, k[0]) >= .40 - 1e-6) & ~COAST).sum()) for k in h)
                        lo, hi = (c, hi) if y > goal else (lo, c)
                    A.update({k: draw(M[k], M[k], (lo + hi) / 2, k[0]) for k in q if mon(k[0]) == m})
            ca, cx = count({k: put(A[k]) for k in K}, P), count({k: put(X[k]) for k in K}, P)
            for s, f in split:
                q = [k for k in K if f(k)]
                say(f"  {name[0]} {s:18s} " + txt(np.sum([cx[k] for k in q], 0)) + f"\n  own {s:16s} " + txt(np.sum([ca[k] for k in q], 0)) + f"  | {name[0]} better in {weeks(cx, ca, q):.0%}")


if __name__ == "__main__":
    main()
