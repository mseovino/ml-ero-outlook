"""Section 305: boxes held at Slight by the low-instability rule that the impact calibration lifts back to Moderate (VALIDATION.md 305, plan committed first).
    V2A_TAG=2run python -m scripts.s305_capped          -> output/s305.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np

from ero import config as C, grid
from scripts import s303_score as S
from scripts.s303_tomorrows import L, warm

EAST = (grid.LON2D >= -105)[L]


def main():
    out = []
    def say(s):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s305.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    M, _, _, P = S.load()
    z = np.load(C.PROCESSED / "s251d" / "stages.npz")
    K = sorted(k for k in M if k[1] <= 3 and k[0] in P and f"raw_{k[0]}_{k[1]}" in z.files)
    cap = {k: np.abs(z[f"raw_{k[0]}_{k[1]}"][L].astype(float) - .39) < 1e-5 for k in K}
    say(f"{len(K)} maps with inputs of {sum(k[1] <= 3 for k in M)}; boxes at exactly .39: {sum(int(c.sum()) for c in cap.values())}")
    now, new, rows = {}, {}, []
    for k in K:
        g, p = M[k], P[k[0]][L]
        a = cap[k] & (g >= .40 - S.E6)
        rows += [(k, int(a.sum()), int((a & (p >= 3)).sum()), int(((g >= .40 - S.E6) & ~a & EAST).sum()), int(((g >= .40 - S.E6) & ~a & EAST & (p >= 3)).sum()))]
        now[k], new[k] = S.put(g), S.small(S.put(np.where(a, .399, g)), S.least(k[0])) if a.any() else S.put(g)
    for w, n in ((False, "Oct-May"), (True, "Jun-Sep")):
        for d in (0, 1, 2, 3):
            r = [x for x in rows if warm(x[0][0]) == w and (not d or x[0][1] == d)]
            t = np.array([x[1:] for x in r]).sum(0)
            say(f"{n} {'Days 1-3' if not d else f'Day {d}   '}: capped boxes shown as Moderate {t[0]}, right {t[1]} ({t[1] / max(t[0], 1):.0%}) on {sum(x[1] > 0 for x in r)} maps; other East Moderates {t[2]}, right {t[3]} ({t[3] / max(t[2], 1):.0%})")
    say("\nby map (3 or more boxes): " + "; ".join(f"{k[0]} D{k[1]} {a} ({b})" for k, a, b, *_ in rows if a >= 3))
    A, B = S.count(now, P), S.count(new, P)
    for w, n in ((False, "Oct-May"), (True, "Jun-Sep")):
        k = [q for q in K if warm(q[0]) == w]
        x, y = (sum((c[q] for q in k), np.zeros(7)) for c in (A, B))
        say(f"\n{n}, Days 1-3\n  now    {S.txt(x)}\n  rule C {S.txt(y)}  | better in {S.weeks(B, A, k):.0%}")


if __name__ == "__main__":
    main()
