"""Section 212, null test: the live values sent through the invert-and-return step with NO input change must score as live. Also a second way to rank that never uses the calibration map's flat steps.
    V2A_TAG=2run python -m scripts.s212c_null"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C
from scripts import s212_seats as S
from scripts.s200_score import truth
from scripts.s201_score import equal_area

z, UR = np.load(S.D / "arms.npz"), truth()[1]
P, out = S.pp(sorted({int(k.split("_")[1]) for k in z.files})), []
for d, arms in ((1, ("A", "AB", "AR", "ABR")), (2, ("B", "BR"))):
    m = S.MODEL["days"][str(d)]
    cx, cy = np.array(m["calib_x"]), np.array(m["calib_y"])
    u, i = np.unique(cy, return_index=True)
    V = [v for v in sorted(int(k.split("_")[1]) for k in z.files if k.startswith(f"{arms[0]}{d}_")) if v in P and v in UR and v <= 20261219]
    p = np.stack([z[f"L{d}_{v}"] for v in V]).astype(float)
    cat = np.stack([P[v][S.IY, S.IX] for v in V])
    x = np.clip(np.interp(p, u, cx[i]), 1e-7, 1 - 1e-7)
    back = np.interp(1 / (1 + np.exp(-np.log(x / (1 - x)))), cx, cy)
    e = np.abs(back - p)
    c, pb = equal_area(p, back + 1e-6 * x, cat, V, 7)
    out.append(f"Day {d}, no change: {(e > .005).mean():.3%} of cells off by more than .005 ({(e > .005)[p >= .05].mean():.2%} of 5%+ cells); MRGL+ {c[0, 0]:.4f} -> {c[1, 0]:.4f}, SLGT+ {c[0, 1]:.4f} -> {c[1, 1]:.4f}, .40 {c[0, 2]:.4f} -> {c[1, 2]:.4f}")
    lx = np.log(x / (1 - x))
    for a in arms:
        y = np.clip(np.stack([z[f"y{a}{d}_{v}"] for v in V]).astype(float), 1e-7, 1 - 1e-7)
        q = S.lgt(p) + (np.log(y / (1 - y)) - lx)          # the pure input change added to the live value itself
        c, pb = equal_area(p, 1 / (1 + np.exp(-q)), cat, V, 7)
        w = np.array(V) < 20261014
        cs = [equal_area(p[k], 1 / (1 + np.exp(-q[k])), cat[k], [v for v, t in zip(V, k) if t], 7)[0] for k in (w, ~w)]
        g = np.stack([z[f"{a}{d}_{v}"] for v in V])
        out.append(f"   {a}, change added to the live value: MRGL+ {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f} (warm {cs[0][0, 1]:.3f} -> {cs[0][1, 1]:.3f}, cool {cs[1][0, 1]:.3f} -> {cs[1][1, 1]:.3f}), .40 {c[0, 2]:.3f} -> {c[1, 2]:.3f}, P(better) {pb:.0%}; "
                   f"cells at .05/.15/.40 without area matching: live {[(p >= t).sum() for t in (.05, .15, .40)]}, new {[int((g >= t).sum()) for t in (.05, .15, .40)]}".replace("np.int64(", "").replace(")", "", 0))
print("\n".join(out))
(C.OUTPUT / "s212c.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
