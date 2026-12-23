"""Section 214 (diagnostic): observed rain in the AIFS seat, the most a better rain forecast could give at the live weights.
    V2A_TAG=2run python -m scripts.s214_ceiling"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np

from ero import config as C
from scripts import s212_seats as S
from scripts.s201_score import base, equal_area

IY, IX, L = S.IY, S.IX, S.L


def main():
    with np.load(C.PROCESSED / "st4_cell_daily.npz") as z:      # read only
        di, q4 = {int(v): i for i, v in enumerate(z["dates"])}, z["q"]
    ob = lambda v: np.nan_to_num(q4[di[v]].reshape(L.shape)) if v in di and np.isfinite(q4[di[v]].reshape(L.shape)[IY, IX]).mean() > .9 else None
    ur = np.load(C.PROCESSED / "urban_frac.npz")
    un = [k for k in ur.files if ur[k].shape == L.shape][0]
    arms, B = np.load(S.D / "arms.npz"), {d: base(d) for d in (1, 2, 3)}
    G = {}
    for s in S.DAYS:
        ai = S.aifs(s)
        fp, qp = (C.PROCESSED / n / f"ffg_{s}.npz" for n in ("ffg", "ffg_q05"))
        if ai is None or not fp.exists() or not qp.exists():
            continue
        f, q = dict(np.load(fp)), dict(np.load(qp))
        T = {d: ob(S.vday(s, d)) for d in (1, 2, 3)}

        def swap(d, w):
            a = ai[d].sum(0)
            t = (1 - w) * a + w * T[d]
            return np.where(a > .1, ai[d] * (t / np.maximum(a, .1)), t / 4).astype(np.float32)
        for d in (1, 2, 3):
            v = S.vday(s, d)
            if v not in B[d] or T[d] is None or (d > 1 and T[d - 1] is None):
                continue
            p = np.zeros(L.shape, np.float32)
            p[IY, IX] = B[d][v]
            o = S.ai_cols(d, ai[d], ai.get(d - 1), f, q, ur[un])
            for n, w in (("half", .5), ("perfect", 1.)):
                x = S.ai_cols(d, swap(d, w), swap(d - 1, w) if d > 1 else None, f, q, ur[un])
                g, _, y = S.shift(d, p, o, x)
                G[n, d, v] = (g + 1e-6 * y)[IY, IX]
            G["live", d, v] = p[IY, IX]
    P, out = S.pp(sorted({k[2] for k in G})), []
    for d, best in ((1, "A"), (2, "BR"), (3, "B")):
        V = [v for v in sorted(k[2] for k in G if k[:2] == ("live", d)) if v in P and f"{best}{d}_{v}" in arms.files]
        cat, cool = np.stack([P[v][IY, IX] for v in V]), np.array(V) >= 20261014
        A = {"half": np.stack([G["half", d, v] for v in V]), "perfect": np.stack([G["perfect", d, v] for v in V]), f"212 {best}": np.stack([arms[f"{best}{d}_{v}"] + 1e-6 * arms[f"y{best}{d}_{v}"] for v in V])}
        p = np.stack([G["live", d, v] for v in V])
        for nm, k in (("warm", ~cool), ("cool", cool)):
            r = {n: equal_area(p[k], x[k], cat[k], [v for v, t in zip(V, k) if t], 7)[0] for n, x in A.items()}
            c0 = next(iter(r.values()))[0]
            out.append(f"Day {d} {nm} ({k.sum()} days): " + " | ".join(f"{t} live {c0[j]:.3f}, " + ", ".join(f"{n} {x[1, j]:.3f}" for n, x in r.items()) for j, t in enumerate(("MRGL+", "SLGT+", ".40"))))
    print("\n".join(out))
    (C.OUTPUT / "s214.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
