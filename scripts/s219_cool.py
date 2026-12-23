"""Section 219: REFS / RRFS signals that also respond in the cool season (VALIDATION.md 219, pre-registered).
    V2A_TAG=2run python -m scripts.s219_cool feats | score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C
from scripts import s212_seats as S
from scripts.s215_prob import COOL, D, adjust, slight_p

IY, IX = S.IY, S.IX
F19 = C.PROCESSED / "s219.npz"


def feats():
    old, out, miss = np.load(D / "refs.npz"), {}, []
    for s in S.DAYS:
        f = C.PROCESSED / "refs" / f"refs_{s}00.npz"
        f = f if f.exists() else C.PROCESSED / "refs_s215" / f.name
        with np.load(C.PROCESSED / "ffg" / f"ffg_{s}.npz") as z:
            g1 = np.where(z["ffg1"] > 0, z["ffg1"], np.nan)
        lp, rr = S.refs(s)[1], S.rrfs(s).get(2)
        for d, x in ((1, lp), (2, rr)):
            if x is not None:
                out[f"H{d}_{S.vday(s, d)}"] = S.smooth([np.minimum(np.nan_to_num(np.nanmax(x[1], 0) / g1), 1)], 3)[0][IY, IX].astype(np.float32)
        if not f.exists():
            miss.append(s)
            continue
        with np.load(f, allow_pickle=True) as z:
            K = set(z.files)
            for d, (a, b) in {1: (12, 36), 2: (36, 60)}.items():
                v = S.vday(s, d)
                if f"F{d}_{v}" not in old.files:
                    continue
                q = {}
                for y in (1, 2):
                    w = [z[k] for h in range(a, b - 5, 3) if (k := f"ffri|tp|{h}-{h + 6}|{y * 1000}|max") in K]
                    if len(w) >= 6:
                        q[y] = (np.clip(np.nan_to_num(np.nanmax(np.stack(w), 0)), 0, 100) / 100)[IY, IX]
                if len(q) == 2:
                    out[f"T{d}_{v}"] = q[2].astype(np.float32)
                    out[f"L{d}_{v}"] = ((q[1] + q[2] + old[f"R{d}_{v}"] + old[f"F{d}_{v}"]) / 4).astype(np.float32)
                else:
                    miss.append(f"{s} D{d}")
    np.savez_compressed(F19, **out)
    print({n: sum(k.startswith(n) for k in out) for n in ("H1", "H2", "T1", "T2", "L1", "L2")}, "missing", miss)


def score():
    from scripts.s200_score import boot, truth
    from scripts.s201_score import equal_area, sk
    _, UR, W = truth()
    ca, rf, g = np.load(C.PROCESSED / "s213" / "cand.npz"), np.load(D / "refs.npz"), np.load(F19)
    P, out = S.pp(sorted({int(k.split("_")[1]) for k in ca.files})), []
    for d in (1, 2):
        V = [v for v in sorted(int(k.split("_")[1]) for k in ca.files if k.startswith("CAND") and k.endswith(f"_{d}")) if v in P and v in UR and v in W and v <= 20261219 and f"F{d}_{v}" in rf.files and f"L{d}_{v}" in g.files and f"H{d}_{v}" in g.files]
        p, live = (np.stack([ca[f"{n}_{v}_{d}"][IY, IX] for v in V]).astype(float) for n in ("CAND", "LIVE"))
        F, T, Q, H = (np.stack([a[f"{n}{d}_{v}"] for v in V]).astype(float) for a, n in ((rf, "F"), (g, "T"), (g, "L"), (g, "H")))
        y, w, cat = np.stack([UR[v][IY, IX] for v in V]).astype(float), np.stack([W[v][IY, IX] for v in V]).astype(float), np.stack([P[v][IY, IX] for v in V])
        k = np.array(V) >= COOL
        vk, srt, ref = [v for v in V if v >= COOL], np.sort(p.ravel()), {}
        for n, x in (("P1", F), ("G1", T), ("G2", Q), ("G3", np.sqrt(F)), ("G4", H), ("G5", np.stack([np.sqrt(F), H], -1))):
            z, b = adjust(S.lgt(p), x if x.ndim == 3 else x[..., None], y, V, False)
            z = z + 1e-6 * p
            q = np.empty_like(srt)
            q[np.argsort(z.ravel(), kind="stable")] = srt
            q = q.reshape(p.shape)
            c, pb = equal_area(live[k], z[k], cat[k], vk, 7)
            a, _ = equal_area(live, z, cat, V, 7)
            wm, _ = equal_area(live[~k], z[~k], cat[~k], [v for v in V if v < COOL], 7)
            sp = slight_p(live[k], z[k], cat[k], vk)
            pw = boot(np.stack([((u[k] - w[k]) ** 2).sum(1) for u in (live, q)], 1), vk, blk=7)
            if n == "P1":
                ref = {"c": c[1, 1], "a": a[1, 1]}
            r = {"a": c[1, :2].mean() > c[0, :2].mean() and pb >= .975, "b": c[1, 1] >= ref["c"], "c": a[1, 1] >= ref["a"] - .003, "d": pw < .5}
            out += [f"{n} Day {d} COOL ({k.sum()} days): MRGL+ live {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f}, .40 {c[0, 2]:.3f} -> {c[1, 2]:.3f}; P(better) {pb:.1%}, SLGT+ alone {sp:.0%} | warnings skill {sk(live[k], w[k]):.4f} -> {sk(q[k], w[k]):.4f}, P(worse) {pw:.0%}",
                    f"      warm SLGT+ {wm[0, 1]:.3f} -> {wm[1, 1]:.3f}; all days SLGT+ {a[0, 1]:.3f} -> {a[1, 1]:.3f}, MRGL+ {a[0, 0]:.3f} -> {a[1, 0]:.3f}, .40 {a[0, 2]:.3f} -> {a[1, 2]:.3f} | number by left-out month {[x[0] if len(x) == 1 else x for x in b.values()]}"
                    + ("" if n == "P1" else f" | { {u: bool(t) for u, t in r.items()} } -> {'PASS' if all(r.values()) else 'FAIL'}")]
    print("\n".join(out))
    (C.OUTPUT / "s219.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
