"""Sections 205b and 198h: unseen fall days (cloud rebuild of the 11/10-12/18 runs, Days 1-5, live and B3; branches status-diag-m00..m12).
    V2A_TAG=2run python -m scripts.s206_unseen_fall gather | nbm | b3"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import base64
import io
import subprocess
import sys

import numpy as np

from ero import config as C, grid
from scripts.s200_score import IX, IY, L, boot, cloud, lg, truth
from scripts.s201_score import FIT, base, day, equal_area, nbm

F, lines, SPAN = C.PROCESSED / "s205" / "fall.npz", [], (20261114, 20261219)


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def gather():
    o = {}
    for i in range(13):
        t = subprocess.run(["git", "show", f"origin/status-diag-m{i:02d}:diag.txt"], capture_output=True, text=True).stdout
        for x in t.splitlines():
            if "Error" in x:
                print(f"m{i:02d}", x[:160])
        with np.load(io.BytesIO(base64.b64decode(t.split("NPZ_BEGIN")[1].split("NPZ_END")[0].strip()))) as z:
            o.update({k: z[k] for k in z.files})
    F.parent.mkdir(exist_ok=True)
    np.savez_compressed(F, **o)
    c, m = cloud(), 0.
    for k in c.files:      # the Days 1-3 live rebuild of section 200 must come out the same
        if k.startswith(("v20_", "impactov_")) and "LIVE_" + k in o:
            m = max(m, float(np.abs(c[k] - o["LIVE_" + k]).max()))
    n = {a: len({k.split("_")[2] for k in o if k.startswith(a)}) for a in ("LIVE_", "B3_")}
    print(f"runs {n}; Day 4 first guess {sum(k.startswith('LIVE_v12e') and k[-1] == '4' for k in o)}; largest difference from the section 200 rebuild {m:.1e}")


def pps():
    c, z = cloud(), np.load(F)
    P = {int(k[3:]): np.where(c[k] > 4, 0, c[k]) for k in c.files if k.startswith("PP_")}
    P.update({int(k[3:]): z[k] for k in z.files if k.startswith("PP_")})
    return P


def nbm_():
    import lightgbm as lgb
    from scripts.s205_nbm_impact import PAR, season
    z, P, W = np.load(F), pps(), truth()[2]
    for d in (4, 5):
        B, K, Y = base(d), {}, {}
        for f, key, o in (("a0_old", "C0", K), ("a1_clean", "y", Y)):
            q = np.load(C.PROCESSED / "s198" / f"cal{d}_{f}.npz")
            u, inv = np.unique(q["v"], return_inverse=True)
            g = np.zeros((len(u), L.size), np.float32)
            g[inv, q["cell"]] = np.nan_to_num(q[key])
            o.update({int(v): x.reshape(L.shape)[IY, IX] for v, x in zip(u, g)})
        N = {day(k.split("_")[2], d - 1): z[k][IY, IX] for k in z.files if k.startswith("LIVE_v12e_") and k.endswith(f"_{d}")}
        N = {v: g for v, g in N.items() if SPAN[0] <= v <= SPAN[1]}
        KS = season(d, N)
        fit = [v for v in sorted(K) if v in Y and v in B and FIT[0] <= v <= FIT[1] and nbm(v, d) is not None]
        t = [v for v in sorted(KS) if nbm(v, d) is not None and v in W and v in P]
        mat = lambda D, E, vs: np.stack([np.column_stack([lg(D[v]), lg(E[v]), nbm(v, d)]) for v in vs]).astype(np.float32)
        X, XT, y = mat(K, B, fit), mat(KS, N, t), np.stack([Y[v] for v in fit]).astype(np.int8)
        k0, cat, w = np.stack([KS[v] for v in t]), np.stack([P[v][IY, IX] for v in t]), np.stack([W[v][IY, IX] for v in t]).astype(float)
        for a, j in (("N0", 2), ("N1", X.shape[-1])):
            g = lgb.train(PAR, lgb.Dataset(X[..., :j].reshape(-1, j), y.ravel(), init_score=X[..., 0].ravel().astype(float)), 200)
            q = (1 / (1 + np.exp(-(g.predict(XT[..., :j].reshape(-1, j), raw_score=True, num_threads=2) + XT[..., 0].ravel())))).reshape(k0.shape)
            s, pb = equal_area(k0, q, cat, np.array(t), 3)
            pw = boot(np.column_stack([((x - w) ** 2).sum(1) for x in (k0, q)]), np.array(t), blk=3)
            log(f"205b Day {d} ({len(t)} unseen days {t[0]}..{t[-1]}) {a}: MRGL+ {s[0, 0]:.3f} -> {s[1, 0]:.3f}, SLGT+ {s[0, 1]:.3f} -> {s[1, 1]:.3f}, .40 level {s[0, 2]:.3f} -> {s[1, 2]:.3f}, P(better) {pb:.0%}, warnings P(worse) {pw:.0%}"
                + (f" -> {'PASS' if pb >= .8 and s[1, :2].mean() > s[0, :2].mean() and s[1, 1] >= s[0, 1] and pw < .5 else 'FAIL'}" if a == "N1" and d == 4 else ""))
    (C.OUTPUT / "s205b.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def b3():
    from ero.categories import cat_of
    from scripts import s114_scorecard as S
    z, P = np.load(F), pps()
    _, UR, W = truth()
    REG = S.regions().astype(str)
    A, V, D = [], [], []
    TT = ("PP", "UFVS with reports", "warnings")
    sets = {"all": L, **{r: L & (REG == r) for r in np.unique(REG) if r}}
    sets["outside WEST other"] = L & (REG != "WEST other")
    for k in sorted(k for k in z.files if k.startswith("LIVE_impactov_")):
        s, d = k.split("_")[2:]
        v = day(s, int(d) - 1)
        if not (SPAN[0] <= v <= SPAN[1] and v in P and v in UR and v in W and "B3" + k[4:] in z.files):
            continue
        K = [np.where(L, cat_of(z[n]), 0) for n in (k, "B3" + k[4:])]
        T = {("PP", c): P[v] >= c for c in (1, 2, 3)} | {("UFVS with reports", 2): UR[v].astype(bool), ("warnings", 2): W[v].astype(bool)}
        A.append([[[[(x >= c) & t & m, (x >= c) & m, t & m, (x >= c) & (P[v] < 2) & m] for x in K] for (_, c), t in T.items()] for m in sets.values()])
        A[-1] = np.array([[[[q.sum() for q in x] for x in t] for t in m] for m in A[-1]], float)
        V.append(v)
        D.append(int(d))
    A, V, D, names = np.array(A), np.array(V), np.array(D), list(sets)
    n = np.array([np.datetime64(f"{v // 10000}-{v // 100 % 100:02d}-{v % 100:02d}").astype(int) for v in V])
    csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
    b = np.unique(n // 3, return_inverse=True)[1]
    pick = np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))

    def test(i, t, sel=slice(None)):
        Q = A[:, i, t][sel]
        S_ = np.stack([Q[b[sel] == j].sum(0) for j in range(b.max() + 1)])
        y = csi(S_[pick].sum(1))
        return csi(Q.sum(0)), float((y[:, 1] > y[:, 0]).mean()), float((y[:, 1] < y[:, 0]).mean()), Q.sum(0)
    log(f"198h: {len(V)} day-grids, valid {V.min()}..{V.max()}")
    for t, nm in enumerate(("MRGL+ vs PP", "SLGT+ vs PP", "MDT+ vs PP", "SLGT+ vs UFVS with reports", "SLGT+ vs warnings")):
        c, pb, pw, q = test(0, t)
        log(f"  {nm:27s} CSI {c[0]:.3f} -> {c[1]:.3f}, P(better) {pb:.0%}, P(worse) {pw:.0%} | right/drawn {q[0, 0]:.0f}/{q[0, 1]:.0f} -> {q[1, 0]:.0f}/{q[1, 1]:.0f}, observed {q[0, 2]:.0f}, false {q[0, 3]:.0f} -> {q[1, 3]:.0f}")
    for d in range(1, 6):
        c, pb, _, q = test(0, 1, D == d)
        log(f"  Day {d} SLGT+ vs PP {c[0]:.3f} -> {c[1]:.3f} (P(better) {pb:.0%}; drawn {q[0, 1]:.0f} -> {q[1, 1]:.0f})")
    for i, r in enumerate(names[1:], 1):
        c, pb, pw, q = test(i, 1)
        log(f"  {r:20s} SLGT+ vs PP {c[0]:.3f} -> {c[1]:.3f} (P(worse) {pw:.0%}; right/drawn {q[0, 0]:.0f}/{q[0, 1]:.0f} -> {q[1, 0]:.0f}/{q[1, 1]:.0f}, observed {q[0, 2]:.0f})")
    s, m, u, w, o = test(0, 1), test(0, 2), test(0, 3), test(0, 4), test(len(names) - 1, 1)
    d3 = min(float(np.diff(csi(A[(n < k) | (n > k + 2), 0, 1].sum(0)))[0]) for k in range(n.min(), n.max() + 1))
    R = {"a": s[0][1] > s[0][0] and s[1] >= .8 and d3 >= 0, "b": u[2] < .5 and w[2] < .5, "c": m[3][1, 3] <= 1.1 * m[3][0, 3] and m[0][1] >= m[0][0] - .01, "d": o[0][1] >= o[0][0] - .01}
    log(f"  smallest SLGT+ change with any 3 days removed {d3:+.4f}; rules { {k: bool(x) for k, x in R.items()} } -> {'PASS' if all(R.values()) else 'FAIL'}")
    (C.OUTPUT / "s198h.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"gather": gather, "nbm": nbm_, "b3": b3}[sys.argv[1]]()
