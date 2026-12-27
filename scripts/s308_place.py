"""Section 308: East Oct-May Days 1-2 Moderates placed by the coverage forecast of 307 (VALIDATION.md 308, plan committed first).
    V2A_TAG=2run python -m scripts.s308_place          -> output/s308.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts.s306_storms import L, N8, REG
from scripts.s306b_map import E6, areas
from scripts.s307_coverage import D, chances

lgt = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def main():
    from scripts.s253_ne_moderates import full_truth
    from scripts.s279_east_options import samples
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s308.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    T, H, Y = full_truth(), chances(), {}
    for d in (1, 2):
        z = np.load(D / f"boxes_{d}.npz")
        v, i, p = z["v"], z["i"], z["p"][1].astype(float)
        e = np.flatnonzero(np.diff(v, prepend=-1, append=-1))
        for a, b in zip(e[:-1], e[1:]):
            g = np.zeros(L.size)
            g[i[a:b]] = p[a:b]
            Y[int(v[a]), d] = g.reshape(L.shape)
    K, own, sc, tr, ins = [], [], [], [], []
    for d in (1, 2):
        for s, days in samples(d).items():
            for v, g in days if s != "copy2" else []:
                if v > 20261217 or (v, d) not in H or (v, d) not in Y:
                    continue
                q, st = np.full(L.shape, np.nan), np.zeros(L.shape, bool)
                for m, c in H[v, d]:
                    q = np.where(m & L, np.fmax(q, lgt(c)), q)
                    st |= m
                K.append(({"fresh": 0, "copy": 1, "ours": 2}[s], v, d))
                own.append(np.nan_to_num(np.asarray(g, float))[REG])
                sc.append((q + lgt(Y[v, d]))[REG])
                ins.append((st & L)[REG])
                tr.append((T[v] >= 3)[REG])
    K, own, sc, tr, ins = np.array(K), np.stack(own), np.stack(sc), np.stack(tr), np.stack(ins)
    sm, ar = K[:, 0], [areas(np.where(REG, T[v] >= 3, False)) for _, v, _ in K]
    lo = lgt(own)
    ok = ins | (own >= .25 - E6)
    a, b = np.isfinite(sc) & ok, ok
    zs, zo = (sc - sc[a].mean()) / sc[a].std(), (lo - lo[b].mean()) / lo[b].std()
    zs = np.where(np.isfinite(zs), zs, np.nanmin(zs))
    A = {"N": np.where(own >= .40 - E6, 1e3 + own, own), "R": np.where(np.isfinite(sc), sc, -99), "M": np.where(ok, zs + zo, -99)}
    def draw(x, share):
        m = np.zeros_like(tr)
        for s in (0, 1, 2):
            j = np.flatnonzero(sm == s)
            n = int(round((own[j] >= .40 - E6).sum() * share))
            f = x[j].ravel()
            q = np.zeros(f.size, bool)
            q[np.argsort(-f, kind="stable")[:n]] = True
            m[j] = q.reshape(len(j), -1)
        return m
    B = {n: draw(x, 1) for n, x in A.items()} | {n + "-": draw(x, .5) for n, x in A.items()}
    def touched(m, j):
        n = 0
        for r in j:
            g = np.zeros(L.shape, bool)
            g[REG] = m[r]
            n += sum((ndi.binary_dilation(q, N8, 2) & g).any() for q in ar[r])
        return n
    wk = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() // 7 for v in K[:, 1]])
    for n, j in (("fresh 2021-24", np.flatnonzero(sm == 0)), ("copy 2024-25", np.flatnonzero(sm == 1)), ("OUR OWN MAPS", np.flatnonzero(sm == 2)), ("  2025-26", np.flatnonzero((sm == 2) & (K[:, 1] < 20260901))), ("  fall 2026", np.flatnonzero((sm == 2) & (K[:, 1] > 20260901)))):
        say(f"{n} ({len(j)} maps, {sum(len(ar[r]) for r in j)} PP areas, {tr[j].sum()} PP boxes)")
        for k, m in B.items():
            r = (m[j] & tr[j]).sum()
            say(f"    {k:3s} boxes {m[j].sum():5d}, right {r:4d} ({r / max(m[j].sum(), 1):3.0%}), score {1.5 * r - .5 * m[j].sum():7.1f}, areas touched {touched(m, j)}, maps with a Moderate {m[j].any(1).sum()}, of them with none right {(m[j].any(1) & ~(m[j] & tr[j]).any(1)).sum()}")
    j = sm < 2
    u, inv = np.unique(wk[j], return_inverse=True)
    W = np.random.default_rng(0).integers(0, len(u), (4000, len(u)))
    f = lambda m: np.bincount(inv, (m[j] & tr[j]).sum(1) * 1.5 - .5 * m[j].sum(1))[W].sum(1)
    say("older maps, whole weeks drawn: " + ", ".join(f"{x} above {y} in {np.mean(f(B[x]) > f(B[y])):.0%}" for x, y in (("R", "N"), ("M", "N"), ("R-", "N-"), ("M-", "N-"))))
    say("\nour own maps, boxes (right), maps where any arm has 5 or more")
    for r in np.flatnonzero(sm == 2):
        if max(B[k][r].sum() for k in B) >= 5:
            say(f"    {K[r, 1]} Day {K[r, 2]} PP {tr[r].sum():3d}: " + "  ".join(f"{k} {B[k][r].sum()} ({(B[k][r] & tr[r]).sum()})" for k in B))


if __name__ == "__main__":
    main()
