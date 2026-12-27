"""Section 301: Moderate areas that end up small are shown as Slight (plan in VALIDATION.md first). Reads saved files only.
    V2A_TAG=2run python -m scripts.s301_trust          -> output/s301.txt"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

PR, E6, KM = C.PROCESSED, 1e-6, 60.0
L = np.load(PR / "land.npy") if (PR / "land.npy").exists() else None
if L is None:
    from scripts.case_table import L
BOX = np.ones((3, 3))
near = lambda m, k: ndi.binary_dilation(m, BOX, iterations=k)
cool = lambda v: v // 100 % 100 not in (6, 7, 8, 9)


def groups(g):
    """Areas of Moderate boxes, grouped as the size rule of the live chain does (60 km): list of box masks."""
    m = (np.nan_to_num(g) >= .40 - E6) & L
    if not m.any():
        return []
    lab, n = ndi.label(grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=KM) & L, structure=BOX)
    return [a for a in ((lab == k) & m for k in range(1, n + 1)) if a.any()]


def trim(g, n, high=False):
    """Rule S(n) / S(n)h: (map, boxes changed)."""
    o, c = g.copy(), 0
    for a in groups(g):
        if a.sum() < n and not (high and np.nan_to_num(g)[a].max() >= .70 - E6):
            o[a], c = np.minimum(o[a], .399), c + int(a.sum())
    return o, c


def areas(M, P):
    """One row per Moderate area: valid, lead, boxes, right boxes, area right, a PP Slight near, peak; and per PP Moderate area: valid, lead, areas that touch it."""
    R, T = [], []
    for (v, d), g in M.items():
        p = P[v]
        n3, n2, lab = near((p >= 3) & L, 2), near((p >= 2) & L, 2), ndi.label((p >= 3) & L, BOX)
        G = groups(g)
        R += [(v, d, a.sum(), (a & (p >= 3)).sum(), (a & n3).any(), (a & n2).any(), np.nan_to_num(g)[a].max()) for a in G]
        for k in range(1, lab[1] + 1):
            q = lab[0] == k
            if q.sum() >= 3:
                T.append((v, d, max([a.sum() for a in G if (near(q, 2) & a).any()], default=0),
                          max([a.sum() if np.nan_to_num(g)[a].max() < .70 - E6 else 999 for a in G if (near(q, 2) & a).any()], default=0)))
    return np.array(R, float).reshape(-1, 7), np.array(T, float).reshape(-1, 4)


def sets():
    """{name: {(valid, lead): map}} and PP v5.6."""
    from scripts.case_table import everything
    from scripts.s253_ne_moderates import full_truth
    from scripts.s279_east_options import samples
    O, K, _, P0, _ = everything("data/processed/s300/site")
    P = {**P0, **full_truth()}
    put = lambda x: (lambda g: (g.__setitem__(L, x), g)[1])(np.zeros(L.shape))
    A = {"copy": {}, "fresh": {}}
    for d in (1, 2, 3):
        z = np.load(PR / "s273" / f"copy_{d}.npz")
        A["copy"].update({(int(v), d): put(g) for v, g, o in zip(z["v"], z["copy"], z["old"]) if o and int(v) in P})
        A["fresh"].update({(v, d): g for v, g in samples(d)["fresh"]})
    ok = lambda k: k[0] in P and k[0] <= 20261217 and k[1] <= 3
    A["own"] = {k: g for k, g in O.items() if ok(k)}
    A["own live"] = {k: g for k, g in A["own"].items() if K[k] == "live"}
    A["own Days 4-5"] = {k: g for k, g in O.items() if k[0] in P and k[0] <= 20261217 and k[1] >= 4}
    return A, P


def line(R, T, M, P, n, h):
    """Numbers of one rule from the area table."""
    k = (R[:, 2] >= n) | (h & (R[:, 6] >= .70 - E6))
    size = T[:, 3] if h else T[:, 2]
    pp = sum(int(((P[v] >= 3) & L).sum()) for v, _ in M)
    q, c = R[k], R[~k]
    had, still = (T[:, 2] > 0).sum(), (size >= max(n, 1)).sum()
    return dict(areas=len(q), right=q[:, 4].mean(), none=1 - q[:, 5].mean(), boxes=q[:, 2].sum(), rb=q[:, 3].sum(), keep=q[:, 3].sum() / max(R[:, 3].sum(), 1), hit=still / max(had, 1), touched=still,
                cut=c[:, 4].mean() if len(c) else np.nan, ncut=len(c), csi=q[:, 3].sum() / max(q[:, 2].sum() + pp - q[:, 3].sum(), 1))


def main():
    A, P = sets()
    out, N = [], {}
    f = lambda x: "  -" if np.isnan(x) else f"{x:4.0%}"
    for s, M in A.items():
        R, T = areas(M, P)
        for w, sel in (("all year", lambda v: True), ("Oct-May", cool), ("Jun-Sep", lambda v: not cool(v))):
            m = {k: g for k, g in M.items() if sel(k[0])}
            r, t = R[[sel(int(v)) for v in R[:, 0]]], T[[sel(int(v)) for v in T[:, 0]]]
            if not len(r):
                continue
            out.append(f"\n{s}, {w}: {len({v for v, _ in m})} valid days")
            for n, h in ((0, False), (4, False), (8, False), (15, False), (4, True), (8, True), (15, True)):
                x = N[s, w, n, h] = line(r, t, m, P, n, h)
                out.append(f"  {'as it is' if n == 0 else 'S(%d)%s' % (n, 'h' if h else ''):9s} areas {x['areas']:4d}, right {f(x['right'])}, no PP Slight near {f(x['none'])} | boxes {x['boxes']:5.0f}, right {x['rb']:5.0f} ({f(x['keep'])} kept) | PP areas touched {x['touched']:4d} ({f(x['hit'])} kept) | taken out {x['ncut']:3d}, right {f(x['cut'])} | threat {x['csi']:.4f}")
    out.append("")
    for n in (4, 8, 15):
        for h in (False, True):
            g = lambda s, w, k: N[s, w, n, h][k]
            b = N["copy", "all year", 0, False]
            x = N["copy", "all year", n, h]
            m = [x["right"] - b["right"] >= .10, x["keep"] >= .95, x["hit"] >= .95, x["cut"] < .5 * x["right"], x["csi"] >= b["csi"],
                 all(g(s, w, "keep") >= .95 and g(s, w, "cut") < .5 * g(s, w, "right") for s, w in (("copy", "Oct-May"), ("copy", "Jun-Sep"), ("own", "all year")))]
            out.append(f"S({n}){'h' if h else ''}: marks {['yes' if i else 'NO' for i in m]} => {'PASS' if all(m) else 'FAIL'}")
    print("\n".join(out))
    (C.OUTPUT / "s301.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
