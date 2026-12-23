"""Section 222: the REFS FFG step applied last, to the finished Days 1-2 outlook (VALIDATION.md 222; a lead only).
    V2A_TAG=2run python -m scripts.s222_last"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json

import numpy as np

from ero import config as C
from ero.categories import cat_of
from scripts import impact_overlay as IO
from scripts import s212_seats as S
from scripts.build_dryness import OUT, Dryness
from scripts.early_detect_smallarea import small_rule
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s178_refit_below_mdt import chain, regime
from scripts.s200_score import truth
from scripts.s213_final import ini
from scripts.s215_prob import adjust, part

IY, IX, L = S.IY, S.IX, S.L


def finished(z, fall, P, W, d, model, dry, SV):
    """{valid: finished live probability}, as s213_final.score."""
    V = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("CAND") and k.endswith(f"_{d}"))
    warm, G = [v for v in V if v <= 20260930 and v in P and v in W], {}
    AI = aifs_grids([(v, d) for v in warm])
    for v in warm:
        si = ini(v, d)
        f = OUT / f"{si}.npz"
        d30 = np.load(f)["d30"] if f.exists() else dry.grids(dt.datetime.strptime(si, "%Y%m%d"))["d30"]
        c = IO.calibrate(small_rule(z[f"LIVE_{v}_{d}"].copy()), d, v, d30, model)
        G[v] = np.nan_to_num(chain(c, small_rule(z[f"LIVE_{v}_{d}"].copy()), AI.get((v, d)), SV.get((v, d)), d, model, regime(int(si), d, L)))
    for v in V:
        k = f"null_{ini(v, d)}_{d}"
        if 20261014 <= v <= 20261219 and v in P and v in W and k in fall.files:
            G[v] = np.nan_to_num(fall[k])
    return G


def remap(e, p, V):
    """Values e onto the distribution of p, from the same season's other months."""
    m, q = np.array([part(v) for v in V]), np.zeros_like(p)
    for k in np.unique(m):
        t = (m != k) & np.char.endswith(m, k[-1])
        r, g = np.sort(e[t].ravel()), np.sort(p[t].ravel())
        q[m == k] = np.interp(np.searchsorted(r, e[m == k]) / len(r), np.linspace(0, 1, len(g)), g)
    return q


def score(G, R0, P, W, d, out):
    """Arms Z1 / Z2 against the finished maps G {valid: grid}, rules 213 (a)-(e); appends to out."""
    vs = np.array([v for v in sorted(G) if f"F{d}_{v}" in R0.files])
    p, F = np.stack([G[v][IY, IX] for v in vs]).astype(float), np.stack([R0[f"F{d}_{v}"] for v in vs]).astype(float)
    y = np.zeros_like(p)
    e = adjust(S.lgt(np.maximum(p, .002)), F[..., None], y, list(vs), False, [2.3])[0] + 1e-6 * p
    low = p < .40
    Z1 = remap(e, p, vs)
    e2 = np.where(low, e, 50 + p)                     # MDT / HIGH keep their place above everything else
    Z2 = np.where(low, np.minimum(remap(e2, p, vs), .399), p)
    c = lambda x: np.stack([np.where(L, cat_of(g), 0)[IY, IX] for g in full(x)])
    cats = [c(q) for q in (p, Z1, Z2)]
    PP, WW = np.stack([P[v][IY, IX] for v in vs]), np.stack([W[v][IY, IX] for v in vs]).astype(bool)
    N = np.array([[[((k[i] >= t) & (PP[i] >= t)).sum(), (k[i] >= t).sum(), (PP[i] >= t).sum(), ((k[i] >= t) & (PP[i] < 2)).sum()] for t in (1, 2, 3)] + [[((k[i] >= 2) & WW[i]).sum(), (k[i] >= 2).sum(), WW[i].sum(), 0]]
                  for i in range(len(vs)) for k in cats], float).reshape(len(vs), 3, 4, 4)
    csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
    b = np.unique([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v in vs], return_inverse=True)[1]
    Y = csi(np.stack([N[b == j].sum(0) for j in range(b.max() + 1)])[np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))].sum(1))
    parts = (("all", vs > 0), ("warm", vs < 20261001), ("cool", vs > 20261001))
    for a, n in ((1, "Z1"), (2, "Z2")):
        pb, cs = (Y[:, a] > Y[:, 0]).mean(0), []
        for nm, k in parts:
            q = N[k].sum(0)
            cs.append(csi(q)[[0, a]])
            out.append(f"{n} Day {d} {nm} ({k.sum()} days): " + " | ".join(f"{h} {csi(q)[0, j]:.3f} -> {csi(q)[a, j]:.3f}, drawn {q[0, j, 1]:.0f} -> {q[a, j, 1]:.0f} (observed {q[0, j, 2]:.0f})" for j, h in enumerate(("MRGL+", "SLGT+", "MDT+")))
                       + f" | false MDT {q[0, 2, 3]:.0f} -> {q[a, 2, 3]:.0f} | SLGT+ vs warnings {csi(q)[0, 3]:.3f} -> {csi(q)[a, 3]:.3f}")
        T, c0 = N.sum(0), cs[0]
        pc = [float((lambda q: (q[:, a] > q[:, 0]).mean())(csi(np.stack([N[k][b[k] == j].sum(0) for j in np.unique(b[k])])[np.random.default_rng(0).integers(0, len(np.unique(b[k])), (4000, len(np.unique(b[k]))))].sum(1))[..., 1])) for _, k in parts[1:]]
        R = {"a": c0[1, 1] > c0[0, 1] and pb[1] >= .9, "b": c0[1, 0] >= c0[0, 0] - .002 and c0[1, 2] >= c0[0, 2] - .010, "c": T[a, 2, 3] <= 1.1 * T[0, 2, 3], "d": all(x[1, 1] >= x[0, 1] - .003 for x in cs[1:]), "e": pb[3] > .5}
        out.append(f"   P(better) MRGL+ {pb[0]:.0%}, SLGT+ {pb[1]:.0%} (warm {pc[0]:.0%}, cool {pc[1]:.0%}), MDT+ {pb[2]:.0%}, warnings {pb[3]:.0%}; { {k: bool(x) for k, x in R.items()} } -> {'PASS (lead only)' if all(R.values()) else 'FAIL'}")


def main():
    D = C.PROCESSED / "s216x"
    z, fall, R0, W, out = np.load(D / "cand.npz"), np.load(D / "fall.npz"), np.load(C.PROCESSED / "s215" / "refs.npz"), truth()[2], []
    P = S.pp(sorted({int(k.split("_")[1]) for k in z.files}))
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    dry, SV = Dryness(), sev_grids()
    for d in (1, 2):
        G = finished(z, fall, P, W, d, model, dry, SV)
        score(G, R0, P, W, d, out)
    print("\n".join(out))
    (C.OUTPUT / "s222.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def full(x):
    for r in x:
        g = np.zeros(L.shape)
        g[IY, IX] = r
        yield g


if __name__ == "__main__":
    main()
