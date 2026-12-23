"""Section 213: RRFS on Day 1 (arm A) and the REFS mean on Day 2 (arm BR) through the final outlook (VALIDATION.md 213, pre-registered).
    V2A_TAG=2run python -m scripts.s213_final cand                  candidate raw first guesses on the live distribution -> data/processed/s213/cand.npz
    V2A_TAG=2run python -m scripts.s213_final replay INIT [INIT..]  the live code with only the first guess swapped (after s198d_replay run INIT)
    V2A_TAG=2run python -m scripts.s213_final score                 the rules, output/s213.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys

import numpy as np

from ero import config as C, grid

D = C.PROCESSED / os.environ.get("S213_SET", "s213")      # section 216: s216x, s216y
D.mkdir(exist_ok=True)
L = grid.land_mask()
IY, IX = np.nonzero(L)
REP = C.PROCESSED / "s198" / "replay" / "LIVE"
ARM = {1: "A", 2: "BR"}
ini = lambda v, d: f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}"


def cand():
    from scripts import s212_seats as S
    z, out = np.load(S.D / "arms.npz"), {}
    for d, a in ARM.items():
        V = sorted(int(k.split("_")[1]) for k in z.files if k.startswith(f"{a}{d}_"))
        p = np.stack([z[f"L{d}_{v}"] for v in V]).astype(float)
        m = S.MODEL["days"][str(d)]
        cx, cy = np.array(m["calib_x"]), np.array(m["calib_y"])
        u, i = np.unique(cy, return_index=True)
        lo = lambda x: np.log(np.clip(x, 1e-7, 1 - 1e-7) / (1 - np.clip(x, 1e-7, 1 - 1e-7)))
        r = lo(p) + lo(np.stack([z[f"y{a}{d}_{v}"] for v in V]).astype(float)) - lo(np.interp(p, u, cx[i]))
        mo, q = np.array(V) // 100, np.zeros_like(p)
        for k in np.unique(mo):
            ref, tgt = np.sort(r[mo != k].ravel()), np.sort(p[mo != k].ravel())
            q[mo == k] = np.interp(np.searchsorted(ref, r[mo == k]) / len(ref), np.linspace(0, 1, len(tgt)), tgt)
        for v, x, y in zip(V, p, q):
            for n, t in (("LIVE", x), ("CAND", y)):
                g = np.zeros(L.shape, np.float32)
                g[IY, IX] = t
                out[f"{n}_{v}_{d}"] = g
        print(f"Day {d}: {len(V)} days; cells >= .05/.15/.40 live {[int((p >= t).sum()) for t in (.05, .15, .4)]}, candidate {[int((q >= t).sum()) for t in (.05, .15, .4)]}")
    np.savez_compressed(D / "cand.npz", **out)
    np.savez_compressed(D / "cand_fall.npz", **{k: x for k, x in out.items() if k[:4] == "CAND" and k.split("_")[1] >= "20261110"})


def replay(inits):
    from ero import plot
    from scripts import hfa, live_impact_overlay as LI, live_modelb as MB
    plot.ero_map = MB.sev_map = lambda *a, **k: None
    f = D / "cand.npz"
    z = np.load(f if f.exists() else D / "cand_fall.npz")
    for s in inits:
        init, out, src = dt.datetime.strptime(s, "%Y%m%d"), D / "replay" / s, REP / s
        out.mkdir(parents=True, exist_ok=True)
        if f.exists():      # on the laptop: never rewrite the shared Stage IV file
            from scripts.build_dryness import OUT, Dryness
            d30 = np.load(OUT / f"{s}.npz")["d30"] if (OUT / f"{s}.npz").exists() else Dryness().grids(init)["d30"]
        else:
            from scripts.build_dryness import dryness_for
            d30 = dryness_for(init)["d30"]
        with np.load(C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz") as q:
            aifs = {d: q[f"{d}_aifs_tot"] / 25.4 for d in (1, 2, 3) if f"{d}_aifs_tot" in q.files}
        par = []
        for n in ("null", "cand"):
            o = out / n
            o.mkdir(exist_ok=True)
            for d in (1, 2, 3):
                p = np.load(src / f"day{d}_v20.npz")["prob"]
                k = f"CAND_{f'{init + dt.timedelta(days=d - 1):%Y%m%d}'}_{d}"
                if n == "cand" and k in z.files:
                    p = z[k]
                np.savez_compressed(o / f"day{d}_v20.npz", prob=p.astype(np.float32), stack=np.array(hfa.MODEL_U.name))
            for d in (4, 5):
                if (src / f"day{d}_v12e.npz").exists():
                    (o / f"day{d}_v12e.npz").write_bytes((src / f"day{d}_v12e.npz").read_bytes())
            MB.run(init, o, v12_dir=o, base="v20", v20_dir=o)
            LI.write(s, o, d30, aifs, "replay")
        for d in (1, 2, 3):
            a, b = (np.nan_to_num(np.load(x / f"day{d}_impactov.npz")["prob"]) for x in (src, out / "null"))
            par.append(f"D{d} {np.abs(a - b).max():.0e}")
        print(f"NULL {s}: " + ", ".join(par), flush=True)


def score():
    from ero.categories import cat_of
    from scripts import impact_overlay as IO
    from scripts.build_dryness import OUT, Dryness
    from scripts.early_detect_smallarea import small_rule
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s178_refit_below_mdt import chain, regime
    from scripts.s200_score import truth
    from scripts.s212_seats import pp
    z, fall = np.load(D / "cand.npz"), np.load(D / "fall.npz")
    W, out = truth()[2], []
    P = pp(sorted({int(k.split("_")[1]) for k in z.files}))
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    dry, SV = Dryness(), sev_grids()
    for d in (2,) if D.name == "s216y" else (1, 2):
        V = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("CAND") and k.endswith(f"_{d}"))
        warm = [v for v in V if v <= 20260930 and v in P and v in W]
        AI = aifs_grids([(v, d) for v in warm])

        def final(g, v):
            si = ini(v, d)
            f = OUT / f"{si}.npz"
            d30 = np.load(f)["d30"] if f.exists() else dry.grids(dt.datetime.strptime(si, "%Y%m%d"))["d30"]
            g = small_rule(g.copy())
            c = IO.calibrate(g, d, v, d30, model)
            return np.where(L, cat_of(np.nan_to_num(chain(c, g, AI.get((v, d)), SV.get((v, d)), d, model, regime(int(si), d, L)))), 0)
        G = {v: [final(z[f"{n}_{v}_{d}"], v) for n in ("LIVE", "CAND")] for v in warm}
        for v in V:
            k = f"_{ini(v, d)}_{d}"
            if 20261014 <= v <= 20261219 and v in P and v in W and "null" + k in fall.files:
                G[v] = [np.where(L, cat_of(fall[n + k]), 0) for n in ("null", "cand")]
        vs = np.array(sorted(G))
        N = np.array([[[((k >= c) & (P[v] >= c) & L).sum(), ((k >= c) & L).sum(), ((P[v] >= c) & L).sum(), ((k >= c) & (P[v] < 2) & L).sum()] for c in (1, 2, 3)] + [[((k >= 2) & W[v] & L).sum(), ((k >= 2) & L).sum(), (W[v] & L).sum(), 0]]
                       for v in vs for k in G[v]], float).reshape(len(vs), 2, 4, 4)
        csi = lambda c: c[..., 0] / np.maximum(c[..., 1] + c[..., 2] - c[..., 0], 1)
        b = np.unique([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v in vs], return_inverse=True)[1]
        Y = csi(np.stack([N[b == j].sum(0) for j in range(b.max() + 1)])[np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))].sum(1))
        pb, T, cs = (Y[:, 1] > Y[:, 0]).mean(0), N.sum(0), []
        for nm, k in (("all", vs > 0), ("warm", vs < 20261001), ("cool", vs > 20261001), *((str(m), vs // 100 == m) for m in np.unique(vs // 100))):
            c = N[k].sum(0)
            cs.append(csi(c))
            out.append(f"Day {d} {nm} ({k.sum()} days): " + " | ".join(f"{n} {csi(c)[0, j]:.3f} -> {csi(c)[1, j]:.3f}, drawn {c[0, j, 1]:.0f} -> {c[1, j, 1]:.0f} (observed {c[0, j, 2]:.0f})" for j, n in enumerate(("MRGL+", "SLGT+", "MDT+")))
                       + f" | false MDT {c[0, 2, 3]:.0f} -> {c[1, 2, 3]:.0f} | SLGT+ vs warnings {csi(c)[0, 3]:.3f} -> {csi(c)[1, 3]:.3f}")
        c = cs[0]
        R = {"a": c[1, 1] > c[0, 1] and pb[1] >= .9, "b": c[1, 0] >= c[0, 0] - .002 and c[1, 2] >= c[0, 2] - .010, "c": T[1, 2, 3] <= 1.1 * T[0, 2, 3], "d": all(x[1, 1] >= x[0, 1] - .003 for x in cs[1:3]), "e": pb[3] > .5}
        out.append(f"   P(better) MRGL+ {pb[0]:.0%}, SLGT+ {pb[1]:.0%}, MDT+ {pb[2]:.0%}, warnings {pb[3]:.0%}; { {k: bool(x) for k, x in R.items()} } -> {'PASS' if all(R.values()) else 'FAIL'}")
        j = np.argsort(N[:, 1, 1, 0] - N[:, 0, 1, 0] - .5 * (N[:, 1, 1, 1] - N[:, 0, 1, 1]))
        out.append("   days most changed (SLGT+ hits, cells drawn): worst " + "; ".join(f"{vs[i]} {N[i, 0, 1, 0]:.0f}/{N[i, 0, 1, 1]:.0f} -> {N[i, 1, 1, 0]:.0f}/{N[i, 1, 1, 1]:.0f}" for i in j[:4]) + " | best " + "; ".join(f"{vs[i]} {N[i, 0, 1, 0]:.0f}/{N[i, 0, 1, 1]:.0f} -> {N[i, 1, 1, 0]:.0f}/{N[i, 1, 1, 1]:.0f}" for i in j[::-1][:4]))
    print("\n".join(out))
    (C.OUTPUT / f"{D.name}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    replay(sys.argv[2:]) if sys.argv[1] == "replay" else globals()[sys.argv[1]]()
