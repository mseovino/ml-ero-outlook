"""Section 198 (f): this season's archived runs replayed through the live code with the live models and with the candidate B3.
Everything is written to data/processed/s198/replay/<LIVE|B3>/<init>; output/live and models/ are only read.
    V2A_TAG=2run python -m scripts.s198d_replay run INIT [INIT ...]
    V2A_TAG=2run python -m scripts.s198d_replay score
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys

import numpy as np

from ero import config as C, grid
from scripts.s198_flash_refit import D

REP, CAND = D / "replay", D / "cand"
L = grid.land_mask()


def run(inits):
    from ero import plot, stack
    from scripts import hfa, impact_overlay as IO, live_impact_overlay as LI, live_modelb as MB
    from scripts.build_dryness import dryness_for
    from scripts.live_v12 import addon_A, eps_block
    from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows
    from scripts.s117_replay import stack_inputs
    plot.ero_map = MB.sev_map = lambda *a, **k: None
    rd = lambda p: json.loads(p.read_text(encoding="utf-8"))
    live0 = {"LOWRATE": MB.LOWRATE, "D45": MB.D45, "MODEL": IO.MODEL}
    _init_worker(PLAN[rd(hfa.MODEL_U)["base"]])
    for s in inits:
        init = dt.datetime.strptime(s, "%Y%m%d")
        arch = C.OUTPUT / "live" / s
        inp, rows = stack_inputs(init), base_rows(init)
        X45 = {}
        for d in (4, 5):
            eb = eps_block(init, d)
            r = rows[rows.day == d]
            if eb is None or r.empty:
                continue
            b = np.zeros((grid.NY, grid.NX), np.float32)
            b[r.iy.values, r.ix.values] = r.prob.values
            f = stack.v12_fields(init, d)
            X45[d] = np.hstack([stack.v12_design(plot.smooth_prob(b).ravel(), {k: v.ravel() for k, v in f.items()}), addon_A(init, d).reshape(-1, 3), eb])
        d30 = dryness_for(init)["d30"]
        with np.load(C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz") as z:
            aifs = {d: z[f"{d}_aifs_tot"] / 25.4 for d in (1, 2, 3) if f"{d}_aifs_tot" in z.files}
        par = []
        for arm, src in (("LIVE", C.MODELS), ("B3", CAND)):
            out = REP / arm / s
            out.mkdir(parents=True, exist_ok=True)
            m, e2 = rd(src / "stack_v20_hfa_u_2run.json"), rd(src / "stack_e2.json")
            for d, (X, Hu, _) in inp.items():
                p = np.where(L, stack.predict(m, d, np.hstack([X, Hu])).reshape(L.shape), 0).astype(np.float32)
                np.savez_compressed(out / f"day{d}_v20.npz", prob=p, stack=np.array(hfa.MODEL_U.name))
                f = arch / f"day{d}_v20.npz"
                if arm == "LIVE" and f.exists():
                    with np.load(f) as za:
                        par.append(f"D{d} {np.abs(p - za['prob']).max():.0e}" + ("" if "stack" in za.files and str(za["stack"]) == hfa.MODEL_U.name else "(other stack then)"))
            for d, X in X45.items():
                p = np.where(L, stack.predict(e2, d, X).reshape(L.shape), 0).astype(np.float32)
                np.savez_compressed(out / f"day{d}_v12e.npz", prob=p)
                f = arch / f"day{d}_v12e.npz"
                if arm == "LIVE" and f.exists():
                    with np.load(f) as za:
                        par.append(f"D{d} {np.abs(p - za['prob']).max():.0e}")
            MB.LOWRATE, MB.D45 = src / "lowrate_cal.json", src / "d45_fixes.json"
            IO.MODEL = LI.MODEL = src / "impact_overlay.json"
            try:
                MB.run(init, out, v12_dir=out, base="v20", v20_dir=out)
                LI.write(s, out, d30, aifs, "replay")
            finally:
                MB.LOWRATE, MB.D45 = live0["LOWRATE"], live0["D45"]
                IO.MODEL = LI.MODEL = live0["MODEL"]
        print(f"PARITY {s}: " + ", ".join(par), flush=True)


def score():
    from ero.categories import cat_of
    from scripts.fit_v12r import group_of
    from scripts.s198_flash_refit import flash_grids
    FL, T, PP = flash_grids(), {}, {}
    for f in sorted((D / "season").glob("ufvs_2026*.npz")):   # scripts/s194_ufvs_events.py pull
        with np.load(f) as z:
            T.update({int(k): z[k].astype(bool) | FL.get(int(k), np.zeros_like(L)) for k in z.files})
    st = {}
    for f in (C.PROCESSED / "pp_live").glob("2026*.npz"):
        with np.load(f) as z:
            PP[int(f.stem)] = np.where(z["cat"] > 4, 0, z["cat"])
            st[int(f.stem)] = str(z["status"])
    print("UFVS days", len(T), "| PP days", len(PP), {x: list(st.values()).count(x) for x in set(st.values())})
    reg = group_of(grid.LAT2D, grid.LON2D)
    acc, big, n = {}, [], 0
    for p in sorted((REP / "B3").iterdir()):
        s = p.name
        for d in range(1, 6):
            fs = [REP / a / s / f"day{d}_impactov.npz" for a in ("LIVE", "B3")]
            if not all(f.exists() for f in fs):
                continue
            v = int((dt.datetime.strptime(s, "%Y%m%d") + dt.timedelta(days=d - 1)).strftime("%Y%m%d"))
            G = [np.nan_to_num(np.load(f)["prob"]) for f in fs]
            K = [np.where(L, cat_of(g), 0) for g in G]
            n += 1
            for r in np.unique(reg[L]):
                rm = L & (reg == r)
                for c in (1, 2, 3):
                    a, b = ((k >= c) & rm for k in K)
                    if b.sum() - a.sum() >= 40 and b.sum() > 1.5 * a.sum() or a.sum() - b.sum() >= 40 and a.sum() > 1.5 * b.sum():
                        big.append(f"{s} D{d} {r} cat{c}+: {a.sum()} -> {b.sum()} cells" + (f", flooded cells inside {(a & T[v]).sum()} -> {(b & T[v]).sum()}" if v in T else "")
                                   + (f", PP cat{c}+ inside {(a & (PP[v] >= c)).sum()} -> {(b & (PP[v] >= c)).sum()}" if v in PP else ""))
            for tn, tr in (("UFVS with reports", {c: T[v] & L for c in (1, 2, 3)} if v in T else None),
                           ("PP live v5.3", {c: (PP[v] >= c) & L for c in (1, 2, 3)} if v in PP else None)):
                if tr is None:
                    continue
                for i, k in enumerate(K):
                    for c in (1, 2, 3):
                        f = k >= c
                        for dd in (d, "1-5"):
                            q = acc.setdefault((tn, dd, c), np.zeros((2, 3)))
                            q[i] += (f & tr[c]).sum(), f.sum(), tr[c].sum()
    print(f"{n} day-grids")
    for (tn, dd, c), q in sorted(acc.items(), key=str):
        h, f, o = q.T
        csi = h / np.maximum(f + o - h, 1)
        print(f"{tn:18s} D{dd} cat{c}+: CSI LIVE {csi[0]:.3f} -> B3 {csi[1]:.3f} | hit rate of cells {h[0] / max(f[0], 1):.2f} -> {h[1] / max(f[1], 1):.2f} | cells {int(f[0])} -> {int(f[1])} (obs {int(o[0])})")
    print("large area changes:", len(big))
    print("\n".join(big))


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else score()
