"""Section 266: cool-season Slights without the AIGEFS, Moderates with it (VALIDATION.md 266, pre-registered).
    V2A_TAG=2run python -m scripts.s266_cool_slights replay INIT [INIT ..]   one 00Z run through the live code with the AIGEFS (A) and with it blank (M)
    V2A_TAG=2run python -m scripts.s266_cool_slights collect                 laptop and cloud replays -> data/processed/s266/fall.npz
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s266_cool_slights score    the rule, output/s266.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import base64
import contextlib
import datetime as dt
import io
import json
import subprocess
import sys

import numpy as np

from ero import config as C, grid

D, L, E6 = C.PROCESSED / "s266", grid.land_mask(), 1e-6
_load = np.load


class _View(dict):
    """An npz file held in memory (keys, .files, with-block)."""
    files = property(lambda self: list(self))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


@contextlib.contextmanager
def blank():
    """Every AIGEFS input missing, as on a night without it; nothing on disk is touched."""
    from ero import stack
    old, swap = stack.ai_path, {"v20_inputs_live_2run", "d45_inputs"}

    def load(p, *a, **k):
        z = _load(p, *a, **k)
        if getattr(p, "parent", None) is None or p.parent.name not in swap:
            return z
        with z:
            return _View({n: np.full_like(z[n], np.nan) if "ag_pk6" in n or "ag_peak6" in n else z[n] for n in z.files})
    stack.ai_path = lambda n, init: C.PROCESSED / "no_such_file.npz" if n == "aigefs" else old(n, init)
    np.load = load
    try:
        yield
    finally:
        stack.ai_path, np.load = old, _load


def replay(inits):
    from ero import plot, stack
    from scripts import hfa, live_impact_overlay as LI, live_modelb as MB
    from scripts.build_dryness import OUT, Dryness
    from scripts.live_v12 import addon_A, eps_block
    from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows
    from scripts.s117_replay import stack_inputs
    plot.ero_map = MB.sev_map = lambda *a, **k: None
    rd = lambda p: json.loads(p.read_text(encoding="utf-8"))
    m, e2, dry = rd(hfa.MODEL_U), rd(C.MODELS / "stack_e2.json"), None
    _init_worker(PLAN[m["base"]])
    for s in inits:
        init = dt.datetime.strptime(s, "%Y%m%d")
        if (OUT / f"{s}.npz").exists():
            d30 = _load(OUT / f"{s}.npz")["d30"]
        else:                                               # read only; dryness_for would rewrite the shared daily file
            dry = dry or Dryness()
            d30 = dry.grids(init)["d30"]
        ag, note = stack.ai_path("aigefs", init).exists(), []
        for arm in ("A", "M"):
            out = D / "replay" / arm / s
            out.mkdir(parents=True, exist_ok=True)
            with blank() if arm == "M" else contextlib.nullcontext():
                rows = base_rows(init)
                for d, (X, Hu, _) in stack_inputs(init).items():
                    p = np.where(L, stack.predict(m, d, np.hstack([X, Hu])).reshape(L.shape), 0).astype(np.float32)
                    np.savez_compressed(out / f"day{d}_v20.npz", prob=p, stack=np.array(hfa.MODEL_U.name))
                for d in (4, 5):
                    eb, r = eps_block(init, d), rows[rows.day == d]
                    if eb is None or r.empty:
                        continue
                    b = np.zeros(L.shape, np.float32)
                    b[r.iy.values, r.ix.values] = r.prob.values
                    f = stack.v12_fields(init, d)
                    X = np.hstack([stack.v12_design(plot.smooth_prob(b).ravel(), {k: v.ravel() for k, v in f.items()}), addon_A(init, d).reshape(-1, 3), eb])
                    np.savez_compressed(out / f"day{d}_v12e.npz", prob=np.where(L, stack.predict(e2, d, X).reshape(L.shape), 0).astype(np.float32))
                with np.load(C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz") as z:
                    aifs = {d: z[f"{d}_aifs_tot"] / 25.4 for d in (1, 2, 3) if f"{d}_aifs_tot" in z.files}
                MB.run(init, out, v12_dir=out, base="v20", v20_dir=out)
                LI.write(s, out, d30, aifs, "replay")
        for d in range(1, 6):
            a, b = (D / "replay" / x / s / f"day{d}_impactov.npz" for x in "AM")
            if a.exists() and b.exists():
                a, b = (np.nan_to_num(_load(x)["prob"]) for x in (a, b))
                note.append(f"D{d} S {(a >= .15).sum()} -> {(b >= .15).sum()}")
        print(f"DONE {s}: AIGEFS there {ag}; " + ", ".join(note), flush=True)


def pack(inits):
    """The finished maps of some runs as one text block (cloud runner)."""
    o = {}
    for s in inits:
        for arm in "AM":
            for p in sorted((D / "replay" / arm / s).glob("day[1-5]_impactov.npz")):
                o[f"{arm}_{s}_{p.name[3]}"] = np.nan_to_num(_load(p)["prob"]).astype(np.float32)
    b = io.BytesIO()
    np.savez_compressed(b, **o)
    print("NPZ_BEGIN\n" + base64.b64encode(b.getvalue()).decode() + "\nNPZ_END")


if __name__ == "__main__" and sys.argv[1] in ("replay", "pack"):
    {"replay": replay, "pack": pack}[sys.argv[1]](sys.argv[2:])
