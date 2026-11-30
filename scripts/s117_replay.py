"""Section 117 out-of-sample replay: re-predict the Days 1-3 v2.0 stack for archived live runs from their archived inputs,
with the deployed U2 stack (parity check against the archived day{d}_v20.npz) and with a candidate stack, then run the
rest of the live first-guess chain (scripts/live_modelb.run) into a scratch folder. Nothing in output/live is touched.
    python -m scripts.s117_replay CANDIDATE_STACK.json OUT_DIR [first_init last_init]
"""
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from ero import config as C, grid, plot, stack
from scripts.fit_v20 import NAMES, columns
from scripts.live_v12 import addon_A
from scripts.predict_base_2026 import PLAN, _init_worker, one as base_rows

L = grid.land_mask()


def stack_inputs(init):
    """{day: (X, H_u)} for an archived init, as scripts/live_v20.run builds them (2-run variant, 00Z)."""
    from scripts import hfa
    s = f"{init:%Y%m%d}"
    f = np.load(C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz")
    rows = base_rows(init)
    out = {}
    for day in (1, 2, 3):
        r = rows[rows.day == day]
        base = np.zeros((grid.NY, grid.NX), np.float32)
        base[r.iy.values, r.ix.values] = r.prob.values
        base = plot.smooth_prob(base)
        fl = stack.v12_fields(init, day)
        X12 = np.hstack([stack.v12_design(base.ravel(), {k: v.ravel() for k, v in fl.items()}), addon_A(init, day).reshape(-1, 3)])
        g = lambda k: f[f"{day}_{k}"].ravel() if f"{day}_{k}" in f.files else None
        X = np.hstack([X12, columns(g, day, grid.NY * grid.NX)])
        H, st = hfa.live_columns(init, day, C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz")
        off = X12.shape[1]
        iy0, ix0 = np.divmod(np.arange(grid.NY * grid.NX), grid.NX)
        Hu = np.hstack([H, hfa.urban_columns(iy0, ix0, X[:, off + NAMES.index("r_aifs_pk6")], X[:, off + NAMES.index("r_ag_pk6")])])
        out[day] = (X, Hu, st)
    return out


def main():
    from scripts import hfa, live_modelb
    cand = json.loads(Path(sys.argv[1]).read_text())
    outd = Path(sys.argv[2])
    a = dt.datetime.strptime(sys.argv[3], "%Y%m%d") if len(sys.argv) > 3 else dt.datetime(2026, 10, 14)
    b = dt.datetime.strptime(sys.argv[4], "%Y%m%d") if len(sys.argv) > 4 else dt.datetime(2026, 11, 9)
    cur = json.loads(hfa.MODEL_U.read_text())
    if cand.get("rq") and cand.get("own_maps", True):  # the candidate's own low-rate maps (refitted on its out-of-fold v2.0, as at deployment)
        live_modelb.LOWRATE = hfa.MAPS_RQ
    _init_worker(PLAN[cur["base"]])
    init = a
    while init <= b:
        s = f"{init:%Y%m%d}"
        live = C.OUTPUT / "live" / s
        if not (live / "day1_v20.npz").exists() or not (C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz").exists():
            print(f"{s}: skipped (no archive / inputs)", flush=True)
            init += dt.timedelta(days=1)
            continue
        try:
            inp = stack_inputs(init)
        except Exception as e:
            print(f"{s}: inputs failed ({str(e)[:120]})", flush=True)
            init += dt.timedelta(days=1)
            continue
        od = outd / s
        if od.exists():
            shutil.rmtree(od)
        shutil.copytree(live, od)  # scratch copy of the archived run; only v20 / modelb files are replaced below
        par = {}
        for day, (X, Hu, st) in inp.items():
            arch = np.load(live / f"day{day}_v20.npz")
            used = str(arch["stack"]) if "stack" in arch.files else ""
            pu = np.where(L, stack.predict(cur, day, np.hstack([X, Hu])).reshape(grid.NY, grid.NX), 0).astype(np.float32)
            par[day] = (float(np.max(np.abs(pu - arch["prob"]))), used)
            Hc = np.hstack([Hu, hfa.rq_columns(init, day)]) if cand.get("rq") else Hu
            pc = np.where(L, stack.predict(cand, day, np.hstack([X, Hc])).reshape(grid.NY, grid.NX), 0).astype(np.float32)
            if used != hfa.MODEL_U.name:  # that day ran another stack live (fallback / seasonal): keep it unchanged
                pc = arch["prob"]
            np.savez_compressed(od / f"day{day}_v20.npz", prob=pc, stack=np.array("candidate"))
        for d in range(1, 6):
            for suffix in ("modelb20", "impactov"):
                for f in od.glob(f"day{d}_{suffix}*"):
                    f.unlink()
        live_modelb.run(init, od, v12_dir=od, base="v20", v20_dir=od)
        print(f"{s}: parity U2 vs archive " + ", ".join(f"D{d} {v:.1e} ({u})" for d, (v, u) in par.items()), flush=True)
        init += dt.timedelta(days=1)


if __name__ == "__main__":
    main()
