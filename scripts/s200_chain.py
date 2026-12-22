"""Section 200: the Day 2 candidate through the unchanged live chain (maps, gates, impact step), next to the live rebuild.
Needs data/processed/s198/replay/LIVE/<init> (s198d_replay run) and data/processed/s200/day2.npz (s200 stepb).
    V2A_TAG=2run python -m scripts.s200_chain INIT [INIT ...]   -> data/processed/s200/chain/<LIVE|CAND>/<init>/day2_impactov.npz"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import shutil
import sys

import numpy as np

from ero import config as C, grid

S, REP = C.PROCESSED / "s200", C.PROCESSED / "s198" / "replay" / "LIVE"


def main(inits):
    from ero import plot
    from scripts import live_impact_overlay as LI, live_modelb as MB
    from scripts.build_dryness import dryness_for
    plot.ero_map = MB.sev_map = lambda *a, **k: None
    G, L = np.load(S / "day2.npz"), grid.land_mask()
    for s in inits:
        if f"CAND_{s}" not in G.files:
            print(f"CHAIN {s}: no candidate grid", flush=True)
            continue
        init = dt.datetime.strptime(s, "%Y%m%d")
        d30 = dryness_for(init)["d30"]
        with np.load(C.PROCESSED / "v20_inputs_live_2run" / f"{s}.npz") as z:
            aifs = {d: z[f"{d}_aifs_tot"] / 25.4 for d in (1, 2, 3) if f"{d}_aifs_tot" in z.files}
        for arm in ("LIVE", "CAND"):
            out = S / "chain" / arm / s
            out.mkdir(parents=True, exist_ok=True)
            for f in [*REP.joinpath(s).glob("day*_v20.npz"), *REP.joinpath(s).glob("day*_v12e.npz")]:
                shutil.copy(f, out / f.name)
            if arm == "CAND":
                with np.load(out / "day2_v20.npz") as z:
                    stk = z["stack"]
                np.savez_compressed(out / "day2_v20.npz", prob=np.where(L, G[f"CAND_{s}"], 0).astype(np.float32), stack=stk)
            MB.run(init, out, v12_dir=out, base="v20", v20_dir=out)
            LI.write(s, out, d30, aifs, "replay")
        a = np.nan_to_num(np.load(REP / s / "day2_impactov.npz")["prob"])
        b, c = (np.nan_to_num(np.load(S / "chain" / k / s / "day2_impactov.npz")["prob"]) for k in ("LIVE", "CAND"))
        print(f"CHAIN {s}: live rerun vs replay max {np.abs(a - b).max():.0e}; Day 2 cells 15%+ {int((b >= .15).sum())} -> {int((c >= .15).sum())}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
