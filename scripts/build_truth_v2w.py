"""Truth v2w (VALIDATION.md section 36): masked UFVS with Stage IV > 5-yr ARI-only hits removed in the cool-season West.

A cell is dropped when the region group is WEST, the valid month is Oct-May, and the cell verified in the masked full
UFVS but neither in ST4 > FFG (masked) nor in the reports layers (LSR flash/regular, USGS). Everything else unchanged.
    python -m scripts.build_truth_v2w   -> data/processed/ufvs_v2w_masked.npz
"""
import numpy as np

from ero import config as C, grid
from scripts.fit_v12r import group_of

OUT = C.PROCESSED / "ufvs_v2w_masked.npz"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def main():
    full, ffg, rep = (np.load(C.PROCESSED / f"{n}.npz") for n in ("ufvs_v2_masked", "ufvs_ffg_masked", "ufvs_reports"))
    assert (full["dates"] == ffg["dates"]).all() and (full["dates"] == rep["dates"]).all()
    west = group_of(grid.LAT2D, grid.LON2D) == "WEST"
    obs = full["obs"].astype(bool).copy()
    dropped = 0
    for k, v in enumerate(full["dates"]):
        if (int(v) // 100) % 100 not in COOL:
            continue
        drop = obs[k] & west & ~ffg["obs"][k].astype(bool) & ~rep["obs"][k].astype(bool)
        dropped += int(drop.sum())
        obs[k] &= ~drop
    before = int(full["obs"].astype(bool)[:, west].sum())
    np.savez_compressed(OUT, dates=full["dates"], obs=obs.astype(np.uint8))
    print(f"{OUT}: dropped {dropped} West cool-season ARI-only cell-days of {before} West verified cell-days "
          f"(all months); CONUS verified {int(full['obs'].astype(bool).sum())} -> {int(obs.sum())}")


if __name__ == "__main__":
    main()
