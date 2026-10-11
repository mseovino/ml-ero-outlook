"""Verification audit, part 5: do our code paths agree with each other?

a) Live scoring's truth construction (scripts/score_live.truths logic, without its re-download step) vs the stored
   masked truths used by the backtests, for the last stored days.
b) The viewer's provisional truth (ero/provisional.py, own download copy) vs the stored unmasked truth for days that are
   final (no frozen mask in the viewer, by design).
c) Live v1.2 reproducibility: re-run live_v12 for the 00Z Oct 9 and Oct 10 2026 inits into a scratch folder and compare
   with the archived day{N}_v12.npz.
d) Brier/BSS unit checks on synthetic data and the live scorer's formula.
    python -m scripts.audit_pipelines
"""
import datetime as dt
import tempfile
from pathlib import Path

import numpy as np

from ero import config as C, grid, provisional, ptype, ufvs
from ero.verify import brier
from scripts.fit_v12 import cat_bss
from scripts.frozen_mask import FROZEN_SHARE, cell_frozen

L = grid.land_mask()


def live_truths(valid):
    st4 = ufvs._rasterize_day(valid, ["ST4gFFG", "ST4gARI"])
    ffg = ufvs._rasterize_day(valid, ["ST4gFFG"])
    rep = ufvs._rasterize_day(valid, ["LSRFLASH", "LSRREG", "USGS"])
    zero = np.zeros(L.shape, bool)
    ffg = ffg if ffg is not None else zero
    rep = rep if rep is not None else zero
    ptype.process_day(valid)
    fz = cell_frozen(valid)
    frozen = fz > FROZEN_SHARE if fz is not None else zero
    return (st4 & ~frozen) | rep, ffg & ~frozen


def main():
    zm, zf, zu = (np.load(C.PROCESSED / f) for f in ("ufvs_v2_masked.npz", "ufvs_ffg_masked.npz", "ufvs_v2.npz"))
    Mm, Mf, Mu = (dict(zip(z["dates"].tolist(), z["obs"].astype(bool))) for z in (zm, zf, zu))
    days = sorted(Mm)[-12:]
    print("a) live-scoring truth vs stored masked truths (differing land cells / stored hits):")
    for v in days:
        d = dt.date(v // 10000, v // 100 % 100, v % 100)
        full, ffg = live_truths(d)
        print(f"   {v}: full {int(((full & L) != (Mm[v] & L)).sum())}/{int((Mm[v] & L).sum())}  "
              f"ffg {int(((ffg & L) != (Mf[v] & L)).sum())}/{int((Mf[v] & L).sum())}")
    print("b) viewer provisional truth vs stored unmasked truth (final days):")
    for v in days[-6:]:
        d = dt.date(v // 10000, v // 100 % 100, v % 100)
        t = provisional.truth(d)
        if t is None:
            print(f"   {v}: no provisional truth")
            continue
        print(f"   {v}: {t['source']}: differing {int(((t['obs'] & L) != (Mu[v] & L)).sum())}/{int((Mu[v] & L).sum())}")
    print("c) live v1.2 reproducibility (max |re-run - archived| over land):")
    from scripts import live_v12
    for s in ("20261009", "20261010"):
        init = dt.datetime.strptime(s, "%Y%m%d")
        with tempfile.TemporaryDirectory() as tmp:
            live_v12.run(init, Path(tmp))
            for day in (1, 2, 3, 4, 5):
                a = np.load(C.OUTPUT / "live" / s / f"day{day}_v12.npz")["prob"]
                b = np.load(Path(tmp) / f"day{day}_v12.npz")["prob"]
                print(f"   {s} Day {day}: {float(np.abs(a - b)[L].max()):.2e}")
    print("d) scorer unit checks:")
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.05).astype(float)
    print(f"   perfect forecast Brier {brier(y, y):.6f} (expect 0); constant base-rate Brier {brier(np.full_like(y, y.mean()), y):.6f} "
          f"vs p(1-p) {y.mean() * (1 - y.mean()):.6f}")
    clim = np.full_like(y, y.mean())
    valid = np.repeat(np.arange(200), 100)
    print(f"   cat_bss(perfect) {cat_bss(y, y, clim, valid)[0]:.4f} (expect 1); cat_bss(climatology) "
          f"{cat_bss(clim, y, clim, valid)[0]:.4f} (expect 0: one bin, best-case = base rate)")


if __name__ == "__main__":
    main()
