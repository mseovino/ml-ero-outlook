"""VALIDATION.md section 108 scores. Truth: UFVS on land, valid 2026-01-01 .. 2026-10-04, Days 1-3.
    python -m scripts.s108_score --check     -> machinery (B0 vs B0; label set w vs b0 away from the West)
    python -m scripts.s108_score             -> seed 0, every finished candidate vs B0 (output/s108_score.txt)
    python -m scripts.s108_score --seeds W   -> seeds 0-2 of one candidate vs B0 at the same seed
"""
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid, ufvs
from scripts.s104_score import Frame as F104, table, OUT, log
from scripts.s108_base import CANDS, LABELS, S, WEST

KEYS = ["init", "valid", "day", "iy", "ix"]
T0, T1 = 20260101, 20261004


class Frame(F104):
    """As section 104's frame, on 2026 rows, with section 108 strata (seed 104 -> 108)."""

    def __init__(self):
        import scripts.s104_score as s104
        b = pd.read_parquet(S / "B0_s0" / "pred.parquet")
        U = ufvs.load()
        keep = (b.valid.isin(list(U)) & (b.valid >= T0) & (b.valid <= T1) & b.day.isin([1, 2, 3])).to_numpy()
        self.keys_all, self.keep = b[KEYS].to_numpy(), keep
        k = b[keep]
        y = np.empty(len(k))
        for v, idx in k.groupby("valid").indices.items():
            y[idx] = U[v][k.iy.values[idx], k.ix.values[idx]]
        self.y, self.day = y, k.day.to_numpy()
        self.month = (k.valid.to_numpy() // 100) % 100
        ordv = pd.to_datetime(k.valid.astype(str)).map(dt.datetime.toordinal).to_numpy()
        self.block = (ordv - dt.date(2026, 1, 1).toordinal()) // s104.BLOCK
        self.nb = int(self.block.max()) + 1
        lat, lon = grid.LATS[k.iy.values], grid.LONS[k.ix.values]
        reg = grid.region_of(lat, lon)
        warm = np.isin(self.month, [5, 6, 7, 8, 9])
        self.strata = {"pooled": np.ones(len(k), bool), "Day 1": self.day == 1, "Day 2": self.day == 2, "Day 3": self.day == 3,
                       "West": lon < -104, "East": lon >= -104, "warm May-Sep": warm, "cool": ~warm,
                       **{f"region {r}": reg == r for r in grid.REGIONS}}
        rng = np.random.default_rng(108)
        self.W = np.stack([np.bincount(rng.integers(0, self.nb, self.nb), minlength=self.nb) for _ in range(s104.NREP)]).astype(float)
        self.n_valid = k.valid.nunique()


def verdict(res):
    a = res["pooled"][0] > 0 and res["pooled"][1] >= 0.90
    b = all(res[f"Day {d}"][2] < 0.80 for d in (1, 2, 3))
    c = res["East"][2] < 0.80
    return a, b, c


def label_check():
    z0, zw = np.load(LABELS["b0"]), np.load(LABELS["w"])
    assert (z0["dates"] == zw["dates"]).all()
    west = np.isin(grid.region_of(grid.LAT2D, grid.LON2D), WEST)
    band = ndi.binary_dilation(west, structure=np.ones((3, 3), bool)) & ~west
    far = ~west & ~band
    diff = z0["labels"] != zw["labels"]
    n_far = int(diff[:, far].sum())
    log(f"label check: w vs b0 differing cell-days: West {int(diff[:, west].sum()):,}, border band {int(diff[:, band].sum()):,}, "
        f"farther away {n_far:,} -> {'OK' if n_far == 0 else 'FAILED'}")
    return n_far == 0


def meta(cand, seed=0):
    m = json.loads((S / f"{cand}_s{seed}" / "meta.json").read_text())
    return f"best iteration {m['best_iter']}, train rows {m['train_rows']:,} (event rate {m['train_event_rate']:.4f}), pred mean {m['pred_mean']:.4f}"


def main():
    a = sys.argv[1:]
    F = Frame()
    log(f"Section 108 score, {dt.datetime.now():%Y-%m-%d %H:%M}: rows {len(F.y):,}, valid days {F.n_valid}, "
        f"7-day blocks {F.nb}, events {int(F.y.sum()):,} (rate {F.y.mean():.4f})")
    r0 = F.probs(S / "B0_s0" / "pred.parquet")
    c0 = F.calibrated(r0)
    if "--check" in a:
        res = table(F, "B0 (itself)", c0, c0, r0, r0)
        log(f"check 1 {'OK' if all(v[0] == 0 for v in res.values()) else 'FAILED'}: B0 vs B0, every delta exactly 0")
        label_check()
        (C.OUTPUT / "s108_check.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
        return
    if "--seeds" in a:
        cand = a[a.index("--seeds") + 1]
        for s in (0, 1, 2):
            rb, rc = F.probs(S / f"B0_s{s}" / "pred.parquet"), F.probs(S / f"{cand}_s{s}" / "pred.parquet")
            res = table(F, f"{cand} seed {s}", F.calibrated(rc), F.calibrated(rb), rc, rb, base=f"B0 seed {s}")
            log(f"  seed {s}: pooled delta {res['pooled'][0]:+.4f} -> {'> 0' if res['pooled'][0] > 0 else 'NOT > 0'}")
        (C.OUTPUT / f"s108_seeds_{cand}.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
        return
    summ = []
    for cand in CANDS:
        f = S / f"{cand}_s0" / "pred.parquet"
        if cand == "B0" or not (f.parent / "pred.parquet.done").exists():
            continue
        r = F.probs(f)
        res = table(F, cand, F.calibrated(r), c0, r, r0)
        log("  " + meta(cand))
        summ.append((cand, res["pooled"][0], res["pooled"][1], *verdict(res)))
    log("\nB0: " + meta("B0"))
    log("\n### Seed-0 screen, rules (a)-(c) of 108.4")
    for cand, d, pg, va, vb, vc in summ:
        log(f"  {cand:4s} pooled delta {d:+.4f}  P(>0) {pg:.0%}  (a) {'pass' if va else 'fail'}  (b) {'pass' if vb else 'fail'}  "
            f"(c) {'pass' if vc else 'fail'}  -> {'to the seed check' if va and vb and vc else 'does not pass'}")
    (C.OUTPUT / "s108_score.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
