"""VALIDATION.md section 104 scores (Stage 1). Truth: UFVS on land, valid 2025, Days 1-3.
    python -m scripts.s104_score --check        -> machinery only: B0 vs B0, B0 vs the existing v3 forward predictions
    python -m scripts.s104_score                -> seed 0, every finished candidate vs B0 (output/s104_score.txt)
    python -m scripts.s104_score --seeds B1     -> seeds 0-2 of one candidate vs B0 at the same seed
"""
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

from ero import config as C, grid, ufvs
from scripts.s104_base import CANDS, LABSETS, S

NREP, BLOCK = 2000, 7
KEYS = ["init", "valid", "day", "iy", "ix"]
NAN = float("nan")
OUT = []


def log(s=""):
    OUT.append(s)
    print(s, flush=True)


class Frame:
    """The common rows and their truth; every prediction file must carry exactly these rows in this order."""

    def __init__(self):
        b = pd.read_parquet(S / "B0_s0" / "pred.parquet")
        U = ufvs.load()
        keep = (b.valid.isin(list(U)) & (b.valid >= 20250101) & (b.valid <= 20251231) & b.day.isin([1, 2, 3])).to_numpy()
        self.keys_all = b[KEYS].to_numpy()
        self.keep = keep
        k = b[keep]
        y = np.empty(len(k), np.float64)
        for v, idx in k.groupby("valid").indices.items():
            y[idx] = U[v][k.iy.values[idx], k.ix.values[idx]]
        self.y, self.day = y, k.day.to_numpy()
        self.month = (k.valid.to_numpy() // 100) % 100
        ordv = pd.to_datetime(k.valid.astype(str)).map(dt.datetime.toordinal).to_numpy()
        self.block = (ordv - dt.date(2025, 1, 1).toordinal()) // BLOCK
        self.nb = int(self.block.max()) + 1
        lat, lon = grid.LATS[k.iy.values], grid.LONS[k.ix.values]
        assert grid.REGION_MAP == "", "score with the switches off"
        changed = grid.region_of(lat, lon) != grid.region_csu(lat, lon)
        warm = np.isin(self.month, [5, 6, 7, 8, 9])
        self.strata = {"pooled": np.ones(len(k), bool), "Day 1": self.day == 1, "Day 2": self.day == 2,
                       "Day 3": self.day == 3, "changed cells": changed, "warm May-Sep": warm, "cool": ~warm,
                       "West": lon < -104, "East": lon >= -104}
        rng = np.random.default_rng(104)
        self.W = np.stack([np.bincount(rng.integers(0, self.nb, self.nb), minlength=self.nb)
                           for _ in range(NREP)]).astype(float)
        self.n_valid = k.valid.nunique()

    def probs(self, path):
        p = pd.read_parquet(path)
        assert (p[KEYS].to_numpy() == self.keys_all).all(), f"row mismatch: {path}"
        return p.prob.to_numpy()[self.keep]

    def calibrated(self, p):
        """Per lead day, 2-fold by valid-month parity."""
        c = np.empty(len(p))
        odd = self.month % 2 == 1
        for d in (1, 2, 3):
            m = self.day == d
            for fit, app in ((odd, ~odd), (~odd, odd)):
                iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p[m & fit], self.y[m & fit])
                c[m & app] = iso.predict(p[m & app])
        return c

    def sums(self, x, mask):
        """Per-block sums of squared error of x and of the reference (the lead day's base rate in the mask)."""
        se = np.bincount(self.block[mask], weights=(x[mask] - self.y[mask]) ** 2, minlength=self.nb)
        ref = np.zeros(len(x))
        for d in (1, 2, 3):
            md = mask & (self.day == d)
            if md.any():
                ref[md] = self.y[md].mean()
        sr = np.bincount(self.block[mask], weights=(ref[mask] - self.y[mask]) ** 2, minlength=self.nb)
        return se, sr

    def delta(self, xa, xb, mask):
        """BSS(a), BSS(b), delta = a - b, P(delta > 0), P(delta < 0), 5 / 95% quantiles."""
        sa, sr = self.sums(xa, mask)
        sb, _ = self.sums(xb, mask)
        ba, bb = 1 - sa.sum() / sr.sum(), 1 - sb.sum() / sr.sum()
        dd = (self.W @ sb - self.W @ sa) / (self.W @ sr)
        return ba, bb, ba - bb, float((dd > 0).mean()), float((dd < 0).mean()), np.quantile(dd, [.05, .95])


def table(F, name, ca, cb, ra=None, rb=None, base="B0"):
    log(f"\n### {name} vs {base}")
    out = {}
    for s, m in F.strata.items():
        a, b, d, pg, pl, q = F.delta(ca, cb, m)
        out[s] = (d, pg, pl)
        log(f"  {s:14s} cal-BSS {a:.4f} vs {b:.4f}  delta {d:+.4f}  5/95% {q[0]:+.4f} / {q[1]:+.4f}  "
            f"P(>0) {pg:.0%}  P(<0) {pl:.0%}  (rows {int(m.sum()):,}, events {int(F.y[m].sum()):,})")
    if ra is not None:
        a, b, d, pg, pl, q = F.delta(ra, rb, F.strata["pooled"])
        log(f"  raw BSS {a:.4f} vs {b:.4f} (delta {d:+.4f}); AUPRC {average_precision_score(F.y, ra):.4f} vs "
            f"{average_precision_score(F.y, rb):.4f}")
        for t in (.05, .15, .40):
            sa, sb = ca >= t, cb >= t
            oa = F.y[sa].mean() if sa.any() else NAN
            ob = F.y[sb].mean() if sb.any() else NAN
            log(f"  calibrated >= {t:.0%}: observed {oa:.3f} (n {int(sa.sum()):,}) vs {ob:.3f} (n {int(sb.sum()):,})")
    return out


def verdict(res):
    a = res["pooled"][0] > 0 and res["pooled"][1] >= 0.90
    b = all(res[f"Day {d}"][2] < 0.80 for d in (1, 2, 3))
    c = res["changed cells"][2] < 0.80
    return a, b, c


def label_rates():
    land = grid.land_mask()
    log("\n### Label sets: land rate by period (reports / Stage IV / any)")
    periods = (("2002-04", 2002, 2004), ("2005-06", 2005, 2006), ("2007-19", 2007, 2019), ("2021-24", 2021, 2024))
    for lab in LABSETS:
        z = np.load(S / f"labels_{lab}.npz")
        yr = z["dates"] // 10000
        L = z["labels"][:, land]
        parts = []
        for name, y0, y1 in periods:
            x = L[(yr >= y0) & (yr <= y1)]
            parts.append(f"{name} {(x & 1 > 0).mean():.4f} / {(x & 2 > 0).mean():.4f} / {(x > 0).mean():.4f}")
        log(f"  {lab:4s} " + "; ".join(parts))


def meta_line(cand):
    m = json.loads((S / f"{cand}_s0" / "meta.json").read_text())
    return (f"best iteration {m['best_iter']}, train rows {m['train_rows']:,} (event rate {m['train_event_rate']:.4f}), "
            f"region_id gain share {m['region_id_gain_share']:.4f}")


def main():
    a = sys.argv[1:]
    F = Frame()
    log(f"Section 104 score, {dt.datetime.now():%Y-%m-%d %H:%M}: rows {len(F.y):,}, valid days {F.n_valid}, "
        f"7-day blocks {F.nb}, events {int(F.y.sum()):,} (rate {F.y.mean():.4f})")
    r0 = F.probs(S / "B0_s0" / "pred.parquet")
    c0 = F.calibrated(r0)
    if "--check" in a:
        res = table(F, "B0 (itself)", c0, c0, r0, r0)
        log(f"check 1 {'OK' if all(v[0] == 0 for v in res.values()) else 'FAILED'}: B0 vs B0, every delta exactly 0")
        old = pd.read_parquet(C.PROCESSED / "v3" / "test_pred.parquet")
        assert (old[KEYS].to_numpy() == F.keys_all).all()
        ro = old.prob.to_numpy()[F.keep]
        log(f"check 2: rebuilt B0 vs the existing forward predictions: max |diff| {np.abs(ro - r0).max():.2e}, "
            f"correlation {np.corrcoef(ro, r0)[0, 1]:.6f}, identical rows {np.mean(ro == r0):.1%}")
        table(F, "existing v3 forward predictions", F.calibrated(ro), c0, ro, r0, base="rebuilt B0")
        (C.OUTPUT / "s104_check.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
        return
    if "--seeds" in a:
        cand = a[a.index("--seeds") + 1]
        for s in (0, 1, 2):
            rb, rc = F.probs(S / f"B0_s{s}" / "pred.parquet"), F.probs(S / f"{cand}_s{s}" / "pred.parquet")
            res = table(F, f"{cand} seed {s}", F.calibrated(rc), F.calibrated(rb), rc, rb, base=f"B0 seed {s}")
            log(f"  seed {s}: pooled delta {res['pooled'][0]:+.4f} -> {'> 0' if res['pooled'][0] > 0 else 'NOT > 0'}")
        (C.OUTPUT / f"s104_seeds_{cand}.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
        return
    label_rates()
    cal, summ = {"B0": c0}, []
    for cand in CANDS:
        f = S / f"{cand}_s0" / "pred.parquet"
        if cand == "B0" or not (f.parent / "pred.parquet.done").exists():
            continue
        r = F.probs(f)
        cal[cand] = F.calibrated(r)
        res = table(F, cand, cal[cand], c0, r, r0)
        log("  " + meta_line(cand))
        va, vb, vc = verdict(res)
        summ.append((cand, res["pooled"][0], res["pooled"][1], va, vb, vc))
    log("\nB0: " + meta_line("B0"))
    if "B1" in cal and "B0c" in cal:
        table(F, "B1 (map effect alone)", cal["B1"], cal["B0c"], base="B0c")
    log("\n### Seed-0 screen, rules (a)-(c) of 104.5")
    for cand, d, pg, va, vb, vc in summ:
        ok = va and vb and vc
        log(f"  {cand:4s} pooled delta {d:+.4f}  P(>0) {pg:.0%}  (a) {'pass' if va else 'fail'}  (b) {'pass' if vb else 'fail'}  "
            f"(c) {'pass' if vc else 'fail'}  -> {'to the seed check' if ok else 'does not pass'}")
    (C.OUTPUT / "s104_score.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
