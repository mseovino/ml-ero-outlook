"""VALIDATION.md section 106 (audit H2): sections 54 and 56 rescored with calibration-sensitive measures.
    python -m scripts.s106_rescore   -> output/s106_rescore.txt   (report only)
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"  # as sections 54 / 56: clim (the BSS reference) comes from this truth

import datetime as dt

import numpy as np

from ero import config as C

P = C.PROCESSED
THR = np.array([0.05, 0.15, 0.40, 0.70])
BINS = [(0.05, 0.15), (0.15, 0.40), (0.40, 0.70), (0.70, 1.01)]
VERDICTS = {"54": ("s49_current", "s54_HFA", "HFA", 0.0810, 0.0865), "56": ("s56_current", "s56_U2", "U2", 0.0865, 0.0887)}
NREP = 2000
OUT = []


def log(s=""):
    OUT.append(s)
    print(s, flush=True)


def load(name):
    return np.load(P / f"early_detect_preds_{name}.npz")["p_v20"].astype(float)


class Frame:
    def __init__(self):
        from scripts import fit_v12
        from scripts.early_detect import CACHE
        from scripts.impact_gate import impact_labels
        from scripts.ne_analogs import frame
        from scripts.truth_v2w_maps import truth_labels
        z = np.load(CACHE)
        self.df, _ = fit_v12.load("v10")
        assert (self.df.init.values == z["init"]).all()
        fr = frame()
        lab, _, _ = impact_labels(fr)
        imp = np.zeros(len(self.df))
        imp[fr.k.values] = lab
        yw, _ = truth_labels("ufvs_v2w_masked", z)
        self.truth = {"impact": imp, "v2w": yw, "official": z["label"].astype(float)}
        self.day = self.df.day.to_numpy()
        self.valid = self.df.valid.to_numpy()
        self.month = self.valid // 100
        self.clim = self.df.clim.to_numpy(float)
        ordv = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in self.valid])
        self.block = (ordv - ordv.min()) // 14

    def masks(self, cur):
        d13 = (self.day <= 3) & np.isfinite(cur)
        return {"pooled": d13, **{f"Day {d}": d13 & (self.day == d) for d in (1, 2, 3)}}


def oos_cat(p, y, month, m):
    """Category value = observed frequency of that category in the other months (leave-one-month-out)."""
    cat = np.searchsorted(THR, p, side="right")
    mo = np.unique(month[m])
    mi = np.searchsorted(mo, month)
    n = np.zeros((len(mo), 5)); o = np.zeros((len(mo), 5))
    np.add.at(n, (mi[m], cat[m]), 1)
    np.add.at(o, (mi[m], cat[m]), y[m])
    with np.errstate(invalid="ignore", divide="ignore"):
        f = (o.sum(0) - o) / (n.sum(0) - n)
    v = np.zeros(len(p))
    v[m] = f[mi[m], cat[m]]
    v[m] = np.where(np.isfinite(v[m]), v[m], p[m])  # category absent elsewhere: fall back to the forecast
    return v


def boot(F, ea, eb, ec, m, seed=106):
    """BSS a, BSS b, P(b worse than a): 14-day calendar blocks, local RNG."""
    nb = int(F.block[m].max()) + 1
    A = np.bincount(F.block[m], weights=ea[m], minlength=nb)
    B = np.bincount(F.block[m], weights=eb[m], minlength=nb)
    R = np.bincount(F.block[m], weights=ec[m], minlength=nb)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(NREP)]).astype(float)
    pw = float(((W @ B) > (W @ A)).mean())  # b's error larger with the same reference sum = b worse
    return 1 - A.sum() / R.sum(), 1 - B.sum() / R.sum(), pw, nb


def main():
    from scripts import fit_v20
    from scripts.fit_v12_addons import bss
    F = Frame()
    log(f"Section 106 rescoring, {dt.datetime.now():%Y-%m-%d %H:%M}")
    verdicts = {}
    for sec, (cn, kn, lab, pub0, pub1) in VERDICTS.items():
        cur, cand = load(cn), load(kn)
        M = F.masks(cur)
        y = F.truth["impact"]
        f0 = bss(fit_v20.cat_table(cur, y, F.df, M["pooled"]))
        f1 = bss(fit_v20.cat_table(cand, y, F.df, M["pooled"]))
        ok = abs(f0 - pub0) <= 0.0005 and abs(f1 - pub1) <= 0.0005
        log(f"\n## Section {sec}: current vs {lab}")
        log(f"machinery: pooled impact fair BSS {f0:.4f} / {f1:.4f} vs published {pub0:.4f} / {pub1:.4f} -> {'OK' if ok else 'FAILED'}")
        if not ok:
            verdicts[sec] = "machinery FAILED"
            continue
        for tn, y in F.truth.items():
            log(f"### truth {tn}")
            for mn, m in M.items():
                ec = (F.clim - y) ** 2
                Pa, Pb, Ppw, nb = boot(F, (cur - y) ** 2, (cand - y) ** 2, ec, m)
                xa, xb = oos_cat(cur, y, F.month, m), oos_cat(cand, y, F.month, m)
                Xa, Xb, Xpw, _ = boot(F, (xa - y) ** 2, (xb - y) ** 2, ec, m)
                fa = bss(fit_v20.cat_table(cur, y, F.df, m)); fb = bss(fit_v20.cat_table(cand, y, F.df, m))
                log(f"  {mn:7s} plain BSS {Pa:.4f} -> {Pb:.4f} (P(worse) {Ppw:.0%}) | out-of-sample cat BSS {Xa:.4f} -> {Xb:.4f} "
                    f"(P(worse) {Xpw:.0%}) | fair BSS {fa:.4f} -> {fb:.4f} | rows {int(m.sum()):,}, blocks {nb}")
                if tn == "impact" and mn == "pooled":
                    lower = Pb < Pa or Xb < Xa
                    worse = (Pb < Pa and Ppw >= 0.8) or (Xb < Xa and Xpw >= 0.8)
                    verdicts[sec] = "FLIPS" if worse else "weakens" if lower else "holds"
            m = M["pooled"]
            for lo, hi in BINS:
                row = []
                for nm, p in (("current", cur), (lab, cand)):
                    s = m & (p >= lo) & (p < hi)
                    row.append(f"{nm} fc {p[s].mean():.3f} obs {y[s].mean():.3f} (n {int(s.sum()):,})" if s.any() else f"{nm} -")
                log(f"  reliability [{lo:.0%},{min(hi, 1):.0%}): " + " | ".join(row))
    log("\n### Section 106.4 reading (impact, pooled)")
    for sec, v in verdicts.items():
        log(f"  section {sec}: {v}")
    (C.OUTPUT / "s106_rescore.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
