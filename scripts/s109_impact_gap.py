"""VALIDATION.md section 109 (descriptive): impact vs rainfall verification by rate/FFG ratio x CAPE.
    python -m scripts.s109_impact_gap   -> output/s109_impact_gap.txt
"""
import os

if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt

import numpy as np
import pandas as pd

from ero import config as C, grid

NREP = 2000
OUT = []


def log(s=""):
    OUT.append(s)
    print(s, flush=True)


def main():
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    z = np.load(C.PROCESSED / "early_detect_preds.npz")
    zz = {k: z[k] for k in ("valid", "iy", "ix", "label")}
    p_all = np.load(C.PROCESSED / "early_detect_preds_s56_U2.npz")["p_v20"].astype(float)
    fr = frame()
    k = fr.k.values
    imp, _, _ = impact_labels(fr)
    yw_all, _ = truth_labels("ufvs_v2w_masked", zz)
    d = pd.DataFrame({"valid": fr.valid.values, "day": fr.day.values, "p": p_all[k], "off": z["label"][k].astype(float),
                      "v2w": yw_all[k], "imp": imp.astype(float), "cape": fr.cape_max.values.astype(float),
                      "r": np.fmax(fr.r_aifs_pk6.values.astype(float), fr.r_ag_pk6.values.astype(float))})
    lon = grid.LON2D[fr.iy.values, fr.ix.values]
    reg = fr.region.to_numpy().astype(object)
    d["region"] = np.where((reg == "WEST") & (lon < -117), "Pacific", np.where(reg == "WEST", "WEST other",
                           np.where(reg == "PLAINS", "PLAINS", "East")))
    mon = d.valid // 100 % 100
    d["season"] = np.where(mon.isin([10, 11, 12, 1, 2, 3, 4, 5]), "cool", "warm")
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(dd)): c for v, dd, c in zip(wz["valid"], wz["day"], wz["cat"])}
    wc = np.full(len(d), -1)
    for (v, dd), g in d.groupby(["valid", "day"]).indices.items():
        c = W.get((int(v), int(dd)))
        if c is not None:
            wc[g] = c[fr.iy.values[g], fr.ix.values[g]]
    d["wpc"] = wc
    ordv = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in d.valid])
    d["block"] = (ordv - ordv.min()) // 14
    d = d[np.isfinite(d.p) & (d.p >= 0.15) & np.isfinite(d.r) & np.isfinite(d.cape)].copy()
    d["rb"] = pd.cut(d.r, [-np.inf, 0.5, 1.0, np.inf], right=False, labels=["r<0.5", "r0.5-1", "r>=1"])
    d["cb"] = pd.cut(d.cape, [-np.inf, 50, 250, np.inf], right=False, labels=["CAPE<50", "CAPE50-250", "CAPE>=250"])
    d["band"] = np.where(d.p >= 0.40, "40%+", "15-40%")
    nb = int(d.block.max()) + 1
    rng = np.random.default_rng(109)
    Wb = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(NREP)]).astype(float)
    log(f"Section 109, {dt.datetime.now():%Y-%m-%d %H:%M}: rows (Days 1-3, fc >= 15%, ingredients known) {len(d):,}, "
        f"valid days {d.valid.nunique()}, 14-day blocks {nb}")

    def row(s):
        bs = lambda c: np.bincount(s.block, weights=s[c], minlength=nb)
        P, I = bs("p"), bs("imp")
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.quantile((Wb @ I) / (Wb @ P), [.05, .95])
        n = len(s)
        w = s.wpc[s.wpc >= 0]
        mix = np.bincount(w.clip(0, 3), minlength=4) / max(len(w), 1)
        r_off, r_imp = s.off.mean() / s.p.mean(), s.imp.mean() / s.p.mean()
        return (n, s.valid.nunique(), s.p.mean(), s.off.mean(), s.v2w.mean(), s.imp.mean(), r_off, s.v2w.mean() / s.p.mean(),
                r_imp, q, r_imp / r_off if r_off else np.nan, mix)

    def show(tag, s):
        if len(s) < 30:
            return None
        n, nd, fc, o, v, i, ro, rv, ri, q, gap, mix = row(s)
        log(f"  {tag:44s} n {n:7,} days {nd:3d} | fc {fc:.3f} obs off {o:.3f} v2w {v:.3f} imp {i:.3f} | obs/fc off {ro:.2f} "
            f"v2w {rv:.2f} imp {ri:.2f} [{q[0]:.2f}-{q[1]:.2f}] | imp/off {gap:.2f} | WPC none {mix[0]:.0%} MRGL {mix[1]:.0%} "
            f"SLGT {mix[2]:.0%} MDT+ {mix[3]:.0%}")
        return ri, q, n

    res = {}
    for band in ("40%+", "15-40%"):
        for scope in ("all", "Pacific", "WEST other", "PLAINS", "East"):
            log(f"\n### band {band}, region {scope}")
            s0 = d[(d.band == band) & ((d.region == scope) if scope != "all" else True)]
            for rb in ("r<0.5", "r0.5-1", "r>=1"):
                for cb in ("CAPE<50", "CAPE50-250", "CAPE>=250", "any CAPE"):
                    s = s0[(s0.rb == rb) & ((s0.cb == cb) if cb != "any CAPE" else True)]
                    out = show(f"{rb:7s} {cb}", s)
                    res[(band, scope, rb, cb)] = out
            for sea in ("cool", "warm"):
                s = s0[(s0.rb == "r<0.5") & (s0.cb == "CAPE<50") & (s0.season == sea)]
                show(f"r<0.5   CAPE<50, {sea} season", s)
    a = d[d.band == "40%+"]
    log(f"\nshare of 40%+ cells with r < 0.5 and CAPE < 50: {((a.rb == 'r<0.5') & (a.cb == 'CAPE<50')).mean():.1%} "
        f"(by region: " + ", ".join(f"{g} {((a.region == g) & (a.rb == 'r<0.5') & (a.cb == 'CAPE<50')).sum() / max((a.region == g).sum(), 1):.0%}"
                                    for g in ("Pacific", "WEST other", "PLAINS", "East")) + ")")
    log("\n### Section 109.4 reading (40%+ band)")

    def conc(scope):
        lo, hi = res.get(("40%+", scope, "r<0.5", "CAPE<50")), res.get(("40%+", scope, "r>=1", "any CAPE"))
        if lo is None or hi is None or lo[2] < 100 or hi[2] < 100:
            return None
        return lo[0] < 0.6 * hi[0] and lo[1][1] < hi[1][0], lo[0], hi[0]
    c_all = conc("all")
    regs = {g: conc(g) for g in ("Pacific", "WEST other", "PLAINS", "East")}
    for g, v in [("all", c_all), *regs.items()]:
        log(f"  {g:10s}: " + ("too few cells (< 100 in a stratum)" if v is None else
                              f"impact obs/fc low-r low-CAPE {v[1]:.2f} vs r >= 1 {v[2]:.2f} -> {'concentrated' if v[0] else 'not concentrated'}"))
    nreg = sum(1 for v in regs.values() if v and v[0])
    log("VERDICT: " + ("CONCENTRATED" if c_all and c_all[0] and nreg >= 2 else "NOT CONCENTRATED") + f" ({nreg} of 4 regions)")
    (C.OUTPUT / "s109_impact_gap.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
