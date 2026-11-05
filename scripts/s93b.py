"""Section 93 Part B (VALIDATION.md, frozen 2dc4423): dry-antecedent Moderate check on sample A with CPC leaky-bucket
soil moisture percentile <= P (scripts/cpc_soil). 2025 values are CPC's reprocessed annual archive, 2026 the as-issued
dailies; both reported separately. Discovery data; nothing goes live.
    V2A_TAG=2run python -m scripts.s93b [seed]      -> output/s93b_seed<seed>.txt
"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C

MEAS = {"CPC": (30.0, 20.0, 10.0)}
END = 20261004
NB = 5000
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def blocks(valid):
    import datetime as dt
    d = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in valid])
    return (d - d.min()) // 7


def main(seed):
    from scripts import fit_v12, hfa
    from scripts.doctrine_gate import gates, HIGH_TAU
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    df, _ = fit_v12.load("v10")
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    pre_full = deployed(fr, z["p_v20"].astype(float), yw)
    k = fr.k.values
    sev = z["sev"][k]
    pre = pre_full[k]
    conv, _, _ = gates(fr, pre, sev)
    cur = np.where(conv, np.minimum(pre, 0.39), pre)
    day = fr.day.to_numpy()
    valid = fr.valid.to_numpy()
    reg = fr.region.to_numpy()
    r = np.fmax(fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float))
    exempt = np.zeros(len(fr), bool)
    for d, t in HIGH_TAU.items():
        exempt |= (day == d) & (sev >= t) & (pre >= 0.40)
    y = yw[k].astype(float)
    imp, _, _ = impact_labels(fr)
    c = np.load(C.PROCESSED / "ufvs_layers79.npz")
    di = {d: i for i, d in enumerate(c["dates"].tolist())}
    ffg = np.full(len(fr), np.nan)
    ok = np.isin(valid, list(di))
    ffg[ok] = c["Z"][np.array([di[v] for v in valid[ok]]), 0, fr.iy.values[ok], fr.ix.values[ok]].astype(float)
    from scripts.cpc_soil import Pct
    P = Pct()
    dry = {"CPC": np.full(len(fr), np.nan)}
    inits = fr.init.to_numpy()
    for s_ in np.unique(inits):
        g = P.grid(int(s_))
        if g is None:
            continue
        j = np.flatnonzero(inits == s_)
        dry["CPC"][j] = g[fr.iy.values[j], fr.ix.values[j]]
    b = blocks(valid)
    nb = b.max() + 1
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, nb, (NB, nb))
    log(f"Section 93 Part B (frozen 2dc4423), seed {seed}. Sample A Days 1-3, valid <= {END}; 7-day blocks {nb}")
    result = {}
    for mn, TS in MEAS.items():
        x = dry[mn]
        base = (day <= 3) & (valid <= END) & np.isfinite(cur) & np.isfinite(y) & np.isfinite(x)
        mod = base & (cur >= 0.40) & ~exempt
        log("")
        log(f"######## {mn}: eligible rows {int(base.sum())}; current Moderate (non-exempt) rows {int(mod.sum())}, v2w freq "
            f"{y[mod].mean():.3f} (mean fcst {cur[mod].mean():.3f}); measure among Moderate rows: median {np.median(x[mod]):.1f}, "
            f"p10 {np.quantile(x[mod], .1):.1f}, p90 {np.quantile(x[mod], .9):.1f}")
        passed = {}
        for t in TS:
            lrm = mod & (x <= t)
            hi = mod & (x > t)
            can = np.where(lrm, 0.39, cur)
            nblk = len(np.unique(b[lrm]))
            sy = np.bincount(b[lrm], weights=y[lrm], minlength=nb)
            sn = np.bincount(b[lrm], minlength=nb).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                Ob = sy[pick].sum(1) / sn[pick].sum(1)
            O = y[lrm].mean() if lrm.any() else np.nan
            Oup = np.nanquantile(Ob, 0.90) if lrm.any() else np.nan
            dB = np.bincount(b[base], weights=((can - y) ** 2 - (cur - y) ** 2)[base], minlength=nb)
            nB = np.bincount(b[base], minlength=nb).astype(float)
            dBb = dB[pick].sum(1) / nB[pick].sum(1)
            dBo = dB.sum() / nB.sum()
            dBup = np.quantile(dBb, 0.90)
            lost = y[lrm].sum() / y[mod].sum()
            p = bool((lrm.sum() >= 200) and (nblk >= 20) and (Oup < 0.40) and (dBup <= 0))
            passed[t] = (p, dBo)
            log("")
            log(f"== {mn} <= {t:g} ==")
            log(f"dry-Moderate rows {int(lrm.sum())} in {nblk} blocks ({lrm.sum() / max(mod.sum(), 1):.0%} of Moderate rows)")
            if lrm.any():
                log(f"(a) dry v2w freq O {O:.3f} (90% upper {Oup:.3f}), mean fcst {cur[lrm].mean():.3f}, O/E {O / cur[lrm].mean():.2f}")
            for yn, ym in (("2025 (reprocessed)", valid < 20260101), ("2026 (as-issued)", valid >= 20260101)):
                m_ = lrm & ym
                log(f"    {yn}: dry n {int(m_.sum())}, freq {y[m_].mean() if m_.any() else np.nan:.3f}, mean fcst {cur[m_].mean() if m_.any() else np.nan:.3f}")
            if hi.any():
                log(f"(b) Moderate not dry: rows {int(hi.sum())}, v2w freq {y[hi].mean():.3f}, mean fcst {cur[hi].mean():.3f}, O/E {y[hi].mean() / cur[hi].mean():.2f}")
            log(f"(c) delta Brier (cand - cur) {dBo:+.6f} (90% upper {dBup:+.6f})")
            log(f"(d) Moderate-level v2w hits in dry rows: {lost:.0%} of hits in all Moderate rows")
            for nm, tr in (("FFG coverage", ffg), ("impact", imp)):
                m1, m2 = lrm & np.isfinite(tr), hi & np.isfinite(tr)
                log(f"    secondary {nm}: dry freq {np.mean(tr[m1]) if m1.any() else np.nan:.3f} (n {int(m1.sum())}); not dry freq "
                    f"{np.mean(tr[m2]) if m2.any() else np.nan:.3f} (n {int(m2.sum())})")
            for dd in (1, 2, 3):
                m = lrm & (day == dd)
                log(f"    Day {dd}: dry n {int(m.sum())}, freq {y[m].mean() if m.any() else np.nan:.3f}, mean fcst {cur[m].mean() if m.any() else np.nan:.3f}")
            for rg in np.unique(reg[mod]):
                m, m2 = lrm & (reg == rg), hi & (reg == rg)
                log(f"    {rg:7s}: dry n {int(m.sum()):5d}, freq {y[m].mean() if m.any() else np.nan:.3f}; not dry n {int(m2.sum()):5d}, freq {y[m2].mean() if m2.any() else np.nan:.3f}")
            log(f"-> criteria: support {lrm.sum() >= 200 and nblk >= 20}, O upper < .40 {Oup < 0.40}, dBrier upper <= 0 {dBup <= 0}: {'PASS' if p else 'FAIL'}")
        sel = None
        for t in sorted(TS):
            if passed[t][0]:
                sel = t
            else:
                break
        result[mn] = (sel, passed[sel][1] if sel is not None else None)
        log(f"-> {mn} selected T: {sel}")
    ch = [m for m in result if result[m][0] is not None]
    best = min(ch, key=lambda m: result[m][1]) if ch else None
    log("")
    log(f"Selection: {result}; preferred: {best}")
    (C.OUTPUT / f"s93b_seed{seed}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 9191)
