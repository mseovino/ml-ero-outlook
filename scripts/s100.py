"""Section 100 (VALIDATION.md, frozen 743b406): joint residence-time x receptivity check on sample A (sections 91-93
machinery). Discovery data; nothing goes live.
    V2A_TAG=2run python -m scripts.s100 [seed]      -> output/s100_seed<seed>.txt
"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C

END = 20261004
NB = 5000
CLS = ["J", "R", "S", "N"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def blocks(valid):
    import datetime as dt
    d = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in valid])
    return (d - d.min()) // 7


def main(seed):
    from scripts import hfa
    from scripts.cpc_soil import Pct
    from scripts.doctrine_gate import HIGH_TAU, gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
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
    cor = fr.corfidi.to_numpy(float)
    cape = fr.cape_max.to_numpy(float)
    exempt = np.zeros(len(fr), bool)
    for d, t in HIGH_TAU.items():
        exempt |= (day == d) & (sev >= t) & (pre >= 0.40)
    y = yw[k].astype(float)
    imp, _, _ = impact_labels(fr)
    imp = imp.astype(float)
    c = np.load(C.PROCESSED / "ufvs_layers79.npz")
    di = {d: i for i, d in enumerate(c["dates"].tolist())}
    ffg = np.full(len(fr), np.nan)
    ok = np.isin(valid, list(di))
    ffg[ok] = c["Z"][np.array([di[v] for v in valid[ok]]), 0, fr.iy.values[ok], fr.ix.values[ok]].astype(float)
    P = Pct()
    cpc = np.full(len(fr), np.nan)
    inits = fr.init.to_numpy()
    for s_ in np.unique(inits):
        g = P.grid(int(s_))
        if g is None:
            continue
        j = np.flatnonzero(inits == s_)
        cpc[j] = g[fr.iy.values[j], fr.ix.values[j]]
    RU = (cor >= 15) | ((cape < 250) & (r < 0.25))
    SU = cpc <= 30
    cls = np.where(RU & SU, "J", np.where(RU, "R", np.where(SU, "S", "N")))
    F = (cor < 10) & (cape >= 250) & (cpc >= 70)
    elig = ((day <= 3) & (valid <= END) & np.isfinite(cur) & np.isfinite(y) & ~exempt & (cur >= 0.15)
            & np.isfinite(cor) & np.isfinite(cape) & np.isfinite(r) & np.isfinite(cpc) & np.isfinite(imp))
    b = blocks(valid)
    nb = b.max() + 1
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, nb, (NB, nb))
    log(f"Section 100 (frozen 743b406), seed {seed}. Sample A Days 1-3, valid <= {END}; 7-day blocks {nb}; "
        f"eligible Slight+ non-exempt rows {int(elig.sum())}")
    labels = {}
    for band, lo, hi in (("MDT", 0.40, 9.0), ("SLGT", 0.15, 0.40)):
        m0 = elig & (cur >= lo) & (cur < hi)
        log("")
        log(f"######## {band} band: rows {int(m0.sum())}; class shares " +
            ", ".join(f"{q} {np.mean(cls[m0] == q):.0%}" for q in CLS) + f"; favorable corner F {np.mean(F[m0]):.0%}")
        S = {}
        for q in CLS + ["F"]:
            m = m0 & (F if q == "F" else (cls == q))
            S[q] = dict(m=m, n=np.bincount(b[m], minlength=nb).astype(float), y=np.bincount(b[m], weights=y[m], minlength=nb),
                        e=np.bincount(b[m], weights=cur[m], minlength=nb), i=np.bincount(b[m], weights=imp[m], minlength=nb))
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = {q: dict(oe=S[q]["y"][pick].sum(1) / S[q]["e"][pick].sum(1), ie=S[q]["i"][pick].sum(1) / S[q]["e"][pick].sum(1))
                    for q in S}
        pt = {q: dict(oe=S[q]["y"].sum() / max(S[q]["e"].sum(), 1e-9), ie=S[q]["i"].sum() / max(S[q]["e"].sum(), 1e-9)) for q in S}
        log("class | rows | blocks | mean fcst | v2w O (O/E [80%]) | FFG cov | impact I (I/E [80%]) | impact yield")
        for q in CLS + ["F"]:
            m = S[q]["m"]
            if not m.any():
                log(f"  {q}: none")
                continue
            fm = m & np.isfinite(ffg)
            yl = imp[m & (y > 0)].mean() if (m & (y > 0)).any() else np.nan
            log(f"  {q}: {int(m.sum()):6d} | {len(np.unique(b[m])):3d} | {cur[m].mean():.3f} | {y[m].mean():.3f} ({pt[q]['oe']:.2f} "
                f"[{np.nanquantile(boot[q]['oe'], .1):.2f}, {np.nanquantile(boot[q]['oe'], .9):.2f}]) | "
                f"{ffg[fm].mean() if fm.any() else np.nan:.3f} | {imp[m].mean():.3f} ({pt[q]['ie']:.2f} "
                f"[{np.nanquantile(boot[q]['ie'], .1):.2f}, {np.nanquantile(boot[q]['ie'], .9):.2f}]) | {yl:.3f}")
        qc, qi = {}, {}
        for q in ("J", "R", "S", "F"):
            with np.errstate(invalid="ignore", divide="ignore"):
                bc = boot[q]["oe"] / boot["N"]["oe"]
                bi = boot[q]["ie"] / boot["N"]["ie"]
            qc[q] = (pt[q]["oe"] / pt["N"]["oe"], np.nanquantile(bc, .1), np.nanquantile(bc, .9))
            qi[q] = (pt[q]["ie"] / pt["N"]["ie"], np.nanquantile(bi, .1), np.nanquantile(bi, .9))
            log(f"  ratio vs N, {q}: q_cov {qc[q][0]:.2f} [{qc[q][1]:.2f}, {qc[q][2]:.2f}]  q_imp {qi[q][0]:.2f} [{qi[q][1]:.2f}, {qi[q][2]:.2f}]")
        mJ = S["J"]["m"]
        sup = bool(mJ.sum() >= 200 and len(np.unique(b[mJ])) >= 20)
        cs = sup and qc["J"][2] < 0.90 and qc["J"][0] < min(qc["R"][0], qc["S"][0])
        isg = sup and qi["J"][2] < 0.80 and qi["J"][0] < min(qi["R"][0], qi["S"][0])
        lab = [x for x, f in (("joint coverage signal", cs), ("joint impact signal", isg)) if f] or ["no joint signal"]
        labels[band] = lab
        log(f"-> {band}: support {sup}; coverage signal {cs}; impact signal {isg}: {', '.join(lab)}")
        for dd in (1, 2, 3):
            m = mJ & (day == dd)
            log(f"    J Day {dd}: n {int(m.sum())}, O/E {y[m].sum() / max(cur[m].sum(), 1e-9):.2f}, I/E {imp[m].sum() / max(cur[m].sum(), 1e-9):.2f}")
        for rg in np.unique(reg[m0]):
            m, mn = mJ & (reg == rg), S["N"]["m"] & (reg == rg)
            if m.sum() or mn.sum():
                log(f"    {rg:7s}: J n {int(m.sum()):5d} O/E {y[m].sum() / max(cur[m].sum(), 1e-9):.2f} I/E {imp[m].sum() / max(cur[m].sum(), 1e-9):.2f}"
                    f" | N n {int(mn.sum()):5d} O/E {y[mn].sum() / max(cur[mn].sum(), 1e-9):.2f} I/E {imp[mn].sum() / max(cur[mn].sum(), 1e-9):.2f}")
        if band == "MDT":
            base = (day <= 3) & (valid <= END) & np.isfinite(cur) & np.isfinite(y)
            can = np.where(mJ, 0.39, cur)
            dB = np.bincount(b[base], weights=((can - y) ** 2 - (cur - y) ** 2)[base], minlength=nb)
            nB = np.bincount(b[base], minlength=nb).astype(float)
            dBb = dB[pick].sum(1) / nB[pick].sum(1)
            log(f"    secondary: delta Brier if MDT-band J rows -> .39: {dB.sum() / nB.sum():+.6f} [80% {np.quantile(dBb, .1):+.6f}, {np.quantile(dBb, .9):+.6f}]")
    log("")
    log(f"Labels: {labels}")
    (C.OUTPUT / f"s100_seed{seed}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 9191)
