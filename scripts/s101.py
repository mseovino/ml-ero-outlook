"""Section 101 (VALIDATION.md, frozen e48a082): consequence-side control check of the section 100 classes - indirect
standardization on forecast bin x region x day x season, impact components separately. Discovery data; nothing live.
    V2A_TAG=2run python -m scripts.s101 [seed]      -> output/s101_seed<seed>.txt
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
REG = ["NE", "SE", "MDWST", "PLAINS", "WEST"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def blocks(valid):
    import datetime as dt
    d = np.array([dt.date(v // 10000, v // 100 % 100, v % 100).toordinal() for v in valid])
    return (d - d.min()) // 7


def load():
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
    sev, pre = z["sev"][k], pre_full[k]
    conv, _, _ = gates(fr, pre, sev)
    cur = np.where(conv, np.minimum(pre, 0.39), pre)
    day, valid = fr.day.to_numpy(), fr.valid.to_numpy()
    r = np.fmax(fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float))
    cor, cape = fr.corfidi.to_numpy(float), fr.cape_max.to_numpy(float)
    exempt = np.zeros(len(fr), bool)
    for d, t in HIGH_TAU.items():
        exempt |= (day == d) & (sev >= t) & (pre >= 0.40)
    y = yw[k].astype(float)
    imp, ffw, rep = impact_labels(fr)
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
    elig = ((day <= 3) & (valid <= END) & np.isfinite(cur) & np.isfinite(y) & ~exempt & (cur >= 0.15)
            & np.isfinite(cor) & np.isfinite(cape) & np.isfinite(r) & np.isfinite(cpc))
    mo = valid // 100 % 100
    season = np.where(np.isin(mo, (6, 7, 8, 9)), 1, 0)
    out = dict(cur=cur, day=day, valid=valid, reg=fr.region.to_numpy(), cls=cls, elig=elig, season=season,
               y=y, ffg=ffg, imp=imp.astype(float), ffw=ffw.astype(float), rep=rep.astype(float))
    return out


def main(seed):
    D = load()
    cur, day, reg, cls, season = D["cur"], D["day"], D["reg"], D["cls"], D["season"]
    b = blocks(D["valid"])
    nb = b.max() + 1
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, nb, (NB, nb))
    W = np.stack([np.bincount(p, minlength=nb) for p in pick]).astype(float)  # (NB, nb) block multiplicities
    log(f"Section 101 (frozen e48a082), seed {seed}. Sample A Days 1-3, valid <= {END}; 7-day blocks {nb}")
    labels = {}
    OUTS = [("impact", "imp"), ("FFW only", "ffw"), ("report only", "rep"), ("v2w coverage", "y"), ("FFG coverage", "ffg")]
    for band, edges in (("MDT", (0.40, 0.50, 0.60, 9.0)), ("SLGT", (0.15, 0.25, 0.40))):
        m0 = D["elig"] & (cur >= edges[0]) & (cur < edges[-1])
        fb = np.digitize(cur, edges[1:-1])
        ri = np.array([REG.index(x) if x in REG else -1 for x in reg])
        m0 &= ri >= 0
        st = ((fb * len(REG) + ri) * 3 + (day - 1)) * 2 + season
        nS = (len(edges) - 1) * len(REG) * 3 * 2
        log("")
        log(f"######## {band} band: rows {int(m0.sum())}, strata {nS}")
        point = {}
        for oname, okey in OUTS:
            o = D[okey]
            mo_ = m0 & np.isfinite(o)
            cnt = {q: np.zeros((nb, nS)) for q in CLS}
            obs = {q: np.zeros((nb, nS)) for q in CLS}
            for q in CLS:
                m = mo_ & (cls == q)
                np.add.at(cnt[q], (b[m], st[m]), 1.0)
                np.add.at(obs[q], (b[m], st[m]), o[m])
            nN = cnt["N"].sum(0)
            ok = nN >= 30
            rate = np.where(ok, obs["N"].sum(0) / np.maximum(nN, 1), np.nan)
            res = {}
            for q in ("J", "R", "S"):
                nq = cnt[q].sum(0)
                matched = nq[ok].sum() / max(nq.sum(), 1)
                O = obs[q].sum(0)[ok].sum()
                E = (nq[ok] * rate[ok]).sum()
                # bootstrap
                nNr = W @ cnt["N"]
                oNr = W @ obs["N"]
                nqr = W @ cnt[q]
                oqr = W @ obs[q]
                with np.errstate(invalid="ignore", divide="ignore"):
                    rr = np.where(nNr[:, ok] > 0, oNr[:, ok] / nNr[:, ok], np.nan)
                    Er = np.nansum(np.where(np.isfinite(rr), nqr[:, ok] * rr, 0), 1)
                    Or = np.nansum(np.where(np.isfinite(rr), oqr[:, ok], 0), 1)
                    sir = Or / Er
                res[q] = (O / E if E > 0 else np.nan, np.nanquantile(sir, .1), np.nanquantile(sir, .9), matched,
                          int(nq[ok].sum()), len(np.unique(b[mo_ & (cls == q) & ok[st]])))
            point[okey] = (res, ok, rate)
            log(f"  {oname:13s}: " + " | ".join(f"SIR_{q} {res[q][0]:.2f} [{res[q][1]:.2f}, {res[q][2]:.2f}] (matched {res[q][3]:.0%}, n {res[q][4]})"
                                                for q in ("J", "R", "S")))
        # decision (combined impact, J)
        resJ = point["imp"][0]["J"]
        sup = resJ[4] >= 200 and resJ[5] >= 20 and resJ[3] >= 0.70
        loro = {}
        o = D["imp"]
        for rgx in REG:
            mm = m0 & (reg != rgx)
            nN = np.bincount(st[mm & (cls == "N")], minlength=nS).astype(float)
            oN = np.bincount(st[mm & (cls == "N")], weights=o[mm & (cls == "N")], minlength=nS)
            okk = nN >= 30
            rt = np.where(okk, oN / np.maximum(nN, 1), np.nan)
            nJ = np.bincount(st[mm & (cls == "J")], minlength=nS).astype(float)
            oJ = np.bincount(st[mm & (cls == "J")], weights=o[mm & (cls == "J")], minlength=nS)
            loro[rgx] = oJ[okk].sum() / max((nJ[okk] * rt[okk]).sum(), 1e-9)
        loso = {}
        for sn, sv in (("cool", 0), ("warm", 1)):
            mm = m0 & (season != sv)
            nN = np.bincount(st[mm & (cls == "N")], minlength=nS).astype(float)
            oN = np.bincount(st[mm & (cls == "N")], weights=o[mm & (cls == "N")], minlength=nS)
            okk = nN >= 30
            rt = np.where(okk, oN / np.maximum(nN, 1), np.nan)
            nJ = np.bincount(st[mm & (cls == "J")], minlength=nS).astype(float)
            oJ = np.bincount(st[mm & (cls == "J")], weights=o[mm & (cls == "J")], minlength=nS)
            loso[sn] = oJ[okk].sum() / max((nJ[okk] * rt[okk]).sum(), 1e-9)
        log("  leave-one-region-out SIR_J (impact): " + ", ".join(f"-{k_} {v:.2f}" for k_, v in loro.items()))
        log("  leave-one-season-out SIR_J (impact): " + ", ".join(f"-{k_} {v:.2f}" for k_, v in loso.items()))
        surv = bool(sup and resJ[2] < 0.80 and all(v < 1 for v in loro.values()))
        comps = [nm for nm, kk in (("FFW", "ffw"), ("reports", "rep")) if point[kk][0]["J"][2] < 1]
        lab = ("survives controls" if surv else "does not survive controls")
        labels[band] = (lab, comps)
        log(f"-> {band}: support {sup} (matched {resJ[3]:.0%}, n {resJ[4]}, blocks {resJ[5]}); SIR_J 90th {resJ[2]:.2f} < .80 "
            f"{resJ[2] < 0.80}; LORO all < 1 {all(v < 1 for v in loro.values())}: {lab}; components carrying: {comps or 'neither'}")
    log("")
    log(f"Labels: {labels}")
    (C.OUTPUT / f"s101_seed{seed}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 9191)
