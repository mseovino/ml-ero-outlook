"""Section 82: the CAPE boundary of the D2b low-instability rule (VALIDATION.md section 82; descriptive, no live change).
O/E of the pre-rule Layer 1 score by GEFS CAPE band among low-rate cells the rule could govern, on FFG truth and on
flash-flood impact truth (FFW or reports), with a 7-day valid-date block bootstrap.
    V2A_TAG=2run python -m scripts.edge82   -> output/edge82.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np

from ero import config as C, grid

REPORT = C.OUTPUT / "edge82.txt"
SAMPLE = (20250702, 20261004)
BANDS = {"G": (0, 50), "E": (50, 100), "U": (100, 200)}
BINS = [(a, a + 25) for a in range(0, 200, 25)] + [(200, 1e9)]
NBOOT = 2000
_lines = []


def log(s):
    print(s, flush=True)
    _lines.append(s)


def blocks(v, days):
    d0 = dt.date(2025, 7, 2)
    return np.array([(dt.date(x // 10000, x // 100 % 100, x % 100) - d0).days // days for x in v])


def systems(v):
    """Runs of consecutive valid days (a gap of >= 2 days splits)."""
    u = sorted({dt.date(x // 10000, x // 100 % 100, x % 100) for x in v})
    return sum(1 for i, d in enumerate(u) if i == 0 or (d - u[i - 1]).days >= 2)


def boot(p, y, band, blk, seed=82):
    """O/E per band (G, E, U) for the full sample and NBOOT block resamples (bands resampled jointly)."""
    ub, inv = np.unique(blk, return_inverse=True)
    S = {}
    for b in BANDS:
        m = band == b
        S[b] = (np.bincount(inv[m], weights=y[m], minlength=len(ub)), np.bincount(inv[m], weights=p[m], minlength=len(ub)))
    pick = np.random.default_rng(seed).integers(0, len(ub), (NBOOT, len(ub)))
    full = {b: S[b][0].sum() / S[b][1].sum() for b in BANDS}
    bs = {}
    for b in BANDS:
        o, e = S[b][0][pick].sum(1), S[b][1][pick].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            bs[b] = o / e
    return full, bs


def ci(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, [5, 95]) if len(x) else (np.nan, np.nan)


def classify(full, bs):
    rG, rU, gu = full["E"] / full["G"], full["E"] / full["U"], full["G"] / full["U"]
    cG, cU, cGU = ci(bs["E"] / bs["G"]), ci(bs["E"] / bs["U"]), ci(bs["G"] / bs["U"])
    inG, inU = cG[0] <= 1 <= cG[1], cU[0] <= 1 <= cU[1]
    if inG and cU[1] < 1:
        c = "resembles governed"
    elif inU and cG[0] > 1:
        c = "resembles ungoverned"
    elif cG[0] > 1 and cU[1] < 1:
        c = "intermediate"
    elif inG and inU:
        c = "unresolved"
    else:
        c = "other"
    txt = (f"rG {rG:.2f} [{cG[0]:.2f}, {cG[1]:.2f}]  rU {rU:.2f} [{cU[0]:.2f}, {cU[1]:.2f}]  "
           f"G/U {gu:.2f} [{cGU[0]:.2f}, {cGU[1]:.2f}]{' (boundary discriminates)' if cGU[1] < 1 else ''}")
    return c, txt


def support(v, y, band):
    out, ok = [], True
    for b in BANDS:
        m = band == b
        nd, ns, ne = len(np.unique(v[m])), systems(v[m]) if m.any() else 0, int(y[m].sum())
        out.append(f"{b}: cells {int(m.sum())}, valid days {nd}, systems {ns}, events {ne}")
        if b in ("G", "E"):
            ok &= nd >= 30 and ns >= 15 and ne >= 20
    return ok, "; ".join(out)


def run(tag, p, Y, v, band, days=7):
    """Classification per truth for one population; returns {truth: class}."""
    blk = blocks(v, days)
    res = {}
    log(f"\n--- {tag} ({days}-day blocks) ---")
    for tn, y in Y.items():
        ok, s = support(v, y, band)
        full, bs = boot(p, y, band, blk)
        c, txt = classify(full, bs)
        res[tn] = c if ok else "INSUFFICIENT"
        log(f"{tn}: O/E G {full['G']:.3f}  E {full['E']:.3f}  U {full['U']:.3f}  |  {txt}  ->  {res[tn]}")
        log(f"    support: {s}")
    return res


def main():
    from scripts.doctrine_gate import HIGH_TAU, gates
    from scripts.early_detect import CACHE
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts import hfa
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 82: the CAPE boundary of the D2b low-instability rule (VALIDATION.md section 82). Descriptive; no live change.")
    c = np.load(C.PROCESSED / "ufvs_layers79.npz")
    dates = c["dates"].tolist(); Z = c["Z"].astype(bool)
    di = {d: i for i, d in enumerate(dates)}
    z0 = np.load(CACHE)
    zz = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", zz)
    load("v10")
    fr = frame()
    fr["p_v20"] = zz["p_v20"][fr.k.values]
    k = fr.k.values
    pre = deployed(fr, zz["p_v20"].astype(float), yw)[k]
    sev = z0["sev"][k]
    conv, _, _ = gates(fr, pre, sev)

    day = fr.day.to_numpy(); vd = fr.valid.to_numpy(); region = fr.region.to_numpy()
    cape = fr.cape_max.to_numpy(float); ffg6 = fr.ffg6.to_numpy(float); pk1 = fr.hrrr_pk1.to_numpy(float)
    pk6 = np.fmax(fr.r_aifs_pk6.to_numpy(float) * ffg6, fr.r_ag_pk6.to_numpy(float) * ffg6)
    with np.errstate(invalid="ignore"):
        rate_low = np.where(day == 1, pk1 < 12.7, pk6 < 25.4)
        rate_known = np.where(day == 1, np.isfinite(pk1), np.isfinite(pk6))
        exempt = np.zeros(len(fr), bool)
        for d, t in HIGH_TAU.items():
            exempt |= (day == d) & (sev >= t) & (pre >= 0.40)
        pac = (region == "WEST") & (grid.LON2D[fr.iy, fr.ix] < -117)
        elig = (day <= 3) & (pre >= 0.15) & np.isfinite(cape) & rate_known & rate_low & ~pac & ~exempt
    insamp = (vd >= SAMPLE[0]) & (vd <= SAMPLE[1]) & np.isin(vd, dates)
    rep = insamp & (day <= 3)
    same = np.array_equal(elig[rep] & (cape[rep] < 50), conv[rep])
    log(f"Reproduction gate (0-50 band == doctrine_gate.gates conv mask on sample rows): {same}")
    if not same:
        log("STOP: reproduction gate failed.")
        REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        return

    rows = np.flatnonzero(insamp & elig)
    v, dd, rg, ca, p = vd[rows], day[rows], region[rows], cape[rows], pre[rows]
    iy, ix = fr.iy.values[rows], fr.ix.values[rows]
    ti = np.array([di[x] for x in v])
    yF = Z[ti, 0, iy, ix].astype(float)
    import pandas as pd
    imp, _, _ = impact_labels(pd.DataFrame({"valid": v, "iy": iy, "ix": ix}))
    Y = {"FFG": yF, "impact": imp.astype(float)}
    band = np.full(len(rows), "X", object)
    for b, (lo, hi) in BANDS.items():
        band[(ca >= lo) & (ca < hi)] = b
    nonw = rg != "WEST"
    log(f"Eligible rows (all regions) {len(rows)}; non-West {int(nonw.sum())}; WEST {int((~nonw).sum())}")

    res = run("PRIMARY: non-West, score >= 0.15", p[nonw], {t: y[nonw] for t, y in Y.items()}, v[nonw], band[nonw])
    run("Sensitivity: non-West, 14-day blocks", p[nonw], {t: y[nonw] for t, y in Y.items()}, v[nonw], band[nonw], days=14)
    sub = {}
    for name, regs in (("PLAINS+MDWST", ["PLAINS", "MDWST"]), ("NE+SE", ["NE", "SE"])):
        m = np.isin(rg, regs)
        sub[name] = run(f"Regional: {name}", p[m], {t: y[m] for t, y in Y.items()}, v[m], band[m])

    cls = list(res.values())
    conflict = any({sub["PLAINS+MDWST"][t], sub["NE+SE"][t]} == {"resembles governed", "resembles ungoverned"} for t in Y)
    if "INSUFFICIENT" in cls or all(x == "unresolved" for x in cls) or conflict \
            or {"resembles governed", "resembles ungoverned"} <= set(cls):
        verdict = "INCONCLUSIVE (existing rule retained)"
    elif "resembles governed" in cls:
        verdict = "INVESTIGATE THE BOUNDARY (a separately pre-registered amendment test; no live change)"
    elif "resembles ungoverned" in cls:
        verdict = "RETAIN THE BOUNDARY"
    elif "intermediate" in cls:
        verdict = "GRADUAL (no simple revised cutoff supported)"
    else:
        verdict = "INCONCLUSIVE (existing rule retained)"
    log(f"\nPer-truth classes (primary): {res}; regional conflict: {conflict}")
    log(f"VERDICT: {verdict}")

    log("\n=== Descriptive (no decision) ===")
    for tag, m in (("non-West, score >= 0.15", nonw), ("non-West, score >= 0.40", nonw & (p >= 0.40)),
                   ("WEST (east of 117W), score >= 0.15", ~nonw), ("non-West Day 1", nonw & (dd == 1)),
                   ("non-West Days 2-3", nonw & (dd >= 2))):
        log(f"\n{tag}: O/E by CAPE bin [90% interval], cells / valid days / events")
        blk = blocks(v[m], 7); ub, inv = np.unique(blk, return_inverse=True)
        pick = np.random.default_rng(82).integers(0, len(ub), (NBOOT, len(ub)))
        for tn, y in Y.items():
            out = []
            for lo, hi in BINS:
                q = (ca[m] >= lo) & (ca[m] < hi)
                if q.sum() == 0:
                    out.append(f"{lo:.0f}-{hi if hi < 1e8 else 'inf'}: -")
                    continue
                o = np.bincount(inv[q], weights=y[m][q], minlength=len(ub)); e = np.bincount(inv[q], weights=p[m][q], minlength=len(ub))
                with np.errstate(invalid="ignore", divide="ignore"):
                    r = o[pick].sum(1) / e[pick].sum(1)
                a, b = ci(r)
                out.append(f"{lo:.0f}-{hi if hi < 1e8 else 'inf'}: {o.sum() / e.sum():.3f} [{a:.2f},{b:.2f}] "
                           f"{int(q.sum())}/{len(np.unique(v[m][q]))}/{int(y[m][q].sum())}")
            log(f"  {tn}: " + "; ".join(out))
    REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    log(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
