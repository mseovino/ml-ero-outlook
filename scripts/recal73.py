"""Section 73: Southwest low-instability recalibration (Layer 1; rules: VALIDATION.md section 73). Evaluation only.
    V2A_TAG=2run python -m scripts.recal73   -> output/recal73.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

from collections import Counter

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit

from ero import config as C, grid

REPORT = C.OUTPUT / "recal73.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
EPS = 1e-4
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def ll(q, y):
    q = np.clip(q, EPS, 1 - EPS)
    return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))


def fit(c, p, y):
    lp = logit(np.clip(p, EPS, 1 - EPS))
    if c == "C0":
        return ()
    if c == "C1":
        return (minimize_scalar(lambda a: ll(expit(lp + a), y), bounds=(-4, 4), method="bounded").x,)
    if c == "C2":
        return tuple(minimize(lambda t: ll(expit(t[0] + t[1] * lp), y), [0.0, 1.0], method="Nelder-Mead").x)
    t = p >= 0.25
    if not t.any():
        return (1.0,)
    return (minimize_scalar(lambda b: ll(0.25 + b * (p[t] - 0.25), y[t]), bounds=(0, 1.5), method="bounded").x,)


def apply(c, th, p):
    lp = logit(np.clip(p, EPS, 1 - EPS))
    if c == "C0":
        return p.copy()
    if c == "C1":
        return expit(lp + th[0])
    if c == "C2":
        return expit(th[0] + th[1] * lp)
    return np.where(p >= 0.25, np.clip(0.25 + th[0] * (p - 0.25), EPS, 1 - EPS), p)


CANDS = ("C0", "C1", "C2", "C3")


def loso(c, p, y, sysid, ids):
    out = np.full(len(p), np.nan)
    for s in ids:
        te = sysid == s
        tr = np.isin(sysid, ids) & ~te
        out[te] = apply(c, fit(c, p[tr], y[tr]), p[te])
    return out


def sboot(sysid, a, b, n=2000, seed=73):
    """Bootstrap over systems of mean(a) - mean(b) (per-row values)."""
    ids, inv = np.unique(sysid, return_inverse=True)
    sa = np.bincount(inv, weights=a); sb = np.bincount(inv, weights=b); nn = np.bincount(inv).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(ids), (n, len(ids)))
    return (sa[pick].sum(1) - sb[pick].sum(1)) / nn[pick].sum(1)


def main():
    from scripts.cap71 import fa_rows
    from scripts.doctrine_gate import gates
    from scripts.ec_instability import deployed
    from scripts.fit_v12 import load
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.support72 import systems  # noqa: F401  (same system definition, implemented inline below)
    from scripts.truth_v2w_maps import truth_labels
    from scripts import hfa
    from scripts.early_detect import CACHE
    import datetime as dt
    assert C.TRUTH == "ufvs_v2w_masked"
    log("Section 73: Southwest low-instability recalibration (VALIDATION.md section 73). Evaluation only; nothing live changes.")
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    df, _ = load("v10")
    assert (df.init.values == z["init"]).all()
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    pre_full = deployed(fr, z["p_v20"].astype(float), yw)
    k = fr.k.values
    p_all = pre_full[k]
    lat, lon = grid.LAT2D[fr.iy, fr.ix], grid.LON2D[fr.iy, fr.ix]
    cape = fr.cape_max.to_numpy(float)
    with np.errstate(invalid="ignore"):
        ratio = np.fmax(fr.r_aifs_pk6.to_numpy(float), fr.r_ag_pk6.to_numpy(float))
        pop = ((lat >= 31) & (lat <= 42) & (lon >= -117) & (lon <= -102) & (cape < 250) & (ratio < 0.5)
               & np.isin(fr.month.to_numpy(), COOL) & np.isfinite(p_all) & (p_all >= 0.05))
    idx = np.where(pop)[0]
    q = fr.iloc[idx]
    p = p_all[idx]
    y = z["label"].astype(float)[k][idx]
    yv = yw[k][idx].astype(float)
    imp_all, _, _ = impact_labels(fr)
    yi = imp_all[idx].astype(float)
    ye = np.maximum(yi, fa_rows(q.valid.values, q.iy.values, q.ix.values)).astype(float)
    day = q.day.to_numpy()
    cp = cape[idx]
    # systems: runs of the population's valid dates with gaps of at most one day
    od = np.array([dt.datetime.strptime(str(int(v)), "%Y%m%d").toordinal() for v in q.valid.values])
    ud = np.unique(od)
    sid_of = {}
    s = -1
    for i, d in enumerate(ud):
        if i == 0 or d - ud[i - 1] > 1:
            s += 1
        sid_of[d] = s
    sysid = np.array([sid_of[d] for d in od])
    ids = np.unique(sysid)
    log(f"population: {len(idx)} cells, {q.valid.nunique()} valid days, {len(ids)} systems; base rate official {y.mean():.3f}, "
        f"v2w {yv.mean():.3f}, impact {yi.mean():.3f}; mean p {p.mean():.3f}; 40%+ cells {(p >= 0.4).sum()}")
    log("system sizes (cells): " + ", ".join(f"{int((sysid == s).sum())}" for s in ids))

    # fixed candidates, LOSO (descriptive)
    fixed = {c: loso(c, p, y, sysid, ids) for c in CANDS}
    for c in CANDS:
        th = fit(c, p, y)
        log(f"  {c}: all-data parameters {np.round(th, 3).tolist()}; LOSO Brier official {np.mean((fixed[c] - y) ** 2):.5f} (descriptive)")

    # nested procedure
    proc = np.full(len(p), np.nan)
    picks = []
    for s in ids:
        tr_ids = ids[ids != s]
        tr = np.isin(sysid, tr_ids)
        inner = {c: np.mean((loso(c, p, y, sysid, tr_ids)[tr] - y[tr]) ** 2) for c in CANDS}
        best = min(CANDS, key=lambda c: inner[c])
        picks.append(best)
        te = sysid == s
        proc[te] = apply(best, fit(best, p[tr], y[tr]), p[te])
    cnt = Counter(picks)
    modal, mfreq = cnt.most_common(1)[0]
    log(f"nested selection picks per outer fold: {dict(cnt)} (modal {modal} {mfreq / len(ids):.0%})")

    se0, se1 = (p - y) ** 2, (proc - y) ** 2
    b0, b1 = se0.mean(), se1.mean()
    d = sboot(sysid, se1, se0)
    pb = float(np.mean(d < 0))
    r1 = (b1 < b0) and pb >= 0.90
    log(f"\n(1) Brier official: C0 {b0:.5f} -> procedure {b1:.5f} (delta {b1 - b0:+.5f}; 5/50/95% {np.quantile(d, .05):+.5f} / "
        f"{np.quantile(d, .5):+.5f} / {np.quantile(d, .95):+.5f}); P(better) {pb:.0%} -> {'PASS' if r1 else 'FAIL'}")
    m40 = p >= 0.40
    o40 = y[m40].mean() if m40.any() else np.nan
    r2 = bool(m40.any() and abs(proc[m40].mean() - o40) < abs(p[m40].mean() - o40))
    log(f"(2) C0 40%+ cells (n={int(m40.sum())}, {q.valid[m40].nunique()} days): observed {o40:.3f}; C0 mean {p[m40].mean():.3f}; "
        f"procedure mean {proc[m40].mean():.3f} -> {'PASS' if r2 else 'FAIL'}")
    r3 = True
    for tn, yy in (("impact (FFW+reports)", yi), ("expanded (+FA.W)", ye)):
        dd = sboot(sysid, (proc - yy) ** 2, (p - yy) ** 2)
        pw = float(np.mean(dd > 0.002))
        ok = pw < 0.80
        r3 &= ok
        log(f"(3) guardrail {tn}: Brier {np.mean((p - yy) ** 2):.5f} -> {np.mean((proc - yy) ** 2):.5f}; P(worse by > 0.002) {pw:.0%} -> {'PASS' if ok else 'FAIL'}")
    r4 = True
    for dy in (1, 2, 3):
        m = day == dy
        if not m.any():
            continue
        a0, a1 = np.mean(se0[m]), np.mean(se1[m])
        ok = a1 - a0 <= 0.005
        r4 &= ok
        log(f"(4) Day {dy}: n={int(m.sum())} days {q.valid[m].nunique()}: Brier official {a0:.5f} -> {a1:.5f} -> {'ok' if ok else 'WORSE'}")
    r5 = (mfreq / len(ids) >= 0.70) and len(ids) >= 8
    log(f"(5) selection stability: modal {modal} in {mfreq}/{len(ids)} folds; systems {len(ids)} -> {'PASS' if r5 else 'FAIL'}")
    allok = r1 and r2 and r3 and r4 and r5
    log(f"\nVERDICT: {'PASS' if allok else 'NO CHANGE (default)'}  [(1) {r1} (2) {r2} (3) {r3} (4) {r4} (5) {r5}]")

    log("\nReported (official unless named):")
    for nm, m in (("CAPE < 50", cp < 50), ("CAPE 50-250", cp >= 50)):
        log(f"  {nm}: n={int(m.sum())} Brier {np.mean(se0[m]):.5f} -> {np.mean(se1[m]):.5f}; v2w {np.mean((p[m] - yv[m]) ** 2):.5f} -> {np.mean((proc[m] - yv[m]) ** 2):.5f}")
    log(f"  v2w (diagnostic) all: Brier {np.mean((p - yv) ** 2):.5f} -> {np.mean((proc - yv) ** 2):.5f}")
    log("  reliability by bin of each forecast (cells / mean fc / observed official / observed v2w / observed impact):")
    for nm, f in (("C0", p), ("procedure", proc), *((f"{c} fixed", fixed[c]) for c in ("C1", "C2", "C3"))):
        row = []
        for lo, hi in ((0.05, 0.15), (0.15, 0.25), (0.25, 0.40), (0.40, 1.01)):
            m = (f >= lo) & (f < hi)
            row.append(f"[{lo:.2f}-{min(hi, 1):.2f}) {int(m.sum())} / {f[m].mean() if m.any() else np.nan:.3f} / "
                       f"{y[m].mean() if m.any() else np.nan:.3f} / {yv[m].mean() if m.any() else np.nan:.3f} / {yi[m].mean() if m.any() else np.nan:.3f}")
        log(f"    {nm:12s} " + " | ".join(row))
    sizes = {sid: int((sysid == sid).sum()) for sid in ids}
    big = sorted(ids, key=lambda sid: -sizes[sid])[:2]
    wins = sum(np.mean(se1[sysid == sid]) < np.mean(se0[sysid == sid]) - 1e-12 for sid in ids)
    loss = sum(np.mean(se1[sysid == sid]) > np.mean(se0[sysid == sid]) + 1e-12 for sid in ids)
    log(f"  per-system: better {wins}, worse {loss}, unchanged {len(ids) - wins - loss}; systems with C0 >= 25% cells: {sum((p[sysid == sid] >= 0.25).any() for sid in ids)}")
    log(f"  sensitivity (reported, not pre-registered): procedure better in {wins}/{len(ids)} systems; dates of the two largest: "
        + ", ".join(f"{q.valid.values[sysid == sid].min()}-{q.valid.values[sysid == sid].max()} ({sizes[sid]} cells)" for sid in big))
    for nm, m in (("without the largest", sysid != big[0]), ("without the two largest", ~np.isin(sysid, big))):
        dd = sboot(sysid[m], se1[m], se0[m])
        log(f"    {nm}: n={int(m.sum())} Brier {np.mean(se0[m]):.5f} -> {np.mean(se1[m]):.5f}; P(better) {np.mean(dd < 0):.0%}")
    sev = z["sev"][k]
    conv, _, _ = gates(fr, pre_full[k], sev)
    g = conv[idx]
    log(f"  D2b interaction (reported only): governed cells in the population {int(g.sum())}; above 0.39 before {int((g & (p > 0.39)).sum())}, "
        f"after the procedure {int((g & (proc > 0.39)).sum())}")
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
