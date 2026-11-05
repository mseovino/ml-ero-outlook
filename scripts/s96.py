"""Section 96: null-refit check of rule (6). S2E's five columns (section 95) built from date-shuffled CPC grids (seeds
1-10), refit through the section 95 pipeline; the real S2E runs first as the anchor. A check of the rule, not a candidate.
    V2A_TAG=2run python -m scripts.s96   -> output/s96.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import numpy as np

from ero import config as C, grid
from scripts.s95 import d2b

REPORT = C.OUTPUT / "s96.txt"
SEEDS = range(1, 11)


def cpc_columns_mapped(df, P, src):
    """As s94.cpc_columns, but row init s takes the CPC grid of init src[s] (src = identity for the real S2E)."""
    from scipy import ndimage as ndi_
    n = len(df)
    c = np.full(n, np.nan, np.float32); c3 = np.full(n, np.nan, np.float32)
    inits = df.init.to_numpy()
    for s_ in np.unique(inits):
        g = P.grid(int(src[int(s_)]))
        if g is None:
            continue
        g = g / 100.0
        fin = np.isfinite(g)
        num = ndi_.uniform_filter(np.where(fin, g, 0.0), size=3)
        den = ndi_.uniform_filter(fin.astype(float), size=3)
        g3 = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        j = np.flatnonzero(inits == s_)
        c[j] = g[df.iy.values[j], df.ix.values[j]]
        c3[j] = g3[df.iy.values[j], df.ix.values[j]]
    miss = ~np.isfinite(c)
    c = np.where(miss, 0.5, c).astype(np.float32)
    c3 = np.where(np.isfinite(c3), c3, c).astype(np.float32)
    return c[:, None], c3[:, None], miss.astype(np.float32)[:, None]


def main():
    from scripts import fit_v12, fit_v12_addons, fit_v20, hfa
    from scripts.cpc_soil import Pct
    from scripts.ec_instability import deployed
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w_maps import truth_labels
    assert C.TRUTH == "ufvs_v2w_masked"
    out = open(REPORT, "w", encoding="utf-8")

    def log(s):
        out.write(s + "\n"); out.flush(); print(s, flush=True)
    log("Section 96: null-refit check of rule (6) (VALIDATION.md section 96).")
    z0 = np.load(CACHE)
    z = {**{k: z0[k] for k in z0.files}, "p_v20": np.load(hfa.OOF_U)["p_v20"]}
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    cur = d2b(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)
    df, Xc = fit_v12.load("v10")
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    base = np.hstack([Xc, A, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    off = Xc.shape[1] + A.shape[1]
    ra = base[:, off + fit_v20.NAMES.index("r_aifs_pk6")][:, None]
    rg = base[:, off + fit_v20.NAMES.index("r_ag_pk6")][:, None]
    U2 = np.hstack([base, hfa.urban_columns(df.iy.values, df.ix.values, ra[:, 0], rg[:, 0])])
    f32 = lambda a: a.astype(np.float32)
    E = (group_of(grid.LATS[df.iy.values], grid.LONS[df.ix.values]) != "WEST").astype(np.float32)[:, None]
    P = Pct()
    ui = np.unique(df.init.to_numpy()).astype(int)

    def s2e(src):
        cp, cp3, cmiss = cpc_columns_mapped(df, P, src)
        c0, c30 = f32((cp - 0.5) * E), f32((cp3 - 0.5) * E)
        return np.hstack([U2, c0, c30, f32(cmiss * E), f32(c0 * ra), f32(c0 * rg)])

    def refit(X, d):
        fit_v12.rng = np.random.default_rng(0)
        return fit_v20.preds(X, y, df, d, True)[0]

    d13 = (df.day <= 3).to_numpy() & np.isfinite(cur)
    warm = np.isin((df.valid // 100 % 100).to_numpy(), (6, 7, 8, 9))
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    grp = np.full(len(df), "", object)
    grp[d13] = group_of(grid.LATS[df.iy.values[d13]], grid.LONS[df.ix.values[d13]])
    masks = {"pooled": d13, "WEST cool": d13 & (grp == "WEST") & ~warm, "PLAINS cool": d13 & (grp == "PLAINS") & ~warm,
             "MDWST warm": d13 & (grp == "MDWST") & warm}
    T0 = {k: fit_v20.cat_table(cur, imp, df, m) for k, m in masks.items()}
    b0 = {k: bss(t) for k, t in T0.items()}
    log("incumbent impact fair BSS: " + ", ".join(f"{k} {v:+.4f}" for k, v in b0.items()))
    rows = []
    for nm, src in [("S2E (anchor)", {s: s for s in ui})] + [
            (f"null seed {s}", dict(zip(ui, np.random.default_rng(s).permutation(ui)))) for s in SEEDS]:
        if nm != "S2E (anchor)":
            same = np.mean([src[s] == s for s in ui])
            assert same < 0.01, same
        X = s2e(src)
        full = z["p_v20"].astype(float).copy()
        for d in (1, 2, 3):
            m = (df.day == d).to_numpy() & np.isfinite(z["p_v20"])
            full[m] = refit(X, d)[m]
        f2 = fr.copy()
        f2["p_v20"] = full[f2.k.values]
        a = np.where(d13, d2b(f2, deployed(f2, full, yw), sev), cur)
        r = {}
        for k, m in masks.items():
            T1 = fit_v20.cat_table(a, imp, df, m)
            fit_v12_addons.rng = np.random.default_rng(9191)
            r[k] = (bss(T1), p_worse(T1, T0[k]))
        r6 = r["WEST cool"][1] < 0.5 and r["PLAINS cool"][1] < 0.5
        rows.append((nm, r, r6))
        log(f"{nm:13s}: " + ", ".join(f"{k} {v[0]:+.4f} ({v[0] - b0[k]:+.4f}, P(worse) {v[1]:.0%})" for k, v in r.items())
            + f"; rule (6) {'pass' if r6 else 'FAIL'}")
    anc = rows[0][1]
    void = round(anc["WEST cool"][0], 4) != 0.1753 or round(anc["pooled"][0], 4) != 0.0885
    nulls = rows[1:]
    nf = sum(not r6 for _, _, r6 in nulls)
    dW = anc["WEST cool"][0] - b0["WEST cool"]
    nW = sum(r["WEST cool"][0] - b0["WEST cool"] <= dW for _, r, _ in nulls)
    dP = anc["pooled"][0] - b0["pooled"]
    nP = [r["pooled"][0] - b0["pooled"] for _, r, _ in nulls]
    nwf = sum(r["WEST cool"][1] >= 0.5 for _, r, _ in nulls)
    log(f"anchor reproduces section 95 (cool WEST .1753, pooled .0885): {not void}")
    log(f"(a) rule (6) fails in {nf} / 10 null draws (cool WEST alone {nwf} / 10) -> "
        + ("rule (6) fails often on refit noise" if nf >= 3 else "West failures are not ordinary refit noise" if nf <= 1 else "inconclusive"))
    log(f"(b) S2E cool WEST change {dW:+.4f}; null draws dropping as much or more: {nW} / 10 -> "
        + ("within the null range" if nW >= 2 else "outside the null range"))
    log(f"(c) S2E pooled impact change {dP:+.4f}; null pooled changes min {min(nP):+.4f} median {np.median(nP):+.4f} max {max(nP):+.4f}; "
        + ("larger than every null draw" if dP > max(nP) else "not larger than every null draw"))
    if void:
        log("VERDICT: void - the anchor did not reproduce section 95")
    out.close()


if __name__ == "__main__":
    main()
