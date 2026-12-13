"""Section 171: is the upper-end trade-off partly a truth artifact? CREST streamflow as an evaluation-only truth
(VALIDATION.md 171).
    python -m scripts.s171_crest_truth   -> output/s171_crest_truth.txt
CREST-PP (CP): impact cells = cell max unit streamflow >= U; s124 Gaussian (sigma 2.5); categories .05/.15/.40/.70.
U frequency-matched to PP v5.3's total >= MRGL cell count over the window.
"""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s165_reliability import design

OUTF = C.OUTPUT / "s171_crest_truth.txt"
CDIR = C.PROCESSED / "crest_usf"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
THR = np.array([0.05, 0.15, 0.40, 0.70])
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def usf(v):
    p = CDIR / f"usf_{v}.npz"
    return np.load(p)["usf"] if p.exists() else None


def cp_cat(u, U, gauss, L):
    p = gauss(np.nan_to_num(u, nan=0.0) >= U, 2.5)
    return np.where(L, np.searchsorted(THR, p, "right"), 0)


def area_verdicts(f, truths, L, reg=None):
    """[(size, max cat near under each truth..., [is SE])] for 8-connected live areas >= .40."""
    lab, n = ndi.label((np.nan_to_num(f) >= 0.40) & L, K3)
    out = []
    for j in range(1, n + 1):
        m = lab == j
        near = ndi.binary_dilation(m, K3, iterations=2) & L
        r = [int(m.sum())] + [int(t[near].max()) for t in truths]
        if reg is not None:
            r.append(int((reg[m] == "SE").mean() > 0.5))
        out.append(r)
    return out


def main():
    from sklearn.linear_model import LogisticRegression
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, gauss, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML, REG = S.ml_grids(), S.regions()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    U_ = {v: usf(v) for v in sorted({k[0] for k in keys})}
    keys = [k for k in keys if k[0] in PP and U_[k[0]] is not None]
    days = sorted({k[0] for k in keys})
    log(f"Section 171: {len(keys)} Days 1-3 grids, {len(days)} valid days with PP and CREST "
        f"({sum(U_[v] is None for v in U_)} days without CREST)")
    target = sum(int(((np.asarray(PP[v]) >= 1) & L).sum()) for v in days)
    lo, hi = 0.2, 40.0
    for _ in range(30):
        mid = (lo * hi) ** 0.5
        cnt = sum(int((cp_cat(U_[v], mid, gauss, L) >= 1).sum()) for v in days)
        lo, hi = (mid, hi) if cnt > target else (lo, mid)
    U = (lo * hi) ** 0.5
    CP = {v: cp_cat(U_[v], U, gauss, L) for v in days}
    PPc = {v: np.asarray(PP[v]) for v in days}
    log(f"  U (frequency-matched) = {U:.2f} m3/s/km2; >= MRGL cells PP {target}, CP {sum(int((CP[v] >= 1).sum()) for v in days)}")
    for lvl, nm in ((2, "SLGT+"), (3, "MDT+"), (4, "HIGH")):
        a = np.array([(PPc[v] >= lvl).any() for v in days]); b = np.array([(CP[v] >= lvl).any() for v in days])
        ca = sum(int((PPc[v] >= lvl).sum()) for v in days); cb = sum(int((CP[v] >= lvl).sum()) for v in days)
        log(f"  {nm} days: PP {int(a.sum())}, CP {int(b.sum())}, both {int((a & b).sum())} | cells PP {ca}, CP {cb}")
    AI, SV = aifs_grids(keys), sev_grids()
    FG = {k: np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model), nan=0.0) for k in keys}
    cool = {k: (k[0] // 100 % 100) in COOL for k in keys}
    A = []
    for k in keys:
        for r in area_verdicts(FG[k], (PPc[k[0]], CP[k[0]]), L, REG):
            A.append([k[1], cool[k]] + r)
    A = np.array(A, float)            # day, cool, size, ppmax, cpmax, SE
    vP, wP, vC, wC = A[:, 3] >= 3, A[:, 3] <= 2, A[:, 4] >= 3, A[:, 4] <= 2
    n = len(A)
    log(f"\n=== (a)/(b) live MDT+ areas ({n}) ===")
    log(f"  under PP: verified {int(vP.sum())} ({vP.mean():.2f}), wrong {int(wP.sum())} ({wP.mean():.2f})")
    log(f"  under CP: verified {int(vC.sum())} ({vC.mean():.2f}), wrong {int(wC.sum())} ({wC.mean():.2f})")
    agree = ((vP & vC) | (wP & wC) | (~vP & ~wP & ~vC & ~wC)).mean()
    log(f"  verdict agreement (verified / wrong / neither): {agree:.2f}; PP-wrong areas verified under CP: "
        f"{int((wP & vC).sum())} of {int(wP.sum())} ({(wP & vC).sum() / max(wP.sum(), 1):.2f}); PP-verified areas wrong under CP: "
        f"{int((vP & wC).sum())} of {int(vP.sum())}")
    for nm, s in (("cool", A[:, 1] == 1), ("warm", A[:, 1] == 0), ("small <= 4 cells", A[:, 2] <= 4), ("large > 4", A[:, 2] > 4), ("SE cool", (A[:, 1] == 1) & (A[:, 5] == 1))):
        log(f"  {nm:16s} n {int(s.sum()):4d}: PP verified {vP[s].mean():.2f} wrong {wP[s].mean():.2f} | CP verified {vC[s].mean():.2f} wrong {wC[s].mean():.2f}")
    # (c) curve of the 165 R arm under both truths
    rows = {n_: [] for n_ in ("f", "yM", "rs", "d", "mon", "kidx", "cell")}
    for i, k in enumerate(keys):
        f, pp = FG[k], PPc[k[0]]
        m = L & (f >= 0.15)
        rows["f"].append(f[m]); rows["yM"].append(ndi.binary_dilation(pp >= 3, K3)[m])
        rows["rs"].append(np.char.add(REG[m].astype(str), "|cool" if cool[k] else "|warm"))
        rows["d"].append(np.full(m.sum(), k[1])); rows["mon"].append(np.full(m.sum(), k[0] // 100))
        rows["kidx"].append(np.full(m.sum(), i)); rows["cell"].append(np.flatnonzero(m.ravel()))
    T = {n_: np.concatenate(x) for n_, x in rows.items()}
    X = design(T["f"], T["rs"], T["d"], sorted(set(T["rs"].tolist())), True)
    PM = np.full(len(X), np.nan)
    for mo in sorted(set(T["mon"].tolist())):
        te, tr = T["mon"] == mo, T["mon"] != mo
        PM[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], T["yM"][tr]).predict_proba(X[te])[:, 1]
    up = T["f"] >= 0.40
    idx = [np.flatnonzero((T["kidx"] == i) & up) for i in range(len(keys))]
    log("\n=== (c) 165 R-arm curve (theta: wrong / verified MDT+ areas) under PP and CP ===")
    out = {"PP": [], "CP": []}
    for th in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        tot = {"PP": np.zeros(2), "CP": np.zeros(2)}
        for i, k in enumerate(keys):
            g = FG[k].copy().ravel()
            j = idx[i]
            keep = PM[j] >= th
            g[T["cell"][j][~keep]] = 0.39
            for r in area_verdicts(g.reshape(FG[k].shape), (PPc[k[0]], CP[k[0]]), L):
                tot["PP"] += [r[1] <= 2, r[1] >= 3]
                tot["CP"] += [r[2] <= 2, r[2] >= 3]
        for t in out:
            out[t].append((th, *tot[t]))
    for t in out:
        log(f"  {t}: " + "; ".join(f"{th:.2f}: {int(w)}/{int(v)} ({v / max(v + w, 1):.2f})" for th, w, v in out[t]))
    dv = vC.mean() - vP.mean()
    flip = (wP & vC).sum() / max(wP.sum(), 1)
    rep = agree
    log("\n=== Pre-declared reading ===")
    log(f"  share verified CP - PP {dv:+.2f}; PP-wrong verified under CP {flip:.2f}; verdict agreement {rep:.2f}")
    if dv >= 0.10 and flip >= 0.30:
        log("=> PARTLY A TRUTH ARTIFACT")
    elif rep >= 0.70 and abs(dv) < 0.05:
        log("=> TRADE-OFF IS REAL")
    else:
        log("=> MIXED")
    log("\n=== Descriptive ===")
    for v_lab, v in (("12/01/26 CA", 20261201), ("11/30/26 CA", 20261130), ("12/02/26", 20261202), ("12/12/26", 20261212)):
        u = usf(v)
        if u is None:
            log(f"  {v_lab}: no CREST file"); continue
        c = cp_cat(u, U, gauss, L)
        for rn, rr in (("West", ["Pacific", "WEST other"]), ("SE", ["SE"])):
            m = np.isin(REG, rr) & L
            log(f"  {v_lab} {rn}: max usf {np.nanmax(u[m]):.1f}, CP max cat {int(c[m].max())}, cells CP >= MDT {int((c[m] >= 3).sum())}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
