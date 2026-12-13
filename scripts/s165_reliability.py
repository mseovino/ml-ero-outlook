"""Section 165: reliability step on the live impact-scale upper end (VALIDATION.md 165; PRODUCT_PHILOSOPHY.md).
    python -m scripts.s165_reliability   -> output/s165_reliability.txt
Live cells >= .40 are re-categorized by P_M = P(PP >= MDT within 1 cell) and P_H = P(PP HIGH within 1 cell), each a
penalized logistic regression on logit(live value) + region x season (+ day) offsets, leave-one-month-out.
MDT if P_M >= .40 (else SLGT .39); HIGH if P_M >= .60 and P_H >= .25. MRGL / SLGT unchanged.
"""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s158_layer_audit import boot, counts, csi
from scripts.s163_neighbourhood import areas

OUTF = C.OUTPUT / "s165_reliability.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
K3 = np.ones((3, 3), bool)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def design(f, rs, d, levels, regional):
    cols = [lg(f)[:, None], np.stack([d == 2, d == 3], 1).astype(float)]
    if regional:
        cols.append(np.stack([rs == lv for lv in levels], 1).astype(float))
    return np.hstack(cols)


def main():
    from sklearn.linear_model import LogisticRegression
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML, REG = S.ml_grids(), S.regions()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    FG, PPG = {}, {}
    for k in keys:
        FG[k] = shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model)
        PPG[k] = np.asarray(PP[k[0]])
    # cell table: cells with live >= .15
    rows = {n: [] for n in ("f", "yM", "yH", "rs", "d", "mon", "kidx", "cell", "se_cool")}
    for i, k in enumerate(keys):
        f, pp = np.nan_to_num(FG[k], nan=0.0), PPG[k]
        m = L & (f >= 0.15)
        cool = (k[0] // 100 % 100) in COOL
        rows["f"].append(f[m]); rows["yM"].append(ndi.binary_dilation(pp >= 3, K3)[m])
        rows["yH"].append(ndi.binary_dilation(pp >= 4, K3)[m])
        rows["rs"].append(np.char.add(REG[m].astype(str), "|cool" if cool else "|warm"))
        rows["d"].append(np.full(m.sum(), k[1])); rows["mon"].append(np.full(m.sum(), k[0] // 100))
        rows["kidx"].append(np.full(m.sum(), i)); rows["cell"].append(np.flatnonzero(m.ravel()))
        rows["se_cool"].append(np.full(m.sum(), cool) & (REG[m] == "SE"))
    T = {n: np.concatenate(x) for n, x in rows.items()}
    levels = sorted(set(T["rs"].tolist()))
    months = sorted(set(T["mon"].tolist()))
    log(f"Section 165: {len(keys)} Days 1-3 grids; {len(T['f'])} cells >= .15 ({int((T['f'] >= .4).sum())} >= .40); "
        f"{len(months)} months; region x season levels {len(levels)}")
    arms = {"R": (True, 0.60, False), "R70": (True, 0.70, False), "RN": (False, 0.60, False), "Rx": (True, 0.60, True)}
    PMa, PHa = {}, {}
    for a, (regional, _, excl) in arms.items():
        pm, ph = np.full(len(T["f"]), np.nan), np.full(len(T["f"]), np.nan)
        Xall = design(T["f"], T["rs"], T["d"], levels, regional)
        for mo in months:
            te, tr = T["mon"] == mo, T["mon"] != mo
            if excl:
                tr &= ~T["se_cool"]
            lm = LogisticRegression(C=1.0, max_iter=2000).fit(Xall[tr], T["yM"][tr])
            trh = tr & (T["f"] >= 0.40)
            lh = LogisticRegression(C=1.0, max_iter=2000).fit(Xall[trh], T["yH"][trh])
            pm[te], ph[te] = lm.predict_proba(Xall[te])[:, 1], lh.predict_proba(Xall[te])[:, 1]
        PMa[a], PHa[a] = pm, ph
    log("\n=== Fitted P_M / P_H (LOMO) vs observed, live cells >= .40 ===")
    up = T["f"] >= 0.40
    for a in arms:
        for nm, sel in (("all", up), ("SE cool", up & T["se_cool"]), ("other cool", up & ~T["se_cool"] & np.char.endswith(T["rs"], "cool")),
                        ("warm", up & np.char.endswith(T["rs"], "warm"))):
            if sel.any():
                log(f"  {a:3s} {nm:10s} n {int(sel.sum()):5d} | mean P_M {PMa[a][sel].mean():.2f} obs {T['yM'][sel].mean():.2f} | "
                    f"mean P_H {PHa[a][sel].mean():.2f} obs {T['yH'][sel].mean():.2f} | P_M >= .40 {int((PMa[a][sel] >= .4).sum())}")
    names = ["live"] + list(arms)
    AR = {a: [] for a in names}
    CNT = {a: [] for a in names}
    kd = np.array([k[1] for k in keys])
    cool_k = np.array([(k[0] // 100 % 100) in COOL for k in keys])
    for i, k in enumerate(keys):
        f, pp = FG[k], PPG[k]
        AR["live"].append(areas(f, pp, L)); CNT["live"].append(counts(f, pp, L))
        s = T["kidx"] == i
        cell, fv = T["cell"][s], T["f"][s]
        for a, (_, hm, _) in arms.items():
            g = f.copy().ravel()
            pm, ph = PMa[a][s], PHa[a][s]
            u = fv >= 0.40
            mdt = u & (pm >= 0.40)
            hi = mdt & (pm >= hm) & (ph >= 0.25)
            g[cell[u & ~mdt]] = 0.39
            g[cell[mdt]] = 0.40 + 0.29 * np.minimum(1, (pm[mdt] - 0.40) / 0.30)
            g[cell[hi]] = 0.70
            g = g.reshape(f.shape)
            AR[a].append(areas(g, pp, L)); CNT[a].append(counts(g, pp, L))
    AR = {a: np.array(x, float) for a, x in AR.items()}
    CNT = {a: np.array(x, float) for a, x in CNT.items()}
    log(f"\n=== Areas: MDT+ n / verified / wrong (share) | HIGH n / PP HIGH / wrong | cool MDT+ wrong | cell CSI MDT+ D1-3 | HIGH D1-3 ===")
    for a in names:
        s, sc = AR[a].sum(0), AR[a][cool_k].sum(0)
        log(f"  {a:4s} MDT+ {int(s[0]):4d} / {int(s[1]):4d} / {int(s[2]):4d} ({s[1] / max(s[0], 1):.2f}) | HIGH {int(s[3]):3d} / {int(s[4]):3d} / "
            f"{int(s[5]):3d} | cool wrong {int(sc[2]):3d} | " + " ".join(f"{csi(CNT[a][kd == d].sum(0), 2):.3f}" for d in (1, 2, 3))
            + " | " + " ".join(f"{csi(CNT[a][kd == d].sum(0), 3):.3f}" for d in (1, 2, 3)))
    for d in (1, 2, 3):
        log(f"  Day {d}: " + " | ".join(f"{a} MDT+ {int(AR[a][kd == d].sum(0)[0])}/{int(AR[a][kd == d].sum(0)[1])}/"
                                         f"{int(AR[a][kd == d].sum(0)[2])} HIGH {int(AR[a][kd == d].sum(0)[3])}/"
                                         f"{int(AR[a][kd == d].sum(0)[4])}/{int(AR[a][kd == d].sum(0)[5])}" for a in names))
    log("\n=== Pre-registered rule (R vs live) ===")
    L0, R0 = AR["live"].sum(0), AR["R"].sum(0)
    Lc, Rc = AR["live"][cool_k].sum(0), AR["R"][cool_k].sum(0)
    c = [R0[2] <= 0.7 * L0[2], R0[1] >= 0.85 * L0[1], R0[1] / max(R0[0], 1) >= L0[1] / max(L0[0], 1) + 0.05,
         R0[5] <= 0.5 * L0[5] and R0[4] >= 0.6 * L0[4], Rc[2] <= 0.6 * Lc[2]]
    msg, ok6 = [], True
    for d in (1, 2, 3):
        m = kd == d
        b = boot(CNT["R"][m], CNT["live"][m], seeds=(165, 2))
        lo = min(b[sd][0][2] for sd in b)
        ok6 &= lo >= -0.01
        msg.append(f"D{d} {csi(CNT['R'][m].sum(0), 2) - csi(CNT['live'][m].sum(0), 2):+.3f} (lo {lo:+.3f})")
    c.append(ok6)
    log(f"  (1) wrong MDT+ {int(R0[2])} vs {int(L0[2])} (<= 70%) {'ok' if c[0] else 'FAIL'}")
    log(f"  (2) verified MDT+ {int(R0[1])} vs {int(L0[1])} (>= 85%) {'ok' if c[1] else 'FAIL'}")
    log(f"  (3) share verified {R0[1] / max(R0[0], 1):.2f} vs {L0[1] / max(L0[0], 1):.2f} (+.05) {'ok' if c[2] else 'FAIL'}")
    log(f"  (4) wrong HIGH {int(R0[5])} vs {int(L0[5])} (<= 50%); PP-HIGH HIGH {int(R0[4])} vs {int(L0[4])} (>= 60%) {'ok' if c[3] else 'FAIL'}")
    log(f"  (5) cool wrong MDT+ {int(Rc[2])} vs {int(Lc[2])} (<= 60%) {'ok' if c[4] else 'FAIL'}")
    log(f"  (6) cell CSI MDT+ {'; '.join(msg)} {'ok' if c[5] else 'FAIL'}")
    log("=> PASS: offer to the forecaster" if all(c) else "=> FAIL: recorded, no live change")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
