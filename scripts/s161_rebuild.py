"""Section 161: rebuild phases 2-3 - severity models, category map, head-to-head vs the live chain (VALIDATION.md 161).
    python -m scripts.s161_rebuild   -> output/s161_rebuild.txt (+ data/processed/research/s161_counts.npz)
Severity models (s160 RI features, trained on valid < 2025-07-02) -> s_M (Days 1-3), s_H (Day 1) on 142 candidate cells;
rebuilt grid = clean-truth Candidate C lower chain (S, M) + MDT from (c, s_M) + D + Day 1 HIGH from (c, s_H); thresholds
fitted leave-one-month-out on PP v5.3; compared with the live chain (s133_d45.shadow on C0).
"""
import datetime as dt
import itertools
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import impact_overlay as IO
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s142_highmodel import LGB_PARAMS, LGB_ROUNDS, feats
from scripts.s158_layer_audit import boot, counts, csi
from scripts.s160_ingredients import INAMES, RCOLS, TABLE, ingredients

OUTF = C.OUTPUT / "s161_rebuild.txt"
CNT = C.PROCESSED / "research" / "s161_counts.npz"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
A1, B1, A2 = (.15, .20, .25, .30, .35), (.2, .3, .4, .5, .6), (.40, .50, .60, 9.0)
A3, B3 = (.30, .40, .50), (.05, .10, .15, .20, .30)
MCOMB = list(itertools.product(A1, B1, A2))
HCOMB = [None] + list(itertools.product(A3, B3))
SEEDS = (161, 2)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def sev_models():
    import lightgbm as lgb
    Z = np.load(TABLE)
    M = {}
    for d in (1, 2, 3):
        v = Z[f"{d}_v"]
        tr = v < 20250702
        F = np.column_stack([Z[f"{d}_X"][:, RCOLS], Z[f"{d}_Xi"]])[tr]
        for tgt, nm in (("yM", "M"), ("yH", "H")):
            if nm == "H" and d != 1:
                continue
            y = Z[f"{d}_{tgt}"][tr].astype(np.float32)
            M[(nm, d)] = lgb.train({**LGB_PARAMS, "seed": 101}, lgb.Dataset(F, y), LGB_ROUNDS)
            log(f"  severity model {nm} Day {d}: {int(tr.sum()):,} rows, {int(y.sum()):,} positive")
    return M


def sev_grids(M, v, d):
    out = {}
    z = np.zeros(grid.NY * grid.NX)
    r = feats(v, d)
    init = int(f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}")
    G = ingredients(init, d) if r is not None else None
    for nm in ("M", "H"):
        if (nm, d) not in M:
            continue
        g = z.copy()
        if r is not None and G is not None:
            idx, x = r
            F = np.column_stack([x[:, RCOLS]] + [G[n].ravel()[idx] for n in INAMES])
            g[idx] = M[(nm, d)].predict(F)
        out[nm] = g.reshape(grid.NY, grid.NX)
    return out, r is not None and G is not None


def lower(c, model):
    r = model["rules"]
    g = IO._small(c, 0.15, 0.40, 0.149, r["S_n"], r["buf_km"])
    g = np.where(np.isfinite(g) & (g >= r["M_t"]) & (g < 0.05), 0.05, g)
    return g


def mdt_grid(c, low, sM, comb, dn, model):
    a1, b1, a2 = comb
    cc = np.nan_to_num(c, nan=0.0)
    m = ((cc >= a1) & (sM >= b1)) | (cc >= a2)
    pre = np.where(m, np.clip(cc, 0.40, 0.69), np.minimum(np.nan_to_num(low, nan=0.0), 0.39))
    return IO._small(pre, 0.40, 0.70, 0.399, dn, model["rules"]["buf_km"])


def high_mask(g, c, sH, hc):
    if hc is None:
        return np.zeros(g.shape, bool)
    a3, b3 = hc
    h = (g >= 0.40) & (np.nan_to_num(c, nan=0.0) >= a3) & (sH >= b3)
    lab, n = ndi.label(h, np.ones((3, 3)))
    for j in range(1, n + 1):
        if (lab == j).sum() < 3:
            h[lab == j] = False
    return h


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids as mb_sev
    from scripts.s124_pp import FLASH_SRC, L, PPV, pp_backtest
    from scripts.s133_d45 import shadow
    assert PPV == "v5" and FLASH_SRC == "iem"
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    p0 = np.load(C.PROCESSED / "s159_preds.npz")["P0"]
    Rk = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    GC, GP = to_grids(Rk, z["C0"], ML), to_grids(Rk, p0, ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP and k in GC and k in GP]
    log(f"Section 161: {len(keys)} Days 1-3 grids, 2025-07-02 .. 2026-09-30 vs PP v5.3")
    M = sev_models()
    AI, SV = aifs_grids(keys), mb_sev()
    F = np.load(C.PROCESSED / "ffw_truth.npz")
    fi = {int(v): i for i, v in enumerate(F["dates"])}
    nM, nH = len(MCOMB), len(HCOMB)
    Acnt = np.zeros((len(keys), nM, 14))
    Hcnt = np.zeros((len(keys), nM, nH, 4))         # HIGH hits, forecast cells, PP HIGH cells, false HIGH
    Live = np.zeros((len(keys), 14))
    SigA = np.zeros((len(keys), nM, 2))             # descriptive: (MDT+ cells on FFW-sig-near cells, MDT+ cells)
    SigL = np.zeros((len(keys), 3))                  # live: same two, plus sig-near cells
    have = 0
    for i, k in enumerate(keys):
        v, d = k
        pp = np.asarray(PP[v])
        Live[i] = counts(shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model), pp, L)
        sg, ok = sev_grids(M, v, d)
        have += ok
        c = GP[k]
        low = lower(c, model)
        dn = IO.day_rules(model, d)[1]
        om = (pp >= 4) & L
        sig = (ndi.binary_dilation(F["sig"][fi[v]].astype(bool), np.ones((3, 3), bool)) & L) if v in fi else np.zeros_like(L)
        lv = np.nan_to_num(shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model), nan=0.0) >= 0.40
        SigL[i] = [(lv & sig & L).sum(), (lv & L).sum(), sig.sum()]
        for j, comb in enumerate(MCOMB):
            g = mdt_grid(c, low, sg["M"], comb, dn, model)
            Acnt[i, j] = counts(g, pp, L)
            SigA[i, j] = [((g >= 0.40) & sig & L).sum(), ((g >= 0.40) & L).sum()]
            if d == 1:
                for h, hc in enumerate(HCOMB):
                    hm = high_mask(g, c, sg["H"], hc) & L
                    Hcnt[i, j, h] = [(hm & om).sum(), hm.sum(), om.sum(), (hm & (pp < 3)).sum()]
            else:
                Hcnt[i, j, 0] = [0, 0, om.sum(), 0]
        if i % 100 == 0:
            print(f"  {i}/{len(keys)}", flush=True)
    log(f"  severity inputs available for {have} of {len(keys)} grids (others s = 0)")
    np.savez_compressed(CNT, A=Acnt, H=Hcnt, live=Live, keys=np.array(keys))

    # ---- leave-one-month-out threshold choice
    kd = np.array([k[1] for k in keys])
    mon = np.array([k[0] // 100 for k in keys])
    New = np.zeros((len(keys), 14))
    NewSig = np.zeros((len(keys), 2))
    chosen = []
    for d in (1, 2, 3):
        for mth in np.unique(mon[kd == d]):
            te, tr = (kd == d) & (mon == mth), (kd == d) & (mon != mth)
            sc = [csi(Acnt[tr, j].sum(0), 2) for j in range(nM)]
            j = int(np.argmax(sc))
            h = 0
            if d == 1:
                hs = [Hcnt[tr, j, hh].sum(0) for hh in range(nH)]
                hcsi = [s[0] / max(s[1] + s[2] - s[0], 1) for s in hs]
                h = int(np.argmax(hcsi)) if max(hcsi) > 0 else 0
            New[te] = Acnt[te, j]
            NewSig[te] = SigA[te, j]
            New[te, 9:12] = Hcnt[te, j, h, :3]
            New[te, 13] = Hcnt[te, j, h, 3]
            chosen.append((d, int(mth), MCOMB[j], HCOMB[h]))
    log("\n=== LOMO thresholds (day, month: a1 b1 a2 | HIGH a3 b3) ===")
    for d in (1, 2, 3):
        log(f"  Day {d}: " + "; ".join(f"{m % 100:02d}/{m // 100 % 100:02d}: {c[0]:.2f} {c[1]:.1f} {'off' if c[2] > 1 else c[2]:} | "
                                     f"{'none' if hc is None else f'{hc[0]:.2f} {hc[1]:.2f}'}" for dd, m, c, hc in chosen if dd == d))

    # ---- comparison
    cool = np.isin(mon % 100, COOL)
    log("\n=== CSI MRGL+ / SLGT+ / MDT+ / HIGH | cells SLGT+ MDT+ HIGH | false MDT+ | false HIGH ===")
    for sn, sm in (("full", np.ones(len(keys), bool)), ("cool", cool), ("warm", ~cool)):
        for d in (1, 2, 3):
            for nm, X in (("live", Live), ("rebuilt", New)):
                s = X[sm & (kd == d)].sum(0)
                log(f"  {sn:4s} D{d} {nm:7s} {csi(s, 0):.3f} / {csi(s, 1):.3f} / {csi(s, 2):.3f} / {csi(s, 3):.3f} | "
                    f"{int(s[4]):6d} {int(s[7]):5d} {int(s[10]):4d} | {int(s[12]):5d} | {int(s[13]):4d}")
    log("\n=== Pre-registered criteria (rebuilt - live; CI seeds 161, 2) ===")
    c1 = c2 = True
    for d in (1, 2, 3):
        m = kd == d
        b = boot(New[m], Live[m], seeds=SEEDS)
        for j, nm in enumerate(("MRGL+", "SLGT+", "MDT+", "HIGH")):
            dd = csi(New[m].sum(0), j) - csi(Live[m].sum(0), j)
            lo = min(b[s][0][j] for s in SEEDS)
            log(f"  D{d} {nm:5s} {dd:+.3f}  CI lower (min of seeds) {lo:+.3f}")
            if j < 2:
                c1 &= lo >= -0.01
            elif j == 2:
                c2 &= lo >= -0.01
    fm = (New[:, 12].sum(), Live[:, 12].sum())
    fh = (New[:, 13].sum(), Live[:, 13].sum())
    fhc = (New[cool, 13].sum(), Live[cool, 13].sum())
    c3 = fm[0] <= 0.8 * fm[1]
    c4 = fh[0] <= 0.5 * fh[1] and fhc[0] <= fhc[1]
    h1 = (csi(New[kd == 1].sum(0), 3), csi(Live[kd == 1].sum(0), 3))
    c5 = h1[0] >= h1[1] - 0.01
    lost = Live[kd >= 2][:, 9].sum()
    log(f"  (1) MRGL+ / SLGT+ non-inferior: {'pass' if c1 else 'FAIL'}")
    log(f"  (2) MDT+ non-inferior: {'pass' if c2 else 'FAIL'}")
    log(f"  (3) false MDT+ {int(fm[0])} vs live {int(fm[1])} ({fm[0] / max(fm[1], 1) - 1:+.0%}; need <= -20%): {'pass' if c3 else 'FAIL'}")
    log(f"  (4) false HIGH {int(fh[0])} vs {int(fh[1])} (need <= 50%); cool {int(fhc[0])} vs {int(fhc[1])}: {'pass' if c4 else 'FAIL'}")
    log(f"  (5) Day 1 HIGH CSI {h1[0]:.3f} vs live {h1[1]:.3f} (need >= live - .01): {'pass' if c5 else 'FAIL'}")
    log(f"  cost (reported): live Days 2-3 HIGH hit cells removed: {int(lost)}")
    for d in (1, 2, 3):
        m = kd == d
        a, b = NewSig[m].sum(0), SigL[m].sum(0)
        log(f"  descriptive D{d} vs FFW significant tags: MDT+ cells on sig-near cells rebuilt {int(a[0])} of {int(a[1])} "
            f"({a[0] / max(a[1], 1):.1%}), live {int(b[0])} of {int(b[1])} ({b[0] / max(b[1], 1):.1%}); sig-near cells {int(b[2])}")
    ok = c1 and c2 and c3 and c4 and c5
    log(f"=> {'PASS - offered to the forecaster for deployment on judgment (phase 4)' if ok else 'FAIL - recorded, no live change'}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
