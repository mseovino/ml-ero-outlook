"""Section 164: two-tier upper end - MDT / HIGH as an impact decision on top of the coverage (VALIDATION.md 164;
PRODUCT_PHILOSOPHY.md).
    python -m scripts.s164_two_tier build   -> data/processed/research/s164_table.npz
    python -m scripts.s164_two_tier run     -> output/s164_two_tier.txt
Rows = 142 candidate cells (forecast side), Days 1-3; features = 142 rainfall (14) + 160 ingredients (11) + object
context (no location / season); targets PP >= MDT / PP HIGH within 1 cell. Fit 2008-2019, isotonic 2021-09 .. 2025-07-01,
test once 2025-07-02 .. 2026-09-30 against the live chain.
"""
import datetime as dt
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s137_highsep import K3
from scripts.s142_highmodel import LGB_PARAMS, LGB_ROUNDS, feats, truths
from scripts.s160_ingredients import INAMES, ingredients

TABLE = C.PROCESSED / "research" / "s164_table.npz"
OUTF = C.OUTPUT / "s164_two_tier.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
ONAMES = ["obj_size", "obj_nbmax", "obj_pctmean", "obj_pwatmax", "obj_mfluxmax", "obj_capemax"]
TEST0, TEST1, CAL0, CAL1 = 20250702, 20260930, 20210901, 20250701
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def init_of(v, d):
    return int(f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}")


def obj_feats(idx, x, G):
    """Object context per candidate cell: candidate cells grouped 8-connected."""
    cand = np.zeros(grid.NY * grid.NX, bool)
    cand[idx] = True
    lab = ndi.label(cand.reshape(grid.NY, grid.NX), K3)[0].ravel()[idx]
    out = np.zeros((len(idx), len(ONAMES)), np.float32)
    pw, mf, cp = (G[n].ravel()[idx] for n in ("pwat_nb3", "mflux_nb3", "cape_max"))
    for j in np.unique(lab):
        m = lab == j
        out[m] = [m.sum(), x[m, 11].max(), x[m, 9].mean(), pw[m].max(), mf[m].max(), cp[m].max()]
    return out


def build():
    T = truths()
    out, miss = {}, {}
    for d in (1, 2, 3):
        V, I, X, Xi, XO, YM, YH = [], [], [], [], [], [], []
        miss[d] = 0
        for k, (v, c) in enumerate(sorted(T.items())):
            r = feats(v, d)
            if r is None:
                continue
            idx, x = r
            G = ingredients(init_of(v, d), d)
            if G is None:
                miss[d] += len(idx)
                continue
            c = np.asarray(c)
            V.append(np.full(len(idx), v, np.int32)); I.append(idx.astype(np.int32)); X.append(x[:, :14])
            Xi.append(np.column_stack([G[n].ravel()[idx] for n in INAMES]).astype(np.float32))
            XO.append(obj_feats(idx, x, G))
            YM.append(ndi.binary_dilation(c >= 3, K3).ravel()[idx]); YH.append(ndi.binary_dilation(c >= 4, K3).ravel()[idx])
            if k % 500 == 0:
                print(f"Day {d}: {k}/{len(T)} days", flush=True)
        out.update({f"{d}_v": np.concatenate(V), f"{d}_i": np.concatenate(I), f"{d}_X": np.concatenate(X),
                    f"{d}_Xi": np.concatenate(Xi), f"{d}_Xo": np.concatenate(XO), f"{d}_yM": np.concatenate(YM),
                    f"{d}_yH": np.concatenate(YH)})
        print(f"Day {d}: {len(out[f'{d}_v'])} rows (MDT+ {int(out[f'{d}_yM'].sum())}, HIGH {int(out[f'{d}_yH'].sum())}); "
              f"rows without ingredient file {miss[d]}", flush=True)
    np.savez_compressed(TABLE, **out, miss=np.array([miss[d] for d in (1, 2, 3)]))


def fit_cal(X, y, v):
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression
    dev, cal = v <= 20191231, (v >= CAL0) & (v <= CAL1)
    b = lgb.train(LGB_PARAMS, lgb.Dataset(X[dev], y[dev].astype(float)), LGB_ROUNDS)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(b.predict(X[cal]), y[cal].astype(float))
    return lambda Z: iso.predict(b.predict(Z))


def area_list(f, pp, L, cape, cool):
    """[(level, size, PP max near, cool, convective)] for 8-connected areas >= .40 and >= .70."""
    out = []
    for lvl, thr in (("MDT", 0.40), ("HIGH", 0.70)):
        lab, n = ndi.label((np.nan_to_num(f) >= thr) & L, K3)
        for j in range(1, n + 1):
            m = lab == j
            near = ndi.binary_dilation(m, K3, iterations=2) & L
            out.append((lvl, int(m.sum()), int(pp[near].max()), cool, bool(np.nanmax(cape[m]) >= 500) if cape is not None else None))
    return out


def run():
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    from scripts.s158_layer_audit import counts, csi
    Z = np.load(TABLE)
    log(f"Section 164: rows Days 1-3 {[len(Z[f'{d}_v']) for d in (1, 2, 3)]}; rows without ingredients {Z['miss'].tolist()}")
    arms = {"P": (0.50, "RIO"), "P40": (0.40, "RIO"), "PR": (0.50, "RO")}
    PM, PH = {}, {}
    for d in (1, 2, 3):
        v, X, Xi, Xo = Z[f"{d}_v"], Z[f"{d}_X"], Z[f"{d}_Xi"], Z[f"{d}_Xo"]
        sets = {"RIO": np.column_stack([X, Xi, Xo]), "RO": np.column_stack([X, Xo[:, :3]])}
        te = (v >= TEST0) & (v <= TEST1)
        for fs, M in sets.items():
            for tg, y, store in (("M", Z[f"{d}_yM"], PM), ("H", Z[f"{d}_yH"], PH)):
                pr = fit_cal(M, y, v)
                store[(fs, d)] = (v[te], Z[f"{d}_i"][te], pr(M[te]), y[te])
                p, yy = store[(fs, d)][2], store[(fs, d)][3]
                log(f"  Day {d} {fs:3s} {tg}: train {int((v <= 20191231).sum())} rows / {int(y[v <= 20191231].sum())} pos; "
                    f"test {int(te.sum())} rows, base {yy.mean():.3f}, max p {p.max():.2f}, cells p >= .5 {int((p >= .5).sum())}")
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if TEST0 <= k[0] <= TEST1 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    names = ["live"] + list(arms)
    AR = {a: [] for a in names}
    CNT = {a: [] for a in names}
    REL = {a: [] for a in arms}
    for i, k in enumerate(keys):
        v, d = k
        pp = np.asarray(PP[v])
        cool = (v // 100 % 100) in COOL
        G = ingredients(init_of(v, d), d)
        cape = None if G is None else G["cape_max"]
        f = shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model)
        AR["live"] += [(d,) + a for a in area_list(f, pp, L, cape, cool)]
        CNT["live"].append((d, np.asarray(counts(f, pp, L), float)))
        t1 = np.where(np.isfinite(f), np.minimum(f, 0.39), np.nan)
        for a, (thr, fs) in arms.items():
            g = t1.copy().ravel()
            vm, im, pm, ym = PM[(fs, d)]
            vh, ih, ph, yh = PH[(fs, d)]
            s = vm == v
            if s.any():
                cell, p, pH, yM_, yH_ = im[s], pm[s], ph[s], ym[s], yh[s]
                ok = np.nan_to_num(t1.ravel()[cell]) >= 0.15
                mdt = ok & (p >= thr)
                hi = mdt & (pH >= thr)
                g[cell[mdt]] = 0.40 + 0.29 * np.clip((p[mdt] - thr) / (1 - thr), 0, 1)
                g[cell[hi]] = 0.70
                REL[a] += [(d, cool, float(pp_), int(yy_), "M", iss) for pp_, yy_, iss in zip(p[ok], yM_[ok], mdt[ok])]
                REL[a] += [(d, cool, float(pp_), int(yy_), "H", iss) for pp_, yy_, iss in zip(pH[mdt], yH_[mdt], hi[mdt])]
            g = g.reshape(f.shape)
            AR[a] += [(d,) + x for x in area_list(g, pp, L, cape, cool)]
            CNT[a].append((d, np.asarray(counts(g, pp, L), float)))
        if i % 200 == 0:
            print(f"  {i}/{len(keys)}", flush=True)

    def summ(a, sel=lambda r: True):
        R = [r for r in AR[a] if sel(r)]
        M = [r for r in R if r[1] == "MDT"]
        H = [r for r in R if r[1] == "HIGH"]
        return dict(nM=len(M), vM=sum(r[3] >= 3 for r in M), wM=sum(r[3] <= 2 for r in M),
                    nH=len(H), vH=sum(r[3] >= 4 for r in H), wH=sum(r[3] <= 2 for r in H),
                    smallV=sum(r[3] >= 3 and r[2] <= 4 for r in M))
    log(f"\n=== Areas (Days 1-3, {len(keys)} grids): MDT+ n / verified / wrong (share verified) | HIGH n / PP HIGH / wrong | "
        f"verified small MDT+ (<= 4 cells) | cell CSI MDT+ D1-3 | HIGH D1-3 | MRGL+ SLGT+ D1 ===")
    for a in names:
        s = summ(a)
        cm = [csi(sum(c for dd, c in CNT[a] if dd == d), 2) for d in (1, 2, 3)]
        ch = [csi(sum(c for dd, c in CNT[a] if dd == d), 3) for d in (1, 2, 3)]
        lo = [csi(sum(c for dd, c in CNT[a] if dd == 1), j) for j in (0, 1)]
        log(f"  {a:4s} MDT+ {s['nM']:4d} / {s['vM']:4d} / {s['wM']:4d} ({s['vM'] / max(s['nM'], 1):.2f}) | HIGH {s['nH']:3d} / {s['vH']:3d} / "
            f"{s['wH']:3d} | small verified {s['smallV']:3d} | " + " ".join(f"{x:.3f}" for x in cm) + " | "
            + " ".join(f"{x:.3f}" for x in ch) + " | " + " ".join(f"{x:.3f}" for x in lo))
    for nm, sel in (("cool", lambda r: r[4]), ("warm", lambda r: not r[4]), ("convective", lambda r: r[5] is True),
                    ("stratiform", lambda r: r[5] is False)):
        log(f"  {nm}: " + " | ".join(f"{a} MDT+ {summ(a, sel)['nM']}/{summ(a, sel)['vM']}/{summ(a, sel)['wM']} HIGH "
                                     f"{summ(a, sel)['nH']}/{summ(a, sel)['vH']}/{summ(a, sel)['wH']}" for a in names))
    for d in (1, 2, 3):
        log(f"  Day {d}: " + " | ".join(f"{a} MDT+ {summ(a, lambda r: r[0] == d)['nM']}/{summ(a, lambda r: r[0] == d)['vM']}/"
                                         f"{summ(a, lambda r: r[0] == d)['wM']} HIGH {summ(a, lambda r: r[0] == d)['nH']}/"
                                         f"{summ(a, lambda r: r[0] == d)['vH']}/{summ(a, lambda r: r[0] == d)['wH']}" for a in names))
    log("\n=== Reliability (test window; MDT: cells with tier 1 >= .15; HIGH: issued-MDT cells) ===")
    for a in arms:
        for tg in ("M", "H"):
            R = [r for r in REL[a] if r[4] == tg]
            if not R:
                continue
            p, y = np.array([r[2] for r in R]), np.array([r[3] for r in R])
            row = []
            for lo_, hi_ in ((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .7), (.7, 1.01)):
                m = (p >= lo_) & (p < hi_)
                if m.sum():
                    row.append(f"{lo_:.1f}-{min(hi_, 1):.1f}: n {int(m.sum())} obs {y[m].mean():.2f}")
            log(f"  {a} {tg}: " + "; ".join(row))
    log("\n=== Pre-registered rule (P vs live) ===")
    L0, P0 = summ("live"), summ("P")
    Lc, Pc = summ("live", lambda r: r[4]), summ("P", lambda r: r[4])
    RM = [r for r in REL["P"] if r[4] == "M" and r[5]]
    RH = [r for r in REL["P"] if r[4] == "H" and r[5]]
    obsM = np.mean([r[3] for r in RM]) if RM else float("nan")
    obsH = np.mean([r[3] for r in RH]) if RH else float("nan")
    c = [P0["vM"] / max(P0["nM"], 1) >= 0.70, P0["wM"] <= 0.5 * L0["wM"], P0["vM"] >= 0.5 * L0["vM"],
         P0["wH"] <= 0.25 * L0["wH"] and P0["vH"] >= 0.5 * L0["vH"], (obsM >= 0.45) and (not RH or obsH >= 0.40),
         Pc["wM"] <= 0.5 * Lc["wM"]]
    log(f"  (1) share verified {P0['vM'] / max(P0['nM'], 1):.2f} (need >= .70; live {L0['vM'] / max(L0['nM'], 1):.2f}) {'ok' if c[0] else 'FAIL'}")
    log(f"  (2) wrong MDT+ {P0['wM']} vs live {L0['wM']} (need <= 50%) {'ok' if c[1] else 'FAIL'}")
    log(f"  (3) verified MDT+ {P0['vM']} vs live {L0['vM']} (need >= 50%) {'ok' if c[2] else 'FAIL'}")
    log(f"  (4) wrong HIGH {P0['wH']} vs {L0['wH']} (<= 25%); PP-HIGH HIGH {P0['vH']} vs {L0['vH']} (>= 50%) {'ok' if c[3] else 'FAIL'}")
    log(f"  (5) observed yM in issued MDT cells {obsM:.2f} (>= .45); yH in issued HIGH cells {obsH:.2f} (>= .40 if any) "
        f"{'ok' if c[4] else 'FAIL'}")
    log(f"  (6) cool wrong MDT+ {Pc['wM']} vs {Lc['wM']} (<= 50%) {'ok' if c[5] else 'FAIL'}")
    log("=> PASS: offer to the forecaster" if all(c) else "=> FAIL: recorded, no live change")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1]]()
