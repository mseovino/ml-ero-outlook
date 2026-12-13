"""Section 160: rebuild phase 1 - do forecast ingredients separate high-end from ordinary events? (VALIDATION.md 160)
    python -m scripts.s160_ingredients build  -> data/processed/research/s160_table.npz
    python -m scripts.s160_ingredients run    -> output/s160_ingredients.txt
142 candidate rows (GEFS mean 24-h QPF >= model-climate p90), Days 1-3, conditioned on PP >= SLGT within 1 cell; targets
MDT+ / HIGH within 1 cell; feature sets B (where / when), R (142 rainfall), RI (R + c00 ingredients); develop 2008-2017,
test once 2021-09 .. 2026-09; paired day-block bootstrap of the AUC differences.
"""
import datetime as dt
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s137_highsep import K3
from scripts.s142_highmodel import LGB_PARAMS, LGB_ROUNDS, feats, truths
from scripts.s159_clean_truth import auc_boot

TABLE = C.PROCESSED / "research" / "s160_table.npz"
ING = C.PROCESSED / "gefs_refcst_ingr"
INAMES = ["cape_max", "pwat_max", "q850_max", "llj_max", "mflux_max", "mw_speed", "corf_up_min", "corf_dn_min", "shear_max",
          "pwat_nb3", "mflux_nb3"]
RCOLS = list(range(14))          # 142: F9 + pct_mean, pct_rmax, nb_mean, nb_rmax, extent
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def ingredients(init, d):
    """{name: grid} for lead d from the c00 ingredient file of init (refi before 2020, opi after), or None."""
    p = ING / (f"refi_{init}.npz" if init < 20200101 else f"opi_{init}.npz")
    if not p.exists():
        return None
    with np.load(p) as z:
        F, names = z["fields"].astype(np.float32), [str(n) for n in z["names"]]
    g = lambda n, t: F[names.index(n), t]
    out = {k: [] for k in INAMES[:9]}
    for t in (2 * (d - 1), 2 * (d - 1) + 1):          # 18Z and 06Z of the ERO day
        u8, v8 = g("u850", t), g("v850", t)
        mu = (u8 + g("u700", t) + g("u500", t) + g("u300", t)) / 4
        mv = (v8 + g("v700", t) + g("v500", t) + g("v300", t)) / 4
        llj = np.hypot(u8, v8)
        out["cape_max"].append(g("cape", t)); out["pwat_max"].append(g("pwat", t)); out["q850_max"].append(g("q850", t))
        out["llj_max"].append(llj); out["mflux_max"].append(g("q850", t) * llj); out["mw_speed"].append(np.hypot(mu, mv))
        out["corf_up_min"].append(np.hypot(mu - u8, mv - v8)); out["corf_dn_min"].append(np.hypot(2 * mu - u8, 2 * mv - v8))
        out["shear_max"].append(np.hypot(g("u500", t) - u8, g("v500", t) - v8))
    G = {}
    for k, a in out.items():
        a = np.stack(a)
        G[k] = a.min(0) if k.endswith("_min") else a.max(0) if k.endswith("_max") else a.mean(0)
    G["pwat_nb3"] = ndi.maximum_filter(G["pwat_max"], 3)
    G["mflux_nb3"] = ndi.maximum_filter(G["mflux_max"], 3)
    return G


def build():
    T = truths()
    out, miss = {}, {}
    for d in (1, 2, 3):
        V, I, X, Xi, YM, YH = [], [], [], [], [], []
        miss[d] = 0
        for k, (v, c) in enumerate(sorted(T.items())):
            r = feats(v, d)
            if r is None:
                continue
            idx, x = r
            c = np.asarray(c)
            cond = ndi.binary_dilation(c >= 2, K3).ravel()[idx]
            if not cond.any():
                continue
            idx, x = idx[cond], x[cond]
            init = int(f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}")
            G = ingredients(init, d)
            if G is None:
                miss[d] += len(idx)
                continue
            V.append(np.full(len(idx), v, np.int32)); I.append(idx.astype(np.int32)); X.append(x)
            Xi.append(np.column_stack([G[n].ravel()[idx] for n in INAMES]).astype(np.float32))
            YM.append(ndi.binary_dilation(c >= 3, K3).ravel()[idx]); YH.append(ndi.binary_dilation(c >= 4, K3).ravel()[idx])
            if k % 500 == 0:
                print(f"Day {d}: {k}/{len(T)} days", flush=True)
        out.update({f"{d}_v": np.concatenate(V), f"{d}_i": np.concatenate(I), f"{d}_X": np.concatenate(X),
                    f"{d}_Xi": np.concatenate(Xi), f"{d}_yM": np.concatenate(YM), f"{d}_yH": np.concatenate(YH)})
        print(f"Day {d}: {len(out[f'{d}_v'])} rows (MDT+ {int(out[f'{d}_yM'].sum())}, HIGH {int(out[f'{d}_yH'].sum())}); "
              f"rows without ingredient file {miss[d]}", flush=True)
    np.savez_compressed(TABLE, **out, miss=np.array([miss[d] for d in (1, 2, 3)]))


def run():
    import lightgbm as lgb
    Z = np.load(TABLE)
    log("Section 160: ingredients vs rainfall-only vs where/when, conditional on PP >= SLGT within 1 cell. "
        "Develop 2008-2017, test 2021-09..2026-09.")
    log(f"  rows dropped for a missing ingredient file (Days 1-3): {list(map(int, Z['miss']))}")
    verdict = {}
    for tgt in ("yM", "yH"):
        tn = "MDT+" if tgt == "yM" else "HIGH"
        for d in (1, 2, 3):
            v, X, Xi, y = Z[f"{d}_v"], Z[f"{d}_X"], Z[f"{d}_Xi"], Z[f"{d}_{tgt}"].astype(np.float32)
            idx = Z[f"{d}_i"]
            lat, lon = grid.LAT2D.ravel()[idx], grid.LON2D.ravel()[idx]
            doy = np.array([dt.datetime.strptime(str(u), "%Y%m%d").timetuple().tm_yday for u in v])
            a = 2 * np.pi * doy / 365.25
            S = {"B": np.column_stack([lat, lon, np.sin(a), np.cos(a)]), "R": X[:, RCOLS], "RI": np.column_stack([X[:, RCOLS], Xi])}
            dev, tst = v <= 20171231, (v >= 20210901) & (v <= 20260930)
            vt = v[tst]
            days, didx = np.unique(vt, return_inverse=True)
            mon = (vt // 100) % 100
            log(f"\n=== {tn} Day {d}: dev rows {int(dev.sum())} ({int(y[dev].sum())} pos), test rows {int(tst.sum())} "
                f"({int(y[tst].sum())} pos, {len(days)} days) ===")
            ok = True
            for seed in (101, 202):
                P = {}
                for nm, F in S.items():
                    b = lgb.train({**LGB_PARAMS, "seed": seed}, lgb.Dataset(F[dev], y[dev]), LGB_ROUNDS)
                    P[nm] = b.predict(F[tst])
                    if nm == "RI" and seed == 101:
                        imp = b.feature_importance("gain")
                        fn = [f"r{j}" for j in RCOLS] + INAMES
                        log("  RI top features (gain): " + ", ".join(fn[j] for j in np.argsort(-imp)[:8]))
                yt = y[tst]
                parts = []
                for ref in ("B", "R"):
                    (dd, a1, a0), bb = auc_boot(P["RI"], P[ref], yt, didx, len(days), seeds=(160, 2))
                    pos = all(bb[s][0] > 0 for s in bb)
                    ok &= pos
                    parts.append(f"RI {a1:.3f} vs {ref} {a0:.3f} diff {dd:+.3f} CI " +
                                 " ".join(f"{bb[s][0]:+.3f}..{bb[s][1]:+.3f}" for s in bb) + (" ok" if pos else " FAIL"))
                for sn, sm in (("cool", np.isin(mon, COOL)), ("warm", ~np.isin(mon, COOL))):
                    if yt[sm].sum() == 0 or yt[sm].sum() == sm.sum():
                        parts.append(f"{sn}: no positives")
                        continue
                    one = np.ones(int(sm.sum()))
                    (dd, a1, a0), _ = auc_boot(P["RI"][sm], P["R"][sm], yt[sm], np.unique(vt[sm], return_inverse=True)[1],
                                               len(np.unique(vt[sm])), seeds=(), n=0)
                    good = dd >= -0.01
                    ok &= good
                    parts.append(f"{sn} RI-R {dd:+.3f} ({int(yt[sm].sum())} pos){'' if good else ' FAIL'}")
                log(f"  seed {seed}: " + " | ".join(parts))
            verdict[(tn, d)] = ok
            log(f"  => {tn} Day {d}: {'PASS' if ok else 'FAIL'}")
    log("\n=== Pre-registered outcome ===")
    for tn in ("MDT+", "HIGH"):
        ps = [d for d in (1, 2, 3) if verdict[(tn, d)]]
        log(f"  {tn}: pass at Days {ps or 'none'}")
    if not any(verdict[("HIGH", d)] for d in (1, 2, 3)):
        log("  HIGH fails at all leads -> impact-scale HIGH goes to the section 6 fallback (none issued)")
    if not any(verdict[("MDT+", d)] for d in (1, 2, 3)):
        log("  MDT fails at all leads -> the upper end is coverage-only; the rebuild stops at the lower chain")
    (C.OUTPUT / "s160_ingredients.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1]]()
