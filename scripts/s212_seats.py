"""Section 212: RRFS in the seats the live model already has (VALIDATION.md 212, pre-registered; no weight is fitted to floods on RRFS days).
    V2A_TAG=2run python -m scripts.s212_seats rain     share and smoothing of RRFS in the AIFS total, from Stage IV
    V2A_TAG=2run python -m scripts.s212_seats build    live and candidate raw first guesses -> data/processed/s212/arms.npz
    V2A_TAG=2run python -m scripts.s212_seats score    the rules, output/s212.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.build_v20_inputs import WIN, aifs_to_grid

L = grid.land_mask()
IY, IX = np.nonzero(L)
D = C.PROCESSED / "s212"
D.mkdir(exist_ok=True)
DAYS = [f"{dt.date(2026, 8, 14) + dt.timedelta(k):%Y%m%d}" for k in range(128)]
SHARES, SMOOTH = np.arange(0, 1.01, .1), (1, 3)
l1 = lambda mm: np.log1p(np.maximum(np.nan_to_num(mm), 0) / 25.4)
clip5 = lambda a: np.clip(np.nan_to_num(a, nan=0, posinf=5, neginf=0), 0, 5)
lgt = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
MODEL = json.loads((C.MODELS / "stack_v20_hfa_u_2run.json").read_text())
FE = MODEL["feats"]
vday = lambda s, d: int(f"{dt.datetime.strptime(s, '%Y%m%d') + dt.timedelta(days=d - 1):%Y%m%d}")


def aifs(s):
    p = C.PROCESSED / "aifs_single" / f"aifs_{s}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        lead, tp = list(z["lead_h"]), z["tp6"].astype(np.float32)
        return {d: np.stack([aifs_to_grid(tp[lead.index(h)], z["lat"], z["lon"]) for h in WIN[d]]) for d in (1, 2, 3)}


def rrfs(s, retro=False):
    """{day: (24, NY, NX) hourly cell mean, cell max}; None for a day with more than 2 missing hours."""
    o, p = {}, C.PROCESSED / ("rrfs_retro" if retro else "rrfs_hourly") / f"rrfs_{s}.npz"
    if not p.exists():
        return o
    with np.load(p) as z:
        for d in (1, 2, 3):
            m, x = z[f"d{d}_mean"].astype(np.float32), z[f"d{d}_max"].astype(np.float32)
            if (~np.isfinite(m).any((1, 2))).sum() <= 2:
                o[d] = np.nan_to_num(m), np.nan_to_num(x)
    return o


def six(m):
    return m.reshape(4, 6, *m.shape[1:]).sum(1)


def refs(s):
    """(6-h REFS mean by day {1, 2: (4, NY, NX)}, LPMM hourly mean and max for Day 1 or None)."""
    p = C.PROCESSED / "refs_qpf" / f"refs_{s}.npz"
    if not p.exists():
        return {}, None
    with np.load(p) as z:
        m, a, b = (z[k].astype(np.float32) for k in ("mean6", "lp_mean", "lp_max"))
    ok = lambda x: np.isfinite(x).any((1, 2)).all()
    return {d: np.nan_to_num(m[4 * d - 4:4 * d]) for d in (1, 2) if ok(m[4 * d - 4:4 * d])}, (np.nan_to_num(a), np.nan_to_num(b)) if ok(a) else None


def smooth(x, n):
    return x if n == 1 else np.stack([ndi.uniform_filter(a, n, mode="nearest") for a in x])


def source(tag, s, retro=False):
    """6-h rain by day from RRFS ("B") or the REFS mean ("BR")."""
    return {d: six(x[0]) for d, x in rrfs(s, retro).items()} if tag == "B" else refs(s)[0]


def rain():
    with np.load(C.PROCESSED / "st4_cell_daily.npz") as z:      # read only
        dates, q = z["dates"], z["q"]
    di = {int(v): i for i, v in enumerate(dates)}
    ob = lambda i: q[i].reshape(L.shape)[IY, IX]
    # date convention: the shift at which Stage IV matches the AIFS Day 1 rain best, over 40 days
    c = {k: np.mean([np.corrcoef(l1(aifs(s)[1].sum(0))[IY, IX], l1(ob(di[vday(s, 1 + k)])))[0, 1] for s in DAYS[:40]]) for k in (-1, 0, 1)}
    off = max(c, key=c.get)
    print("Stage IV day offset", off, {k: round(float(x), 3) for k, x in c.items()})
    best = {}
    for tag, leads in (("B", (1, 2, 3)), ("BR", (1, 2))):
        E, mo = {d: [] for d in leads}, {d: [] for d in leads}
        runs = [(s, False) for s in DAYS] + [(p.stem[-8:], True) for p in sorted((C.PROCESSED / "rrfs_retro").glob("rrfs_2*.npz")) if tag == "B" and "partial" not in p.name]
        for s, re in runs:
            a, r = aifs(s), source(tag, s, re)
            for d in r:
                i = di.get(vday(s, d + off))
                if a is None or i is None:
                    continue
                x = ob(i)
                ok = np.isfinite(x)
                o = l1(x)[ok].astype(np.float64)
                A = a[d].sum(0)
                e = [[((l1((1 - w) * A + w * R)[IY, IX][ok] - o) ** 2).sum() for w in SHARES] for R in (smooth(r[d], n).sum(0) for n in SMOOTH)]
                E[d].append(e + [[ok.sum()] * len(SHARES)])
                mo[d].append(("retro " if re else "") + s[:6])
        best[tag] = {}
        for d in leads:
            e, m = np.array(E[d]), np.array(mo[d])
            rm = lambda k: np.sqrt(e[k][:, :2].sum(0) / e[k][:, 2, 0].sum())
            live = np.array(["retro" not in x for x in m])
            pick = lambda t: np.unravel_index(t.argmin(), t.shape)
            t = rm(live)
            i, j = pick(t)
            oof = {}
            for u in np.unique(m[live]):
                a, b = pick(rm(live & (m != u)))
                oof[str(u)] = [round(float(SHARES[b]), 1), SMOOTH[a]]
            best[tag][str(d)] = {"share": round(float(SHARES[j]), 1), "smooth": SMOOTH[i], "by_month": oof}
            print(f"{tag} Day {d}: {live.sum()} fall days; log-rain error AIFS alone {t[0, 0]:.4f}, {'RRFS' if tag == 'B' else 'REFS mean'} alone {t[0, -1]:.4f}, best {t[i, j]:.4f} at share {SHARES[j]:.1f}, {SMOOTH[i]}x{SMOOTH[i]}; months left out pick {sorted({tuple(x) for x in oof.values()})}")
            for u in sorted({x for x in m if "retro" in x}):
                t = rm(m == u)
                i, j = pick(t)
                print(f"      {u}: {(m == u).sum()} days, AIFS {t[0, 0]:.4f}, RRFS {t[0, -1]:.4f}, best {t[i, j]:.4f} at share {SHARES[j]:.1f}, {SMOOTH[i]}x{SMOOTH[i]}")
    (D / "shares.json").write_text(json.dumps(best, indent=1))


def runs_hrrr(s):
    for k in ("hrrr", "hrrr_live", "hrrr_s212"):
        p = C.PROCESSED / k / f"hrrr_d1_{s}.npz"
        if p.exists():
            o = {}
            with np.load(p) as z:
                for r in z.files:
                    if r.endswith("_mean") and r[8:10] in ("18", "00"):
                        m = z[r].astype(np.float32)
                        if not np.isnan(m).all(axis=(1, 2)).any():
                            o[r[8:10]] = np.nan_to_num(m), np.nan_to_num(z[r[:10] + "_max"].astype(np.float32))
            return o
    return {}


def one(m, x):
    c = np.cumsum(np.concatenate([np.zeros((1,) + m.shape[1:], np.float32), m]), 0)
    return m.sum(0), x.max(0), m.max(0), (c[3:] - c[:-3]).max(0), (x > 25.4).sum(0).astype(np.float32)


def pair_feats(a, b):
    """fit_v2a.hrrr_feats for two runs (its rain part)."""
    tot, pk1, pk1m, pk3, n1 = (np.stack(q) for q in zip(one(*a), one(*b)))
    F = {"tot_mean": tot.mean(0), "tot_min": tot.min(0), "tot_max": tot.max(0), "pk1_mean": pk1.mean(0), "pk1_max": pk1.max(0), "pk1m_mean": pk1m.mean(0), "pk3_mean": pk3.mean(0), "pk3_max": pk3.max(0),
         "n1in_max": n1.max(0), "agree_1in": (tot > 25.4).mean(0), "agree_2in": (tot > 50.8).mean(0), "agree_pk1": (pk1 > 25.4).mean(0)}
    for k in ("tot_mean", "pk1_max", "pk3_max"):
        F[k + "_n5"] = ndi.maximum_filter(F[k], 5, mode="nearest")
    return F


def stage_a(bst, F, s, ante):
    mo = int(s[4:6])
    one_ = np.ones(len(IY), np.float32)
    c = {**{k: v[IY, IX] for k, v in F.items()}, **ante, "month_sin": one_ * np.sin(2 * np.pi * mo / 12), "month_cos": one_ * np.cos(2 * np.pi * mo / 12), "lat": grid.LAT2D[IY, IX], "lon": grid.LON2D[IY, IX]}
    g = np.zeros(L.shape, np.float32)
    g[IY, IX] = bst.predict(np.column_stack([c[k] for k in bst.feature_name()]).astype(np.float32), num_threads=4)
    return g


def hr_cols(F, ph, f, q):
    """The stack's HRRR inputs from one pair. The GEFS part of 'HRRR minus GEFS' cancels in a change, except in its 3x3 maximum, where GEFS is taken as locally smooth."""
    with np.errstate(all="ignore"):
        r = lambda x, k: clip5(x / f[k])
        return {"lp_hrrr": lgt(ph), "lp_hrrr_n5": lgt(ndi.maximum_filter(ph, 5, mode="nearest")), "l_hrrr_tot": l1(F["tot_mean"]), "l_hrrr_pk1": l1(F["pk1_mean"]), "l_hrrr_pk3": l1(F["pk3_mean"]),
                "r_hrrr_pk1": r(F["pk1_mean"], "ffg1"), "r_hrrr_pk3": r(F["pk3_mean"], "ffg3"), "r_hrrr_tot": r(F["tot_mean"], "ffg6"), "h_hrrr_tot_n3": ndi.maximum_filter(l1(F["tot_mean"]), 3),
                "h_d_hrrr_gefs": l1(F["tot_mean"]), "h_d_hrrr_gefs_n3": ndi.maximum_filter(l1(F["tot_mean"]), 3), "f_r_hrrr_pk1_q05": clip5(F["pk1_mean"] / np.where(q["ffg1_q05"] > 0, q["ffg1_q05"], np.nan))}


def ai_cols(d, tp, prev, f, q, u):
    pk = tp.max(0)
    with np.errstate(all="ignore"):
        r = clip5(pk / f["ffg6"])
        o = {"l_aifs_tot": l1(tp.sum(0)), "l_aifs_pk6": l1(pk), "r_aifs_pk6": r, "f_r_aifs_pk6_q05": clip5(pk / np.where(q["ffg6_q05"] > 0, q["ffg6_q05"], np.nan)), "u_x_r_aifs_pk6": u * r}
    if d > 1:
        o["a_aifs_prev"] = l1(prev.sum(0))
    return o


def shift(d, p, old, new):
    """Move the live probability by the stack's own weights: invert the calibration map, add the input change, map back."""
    m = MODEL["days"][str(d)]
    cx, cy = np.array(m["calib_x"]), np.array(m["calib_y"])
    w = dict(zip(FE, m["coef"]))
    dz = sum(w[k] * (new[k] - old[k]) for k in new)
    u, i = np.unique(cy, return_index=True)
    x = np.interp(p, u, cx[i])
    x = np.clip(x, 1e-7, 1 - 1e-7)
    z = np.log(x / (1 - x))
    back = np.interp(1 / (1 + np.exp(-z)), cx, cy)
    y = 1 / (1 + np.exp(-(z + dz)))
    return np.where(dz == 0, p, np.interp(y, cx, cy)), float(np.abs(back - p)[L].max()), y


def antecedent():
    import pandas as pd
    t = pd.read_parquet(C.PROCESSED / "v2a_table_2run.parquet", columns=["valid", "iy", "ix", "st4_q24_mean", "st4_q72_mean", "st4_q72_mean_max5"], filters=[("valid", ">=", 20260814)])
    return {int(v): {k: g[k].to_numpy() for k in t.columns[3:]} for v, g in t.groupby("valid")}


def build():
    import lightgbm as lgb
    from ero import features3
    from scripts.s201_score import base
    bst = lgb.Booster(model_file=str(C.MODELS / "v2a_hrrr_lgbm_2run.txt"))
    sh = json.loads((D / "shares.json").read_text())
    ur = np.load(C.PROCESSED / "urban_frac.npz")
    un = [k for k in ur.files if ur[k].shape == L.shape][0]
    B, AN, out, worst, miss = {d: base(d) for d in (1, 2, 3)}, antecedent(), {}, 0., []
    for s in DAYS:
        ai, rr, hr, (_, lp) = aifs(s), rrfs(s), runs_hrrr(s), refs(s)
        fp, qp = C.PROCESSED / "ffg" / f"ffg_{s}.npz", C.PROCESSED / "ffg_q05" / f"ffg_{s}.npz"
        if ai is None or not fp.exists() or not qp.exists():
            miss.append(s)
            continue
        f, q = dict(np.load(fp)), dict(np.load(qp))

        def put(arm, d, v, p, o, x):
            nonlocal worst
            g, e, y = shift(d, p, o, x)
            out[f"{arm}{d}_{v}"], out[f"y{arm}{d}_{v}"] = g[IY, IX], y[IY, IX]
            worst = max(worst, e)
        seat = {}
        for d in (1, 2, 3):
            v = vday(s, d)
            if v not in B[d]:
                continue
            p = np.zeros(L.shape, np.float32)
            p[IY, IX] = B[d][v]
            out[f"L{d}_{v}"] = p[IY, IX]
            for tag in ("B", "BR"):
                r = source(tag, s)
                if d not in r or (d > 1 and d - 1 not in r):
                    continue
                mix = {}
                for k in ((d,) if d == 1 else (d - 1, d)):
                    j = sh[tag][str(k)]
                    w, n = j["by_month"].get(s[:6], [j["share"], j["smooth"]])
                    mix[k] = (1 - w) * ai[k] + w * smooth(r[k], n)
                o, x = (ai_cols(d, t[d], t.get(d - 1), f, q, ur[un]) for t in (ai, mix))
                put(tag, d, v, p, o, x)
                seat[tag, d] = o, x
            if d > 1 or not {"18", "00"} <= set(hr):
                continue
            if v in AN:
                an = AN[v]
            else:
                a = features3.antecedent_stage4(dt.datetime.strptime(s, "%Y%m%d").date())
                an = {k: a[k][IY, IX].astype(np.float32) for k in ("st4_q24_mean", "st4_q72_mean", "st4_q72_mean_max5")}
            h0 = None
            for arm, third, ai_arm in (("A", rr.get(1), "B"), ("AR", lp, "BR")):
                if third is None:
                    continue
                R, H = {**hr, "x": third}, []
                for a, b in (("18", "00"), ("18", "x"), ("00", "x")):
                    if b == "00" and h0 is not None:
                        H.append(h0)
                        continue
                    F = pair_feats(R[a], R[b])
                    H.append(hr_cols(F, stage_a(bst, F, s, an), f, q))
                h0 = H[0]
                av = {k: np.mean([h[k] for h in H], 0) for k in h0}
                put(arm, 1, v, p, h0, av)
                if (ai_arm, 1) in seat:
                    o, x = seat[ai_arm, 1]
                    put("AB" if arm == "A" else "ABR", 1, v, p, {**o, **h0}, {**x, **av})
    np.savez_compressed(D / "arms.npz", **{k: a.astype(np.float32) for k, a in out.items()})
    print(f"built {len(out)} grids; calibration map inverts to within {worst:.4f}; days without inputs {miss}; " + ", ".join(f"{t}: {sum(k.startswith(t + '_') for k in out)}" for t in ("A1", "B1", "AB1", "AR1", "BR1", "ABR1", "B2", "BR2", "B3")))


def pp(vs):
    from scripts.s124_pp import pp_backtest
    from scripts.s206_unseen_fall import pps
    P = {int(k): np.where(x > 4, 0, x) for k, x in pp_backtest([v for v in vs if v <= 20260930]).items()}
    for q in sorted((C.PROCESSED / "pp_live").glob("2026*.npz")):
        with np.load(q) as z:
            P.setdefault(int(q.stem), np.where(z["cat"] > 4, 0, z["cat"]))
    P.update(pps())
    return P


def score():
    from scripts.s200_score import boot, truth
    from scripts.s201_score import equal_area, sk
    z = np.load(D / "arms.npz")
    _, UR, W = truth()
    P, out = pp(sorted({int(k.split("_")[1]) for k in z.files})), []
    for arm, d in (("A", 1), ("B", 1), ("AB", 1), ("AR", 1), ("BR", 1), ("ABR", 1), ("B", 2), ("BR", 2), ("B", 3)):
        V = [v for v in sorted(int(k.split("_")[1]) for k in z.files if k.startswith(f"{arm}{d}_")) if v in P and v in UR and v in W and v <= 20261219]
        p, q, y = (np.stack([z[f"{t}{d}_{v}"] for v in V]).astype(float) for t in ("L", arm, "y" + arm))
        cat = np.stack([P[v][IY, IX] for v in V])
        r = q + 1e-6 * y                                # the raw logit breaks ties inside a flat step of the calibration map
        c, pb = equal_area(p, r, cat, V, 7)
        u, w = (np.stack([T[v][IY, IX] for v in V]).astype(float) for T in (UR, W))
        pu, pw = (boot(np.stack([((a - t) ** 2).sum(1) for a in (p, q)], 1), V, blk=7) for t in (u, w))
        cool = np.array(V) >= 20261014
        S = [equal_area(p[k], r[k], cat[k], [v for v, x in zip(V, k) if x], 7)[0] for k in (~cool, cool)]
        need = {1: .975, 2: .95, 3: .90}[d]
        ok = {"a": c[1, :2].mean() > c[0, :2].mean() and pb >= need, "b": c[1, 1] >= c[0, 1], "c": all(x[1, 1] >= x[0, 1] - .003 for x in S), "d": pu < .5 and pw < .5}
        out += [f"{arm} Day {d}: {len(V)} days ({(~cool).sum()} warm, {cool.sum()} cool), live area; CSI vs PP v5.3: MRGL+ {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f}, .40 {c[0, 2]:.3f} -> {c[1, 2]:.3f}; P(better) {pb:.0%}",
                "      " + "; ".join(f"{n} MRGL+ {x[0, 0]:.3f} -> {x[1, 0]:.3f}, SLGT+ {x[0, 1]:.3f} -> {x[1, 1]:.3f}, .40 {x[0, 2]:.3f} -> {x[1, 2]:.3f}" for n, x in zip(("warm", "cool"), S)),
                f"      skill, UFVS with reports {sk(p, u):.4f} -> {sk(q, u):.4f}, P(worse) {pu:.0%}; warnings {sk(p, w):.4f} -> {sk(q, w):.4f}, P(worse) {pw:.0%}; rules {ok} -> {'PASS' if all(ok.values()) else 'FAIL'}"]
    print("\n".join(out))
    (C.OUTPUT / "s212.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
