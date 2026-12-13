"""VALIDATION.md section 114: impact scorecard and baseline (Phase 0 of the impact-scale first guess).
    python -m scripts.s114_scorecard            -> output/s114_scorecard.txt (truth cache data/processed/s114_truth.npz)
    python -m scripts.s114_scorecard truth      -> build the truth cache only
Product hook for Phase 1: score(ml_grids) takes {(valid, day): (NY, NX) prob grid} and returns the measures.
"""
import datetime as dt
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from ero.categories import EDGES
from ero import config as C, grid

OUTF = C.OUTPUT / "s114_scorecard.txt"
TRUTH = C.PROCESSED / "s114_truth.npz"
START, END = 20250702, 20261004
THR = np.array(EDGES)                 # ero/categories.py
CATVAL = np.array([0.01, 0.10, 0.25, 0.50, 0.75])
BAND = {1: (0.05, 0.15), 2: (0.15, 0.40), 3: (0.40, 1.0)}  # 3 = MDT+ (HIGH pooled)
RAIN_KM, RAIN_MM = 25.0, {"I": 25.4, "I-rain0.5": 12.7, "I-rain2.0": 50.8}
TRUTHS = ("I", "I-strict", "I-rain0.5", "I-rain2.0", "I-broad")
LAND = grid.land_mask()
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


# ---------------------------------------------------------------- truth
def _lsrreg_points(d):
    from ero import ufvs
    p = ufvs.RAW_DIR / f"LSRREG_{d:%Y%m%d}.geojson"
    if not p.exists():
        return None
    out = []
    for gg, _ in ufvs._geometries(json.loads(p.read_text())):
        if gg.get("type") == "Point":
            pts = [gg["coordinates"]]
        elif gg.get("type") == "MultiPoint":
            pts = gg["coordinates"]
        else:
            continue
        out += [(y, x) for x, y in pts if not (x == 0 and y == 0)]
    return np.array(out, float).reshape(-1, 2)


def build_truth(out_path=TRUTH, drop=None):
    """drop: {valid date: bool grid} of FFW cells to remove before building (section 128 warning timing)."""
    from ero import stage4
    L = np.load(C.PROCESSED / "ufvs_layers79.npz")
    dates = [int(v) for v in L["dates"] if START <= v <= END]
    li = {int(v): i for i, v in enumerate(L["dates"])}
    F = np.load(C.PROCESSED / "ffw_truth.npz")
    fi = {int(v): i for i, v in enumerate(F["dates"])}
    geo = np.load(stage4.GEO_PATH)
    glat, glon = geo["lat"].ravel(), geo["lon"].ravel()
    glon = np.where(glon > 180, glon - 360, glon)
    tree = cKDTree(grid.to_xyz(glat, glon))
    rad = RAIN_KM / 6371.0
    out = {k: np.zeros((len(dates), grid.NY, grid.NX), bool) for k in TRUTHS}
    keep_dates, no_st4, nrep, nkept = [], 0, 0, defaultdict(int)
    for i, v in enumerate(dates):
        if v not in fi:
            continue
        keep_dates.append(i)
        d = dt.date(v // 10000, v // 100 % 100, v % 100)
        Z = L["Z"][li[v]].astype(bool)
        ffw = F["obs"][fi[v]].astype(bool)
        if drop is not None and v in drop:
            ffw &= ~drop[v]
        strict = ffw | Z[2]
        out["I-strict"][i] = strict
        out["I-broad"][i] = strict | Z[3] | Z[4]
        pts = _lsrreg_points(d)
        sp = C.PROCESSED / "stage4" / f"st4_{d:%Y%m%d}.npz"
        if pts is None or len(pts) == 0 or not sp.exists():
            if pts is not None and len(pts) and not sp.exists():
                no_st4 += 1
            for k in RAIN_MM:
                out[k][i] = strict
            continue
        q = np.load(sp)["q24"].astype(np.float32).ravel()
        nb = tree.query_ball_point(grid.to_xyz(pts[:, 0], pts[:, 1]), rad)
        mx = np.array([np.nanmax(q[j]) if len(j) else np.nan for j in nb])
        nrep += len(pts)
        for k, mm in RAIN_MM.items():
            ok = np.nan_to_num(mx, nan=-1) >= mm
            nkept[k] += int(ok.sum())
            out[k][i] = strict | (grid.points_within(pts[ok, 0], pts[ok, 1]) if ok.any() else False)
        if i % 50 == 0:
            print(f"truth {v}: {len(pts)} LSRREG, kept {int((np.nan_to_num(mx, nan=-1) >= 25.4).sum())}", flush=True)
    keep = np.array(keep_dates)
    np.savez_compressed(out_path, dates=np.array(dates)[keep], **{k.replace("-", "_").replace(".", "p"): a[keep] for k, a in out.items()},
                        no_st4=no_st4, nrep=nrep, **{f"kept_{k.replace('-', '_').replace('.', 'p')}": n for k, n in nkept.items()})
    print(f"truth cache: {len(keep)} days, LSRREG reports {nrep}, kept " + ", ".join(f"{k} {n}" for k, n in nkept.items())
          + f"; LSRREG days without Stage IV {no_st4}", flush=True)


def load_truth(path=TRUTH):
    z = np.load(path)
    T = {k: z[k.replace("-", "_").replace(".", "p")] for k in TRUTHS}
    meta = {k: int(z[k]) for k in z.files if k.startswith("kept_") or k in ("no_st4", "nrep")}
    return z["dates"].tolist(), T, meta


# ---------------------------------------------------------------- products
def ml_grids():
    from scripts.early_detect_smallarea import small_rule
    out = {}
    import os
    d13 = os.environ.get("S114_D13_PREDS")  # test only (section 117): another Days 1-3 first-guess backtest file
    for path, key, days in ((C.PROCESSED / (d13 or "early_detect_preds_s71_D2b.npz"), "p_v20", (1, 2, 3)),
                            (C.PROCESSED / "early_detect_preds_s71d45_current.npz", "p_v12", (4, 5))):
        z = np.load(path)
        p, day, valid, iy, ix = z[key].astype(np.float32), z["day"], z["valid"], z["iy"], z["ix"]
        m = np.isin(day, days) & np.isfinite(p) & (valid >= START) & (valid <= END)
        idx = np.where(m)[0]
        order = np.lexsort((day[idx], valid[idx]))
        idx = idx[order]
        keys = valid[idx] * 10 + day[idx]
        cuts = np.flatnonzero(np.diff(keys)) + 1
        for g in np.split(idx, cuts):
            v, d = int(valid[g[0]]), int(day[g[0]])
            a = np.full((grid.NY, grid.NX), np.nan, np.float32)
            a[iy[g], ix[g]] = p[g]
            if d <= 3:
                fin = np.isfinite(a)
                s = small_rule(np.where(fin, a, 0.0))
                a = np.where(fin, s, np.nan)
            out[(v, d)] = a
    return out


def wpc_grids():
    w = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    return {(int(v), int(d)): c for v, d, c in zip(w["valid"], w["day"], w["cat"]) if START <= v <= END}


def regions():
    from scripts.fit_v12r import group_of
    reg = group_of(grid.LAT2D, grid.LON2D).astype(object)
    reg = np.where((reg == "WEST") & (grid.LON2D < -117), "Pacific", np.where(reg == "WEST", "WEST other", reg))
    return np.where(LAND, reg, "")


def offices():
    from shapely import STRtree, points
    from scripts.office_scale import cwas
    C_ = cwas()
    tree = STRtree([g for _, g in C_])
    ids = [c for c, _ in C_]
    cw = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cw.flat[hit[0]] = [ids[k] for k in hit[1]]
    cw[~LAND] = ""
    return cw


def cat_of(p):
    return np.searchsorted(THR, p, side="right")


# ---------------------------------------------------------------- scoring
def assemble(ML, W, dates, T):
    """Common rows: (valid, day) with both products and truth; land cells finite in ML."""
    di = {v: i for i, v in enumerate(dates)}
    recs = []
    for (v, d), a in ML.items():
        if v not in di or (v, d) not in W:
            continue
        m = LAND & np.isfinite(a)
        recs.append((v, d, di[v], m))
    return recs


def blocks_of(v):
    o = dt.date(v // 10000, v // 100 % 100, v % 100).toordinal()
    return (o - dt.date(2025, 7, 2).toordinal()) // 14


def score(ML, W, dates, T, REG, CWA, truth="I", full=True, seed=0):
    """All section 114 measures for ML vs WPC on one truth. Returns a dict of results (and logs if full)."""
    recs = assemble(ML, W, dates, T)
    Y = T[truth]
    R = {}
    # per-row stacks by lead day
    acc = {d: defaultdict(list) for d in range(1, 6)}
    for v, d, ti, m in recs:
        y = Y[ti][m].astype(np.float32)
        cm = cat_of(ML[(v, d)][m])
        cw = W[(v, d)][m].astype(int)
        a = acc[d]
        a["y"].append(y); a["cm"].append(cm); a["cw"].append(cw)
        a["blk"].append(np.full(len(y), blocks_of(v), np.int32)); a["reg"].append(REG[m]); a["cwa"].append(CWA[m])
        a["valid"].append(np.full(len(y), v, np.int64))
    S = {}
    for d in range(1, 6):
        if acc[d]["y"]:
            S[d] = {k: np.concatenate(x) for k, x in acc[d].items()}
    pools = {f"Day {d}": [d] for d in S} | {"Days 1-3": [d for d in (1, 2, 3) if d in S]}
    rng = np.random.default_rng(seed)

    def pooled(ds):
        return {k: np.concatenate([S[d][k] for d in ds]) for k in S[ds[0]]}, np.concatenate(
            [np.full(len(S[d]["y"]), S[d]["y"].mean(), np.float32) for d in ds])

    for name, ds in pools.items():
        P, ref = pooled(ds)
        y, cm, cw, blk = P["y"], P["cm"], P["cw"], P["blk"]
        cm3, cw3 = np.minimum(cm, 3), np.minimum(cw, 3)
        res = {"n": len(y), "days": len(np.unique(P["valid"])), "base": float(y.mean())}
        # (a) reliability with block intervals
        ub = np.unique(blk)
        bi = {b: i for i, b in enumerate(ub)}
        bk = np.vectorize(bi.get)(blk)
        nb = len(ub)
        draws = rng.integers(0, nb, (1000, nb))
        wts = np.stack([np.bincount(dr, minlength=nb) for dr in draws])  # (1000, nb)
        for tag, c in (("ML", cm3), ("WPC", cw3)):
            for k in (1, 2, 3):
                sel = c == k
                hb = np.bincount(bk[sel], y[sel], nb); nb_ = np.bincount(bk[sel], minlength=nb).astype(float)
                f = hb.sum() / max(nb_.sum(), 1)
                fb = (wts @ hb) / np.maximum(wts @ nb_, 1)
                res[f"rel_{tag}_{k}"] = (f, *np.quantile(fb, [0.05, 0.95]), int(nb_.sum()))
        # (b) skill: Brier of category values (+ fair BSS)
        e_ml = (CATVAL[cm] - y) ** 2; e_w = (CATVAL[cw] - y) ** 2; e_r = (ref - y) ** 2
        sml, sw, sr = (np.bincount(bk, e, nb) for e in (e_ml, e_w, e_r))
        res["bss_ML"] = 1 - sml.sum() / sr.sum(); res["bss_WPC"] = 1 - sw.sum() / sr.sum()
        dbs = (wts @ sw - wts @ sml) / (wts @ sr)  # BSS_ML - BSS_WPC
        res["bss_P_le"] = float(np.mean(dbs <= 0))
        for tag, c in (("ML", cm3), ("WPC", cw3)):
            means = np.bincount(c, y, 4) / np.maximum(np.bincount(c, minlength=4), 1)
            res[f"fair_{tag}"] = 1 - ((means[c] - y) ** 2).sum() / e_r.sum()
        # (c) detection
        for tag, c in (("ML", cm), ("WPC", cw)):
            for lv in (1, 2, 3):
                f_ = c >= lv
                h = (f_ & (y > 0)).sum(); mi = (~f_ & (y > 0)).sum(); fa = (f_ & (y == 0)).sum()
                res[f"det_{tag}_{lv}"] = (h / max(h + mi, 1), h / max(h + mi + fa, 1), int(f_.sum()))
        R[name] = res
    # (d) lead time per event; (e) busts
    R["lead"] = lead_times(ML, W, dates, Y, REG)
    R["busts"] = busts(ML, W, dates, Y, REG)
    if full:
        R["office"] = office_table(S, CWA)
    return R


def lead_times(ML, W, dates, Y, REG):
    di = {v: i for i, v in enumerate(dates)}
    regs = [r for r in np.unique(REG) if r]
    out = {lv: [] for lv in (1, 2)}
    nev = 0
    for v in dates:
        y = Y[di[v]] & LAND
        for r in regs:
            ev = y & (REG == r)
            if ev.sum() < 3:
                continue
            nev += 1
            for lv in (1, 2):
                lead = {"ML": 0, "WPC": 0}
                for d in (5, 4, 3, 2, 1):
                    a, w = ML.get((v, d)), W.get((v, d))
                    if a is None or w is None:
                        continue
                    if lead["ML"] == 0 and (np.nan_to_num(cat_of(np.nan_to_num(a, nan=0))[ev]) >= lv).any():
                        lead["ML"] = d
                    if lead["WPC"] == 0 and (w[ev] >= lv).any():
                        lead["WPC"] = d
                out[lv].append((lead["ML"], lead["WPC"]))
    return {lv: np.array(x) for lv, x in out.items()} | {"n_events": nev}


def busts(ML, W, dates, Y, REG):
    di = {v: i for i, v in enumerate(dates)}
    regs = [r for r in np.unique(REG) if r]
    tally = {(lv, d): defaultdict(int) for lv in (2, 3) for d in range(1, 6)}
    rule = {2: (5, 0.05), 3: (3, 0.15)}
    for (v, d), a in ML.items():
        if v not in di or (v, d) not in W:
            continue
        y, w, c = Y[di[v]], W[(v, d)], cat_of(np.nan_to_num(a, nan=0))
        c[~np.isfinite(a)] = 0
        for r in regs:
            rm = (REG == r) & np.isfinite(a)
            for lv, (nmin, fmax) in rule.items():
                b = {}
                for tag, cc in (("ML", c), ("WPC", w)):
                    s = rm & (cc >= lv)
                    b[tag] = s.sum() >= nmin and y[s].mean() < fmax
                key = "both" if b["ML"] and b["WPC"] else "ML only" if b["ML"] else "WPC only" if b["WPC"] else None
                if key:
                    tally[(lv, d)][key] += 1
    return tally


def office_table(S, CWA):
    rows = []
    y = np.concatenate([S[d]["y"] for d in (1, 2, 3) if d in S])
    cm = np.concatenate([S[d]["cm"] for d in (1, 2, 3) if d in S])
    cw = np.concatenate([S[d]["cw"] for d in (1, 2, 3) if d in S])
    cwa = np.concatenate([S[d]["cwa"] for d in (1, 2, 3) if d in S])
    for o in np.unique(cwa):
        if not o:
            continue
        m = cwa == o
        f = lambda c, lv: (y[m & (c >= lv)].mean() if (m & (c >= lv)).any() else float("nan"), int((m & (c >= lv)).sum()))
        rows.append((o, f(cm, 2), f(cw, 2), f(cm, 1), f(cw, 1), float(y[m].mean())))
    return rows


# ---------------------------------------------------------------- report
def dist(f, k):
    lo, hi = BAND[k]
    return 0.0 if lo <= f < hi or (k == 3 and f >= lo) else min(abs(f - lo), abs(f - hi))


def verdict(R, tag="ML"):
    """Section 114.4 rule (P1-P5) on Days 1-3 pooled and each of Days 1-3; returns {item: bool} and notes."""
    ok, notes = {}, []
    for name in ("Days 1-3", "Day 1", "Day 2", "Day 3"):
        r = R[name]
        f1, lo1, hi1, _ = r["rel_ML_1"]; f2, lo2, hi2, _ = r["rel_ML_2"]; f3, lo3, hi3, n3 = r["rel_ML_3"]
        p1 = ((0.15 <= f2 < 0.40) or (hi2 >= 0.15 and lo2 < 0.40)) and ((0.05 <= f1 < 0.15) or (hi1 >= 0.05 and lo1 < 0.15)) \
            and (f3 >= 0.30 or hi3 >= 0.40 or n3 == 0) \
            and all(dist(r[f"rel_ML_{k}"][0], k) <= dist(r[f"rel_WPC_{k}"][0], k) + 1e-9 for k in (1, 2, 3) if r[f"rel_WPC_{k}"][3] > 0)
        p2 = r["bss_ML"] > r["bss_WPC"] and r["bss_P_le"] < 0.20
        p5 = r["det_ML_1"][0] >= r["det_WPC_1"][0]
        ok[(name, "P1")], ok[(name, "P2")], ok[(name, "P5")] = p1, p2, p5
    L = R["lead"]
    for lv in (1, 2):
        g = L[lv][:, 0] - L[lv][:, 1]
        ok[("Days 1-5", f"P3 lv{lv}")] = bool(np.median(g) >= 1)
    for lv in (2, 3):
        mo = sum(R["busts"][(lv, d)]["ML only"] for d in (1, 2, 3))
        wo = sum(R["busts"][(lv, d)]["WPC only"] for d in (1, 2, 3))
        ok[("Days 1-3", f"P4 lv{lv}")] = mo <= wo
    return ok


def report(R, meta, truth):
    CN = {1: "MRGL", 2: "SLGT", 3: "MDT+"}
    log(f"\n=== Truth {truth} ===")
    for name in ("Days 1-3", "Day 1", "Day 2", "Day 3", "Day 4", "Day 5"):
        if name not in R:
            continue
        r = R[name]
        log(f"{name}: {r['n']:,} cells, {r['days']} days, impact base rate {r['base']:.4f}")
        for k in (1, 2, 3):
            a, b = r[f"rel_ML_{k}"], r[f"rel_WPC_{k}"]
            lo, hi = BAND[k]
            log(f"  (a) {CN[k]:4s} band {lo:.2f}-{hi:.2f}: ML {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}] n={a[3]:,} | "
                f"WPC {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}] n={b[3]:,}")
        log(f"  (b) BSS of category values: ML {r['bss_ML']:.4f}, WPC {r['bss_WPC']:.4f}, P(ML <= WPC) {r['bss_P_le']:.0%}; "
            f"fair BSS ML {r['fair_ML']:.4f}, WPC {r['fair_WPC']:.4f}")
        for lv in (1, 2, 3):
            a, b = r[f"det_ML_{lv}"], r[f"det_WPC_{lv}"]
            log(f"  (c) {CN[lv]}+: POD ML {a[0]:.3f} / WPC {b[0]:.3f}; CSI ML {a[1]:.3f} / WPC {b[1]:.3f}; area ML {a[2]:,} / WPC {b[2]:,}")
    L = R["lead"]
    log(f"(d) Lead time, {L['n_events']} impact events (valid day x region, >= 3 impact cells):")
    for lv in (1, 2):
        g = L[lv][:, 0] - L[lv][:, 1]
        log(f"  {CN[lv]}+: ML mean lead {L[lv][:, 0].mean():.2f} d, WPC {L[lv][:, 1].mean():.2f} d; gain median {np.median(g):+.0f}, "
            f"mean {g.mean():+.2f}; gain >= 1 in {np.mean(g >= 1):.0%}, <= -1 in {np.mean(g <= -1):.0%}; "
            f"never caught ML {np.mean(L[lv][:, 0] == 0):.0%}, WPC {np.mean(L[lv][:, 1] == 0):.0%}")
    log("(e) Busts (region x valid x lead): both / ML only / WPC only")
    for lv in (2, 3):
        for d in range(1, 6):
            t = R["busts"][(lv, d)]
            log(f"  {CN[lv]}+ Day {d}: {t['both']} / {t['ML only']} / {t['WPC only']}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "truth":
        build_truth()
        return
    if not TRUTH.exists():
        build_truth()
    dates, T, meta = load_truth()
    log(f"Section 114 Phase 0, {dt.datetime.now():%Y-%m-%d %H:%M}: truth days {len(dates)} ({dates[0]}..{dates[-1]}); "
        f"LSRREG reports {meta.get('nrep')}, rain-driven kept: " + ", ".join(f"{k[5:]} {v}" for k, v in meta.items() if k.startswith("kept_"))
        + f"; LSRREG days without Stage IV (I = I-strict that day): {meta.get('no_st4')}")
    for k in TRUTHS:
        log(f"  truth {k}: mean cell rate {T[k].mean():.4f}")
    ML, W = ml_grids(), wpc_grids()
    REG, CWA = regions(), offices()
    log(f"ML grids {len(ML)}, WPC grids {len(W)}")
    allR = {}
    for tr in TRUTHS:
        R = score(ML, W, dates, T, REG, CWA, tr, full=(tr == "I"))
        allR[tr] = R
        report(R, meta, tr)
        ok = verdict(R)
        log(f"Section 114.4 rule on {tr} (baseline = raw ML chain): " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items()))
    log("\n(f) Offices (Days 1-3, truth I): CWA | SLGT+ freq ML (n) | SLGT+ freq WPC (n) | MRGL+ freq ML (n) | MRGL+ freq WPC (n) | base")
    rows = allR["I"]["office"]
    top = sorted(rows, key=lambda r: -(r[1][1] + r[2][1]))[:15]
    named = [r for r in rows if r[0] in ("KEY", "MFL", "MTR") and r not in top]
    for o, a, b, c, e, base in top + named:
        log(f"  {o}: {a[0]:.3f} ({a[1]}) | {b[0]:.3f} ({b[1]}) | {c[0]:.3f} ({c[1]}) | {e[0]:.3f} ({e[1]}) | {base:.4f}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
