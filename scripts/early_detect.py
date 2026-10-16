"""Early-detection scorecard (VALIDATION.md section 33): which candidate catches observed events earlier than WPC, at
every level (5/15/25/40/70%), confidently and accurately.

Phase A (slow, cached): out-of-sample predictions for 2025-26 — v1.2 (Days 1-5), v2.0, v1.2L, v2.0L (Days 1-3), exactly
as sections 17/25/31 (leave-one-month-out on the fit period, fit-period model on held-back) — and Model B v0.4d
severity (out-of-sample from 2025) -> data/processed/early_detect_preds.npz.
Phase B: event scoring against practically perfect (UFVS masked, 2.5-cell Gaussian) -> output/early_detect.txt.
    V2A_TAG=2run python -m scripts.early_detect [score]
"""
import os

os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

CACHE = C.PROCESSED / "early_detect_preds.npz"
OUT = C.OUTPUT / "early_detect.txt"
LEVELS = [0.05, 0.15, 0.25, 0.40, 0.70]
WEIGHTS = {0.05: 1, 0.15: 1, 0.25: 1, 0.40: 2, 0.70: 2}
WPC_CAT = {0.05: 1, 0.15: 2, 0.25: None, 0.40: 3, 0.70: 4}
PP_SIGMA, MIN_CELLS, NEAR_KM = 2.5, 3, 100.0
SEV_CUT = 0.025  # MDT-merit variant (section 33; taken from the 2026-10-13 diagnostic -> optimistic)
L = grid.land_mask()
EIGHT = np.ones((3, 3))


def phase_a():
    from scripts import fit_v12, fit_v20, live_modelb as LB
    from scripts.fit_v12_addons import addon_matrix
    from scripts.stack_alternatives import lgb_fit, lr_fit
    df, Xc = fit_v12.load("v10")
    y = df.label.to_numpy().astype(float)
    A, _, _ = addon_matrix(df)
    X12 = np.hstack([Xc, A])
    X20 = np.hstack([X12, fit_v20.v20_matrix(df)])
    P = {k: np.full(len(df), np.nan) for k in ("v12", "v20", "v12l", "v20l")}
    for name, X, days, capped, f in (("v12", X12, (1, 2, 3, 4, 5), False, lr_fit(1.0)), ("v20", X20, (1, 2, 3), True, lr_fit(1.0)),
                                     ("v12l", X12, (1, 2, 3), False, lgb_fit), ("v20l", X20, (1, 2, 3), True, lgb_fit)):
        fit_v20.fit = f
        for day in days:
            fit_v12.rng = np.random.default_rng(0)
            p, fp, hp, _ = fit_v20.preds(X, y, df, day, capped)
            m = (df.day == day).to_numpy()
            P[name][m] = p[m]
        print(f"{name} done", flush=True)
    m = json.load(open(C.MODELS / "modelb_v04d_r100_lgbm.json"))
    iy0, ix0 = np.nonzero(L)
    pos = np.full((grid.NY, grid.NX), -1)
    pos[iy0, ix0] = np.arange(len(iy0))
    sev = np.full(len(df), np.nan)
    pos = np.flatnonzero((df.day <= 3).to_numpy())  # .indices are positions in the filtered frame
    for (init, day), j in df.iloc[pos].groupby(["init", "day"]).indices.items():
        idx = pos[j]
        try:
            X, iy, ix = LB.design(dt.datetime.strptime(str(init), "%Y%m%d"), int(day), m["cols"])
        except Exception as e:
            print("severity skipped", init, day, e, flush=True)
            continue
        s, _ = LB.severity(m, int(day), X)
        k = pos[df.iy.values[idx], df.ix.values[idx]]
        ok = k >= 0
        sev[idx[ok]] = s[k[ok]]
    print("severity done", flush=True)
    np.savez_compressed(CACHE, init=df.init.values, day=df.day.values, valid=df.valid.values, iy=df.iy.values,
                        ix=df.ix.values, label=y, sev=sev, **{f"p_{k}": v for k, v in P.items()})
    print(f"saved {CACHE}")


def components(mask):
    lab, n = ndi.label(mask & L, structure=EIGHT)
    if not n:
        return []
    sizes = np.bincount(lab.ravel())
    return [lab == k for k in range(1, n + 1) if sizes[k] >= MIN_CELLS]


def near(mask, km=NEAR_KM):
    return grid.points_within(grid.LAT2D[mask], grid.LON2D[mask], km=km) & L if mask.any() else np.zeros(L.shape, bool)


def gate(p, sev, day, merit=False):
    """First-guess rule on a probability grid: optional MDT merit rule, then the Model B HIGH gate."""
    from scripts.live_modelb import gate as hg
    p = p.copy()
    if merit and sev is not None:
        p = np.where((p >= 0.40) & (p < 0.55) & (sev < SEV_CUT), 0.39, p)
    tau = {1: 0.4050632911392405, 3: 0.13307984790874525}.get(day)
    prob, *_ = hg(p, sev if sev is not None else np.zeros_like(p), tau, eligible=tau is not None and sev is not None)
    return prob


def phase_b(run_default=True):
    from scripts.report_data import PP_SIGMA as S
    assert S == PP_SIGMA
    z = np.load(CACHE)
    u = np.load(C.PROCESSED / f"{C.TRUTH}.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    norm = ndi.gaussian_filter(L.astype(float), PP_SIGMA)
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    init, day, valid, iy, ix = z["init"], z["day"], z["valid"], z["iy"], z["ix"]
    keys = {}
    for k, (a, b) in enumerate(zip(valid, day)):
        keys.setdefault((int(a), int(b)), []).append(k)
    keys = {k: np.array(v) for k, v in keys.items()}

    def grid_of(arr, idx):
        g = np.zeros((grid.NY, grid.NX), np.float32)
        g[iy[idx], ix[idx]] = np.nan_to_num(arr[idx])
        return g

    def forecasts(v, d):
        idx = keys.get((v, d))
        if idx is None:
            return None
        sev = grid_of(z["sev"], idx) if d <= 3 and np.isfinite(z["sev"][idx]).any() else None
        base = {k: grid_of(z[f"p_{k}"], idx) for k in ("v12", "v20", "v12l", "v20l") if np.isfinite(z[f"p_{k}"][idx]).any()}
        if len(base) == 4:
            base["blend4"] = np.mean([base[k] for k in ("v12", "v20", "v12l", "v20l")], axis=0)
        elif "v12" in base:
            base["blend4"] = base["v12"]
        out = {f"FG-{k}": gate(g, sev, d) for k, g in base.items()}
        return out, sev, base

    valids = sorted({v for v, d in keys if all((v, dd) in keys for dd in (1, 2, 3, 4, 5))})
    stats = {}  # (cand, level, lead) -> [hits, n_obs, fa, n_fc]
    first = {}  # (cand, level) -> list of (earliest_any, earliest_held) per observed event
    merit_base = None
    rows_by_v = {}
    for v in valids:
        if v not in U:
            continue
        pp = ndi.gaussian_filter(np.where(L, U[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        fc = {d: forecasts(v, d) for d in (1, 2, 3, 4, 5)}
        rows_by_v[v] = (pp, fc)
    # MDT-merit variant on the best base is added after the first pass; compute candidates list now
    cands = sorted({c for v, (pp, fc) in rows_by_v.items() for d, f in fc.items() if f for c in f[0]}) + ["WPC"]

    def run(cands, extra=None):
        for v, (pp, fc) in rows_by_v.items():
            for lv in LEVELS:
                ev = components(pp >= lv)
                obs_near = near(pp >= lv)
                ev_near = [near(E) for E in ev]
                det = {c: np.zeros((len(ev), 6), bool) for c in cands}
                for d in (1, 2, 3, 4, 5):
                    f = fc[d]
                    grids = dict(f[0]) if f else {}
                    if extra and f:
                        grids.update(extra(f, d, fc))
                    if (v, d) in W and WPC_CAT[lv] is not None:
                        grids["WPC"] = (W[(v, d)] >= WPC_CAT[lv]).astype(np.float32)
                    for c in cands:
                        if c not in grids:
                            continue
                        thr = 0.5 if c == "WPC" else lv
                        fmask = grids[c] >= thr
                        fcomp = components(fmask)
                        s = stats.setdefault((c, lv, d), [0, 0, 0, 0])
                        s[1] += len(ev)
                        s[3] += len(fcomp)
                        s[2] += sum(1 for C_ in fcomp if not (C_ & obs_near).any())
                        for k, En in enumerate(ev_near):
                            hit = (fmask & En).any()
                            det[c][k, d] = hit
                            s[0] += hit
                for c in cands:
                    for k in range(len(ev)):
                        leads = [d for d in (1, 2, 3, 4, 5) if det[c][k, d]]
                        held = 0
                        for d in (1, 2, 3, 4, 5):
                            if det[c][k, d]:
                                held = d
                            else:
                                break
                        first.setdefault((c, lv), []).append((max(leads) if leads else 0, held))

    if run_default:
        run(cands)
    return stats, first, cands, rows_by_v, run


def report(stats, first, cands):
    lines = ["Early-detection scorecard (VALIDATION.md section 33). Event-level, 100 km matching, patches >= 3 cells.",
             "POD = observed events detected; FAR = forecast areas with no observed event; CSI = hits/(hits+misses+FA)."]
    score = {}
    for c in cands:
        lines.append(f"\n== {c}")
        wsum = wtot = 0
        for lv in LEVELS:
            parts = []
            for d in (1, 2, 3, 4, 5):
                s = stats.get((c, lv, d))
                if not s or s[1] == 0:
                    continue
                hits, nobs, fa, nfc = s
                csi = hits / max(hits + (nobs - hits) + fa, 1)
                parts.append(f"D{d} POD {hits / nobs:.2f} FAR {fa / max(nfc, 1):.2f} CSI {csi:.2f}")
                if d <= 3 and nobs / max(1, 1) >= 10 and lv in WEIGHTS:
                    wsum += WEIGHTS[lv] * csi
                    wtot += WEIGHTS[lv]
            ev = first.get((c, lv), [])
            if ev:
                anyl = np.array([a for a, h in ev]); held = np.array([h for a, h in ev])
                parts.append(f"| events {len(ev)}: detected by Day 3 {np.mean(anyl >= 3):.0%}, by Day 5 {np.mean(anyl >= 5):.0%}; "
                             f"held from Day 3 {np.mean(held >= 3):.0%}, from Day 5 {np.mean(held >= 5):.0%}")
            lines.append(f"  {int(lv * 100):>2d}%: " + "; ".join(parts))
        score[c] = wsum / wtot if wtot else float("nan")
        lines.append(f"  weighted CSI Days 1-3: {score[c]:.4f}")
    return lines, score


def main():
    if sys.argv[1:] != ["score"]:
        phase_a()
    stats, first, cands, rows_by_v, run = phase_b()
    lines, score = report(stats, first, cands)
    best = max((c for c in score if c != "WPC" and np.isfinite(score[c])), key=lambda c: score[c])
    lines.append(f"\nBest base by weighted CSI: {best} ({score[best]:.4f})")
    # MDT-merit variant on the best base (section 33)
    b = best.replace("FG-", "")

    def extra(f, d, fc=None):
        _, sev, base = f
        return {f"{best}+MDTmerit": gate(base[b], sev, d, merit=True)} if b in base else {}
    stats2, first2 = {}, {}
    import scripts.early_detect as me
    st_keep, fi_keep = stats.copy(), {k: list(v) for k, v in first.items()}
    stats.clear(); first.clear()
    run([f"{best}+MDTmerit"], extra)
    l2, s2 = report(stats, first, [f"{best}+MDTmerit"])
    lines += l2[2:]
    stats.update(st_keep); first.update(fi_keep)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
