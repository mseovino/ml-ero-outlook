"""VALIDATION.md section 115: Phase 1 overlay candidates A / B / C (leave-one-month-out), scored by the section 114
scorecard.  python -m scripts.s115_overlay   -> output/s115_overlay.txt (candidate grids data/processed/s115_<k>.npz)
"""
import datetime as dt
import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ero import config as C, grid
from scripts import s114_scorecard as S

OUTF = C.OUTPUT / "s115_overlay.txt"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def init_map():
    m = {}
    for path, days in ((C.PROCESSED / "early_detect_preds_s71_D2b.npz", (1, 2, 3)),
                       (C.PROCESSED / "early_detect_preds_s71d45_current.npz", (4, 5))):
        z = np.load(path)
        sel = np.isin(z["day"], days)
        v, d, i = z["valid"][sel], z["day"][sel], z["init"][sel]
        k = v * 10 + d
        u, first = np.unique(k, return_index=True)
        m.update({(int(a // 10), int(a % 10)): int(i[j]) for a, j in zip(u, first)})
    return m


def rows(ML, dates, T, REG):
    di = {v: i for i, v in enumerate(dates)}
    IM = init_map()
    U = np.load(C.PROCESSED / "urban_frac.npz")["u_frac_n3"]
    dry = {}
    R = {k: [] for k in ("v", "d", "p", "y", "reg", "cell", "u", "d30")}
    for (v, d), a in ML.items():
        if v not in di:
            continue
        m = S.LAND & np.isfinite(a)
        init = IM.get((v, d))
        if init not in dry:
            f = C.PROCESSED / "dryness" / f"{init}.npz"
            dry[init] = np.load(f)["d30"] if f.exists() else np.zeros((grid.NY, grid.NX))
        n = int(m.sum())
        R["v"].append(np.full(n, v)); R["d"].append(np.full(n, d, np.int8)); R["p"].append(a[m])
        R["y"].append(T["I"][di[v]][m]); R["reg"].append(REG[m]); R["cell"].append(np.flatnonzero(m.ravel()))
        R["u"].append(U[m]); R["d30"].append(np.nan_to_num(dry[init][m]))
    R = {k: np.concatenate(x) for k, x in R.items()}
    R["month"] = R["v"] // 100
    mon = R["month"] % 100
    R["season"] = np.where(np.isin(mon, [10, 11, 12, 1, 2, 3, 4, 5]), "cool", "warm")
    return R


def office_counts(dates, T, CWA):
    """Per month: {cwa: (impact cells, ST4 > FFG cells)} over all land cells (for the out-of-fold office factor)."""
    L = np.load(C.PROCESSED / "ufvs_layers79.npz")
    li = {int(v): i for i, v in enumerate(L["dates"])}
    ids = sorted(set(CWA[S.LAND].tolist()) - {""})
    idx = {c: i for i, c in enumerate(ids)}
    cw = np.vectorize(lambda c: idx.get(c, -1))(CWA)
    out = {}
    for i, v in enumerate(dates):
        if v not in li:
            continue
        mth = v // 100
        a = out.setdefault(mth, np.zeros((len(ids), 2)))
        ffg = L["Z"][li[v], 0].astype(bool)
        ok = S.LAND & (cw >= 0)
        np.add.at(a[:, 0], cw[ok], T["I"][i][ok])
        np.add.at(a[:, 1], cw[ok], ffg[ok])
    return out, cw


def iso_fit(p, y):
    r = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    r.fit(p, y)
    return r


def candidates(R, OC, cw):
    n = len(R["p"])
    out = {k: np.full(n, np.nan, np.float32) for k in ("A", "B", "C")}
    months = np.unique(R["month"])
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    ust = np.unique(strata)
    for d in range(1, 6):
        md = R["d"] == d
        for mth in months:
            te = md & (R["month"] == mth)
            tr = md & (R["month"] != mth)
            if not te.any():
                continue
            # A
            ra = iso_fit(R["p"][tr], R["y"][tr])
            out["A"][te] = ra.predict(R["p"][te])
            # B
            pb = out["A"][te].copy()
            for s in ust:
                st_tr, st_te = tr & (strata == s), te & (strata == s)
                if not st_te.any() or R["y"][st_tr].sum() < 200:
                    continue
                rb = iso_fit(R["p"][st_tr], R["y"][st_tr])
                pb[st_te[te]] = rb.predict(R["p"][st_te])
            out["B"][te] = pb
            # C
            tot = sum(v for k, v in OC.items() if k != mth)
            g = tot[:, 0].sum() / max(tot[:, 1].sum(), 1)
            fac = np.log((tot[:, 0] + 5 * g) / (tot[:, 1] + 5))
            cell_fac = np.where(cw.ravel() >= 0, fac[np.clip(cw.ravel(), 0, None)], np.log(g))

            def X(sel):
                lp = np.log(np.clip(R["p"][sel], 1e-3, 0.999) / (1 - np.clip(R["p"][sel], 1e-3, 0.999)))
                oh = (strata[sel][:, None] == ust[None, :]).astype(np.float32)
                return np.column_stack([lp, R["u"][sel], R["d30"][sel], cell_fac[R["cell"][sel]], oh])

            lr = LogisticRegression(C=1.0, max_iter=500)
            xtr = X(tr)
            lr.fit(xtr, R["y"][tr])
            ptr = lr.predict_proba(xtr)[:, 1]
            rc = iso_fit(ptr, R["y"][tr])
            out["C"][te] = rc.predict(lr.predict_proba(X(te))[:, 1])
            print(f"day {d} month {mth} done", flush=True)
    return out


def to_grids(R, vals, ML):
    G = {}
    keys = R["v"] * 10 + R["d"]
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    cuts = np.flatnonzero(np.diff(ks)) + 1
    for g in np.split(order, cuts):
        v, d = int(R["v"][g[0]]), int(R["d"][g[0]])
        a = np.full(grid.NY * grid.NX, np.nan, np.float32)
        a[R["cell"][g]] = vals[g]
        G[(v, d)] = a.reshape(grid.NY, grid.NX)
    return G


def main():
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    log(f"Section 115, {dt.datetime.now():%Y-%m-%d %H:%M}: {len(R['p']):,} rows, months {len(np.unique(R['month']))}")
    OC, cw = office_counts(dates, T, CWA)
    cand = candidates(R, OC, cw)
    grids = {"raw": ML}
    for k, v in cand.items():
        grids[k] = to_grids(R, v, ML)
        np.savez_compressed(C.PROCESSED / f"s115_{k}.npz", v=R["v"], d=R["d"], cell=R["cell"], p=v)
    verdicts = {}
    for k in ("raw", "A", "B", "C"):
        log(f"\n######## Candidate {k}")
        S.lines.clear()
        res = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(grids[k], W, dates, T, REG, CWA, tr, full=(tr == "I"))
            res[tr] = R_
            if tr == "I":
                S.report(R_, meta, tr)
                for l in S.lines:
                    lines.append(l)
                S.lines.clear()
            ok = S.verdict(R_)
            gated = {kk: v for kk, v in ok.items() if kk[1] != "P3 lv1"}
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in gated.items()))
            res[tr + "_ok"] = gated
        main_ok = all(res["I_ok"].values())
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0")
               if any(res[tr + "_ok"][kk] != res["I_ok"][kk] for kk in res["I_ok"] if kk[1].startswith(("P2", "P4")))]
        verdicts[k] = (main_ok, rev, res["I"]["Days 1-3"]["bss_ML"])
        log(f"  => {k}: rule on I {'PASS' if main_ok else 'FAIL'}; P2/P4 reversals under sensitivities: {rev or 'none'}; "
            f"Days 1-3 BSS {res['I']['Days 1-3']['bss_ML']:.4f} (WPC {res['I']['Days 1-3']['bss_WPC']:.4f})")
        if k != "raw":
            rows_ = res["I"]["office"]
            for o, a, b, c, e, base in sorted(rows_, key=lambda r: -(r[1][1] + r[2][1]))[:8] + [r for r in rows_ if r[0] in ("MFL", "MTR", "BIS")]:
                log(f"    office {o}: SLGT+ {a[0]:.3f} ({a[1]}) vs WPC {b[0]:.3f} ({b[1]})")
    passers = [k for k in ("A", "B", "C") if verdicts[k][0] and not verdicts[k][1]]
    if passers:
        best = max(passers, key=lambda k: verdicts[k][2])
        pick = next(k for k in ("A", "B", "C") if k in passers and verdicts[k][2] >= verdicts[best][2] - 0.002)
        log(f"\nSELECTION (115.2): passers {passers}; selected {pick}")
    else:
        log("\nSELECTION (115.2): no candidate passes; none selected")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
