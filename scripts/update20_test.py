"""Daytime-update test (forecaster's request 2026-11-01; rules fixed here and committed before any result).

Candidates, each the current Days 1-3 stack (v2.0 HFA + urban, scripts/hfa.py fit_u) refit with the same folds on the
inputs available at update time, then the deployed pipeline (low-rate maps by month, G-conv; HIGH gate and small-area
rule inside event scoring), compared with the deployed 00Z first guess on the same rows:
  T1 (start ~16:50Z), Days 2-3: 12Z GEFS (v1.0 base, gefs_agree, 5-member mean, CAPE / PW), 06Z AIGEFS + AIFS ENS ep,
     06Z AIFS Single, 00Z FFG (scripts/update20_inputs.py)
  T2 (start ~18:30Z), Days 2-3: T1 with the 12Z AIFS Single
  D1a (16Z, option (a)), Day 1: 06Z GEFS / AI (v1.2 design = data/processed/update16_06, section 49b), the 18Z + 00Z +
     06Z HRRR (3-run Stage A and HRRR columns, the models' own training runs; no 12Z HRRR), 06Z AIFS Single / AIGEFS rate
     columns, rain observed 12-14Z (section 49 OBS columns)
Inputs not refreshed (stay the 00Z run's): FFG, ptype add-ons, Model B severity, urban grid.
Pass (each block; section 50 criteria) vs the 00Z first guess: (1) impact-truth fair BSS improves; (2) weighted event
CSI (v2w) >= 1.00x; (3) 40%-level event POD >= 0.97x; (4) office-scale gap not worse by > 0.02 (Days 2-3: each day);
(5) WEST Jun-Sep 15%-level event POD >= 0.95x. Days 2-3: if both T1 and T2 pass, T1 unless P(T1 worse than T2 on impact
fair BSS) >= 0.95 (earlier is worth more). Day 1: D1a pass/fail. A pass is a candidate for live with the user's OK.
Reported, not judged: v2w / official fair BSS, cell counts, WPC 16Z (Day 1) / 20Z (Days 2-3) on the same rows.
    V2A_TAG=2run python -m scripts.update20_test   -> output/update20_test.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid, stack

REPORT = C.OUTPUT / "update20_test.txt"
U20, U16A = C.PROCESSED / "update20", C.PROCESSED / "update16a"
V2RUN, V3RUN = C.PROCESSED / "v20_inputs_2run", C.PROCESSED / "v20_inputs"


def _nmax(a):
    return np.where(np.isnan(a), np.nan, ndi.maximum_filter(np.nan_to_num(a, nan=-1), size=5, mode="nearest"))


def write_v20(tag):
    """Candidate v2.0 input files: the 00Z files with the update-time AIFS / AIGEFS rate keys (Days 2-3 for t1 / t2 from
    the 2-run files; Day 1 for d1a from the 3-run files). -> data/processed/v20_inputs_u20<tag>/<init>.npz"""
    out = C.PROCESSED / f"v20_inputs_u20{tag}"
    out.mkdir(exist_ok=True)
    src = V3RUN if tag == "d1a" else V2RUN
    n = 0
    for p in sorted(src.glob("*.npz")):
        s = p.stem
        c = (U16A if tag == "d1a" else U20) / f"{s}.npz"
        if not c.exists():
            continue
        f, u = dict(np.load(p)), np.load(c)
        days = (1,) if tag == "d1a" else (1, 2, 3)
        for d in days:
            sfx = "" if tag == "d1a" else f"_{tag}"
            f[f"{d}_aifs_tot"], f[f"{d}_aifs_pk6"] = u[f"{d}_aifs_tot{sfx}"], u[f"{d}_aifs_pk6{sfx}"]
            f[f"{d}_r_aifs_pk6"] = f[f"{d}_aifs_pk6"] / f[f"{d}_ffg6"]
            if f"{d}_ag_peak6" in u.files:
                f[f"{d}_r_ag_pk6"] = u[f"{d}_ag_peak6"] * 25.4 / f[f"{d}_ffg6"]
        np.savez_compressed(out / f"{s}.npz", **{k: np.asarray(v, np.float32) for k, v in f.items()})
        n += 1
    return out, n


def x12_rows(df, Xc, days):
    """v1.2 design for Days 2-3 rows from the update20 cache (12Z GEFS base / agreement, 06Z AI)."""
    X = Xc.copy()
    have = np.zeros(len(df), bool)
    for init, idx in df.groupby("init").indices.items():
        p = U20 / f"{init}.npz"
        if not p.exists():
            continue
        u = np.load(p)
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            day = int(day)
            if day not in days:
                continue
            g = {k: u[f"{day}_{k}"].astype(np.float32) for k in stack.V12_BASE}
            g.update({k: u[f"{day}_{k}"] for k in ("aifsens_missing", "aigefs_missing")})
            g["gefs_missing"] = np.full((grid.NY, grid.NX), float(np.isnan(g["gefs_agree"]).all()), np.float32)
            for k in stack.V12_BASE:
                g[k + "_nmax"] = _nmax(g[k])
            rows = idx[j]
            iy, ix = df.iy.values[rows], df.ix.values[rows]
            X[rows] = stack.v12_design(np.nan_to_num(u[f"{day}_base"][iy, ix]), {k: g[k][iy, ix] for k in stack.V12_FEATS if k != "base"})
            have[rows] = True
    return X, have


def hfa_rows(df, v20_dir, sev5_src):
    """HFA columns with candidate v2.0 files and GEFS 5-member means (sev5_src: init -> getter or None = the 00Z file)."""
    from scripts.hfa import NAMES, getter, grid_columns
    M = np.zeros((len(df), len(NAMES)), np.float32)
    for init, idx in df.groupby("init").indices.items():
        g20 = getter(v20_dir / f"{init}.npz")
        g5 = sev5_src(init) or getter(C.PROCESSED / "sev5_inputs" / f"{init}.npz")
        gq = getter(C.PROCESSED / "ffg_q05" / f"ffg_{init}.npz")
        sub = df.iloc[idx]
        for day, j in sub.groupby("day").indices.items():
            rows = idx[j]
            G = grid_columns(int(day), g20, g5, gq)
            M[rows] = G[df.iy.values[rows] * grid.NX + df.ix.values[rows]]
    return M


def main():
    from scripts import fit_v12, fit_v20, hfa
    from scripts.d45_fixes import gap45
    from scripts.doctrine_gate import west_summer_pod
    from scripts.ec_instability import deployed, with_gconv
    from scripts.early_detect import CACHE, LEVELS, WEIGHTS
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import V20, frame
    from scripts.office_scale import cwas
    from scripts.stack_alternatives import lr_fit
    from scripts.truth_v2w import builds
    from scripts.truth_v2w_maps import truth_labels
    from scripts.update16_06 import matrix_06
    from scripts.update16_test import obs_columns
    from shapely import STRtree, points
    assert C.TRUTH == "ufvs_v2w_masked"
    L = ["Daytime-update test (scripts/update20_test.py; rules in its header)."]
    z = np.load(CACHE)
    yw, U = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    sev = z["sev"][fr.k.values]
    oofu = np.load(hfa.OOF_U)["p_v20"].astype(float)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    rv = lambda X, off: hfa.urban_columns(df.iy.values, df.ix.values, X[:, off + fit_v20.NAMES.index("r_aifs_pk6")],
                                          X[:, off + fit_v20.NAMES.index("r_ag_pk6")])
    off = Xc.shape[1] + A.shape[1]

    def full(Xa, V, H, extra=None):
        X = np.hstack([Xa, A, V, H])
        X = np.hstack([X, rv(X, off)])
        return X if extra is None else np.hstack([X, extra])

    def refit(X, day):
        fit_v12.rng = np.random.default_rng(0)
        p, *_ = fit_v20.preds(X, y, df, day, True)
        return p

    # current (reproduction of the deployed HFA + urban out-of-sample v2.0)
    sfx0 = fit_v20.SFX
    V0, H0 = fit_v20.v20_matrix(df), hfa.extra_columns(df)
    X0 = full(Xc, V0, H0)
    rep = refit(X0, 2)
    m2 = (df.day == 2).to_numpy() & np.isfinite(z["p_v20"])
    L.append(f"reproduction (Day 2 refit of the deployed matrix vs hfa_u_oof): max |diff| {np.nanmax(np.abs(rep[m2] - oofu[m2])):.2e}")
    cur = with_gconv(fr, deployed(fr, oofu, yw), sev)[0]

    # candidate inputs
    dirs = {}
    for tag in ("t1", "t2", "d1a"):
        dirs[tag], n = write_v20(tag)
        L.append(f"candidate v2.0 files {tag}: {n}")
    X12, have23 = x12_rows(df, Xc, (2, 3))
    u20 = lambda init: (lambda k: np.load(U20 / f"{init}.npz")[k].astype(float) if (U20 / f"{init}.npz").exists() and k in np.load(U20 / f"{init}.npz").files else None) if (U20 / f"{init}.npz").exists() else None
    u16 = lambda init: (lambda k: np.load(U16A / f"{init}.npz")[k].astype(float) if k in np.load(U16A / f"{init}.npz").files else None) if (U16A / f"{init}.npz").exists() else None
    m23 = have23 & np.isfinite(z["p_v20"])
    d1 = (df.day == 1).to_numpy()
    have1 = d1 & np.array([(U16A / f"{i}.npz").exists() and (C.PROCESSED / "update16_06" / f"{i}.npz").exists() for i in df.init.values])
    m1 = have1 & np.isfinite(z["p_v20"])
    L.append(f"rows: Days 2-3 with 12Z inputs {int(m23.sum())} of {int(((df.day >= 2) & np.isfinite(z['p_v20'])).sum())}; "
             f"Day 1 with 06Z inputs {int(m1.sum())} of {int((d1 & np.isfinite(z['p_v20'])).sum())}")

    def frame_for(tag, rows_mask, days):
        f2 = fr.copy()
        sel = np.flatnonzero(f2.day.isin(days).to_numpy() & rows_mask[f2.k.values])
        cache = U16A if tag == "d1a" else U20
        for init, j in f2.iloc[sel].groupby("init").indices.items():
            rr = sel[j]
            v = np.load(dirs[tag] / f"{init}.npz")
            c = np.load(cache / f"{init}.npz")
            for day, jj in f2.iloc[rr].groupby("day").indices.items():
                r2 = rr[jj]
                iy, ix = f2.iy.values[r2], f2.ix.values[r2]
                for k in V20:
                    if f"{int(day)}_{k}" in v.files:
                        f2.iloc[r2, f2.columns.get_loc(k)] = v[f"{int(day)}_{k}"][iy, ix]
                for k in ("cape_max", "pwat_mean"):
                    if f"{int(day)}_{k}" in c.files:
                        f2.iloc[r2, f2.columns.get_loc(k)] = c[f"{int(day)}_{k}"][iy, ix]
        return f2

    cands, blocks = {}, {"T1": (2, 3), "T2": (2, 3), "D1a": (1,)}
    for nm, tag in (("T1", "t1"), ("T2", "t2")):
        fit_v20.SFX = f"_u20{tag}"
        V = fit_v20.v20_matrix(df)
        fit_v20.SFX = sfx0
        H = hfa_rows(df, dirs[tag], lambda i: (lambda k: u20(i)(k) if u20(i) and k.endswith("g5_mean24_in") else None) if u20(i) else None)
        X = full(X12, V, H)
        p = oofu.copy()
        for day in (2, 3):
            q = refit(X, day)
            mm = m23 & (df.day == day).to_numpy()
            p[mm] = q[mm]
        f2 = frame_for(tag, m23, (2, 3))
        f2["p_v20"] = p[f2.k.values]
        cand = with_gconv(f2, deployed(f2, p, yw), sev)[0]
        a = cur.copy()
        a[m23] = cand[m23]
        cands[nm] = a
    fit_v20.SFX = "_u20d1a"
    V = fit_v20.v20_matrix(df)
    fit_v20.SFX = sfx0
    H = hfa_rows(df, dirs["d1a"], lambda i: (lambda k: u16(i)(k) if u16(i) and k.startswith("1_g5") else None) if u16(i) else None)
    X = full(matrix_06(df, np.hstack([Xc, A]))[:, :Xc.shape[1]], V, H, obs_columns(df))
    q = refit(X, 1)
    p = oofu.copy()
    p[m1] = q[m1]
    f2 = frame_for("d1a", m1, (1,))
    f2["p_v20"] = p[f2.k.values]
    cand = with_gconv(f2, deployed(f2, p, yw), sev)[0]
    a = cur.copy()
    a[m1] = cand[m1]
    cands["D1a"] = a
    mask = {"T1": m23, "T2": m23, "D1a": m1}
    for k, a in cands.items():
        mm = mask[k]
        L.append(f"{k}: cells >= 15% {int((cur[mm] >= .15).sum())} -> {int((a[mm] >= .15).sum())}, >= 40% "
                 f"{int((cur[mm] >= .4).sum())} -> {int((a[mm] >= .4).sum())}")

    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    prim, tabs = {}, {}
    for tn, yy in (("impact", imp), ("v2w", yw), ("official", y)):
        for k, a in cands.items():
            mm = mask[k] & np.isfinite(cur)
            T0, T1_ = fit_v20.cat_table(cur, yy, df, mm), fit_v20.cat_table(a, yy, df, mm)
            L.append(f"{k} fair BSS {tn:8s}: 00Z first guess {bss(T0):.4f} -> {bss(T1_):.4f} (P(worse) {p_worse(T1_, T0):.0%})")
            if tn == "impact":
                prim[k], tabs[k] = bss(T1_) > bss(T0), T1_

    # WPC reported (16Z Day 1, 20Z Days 2-3) on the same rows
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    C_ = cwas(); tree = STRtree([g for _, g in C_]); ids = [c for c, _ in C_]
    cell_cwa = np.full((grid.NY, grid.NX), "", object)
    hit = tree.query(points(grid.LON2D.ravel(), grid.LAT2D.ravel()), predicate="within")
    cell_cwa.flat[hit[0]] = [ids[k] for k in hit[1]]
    cell_cwa[~grid.land_mask()] = ""
    gap = {}
    for k, a in {"current": cur, **cands}.items():
        for day in ((1,) if k in ("D1a",) else (2, 3) if k in ("T1", "T2") else (1, 2, 3)):
            zd = {q: (np.where(z["day"] == day, 4, 0) if q == "day" else z[q]) for q in ("day", "valid", "iy", "ix")}
            gap[(k, day)] = gap45(a, zd, {(v, 4): c for (v, d), c in W.items() if d == day}, cell_cwa, tree, ids)[0]
    L.append("office-scale gap: " + ", ".join(f"{k} D{d} {v:.3f}" for (k, d), v in gap.items()))

    paths = {"current": C.PROCESSED / "early_detect_preds_u20_current.npz"}
    np.savez_compressed(paths["current"], **{**{q: z[q] for q in z.files}, "p_v20": cur})
    for k, a in cands.items():
        paths[k] = C.PROCESSED / f"early_detect_preds_u20_{k}.npz"
        np.savez_compressed(paths[k], **{**{q: z[q] for q in z.files}, "p_v20": a})
    res = builds(list(paths.items()), "ufvs_v2w_masked")

    def pooled(st, days):
        out = {}
        for lv in LEVELS:
            s = np.zeros(4)
            for d in days:
                s += np.array(st.get(("FG", lv, d), [0, 0, 0, 0]), float)
            out[lv] = s
        return out

    def wcsi(st, days):
        P, ws, wt = pooled(st, days), 0.0, 0.0
        for lv in LEVELS:
            h, n, fa, _ = P[lv]
            if n >= 10 and lv in WEIGHTS:
                ws += WEIGHTS[lv] * h / max(h + (n - h) + fa, 1)
                wt += WEIGHTS[lv]
        return ws / wt if wt else float("nan")
    pod40 = lambda st, days: pooled(st, days)[0.40][0] / max(pooled(st, days)[0.40][1], 1)
    wsp = {k: west_summer_pod(a, z, U)[0] for k, a in {"current": cur, **cands}.items()}
    L.append("WEST Jun-Sep 15%-level POD (Days 1-3 pooled): " + ", ".join(f"{k} {v:.3f}" for k, v in wsp.items()))
    verdict = {}
    for k in cands:
        days = blocks[k]
        c0, c1 = wcsi(res["current"][1], days), wcsi(res[k][1], days)
        q0, q1 = pod40(res["current"][1], days), pod40(res[k][1], days)
        r2, r3 = c1 >= 1.00 * c0, q1 >= 0.97 * q0
        r4 = all(gap[(k, d)] <= gap[("current", d)] + 0.02 for d in days)
        r5 = wsp[k] >= 0.95 * wsp["current"]
        verdict[k] = prim[k] and r2 and r3 and r4 and r5
        L.append(f"{k} (Days {days}): weighted CSI {c0:.4f} -> {c1:.4f}; 40% POD {q0:.3f} -> {q1:.3f} | (1) impact BSS "
                 f"{prim[k]}; (2) CSI {r2}; (3) 40% POD {r3}; (4) office gap {r4}; (5) West summer {r5} -> "
                 f"{'PASS' if verdict[k] else 'FAIL'}")
    if verdict["T1"] and verdict["T2"]:
        pw = p_worse(tabs["T1"], tabs["T2"])
        pick = "T2" if pw >= 0.95 else "T1"
        L.append(f"\nDays 2-3: both pass; P(T1 worse than T2) {pw:.0%} -> {pick}")
    else:
        pick = "T1" if verdict["T1"] else "T2" if verdict["T2"] else None
        L.append(f"\nDays 2-3: {pick + ' passes' if pick else 'no candidate passes'}")
    L.append(f"Day 1: D1a {'PASSES' if verdict['D1a'] else 'fails'}")
    L.append("A pass is a candidate for live only with the user's OK. Days 4-5 are a separate test.")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
