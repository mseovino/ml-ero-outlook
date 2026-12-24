"""Section 262: an older AIGEFS in the overnight run, or none (VALIDATION.md 262, pre-registered). Uses the section 238 fits and chain.
    V2A_TAG=2run python -m scripts.s262_night_old_aigefs fields      AIGEFS fields of the 00Z runs 0, 1 and 2 days before
    V2A_TAG=2run python -m scripts.s262_night_old_aigefs prep        design tables (scratch, data/processed/s262)
    V2A_TAG=2run python -m scripts.s262_night_old_aigefs fit D       out-of-sample first guess for S24 / S48 from the refitted T models
    V2A_TAG=2run python -m scripts.s262_night_old_aigefs maps S24|S48
    V2A_TAG=2run python -m scripts.s262_night_old_aigefs score       -> output/s262.txt"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import contextlib
import datetime as dt
import shutil
from pathlib import Path

import numpy as np

from ero import config as C, grid

D, L = C.PROCESSED / "s262", grid.land_mask()
D.mkdir(exist_ok=True)
AGES = {"S0": 0, "S24": 1, "S48": 2}
SWAP = {C.PROCESSED / n for n in ("v12_inputs", "v20_inputs_2run", "d45_inputs")}
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
_load = np.load


def fields(s):
    """AIGEFS fields for Days 1-4 of the 00Z run s from the 00Z run 0, 1 and 2 days before (Days beyond its saved hours are left out)."""
    from ero import aiens, stack
    d0, R = dt.datetime.strptime(s, "%Y%m%d"), {}
    for arm, k in AGES.items():
        run = d0 - dt.timedelta(days=k)
        p = aiens.path("aigefs", run)
        if not p.exists():
            continue
        with np.load(p) as z:
            fh, q = list(z["fhrs"]), z["mem_apcp"]
        for day in range(1, 6):
            win = C.day_fhrs(day + k)
            if not all(h in fh for h in win):
                continue
            R.update({f"{arm}_{day}_{n}": np.asarray(v, np.float32) for n, v in stack.ai_fields(run, day + k).items() if "aigefs" in n})
            m6 = np.nan_to_num(q[:, [fh.index(h) for h in win]].astype(np.float32))
            sd = m6.sum(1).std(0) / 25.4
            from scipy import ndimage as ndi
            R[f"{arm}_{day}_aigefs_std"], R[f"{arm}_{day}_ag_peak6"] = sd, m6.max(1).mean(0) / 25.4
            R[f"{arm}_{day}_aigefs_std_nmax"] = ndi.maximum_filter(sd, size=5, mode="nearest")
    np.savez(D / f"ag_{s}.npz", **R)
    return s, tuple(sum(k.startswith(a + "_") and k.endswith("ag_peak6") for k in R) for a in AGES)


def nights():
    """Runs with the AIGEFS on time, S24 for Days 1-4 and S48 for Days 1-3."""
    out = set()
    for f in D.glob("ag_*.npz"):
        with _load(f) as z:
            if all(f"{a}_{d}_ag_peak6" in z.files for a, n in (("S0", 3), ("S24", 4), ("S48", 3)) for d in range(1, n + 1)):
                out.add(f.stem[3:])
    return out


class Old:
    """An input file with its AIGEFS fields from an older run; a day the older run does not reach is missing, as in the live code."""
    def __init__(self, z, s, arm):
        self.z, self.arm, self.files = z, arm, z.files
        with _load(D / f"ag_{s}.npz") as a:
            self.a = {k: a[k] for k in a.files if k.startswith(arm + "_")}

    def __getitem__(self, k):
        if not ("aigefs" in k or "ag_p" in k):
            return self.z[k]
        d, n = k[0], k[2:]
        x = self.a.get(f"{self.arm}_{d}_" + ("ag_peak6" if n == "r_ag_pk6" else n))
        if x is None:
            return np.full_like(self.z[k], 1.0 if n == "aigefs_missing" else np.nan)
        return x * 25.4 / self.z[f"{d}_ffg6"] if n == "r_ag_pk6" else x

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.z.close()


@contextlib.contextmanager
def older(arm, ok):
    def load(p, *a, **k):
        f = _load(p, *a, **k)
        q = Path(str(p))
        return Old(f, q.stem, arm) if q.parent in SWAP and q.stem in ok else f
    np.load = load
    try:
        yield
    finally:
        np.load = _load


def table(d, df, Xc):
    """The section 238 design table of one lead day (Days 1-4), from whatever np.load serves."""
    from scripts import fit_v20, hfa
    from scripts.eps66 import eps_rows
    from scripts.fit_v12_addons import addon_matrix
    k = np.flatnonzero((df.day == d).to_numpy())
    q = df.iloc[k].reset_index(drop=True)
    X = np.hstack([Xc[k], addon_matrix(q)[0]])
    if d > 3:
        return np.hstack([X, eps_rows(q, True)])
    V = fit_v20.v20_matrix(q)
    n = fit_v20.NAMES.index
    return np.hstack([X, V, hfa.extra_columns(q), hfa.urban_columns(q.iy.values, q.ix.values, V[:, n("r_aifs_pk6")], V[:, n("r_ag_pk6")])])


def prep():
    from scripts import fit_v12
    from scripts.s238_no_aigefs import R198, ag_cols
    ok = nights()
    df, Xc = fit_v12.load("v10")
    use = df.init.astype(str).isin(ok).to_numpy()
    print(f"{len(ok)} nights with every arm", flush=True)
    T = {}
    for d in range(1, 5):
        k = np.flatnonzero((df.day == d).to_numpy())
        assert np.array_equal(k, _load(R198 / f"rows{d}.npz")["k"])
        T[d] = table(d, df, Xc)
        np.save(D / f"X{d}.npy", T[d])
        np.save(D / f"use{d}.npy", use[k])
        T[d] = T[d].astype(np.float32)
    for arm in AGES:
        with older(arm, ok):
            _, Xa = fit_v12.load("v10")
            for d in range(1, 5):
                X, u = table(d, df, Xa), np.load(D / f"use{d}.npy")
                diff = [j for j in range(X.shape[1]) if np.abs(X[u][:, j] - T[d][u][:, j]).max() > 5e-3]      # v12_inputs is saved as float16
                c = sorted(i % X.shape[1] for i in ag_cols(d))
                print(f"day {d} {arm}: columns that differ {diff}; AIGEFS columns {c}" + (f"; largest difference {np.abs(X[u][:, c] - T[d][u][:, c]).max():.1e}" if arm == "S0" else ""), flush=True)
                assert set(diff) <= set(c) and (arm != "S0" or len(diff) == 0)
                if arm != "S0":
                    np.save(D / f"X{d}_{arm}.npy", X[:, c])


def fit(d):
    from scripts import fit_v12, fit_v20
    from scripts.s238_no_aigefs import D as D238, R198, ag_cols
    from scripts.stack_alternatives import lr_fit
    from sklearn.isotonic import IsotonicRegression
    r = np.load(R198 / f"rows{d}.npz")
    init, valid, k = r["init"], r["valid"], r["k"]
    y = np.load(R198 / "labels.npz")["ufvs_v2_masked"][k].astype(float)
    X, f = np.load(D / f"X{d}.npy"), lr_fit(1.0)
    c = sorted(i % X.shape[1] for i in ag_cols(d))
    S = {a: np.load(D / f"X{d}_{a}.npy") for a in ("S24", "S48")}
    fit_v12.rng = np.random.default_rng(0)
    fp, hp, mo = init <= fit_v20.FIT_END, init >= fit_v20.HOLD_START, valid // 100
    o = {a: np.full(len(y), np.nan) for a in ("T", *S)}

    def predict(g, te):
        x = X[te]
        o["T"][te] = g.predict_proba(x)[:, 1]
        for a, s in S.items():
            x[:, c] = s[te]
            o[a][te] = g.predict_proba(x)[:, 1]
    for m in np.unique(mo[fp]):
        predict(f(X[fp & (mo != m)], y[fp & (mo != m)]), fp & (mo == m))
    if d <= 3:
        _, (cx, cy) = fit_v20.capped_map(o["T"][fp], y[fp], valid[fp])
        cal = lambda q: np.interp(q, cx, cy)
    else:
        cal = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(o["T"][fp], y[fp]).predict
    predict(f(X[fp], y[fp]), hp)
    use = fp | hp
    for a in o:
        p = np.full(len(y), np.nan)
        p[use] = cal(o[a][use])
        if a == "T":
            ref = np.load(D238 / f"oof{d}_T_s0.npy")
            q = np.isfinite(ref) & np.isfinite(p)
            print(f"day {d}: T against section 238, max difference {np.abs(ref[q] - p[q]).max():.1e}", flush=True)
        else:
            (D / a).mkdir(exist_ok=True)
            np.save(D / a / f"oof{d}_T_s0.npy", p)


def maps(arm):
    from scripts import s238_no_aigefs as S
    for d in (4, 5) if arm == "S48" else (5,):      # beyond the older run: missing, as live
        shutil.copy2(S.D / f"oof{d}_M_s0.npy", D / arm / f"oof{d}_T_s0.npy")
    S.D = D / arm
    with older(arm, nights()):
        S.maps("T", 0)


def score():
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    from scripts.s238_no_aigefs import D as D238, ini
    from scripts.s253_ne_moderates import full_truth
    Z = {"T": np.load(D238 / "maps_T_s0.npz"), "M": np.load(D238 / "maps_M_s0.npz"), **{a: np.load(D / a / "maps_T_s0.npz") for a in ("S24", "S48")}}
    P, (_, UR, W), ok = full_truth(), truth(), nights()
    ks = [k for k in sorted(tuple(map(int, k.split("_"))) for k in Z["T"].files) if k[1] <= 4 and ini(*k) in ok and k[0] in P and k[0] in UR and k[0] in W and all(f"{k[0]}_{k[1]}" in z.files for z in Z.values())]
    A = {a: {k: np.nan_to_num(z[f"{k[0]}_{k[1]}"]).astype(float) for k in ks} for a, z in Z.items()}
    out = [f"{len([k for k in ks if k[1] <= 3])} maps Days 1-3, valid {ks[0][0]}..{ks[-1][0]}; Day 4 {len([k for k in ks if k[1] == 4])}"]
    sel = {"all": lambda k: k[1] <= 3, "Oct-May": lambda k: k[1] <= 3 and k[0] // 100 % 100 in COOL, "Jun-Sep": lambda k: k[1] <= 3 and k[0] // 100 % 100 not in COOL,
           **{f"Day {d}": (lambda k, d=d: k[1] == d) for d in (1, 2, 3, 4)}}
    for a in ("S24", "S48", "T"):
        card(f"Days 1-3: M -> {a}", {k: A["M"][k] for k in ks if k[1] <= 3}, {k: A[a][k] for k in ks if k[1] <= 3}, P, UR, W, out)
    t = {}
    for s, f in sel.items():
        K = [k for k in ks if f(k)]
        p, u, w = np.stack([P[k[0]][L] for k in K]), np.stack([UR[k[0]][L] > 0 for k in K]), np.stack([W[k[0]][L] > 0 for k in K])
        csi = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
        for a in Z:
            if a == "S48" and s == "Day 4":
                continue
            g = np.stack([A[a][k][L] for k in K])
            q = g >= .40 - 1e-6
            t[a, s] = dict(sl=csi(g >= .15 - 1e-6, p >= 2), mr=csi(g >= .05 - 1e-6, p >= 1), wa=csi(g >= .15 - 1e-6, w), md=csi(q, p >= 3), br=((np.minimum(g, .69) - u) ** 2).mean(),
                           ns=int((g >= .15 - 1e-6).sum()), nm=int(q.sum()), fm=int((q & (p < 2)).sum()))
            x = t[a, s]
            out.append(f"{s:8s} {a:3s} PP SLGT+ {x['sl']:.4f} MRGL+ {x['mr']:.4f} MDT+ {x['md']:.4f} | warnings SLGT+ {x['wa']:.4f} | Brier {x['br'] / t['T', s]['br'] - 1:+.2%} vs T | SLGT+ boxes {x['ns']} MDT+ {x['nm']} false MDT {x['fm']}")
    good, m0, t0 = True, t["M", "all"], t["T", "all"]
    for a in ("S24", "S48"):
        x = t[a, "all"]
        m = {1: x["sl"] >= m0["sl"] - .002 and x["mr"] >= m0["mr"] - .002 and x["wa"] >= m0["wa"] and x["br"] <= 1.001 * m0["br"] and x["fm"] < m0["fm"],
             2: all(t[a, s]["sl"] >= t["M", s]["sl"] - .005 and t[a, s]["fm"] <= 1.10 * t["M", s]["fm"] for s in ("Oct-May", "Jun-Sep")),
             3: all(abs(x[n] - t0[n]) < abs(m0[n] - t0[n]) for n in ("ns", "nm"))}
        good = good and all(m.values())
        out.append(f"{a} instead of missing: marks { {k: bool(v) for k, v in m.items()} } => {'PASS' if all(m.values()) else 'FAIL'}; usable as the limit: {good}")
    print("\n".join(map(str, out)))
    (C.OUTPUT / "s262.txt").write_text("\n".join(map(str, out)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fields":
        from collections import Counter
        from multiprocessing import Pool
        with Pool(4) as p:
            n = p.map(fields, sorted(f.stem for f in (C.PROCESSED / "v12_inputs").glob("2*.npz")), chunksize=8)
        print(len(n), "runs; lead days on hand (S0, S24, S48):", Counter(b for _, b in n).most_common(6), "| nights with every arm", len(nights()))
    else:
        {"prep": prep, "fit": lambda: fit(int(a[1])), "maps": lambda: maps(a[1]), "score": score}[a[0]]()
