"""Section 97 shadow: v2.0 HFA + U2 + CPC soil moisture outside the West (S2E; S1E alongside). Production fits as
scripts/hfa.fit(urban=True) plus the section 95 columns; low-rate maps refit on each one's out-of-fold v2.0 as hfa.maps.
Never changes the first guess (live_v20 / live_modelb write separate *_v20cpc*.npz / *_modelb20cpc*.npz files).
    V2A_TAG=2run python -m scripts.cpc97 fit S2E|S1E     -> models/stack_v20_hfa_u_cpc[1]_2run.json + out-of-fold v2.0
    V2A_TAG=2run python -m scripts.cpc97 maps S2E|S1E    -> models/lowrate_cal_hfa_u_cpc[1].json
    V2A_TAG=2run python -m scripts.cpc97 check           -> fit check vs section 95 grids + column checks
"""
import hashlib
import json
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"  # as sections 94-96 (whose U2 refit reproduced hfa_u_oof exactly)

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

KINDS = {"S2E": "cpc", "S1E": "cpc1"}  # kind -> file / live suffix
NAMES = {"S1E": ["c_pct_e", "c_pct3_e", "c_miss_e"]}
NAMES["S2E"] = NAMES["S1E"] + ["c_pct_e_x_r_aifs_pk6", "c_pct_e_x_r_ag_pk6"]
MODEL = {k: C.MODELS / f"stack_v20_hfa_u_{s}_2run.json" for k, s in KINDS.items()}
MAPS = {k: C.MODELS / f"lowrate_cal_hfa_u_{s}.json" for k, s in KINDS.items()}
OOF = {k: C.PROCESSED / f"hfa_u_{s}_oof.npz" for k, s in KINDS.items()}
FLAG = C.MODELS / "ENABLE_V20CPC"
_E = []


def east():
    """(NY, NX) float32: 1 outside the WEST group (fit_v12r.group_of), 0 in it."""
    if not _E:
        from scripts.fit_v12r import group_of
        _E.append((group_of(grid.LAT2D, grid.LON2D) != "WEST").astype(np.float32))
    return _E[0]


def pct_fields(pct):
    """Percentile grid (0-100, NaN = missing, or None) -> (c, c3, miss) grids, exactly as s94.cpc_columns."""
    if pct is None:
        return (np.full((grid.NY, grid.NX), 0.5, np.float32),) * 2 + (np.ones((grid.NY, grid.NX), np.float32),)
    g = pct / 100.0
    fin = np.isfinite(g)
    num = ndi.uniform_filter(np.where(fin, g, 0.0), size=3)
    den = ndi.uniform_filter(fin.astype(float), size=3)
    g3 = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    c = np.where(fin, g, 0.5).astype(np.float32)
    c3 = np.where(np.isfinite(g3), g3, c).astype(np.float32)
    return c, c3, (~fin).astype(np.float32)


def assemble(kind, c, c3, miss, E, ra, rg):
    """Columns from per-row (or per-cell) arrays, as s95 (float32 at every step)."""
    f32 = lambda a: np.asarray(a).astype(np.float32)
    c0, c30 = f32((c - 0.5) * E), f32((c3 - 0.5) * E)
    cols = [c0, c30, f32(miss * E)]
    if kind == "S2E":
        cols += [f32(c0 * ra), f32(c0 * rg)]
    return np.column_stack(cols).astype(np.float32)


def grid_columns(kind, pct, r_aifs_pk6, r_ag_pk6):
    """(NY*NX, k) live columns; r_* = the clipped v2.0 Stage B columns of the live X (ravelled)."""
    c, c3, miss = pct_fields(pct)
    return assemble(kind, c.ravel(), c3.ravel(), miss.ravel(), east().ravel(), r_aifs_pk6, r_ag_pk6)


def design(kind):
    """Training design (hfa.fit urban=True + CPC columns) on sample A; returns (X, y, df, z)."""
    from scripts import fit_v12, fit_v20, hfa
    from scripts.cpc_soil import Pct
    from scripts.early_detect import CACHE
    from scripts.fit_v12_addons import addon_matrix
    from scripts.stack_alternatives import lr_fit
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all()
    y = z["label"].astype(float)
    A, _, _ = addon_matrix(df)
    fit_v20.fit = lr_fit(1.0)
    X = np.hstack([Xc, A, fit_v20.v20_matrix(df), hfa.extra_columns(df)])
    off = Xc.shape[1] + A.shape[1]
    ra, rg = X[:, off + fit_v20.NAMES.index("r_aifs_pk6")], X[:, off + fit_v20.NAMES.index("r_ag_pk6")]
    X = np.hstack([X, hfa.urban_columns(df.iy.values, df.ix.values, ra, rg)])
    P = Pct()
    n = len(df)
    c = np.full(n, 0.5, np.float32); c3 = np.full(n, 0.5, np.float32); miss = np.ones(n, np.float32)
    inits = df.init.to_numpy()
    for s_ in np.unique(inits):
        a, b, m = pct_fields(P.grid(int(s_)))
        j = np.flatnonzero(inits == s_)
        iy, ix = df.iy.values[j], df.ix.values[j]
        c[j], c3[j], miss[j] = a[iy, ix], b[iy, ix], m[iy, ix]
    E = east()[df.iy.values, df.ix.values]
    return np.hstack([X, assemble(kind, c, c3, miss, E, ra, rg)]), y, df, z


def fit(kind):
    from scripts import fit_v12, fit_v20, hfa
    from ero import stack
    X, y, df, z = design(kind)
    feats = stack.V12_FEATS + ["A_t2w", "A_frozen", "A_fzl_km"] + fit_v20.NAMES + hfa.NAMES + hfa.URBAN_NAMES + NAMES[kind]
    model = {"feats": feats, "base": "v10", "hfa": True, "urban": True, "cpc": kind, "days": {},
             "variant": f"v2.0 HFA + urban + CPC soil moisture outside the West ({kind}; section 97 shadow)"}
    oof = z["p_v20"].astype(float).copy()
    for day in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        p, _, _, mapping = fit_v20.preds(X, y, df, day, True)
        m = (df.day == day).to_numpy() & np.isfinite(z["p_v20"])
        oof[m] = p[m]
        dd = (df.day == day).to_numpy()
        lr = fit_v20.fit(X[dd], y[dd])
        model["days"][str(day)] = {"intercept": float(lr.intercept_[0]), "coef": [float(c) for c in lr.coef_[0]], **mapping}
        print(f"{kind} day {day} done", flush=True)
    assert all(len(w["coef"]) == len(feats) for w in model["days"].values()), "coefficients vs feature names"
    MODEL[kind].write_text(json.dumps(model, indent=1), encoding="utf-8")
    np.savez_compressed(OOF[kind], p_v20=oof)
    print(f"saved {MODEL[kind]} sha256 {hashlib.sha256(MODEL[kind].read_bytes()).hexdigest()}; out-of-fold -> {OOF[kind]}", flush=True)


def maps(kind):
    from scripts import hfa
    saved = hfa.OOF_U, hfa.MAPS_U
    hfa.OOF_U, hfa.MAPS_U = OOF[kind], MAPS[kind]
    try:
        hfa.maps(urban=True)
    finally:
        hfa.OOF_U, hfa.MAPS_U = saved
    cfg = json.loads(MAPS[kind].read_text())
    cfg["section"] = f"97 shadow ({kind}, refit on HFA + urban + CPC): 36b R-east"
    cfg["seasonal"]["WEST"]["section"] = f"97 shadow ({kind}): 36c"
    MAPS[kind].write_text(json.dumps(cfg, indent=1))
    print(f"maps {kind}: {MAPS[kind]}", flush=True)


def check():
    """(1) production out-of-fold v2.0 -> deployed() + D2b == section 95 saved grids (<= 1e-6, Days 1-3);
    (2) stack.predict with the saved model on the training design == a full-sample refit prediction (sanity);
    (3) grid_columns sampled at the rows == the training columns (a sample of inits)."""
    from scripts.ec_instability import deployed
    from scripts.early_detect import CACHE
    from scripts.ne_analogs import frame
    from scripts.s95 import d2b
    from scripts.truth_v2w_maps import truth_labels
    from scripts.cpc_soil import Pct
    from scripts import hfa
    from ero import stack
    z = {k: v for k, v in np.load(CACHE).items()}
    z["p_v20"] = np.load(hfa.OOF_U)["p_v20"]
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    fr["p_v20"] = z["p_v20"][fr.k.values]
    sev = z["sev"][fr.k.values]
    cur = d2b(fr, deployed(fr, z["p_v20"].astype(float), yw), sev)
    out = []
    for kind in KINDS:
        oof = np.load(OOF[kind])["p_v20"].astype(float)
        f2 = fr.copy()
        f2["p_v20"] = oof[f2.k.values]
        ch = d2b(f2, deployed(f2, oof, yw), sev)
        X, y, df, _ = design(kind)
        d13 = (df.day <= 3).to_numpy() & np.isfinite(cur)
        a = np.where(d13, ch, cur)
        ref = np.load(C.PROCESSED / f"early_detect_preds_s95_{kind}.npz")["p_v20"].astype(float)
        dmax = float(np.nanmax(np.abs(a[d13] - ref[d13])))
        out.append(f"{kind}: (1) production chain vs section 95 grids, Days 1-3 max |diff| {dmax:.2e} -> {'ok' if dmax <= 1e-6 else 'FAIL'}")
        m = json.loads(MODEL[kind].read_text())
        assert m["feats"][-len(NAMES[kind]):] == NAMES[kind] and len(m["feats"]) == X.shape[1]
        P = Pct()
        rng = np.random.default_rng(97)
        inits = rng.choice(np.unique(df.init.to_numpy()), 12, replace=False)
        worst = 0.0
        from scripts import fit_v20
        off = len(stack.V12_FEATS) + 3
        for s_ in inits:
            j = np.flatnonzero(df.init.to_numpy() == s_)
            G = grid_columns(kind, P.grid(int(s_)), np.zeros(grid.NY * grid.NX, np.float32), np.zeros(grid.NY * grid.NX, np.float32))
            k = df.iy.values[j] * grid.NX + df.ix.values[j]
            Gr = G[k].copy()
            if kind == "S2E":  # the products use the row's own clipped AI ratios
                ra, rg = X[j, off + fit_v20.NAMES.index("r_aifs_pk6")], X[j, off + fit_v20.NAMES.index("r_ag_pk6")]
                Gr[:, 3], Gr[:, 4] = (Gr[:, 0] * ra).astype(np.float32), (Gr[:, 0] * rg).astype(np.float32)
            worst = max(worst, float(np.abs(Gr - X[j, -len(NAMES[kind]):]).max()))
        out.append(f"{kind}: (3) live grid columns vs training columns, 12 inits max |diff| {worst:.2e} -> {'ok' if worst <= 1e-6 else 'FAIL'}")
        pr = np.concatenate([stack.predict(m, d, X[(df.day == d).to_numpy()]) for d in (1, 2, 3)])
        out.append(f"{kind}: (2) stack.predict on the training design: finite {np.isfinite(pr).mean():.0%}, range {pr.min():.3f}-{pr.max():.3f}")
    print("\n".join(out), flush=True)
    (C.OUTPUT / "cpc97_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def maps_check():
    """hfa.maps(urban=True) rerun now (to a scratch path) must equal the live models/lowrate_cal_hfa_u.json maps."""
    import tempfile
    from pathlib import Path
    from scripts import hfa
    live = json.loads(hfa.MAPS_U.read_text())
    saved = hfa.MAPS_U
    hfa.MAPS_U = Path(tempfile.mkdtemp()) / "maps_u.json"
    try:
        hfa.maps(urban=True)
        new = json.loads(hfa.MAPS_U.read_text())
    finally:
        hfa.MAPS_U = saved
    ok = new["maps"] == live["maps"] and new["seasonal"]["WEST"]["maps"] == live["seasonal"]["WEST"]["maps"]
    print(f"maps check: rerun of the live U2 maps reproduces models/lowrate_cal_hfa_u.json: {ok}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"fit": lambda: fit(sys.argv[2]), "maps": lambda: maps(sys.argv[2]), "check": check, "maps_check": maps_check}[cmd]()
