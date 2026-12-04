"""Section 145: West cool-season low-rate map refit on PP v5 (VALIDATION.md 145).
    python -m scripts.s145_west_map   -> output/s145_west_map.txt
Variants CUR / OFF / R1 (label PP v5 >= MRGL) / R2 (>= SLGT) on WEST low-rate-regime cells, Oct-May, Days 1-3;
everything else as deployed; then the live chain (as section 144) and scores on West cool-season land cells.
"""
import json
import os

import numpy as np

from ero import config as C, grid
from scripts.lowrate_cal import apply_map, fit_map, regime

SRC = C.PROCESSED / "early_detect_preds_s71_D2b.npz"
OUT_DIR = C.PROCESSED / "research"
OUTF = C.OUTPUT / "s145_west_map.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
NAMES = ("CUR", "R2", "R1", "OFF")          # tie order
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def variants(PP):
    from scripts.ne_analogs import frame
    z = np.load(SRC)
    o = np.load(C.PROCESSED / "hfa_u_oof.npz")["p_v20"].astype(float)
    p = z["p_v20"].astype(float)
    fr = frame()
    fr = fr[(fr.region == "WEST") & fr.month.isin(COOL) & (fr.valid >= 20250702) & (fr.valid <= 20261004)]
    fr = fr.assign(o=o[fr.k.values])
    fr = fr[fr.o >= 0.05]
    reg = np.zeros(len(fr), bool)
    for day in (1, 2, 3):
        m = (fr.day == day).to_numpy()
        reg[m] = regime(day, fr[m]).to_numpy()
    fr = fr[reg]
    k = fr.k.values
    lowered_all = (z["day"] <= 3) & np.isfinite(p) & np.isfinite(o) & (p < o - 1e-6)
    from scripts.fit_v12r import group_of
    G = group_of(grid.LAT2D, grid.LON2D)
    wc = (G[z["iy"], z["ix"]] == "WEST") & np.isin(z["valid"] // 100 % 100, COOL) & (z["day"] <= 3)
    outside = int((lowered_all & wc & ~np.isin(np.arange(len(p)), k)).sum())
    log(f"West cool regime rows (p >= .05): {len(k)}; CUR lowered {int((p[k] < o[k] - 1e-6).sum())} of them; "
        f"West-cool lowered rows outside the regime set (expect ~0 besides the D2b cap): {outside}")
    cap = np.isclose(p[k], 0.39, atol=5e-4) & (o[k] >= 0.40)
    lab = {t: np.array([PP[int(v)][iy, ix] >= t if int(v) in PP else False for v, iy, ix in
                        zip(fr.valid.values, fr.iy.values, fr.ix.values)]) for t in (1, 2)}
    has = np.array([int(v) in PP for v in fr.valid.values])
    out = {"CUR": p.copy(), "OFF": p.copy()}
    out["OFF"][k] = np.where(cap, np.minimum(o[k], 0.39), o[k])
    mo = (fr.valid.values // 100)
    for nm, t in (("R1", 1), ("R2", 2)):
        q = p.copy()
        new = o[k].copy()
        for day in (1, 2, 3):
            dm = (fr.day == day).to_numpy()
            for mm in np.unique(mo[dm]):
                te = dm & (mo == mm)
                tr = dm & (mo != mm) & has
                a, b = fit_map(o[k][tr], lab[t][tr].astype(int), fr.valid.values[tr])
                new[te] = apply_map(o[k][te], a, b, True)
            dmh = dm & has
            a, b = fit_map(o[k][dmh], lab[t][dmh].astype(int), fr.valid.values[dmh])
            log(f"  {nm} Day {day}: full-season map a {a:+.2f}, b {b:.2f}; label rate {lab[t][dmh].mean():.3f}, mean p {o[k][dmh].mean():.3f}")
        q[k] = np.where(cap, np.minimum(new, 0.39), new)
        out[nm] = q
    paths = {}
    for nm, arr in out.items():
        paths[nm] = OUT_DIR / f"early_detect_preds_s145_{nm}.npz"
        np.savez_compressed(paths[nm], **{q: z[q] for q in z.files if q != "p_v20"}, p_v20=arr)
    return paths


def main():
    from scripts import s114_scorecard as S
    from scripts.impact_overlay import calibrate
    from scripts.s115_overlay import init_map
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    base = {k: a for k, a in S.ml_grids().items() if k[1] <= 3}
    PP = pp_backtest(sorted({k[0] for k in base if 20250702 <= k[0] <= 20260930}))
    log("Section 145: West cool-season low-rate map refit on PP v5 (LOMO over 2025-10..2026-05).")
    paths = variants(PP)
    MLs = {}
    for nm, pth in paths.items():
        os.environ["S114_D13_PREDS"] = str(pth)
        MLs[nm] = {k: a for k, a in S.ml_grids().items() if k[1] <= 3}
    del os.environ["S114_D13_PREDS"]
    west = (grid.LON2D <= -104) & L
    keys = sorted(k for k in base if k[0] in PP and (k[0] // 100 % 100) in COOL and all(k in MLs[n] for n in NAMES))
    AI, SV, IM = aifs_grids(keys), sev_grids(), init_map()
    dry = {}
    csi = lambda a, j: a[..., j] / np.maximum(a[..., j + 1] + a[..., j + 2] - a[..., j], 1)
    for d in (1, 2, 3):
        K = [k for k in keys if k[1] == d]
        A = {nm: [] for nm in NAMES}
        hurt = {nm: 0 for nm in NAMES}
        for k in K:
            v = k[0]
            init = IM.get(k)
            if init not in dry:
                f = C.PROCESSED / "dryness" / f"{init}.npz"
                dry[init] = np.load(f)["d30"] if f.exists() else np.zeros((grid.NY, grid.NX))
            for nm in NAMES:
                ML = MLs[nm]
                fin = shadow(calibrate(ML[k], d, v, dry[init], model), ML[k], AI.get(k), SV.get(k), d, model)
                row = []
                for t, thr in ((1, 0.05), (2, 0.15), (3, 0.40)):
                    f, o = (np.nan_to_num(fin, nan=0.0) >= thr) & west, (PP[v] >= t) & west
                    row += [(f & o).sum(), f.sum(), o.sum()]
                A[nm].append(row)
        A = {nm: np.array(a, float) for nm, a in A.items()}
        vday = np.array([k[0] for k in K])
        days = np.unique(vday)
        idx = [np.where(vday == u)[0] for u in days]
        S_ = {nm: A[nm].sum(0) for nm in NAMES}
        log(f"\n=== Day {d}: {len(K)} West cool-season grids ===")
        for nm in NAMES:
            s = S_[nm]
            log(f"  {nm:3s}: MRGL+ {csi(s, 0):.3f}  SLGT+ {csi(s, 3):.3f} (area {int(s[4])} vs PP {int(s[5])})  MDT+ {csi(s, 6):.3f}")
        ok = [nm for nm in NAMES if csi(S_[nm], 0) >= csi(S_["CUR"], 0) - 0.005 and csi(S_[nm], 6) >= csi(S_["CUR"], 6) - 0.005]
        top = max(csi(S_[nm], 3) for nm in ok)
        pick = next(nm for nm in NAMES if nm in ok and csi(S_[nm], 3) >= top - 0.002)
        log(f"  eligible {ok}; pick {pick}")
        if pick == "CUR":
            log(f"  => Day {d}: keep the current map")
            continue
        X, Y = A[pick], A["CUR"]
        cis = []
        for seed in (127, 2):
            rng = np.random.default_rng(seed)
            bs = []
            for _ in range(1000):
                j = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                bs.append(csi(X[j].sum(0), 3) - csi(Y[j].sum(0), 3))
            cis.append(np.percentile(bs, [2.5, 97.5]))
        adopt = all(c[0] > 0 for c in cis)
        log(f"  {pick} - CUR SLGT+ {csi(X.sum(0), 3) - csi(Y.sum(0), 3):+.3f}; CI seed 127 [{cis[0][0]:+.3f}, {cis[0][1]:+.3f}], "
            f"seed 2 [{cis[1][0]:+.3f}, {cis[1][1]:+.3f}] => Day {d}: {'ADOPT ' + pick if adopt else 'keep the current map (CI includes 0)'}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
