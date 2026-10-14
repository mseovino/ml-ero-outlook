"""Section 36: v2.0 stack refit on truth v2w (cool-season West without ARI-only hits) and its first-guess test.

Rules in VALIDATION.md section 36. Scored on v2w (rules) and on official masked UFVS (reported).
    V2A_TAG=2run python -m scripts.truth_v2w   -> output/truth_v2w.txt, data/processed/early_detect_preds_v2w.npz
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":  # parent only (workers inherit the pool's value; forcing it here was the section-36 bug)
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"  # before any ero import: labels and internal scores on v2w

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ero import config as C, grid

REPORT = C.OUTPUT / "truth_v2w.txt"
CACHE_W = C.PROCESSED / "early_detect_preds_v2w.npz"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)


def builds(jobs, truth):
    """First-guess builds in parallel, one per (name, cache path). Refuses colliding inputs (the 36c bug): names and
    paths must be distinct, and candidates whose cached v2.0 arrays differ must not share a file."""
    from scripts.lowrate_cal import run_cand
    names, paths = [n for n, _ in jobs], [str(p) for _, p in jobs]
    assert len(set(names)) == len(names) and len(set(paths)) == len(paths), f"colliding build inputs: {jobs}"
    old = os.environ.get("ERO_TRUTH")
    os.environ["ERO_TRUTH"] = truth  # inherited by the spawned workers
    try:
        with ProcessPoolExecutor(len(jobs)) as ex:
            res = {r[0]: r[1:] for r in ex.map(run_cand, jobs)}
        arr = {}
        for n, p in jobs:
            zz = np.load(p)
            arr[n] = np.where(zz["day"] == 1, zz["p_v20"], 0.0)  # only Day-1 first guesses come back to compare
        for i, (a, _) in enumerate(jobs):
            for b, _ in jobs[i + 1:]:
                if not np.array_equal(arr[a], arr[b], equal_nan=True):
                    same = all(np.array_equal(res[a][2][v], res[b][2].get(v)) for v in res[a][2]
                               if res[a][2][v] is not None and res[b][2].get(v) is not None)
                    assert not same, f"builds {a} and {b} differ in Day-1 input but gave identical Day-1 first guesses"
        return res
    finally:
        if old is None:
            os.environ.pop("ERO_TRUTH", None)
        else:
            os.environ["ERO_TRUTH"] = old


def main():
    from scipy import ndimage as ndi
    from scripts import fit_v12, fit_v20
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.fit_v12_addons import addon_matrix, bss, p_worse
    from scripts.fit_v12r import group_of
    from scripts.lowrate_cal import CANDS, corrected
    from scripts.ne_analogs import frame
    from scripts.report_data import PP_SIGMA
    from scripts.stack_alternatives import lr_fit
    from scripts.system_scorecard import cat_of, systems_for
    assert C.TRUTH == "ufvs_v2w_masked"
    lines = ["Section 36: v2.0 refit on truth v2w (VALIDATION.md section 36)."]
    z = np.load(CACHE)
    df, Xc = fit_v12.load("v10")
    assert (df.init.values == z["init"]).all() and (df.iy.values == z["iy"]).all() and (df.ix.values == z["ix"]).all()
    y = df.label.to_numpy().astype(float)
    y_off = z["label"].astype(float)
    lines.append(f"labels: v2w positives {int(y.sum())} vs official {int(y_off.sum())} (rows {len(y)})")
    A, _, _ = addon_matrix(df)
    X20 = np.hstack([Xc, A, fit_v20.v20_matrix(df)])
    fit_v20.fit = lr_fit(1.0)
    pw = np.full(len(df), np.nan)
    for day in (1, 2, 3):
        fit_v12.rng = np.random.default_rng(0)
        p, _, _, _ = fit_v20.preds(X20, y, df, day, True)
        m = (df.day == day).to_numpy()
        pw[m] = p[m]
    print("refit done", flush=True)
    # section 35 map, if adopted
    mp = C.MODELS / "lowrate_cal.json"
    name = json.loads(mp.read_text()).get("candidate") if mp.exists() else None
    use_map = name in CANDS
    cur = z["p_v20"].astype(float)
    cand = pw.copy()
    if use_map:
        regs = {name: CANDS[name]}
        fr = frame()  # official labels and cached v2.0: the adopted section-35 first guess (out of sample)
        cur = corrected(fr, len(cur), base=cur, cands=regs)[name]
        fr["p_v20"], fr["label"] = pw[fr.k.values], y[fr.k.values]  # refit predictions, v2w labels
        cand = corrected(fr, len(pw), base=pw, cands=regs)[name]
    lines.append(f"section 35 map ({name}) applied to current (official-truth maps) and candidate (v2w maps): {use_map}")
    grp = group_of(grid.LAT2D, grid.LON2D)[df.iy, df.ix]
    west_cool = (grp == "WEST") & np.isin((df.valid // 100 % 100).to_numpy(), COOL)
    for nm, lab in (("v2w", y), ("official", y_off)):
        m = (df.day <= 3).to_numpy() & np.isfinite(cur) & np.isfinite(cand)
        T0, T1 = fit_v20.cat_table(cur, lab, df, m), fit_v20.cat_table(cand, lab, df, m)
        pwr = p_worse(T1, T0)
        lines.append(f"fair BSS Days 1-3 on {nm}: current {bss(T0):.4f} -> refit {bss(T1):.4f} ({bss(T1) - bss(T0):+.4f}, "
                     f"P(worse) {pwr:.0%}); " + ", ".join(f"D{d} {bss(T0.xs(d, level='day')):.4f}->{bss(T1.xs(d, level='day')):.4f}" for d in (1, 2, 3)))
        if nm == "v2w":
            ok1 = not (bss(T1) < bss(T0) - 0.001 and pwr >= 0.8)
        mw = m & west_cool & (df.day == 1).to_numpy()
        lines.append(f"   West Oct-May Day 1 on {nm}: obs {lab[mw].mean():.4f}, current mean {cur[mw].mean():.4f}, refit {cand[mw].mean():.4f}")
    # first-guess builds: v2w (rules) and official (reported)
    pc, pcand = C.PROCESSED / "early_detect_preds_s36_current.npz", CACHE_W
    np.savez_compressed(pc, **{**{k: z[k] for k in z.files}, "p_v20": cur})
    np.savez_compressed(pcand, **{**{k: z[k] for k in z.files}, "p_v20": cand, "label": y})
    res = builds([("current", pc), ("refit", pcand)], "ufvs_v2w_masked")
    res_off = builds([("current", pc), ("refit", pcand)], "ufvs_v2_masked")
    for nm, R in (("v2w", res), ("official", res_off)):
        lines.append(f"weighted event CSI Days 1-3 on {nm}: current {R['current'][0]:.4f} -> refit {R['refit'][0]:.4f}")
    ok2 = res["refit"][0] >= res["current"][0]
    # systems, rule 4 and the philosophy gap, on v2w
    u = np.load(C.PROCESSED / f"{C.TRUTH}.npz")
    U = dict(zip(u["dates"].tolist(), u["obs"].astype(bool)))
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    Lm = grid.land_mask()
    norm = ndi.gaussian_filter(Lm.astype(float), PP_SIGMA)
    GRP = group_of(grid.LAT2D, grid.LON2D)
    recs, fa, gap = [], {"current": 0, "refit": 0}, []
    for v, g0 in res["current"][2].items():
        if v not in U:
            continue
        obs = U[v] & Lm
        pp = ndi.gaussian_filter(np.where(Lm, U[v].astype(float), 0), PP_SIGMA) / np.maximum(norm, 1e-6)
        near40 = grid.points_within(grid.LAT2D[obs], grid.LON2D[obs], km=40.0) & Lm if obs.any() else np.zeros_like(Lm)
        fg = {c: res[c][2].get(v) for c in res}
        fg = {c: (small_rule(g) if g is not None else None) for c, g in fg.items()}
        if (v // 100) % 100 in COOL:
            for c in fa:
                if fg[c] is not None:
                    fa[c] += int(((fg[c] >= 0.25) & (GRP == "WEST") & ~near40).sum())
        w1 = W.get((v, 1))
        if w1 is not None:
            for c in fg:
                if fg[c] is not None:
                    m = (fg[c] >= 0.25) & (w1 == 0) & Lm
                    for reg in np.unique(GRP[m]):
                        mm = m & (GRP == reg)
                        gap.append(dict(cand=c, region=reg, cells=int(mm.sum()), ver=int((mm & near40).sum())))
        fc = {1: ({"FG-v20": g0},) if g0 is not None else None}
        for foot in systems_for(v, pp, fc, W):
            r = dict(valid=v, region=pd.Series(GRP[foot]).mode().iloc[0], obs=cat_of(float(pp[foot].max())))
            for c in fg:
                if fg[c] is not None:
                    r[c] = cat_of(float(fg[c][foot].max()))
            recs.append(r)
    sy = pd.DataFrame(recs).dropna()
    lines.append(f"\nSystems (Day 1, {len(sy)}, v2w): overshoot all / WEST / NE; peak right")
    for c in res:
        ov = lambda q: np.mean(q[c] > q.obs)
        lines.append(f"   {c:8s}: {ov(sy):.1%} / {ov(sy[sy.region == 'WEST']):.1%} / {ov(sy[sy.region == 'NE']):.1%}; "
                     f"peak right {np.mean(sy[c] == sy.obs):.1%}")
    ok3 = True
    lines.append("Peak right on systems observed SLGT+ by region (current / refit):")
    for reg, q in sy[sy.obs >= 2].groupby("region"):
        a, b = np.mean(q["current"] == q.obs), np.mean(q["refit"] == q.obs)
        if reg != "WEST" and a - b > max(0.05, 2 / len(q)):
            ok3 = False
        lines.append(f"   {reg:7s} n={len(q):3d}: {a:.0%} / {b:.0%}")
    ok4 = fa["refit"] < fa["current"]
    lines.append(f"West Oct-May Day-1 first guess >= 25% not verifying within 40 km (cells): current {fa['current']} -> refit {fa['refit']}")
    gd = pd.DataFrame(gap)
    if len(gd):
        lines.append("Philosophy gap (Day 1 first guess >= 25% where WPC 08Z had no risk area; cells, verified within 40 km on v2w):")
        t = gd.groupby(["region", "cand"])[["cells", "ver"]].sum().unstack("cand")
        for reg in t.index:
            lines.append(f"   {reg:7s}: current {int(t.loc[reg, ('cells', 'current')])} ({t.loc[reg, ('ver', 'current')] / max(t.loc[reg, ('cells', 'current')], 1):.0%} verified) -> "
                         f"refit {int(t.loc[reg, ('cells', 'refit')])} ({t.loc[reg, ('ver', 'refit')] / max(t.loc[reg, ('cells', 'refit')], 1):.0%})")
    ok = ok1 and ok2 and ok3 and ok4
    lines.append(f"(1) fair BSS not worse {ok1}; (2) weighted CSI {ok2}; (3) non-West peak-right {ok3}; (4) West cool FA drops {ok4}")
    lines.append(f"\nVERDICT: {'adopt the v2w refit as the first-guess base' if ok else 'refit not adopted; first-guess base unchanged'} (section 36)")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
