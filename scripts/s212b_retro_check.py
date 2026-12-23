"""Section 212, retrospective check of arm A: Day 1 HRRR-to-flooding model refitted without the retrospective months, then the HRRR pair (H) against the average of the three pairs with
RRFS (A) or with the previous 12Z HRRR (K, control), on the 2023-24 retrospective days.
    V2A_TAG=2run python -m scripts.s212b_retro_check fit | score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import sys

import numpy as np

from ero import config as C, grid
from scripts import s212_seats as S

MOD, OUTM = S.D / "stagea_noretro.txt", (202307, 202401, 202402, 202405)
IY, IX, L = S.IY, S.IX, S.L


def fit():
    import lightgbm as lgb
    import pandas as pd
    from scripts.fit_v2a import PARAMS, TRAIN_END
    live = lgb.Booster(model_file=str(C.MODELS / "v2a_hrrr_lgbm_2run.txt"))
    d = pd.read_parquet(C.PROCESSED / "v2a_table_2run.parquet", filters=[("valid", "<=", TRAIN_END)])
    d = d[~(d.valid // 100).isin(OUTM)]
    z = np.load(C.PROCESSED / "labels_2024cal_masked.npz")
    li = {int(v): i for i, v in enumerate(z["dates"])}
    d = d[d.valid.isin(list(li))]
    lab = z["labels"]
    y = lab[d.valid.map(li).to_numpy(), d.iy.to_numpy(), d.ix.to_numpy()].astype(np.int8)
    m = lgb.train(dict(PARAMS, num_threads=4), lgb.Dataset(d[live.feature_name()], y), live.num_trees())
    m.save_model(str(MOD))
    print(f"refitted on {d.valid.nunique()} days, {live.num_trees()} rounds")


def score():
    import lightgbm as lgb
    import pandas as pd
    from scripts.s200_rrfs_d2 import cloud_hrrr
    from scripts.s200_score import boot, truth
    from scripts.s201_score import equal_area, sk
    bst, H12 = lgb.Booster(model_file=str(MOD)), cloud_hrrr()
    z = np.load(C.PROCESSED / "labels_2024cal_masked.npz")
    lab = {int(v): g for v, g in zip(z["dates"], z["labels"])}
    fl, W = np.load(C.PROCESSED / "s200" / "flash.npz"), truth()[2]
    z = np.load(C.PROCESSED / "pp_v5ext.npz")
    P = {int(v): np.where(g > 4, 0, g) for v, g in zip(z["dates"], z["cat"])}
    days = sorted(p.stem[-8:] for p in (C.PROCESSED / "rrfs_retro").glob("rrfs_2*.npz") if "partial" not in p.name)
    t = pd.read_parquet(C.PROCESSED / "v2a_table_2run.parquet", columns=["valid", "st4_q24_mean", "st4_q72_mean", "st4_q72_mean_max5"], filters=[("valid", "in", [int(x) for x in days])])
    AN = {int(v): {k: g[k].to_numpy() for k in t.columns[1:]} for v, g in t.groupby("valid")}
    o, V = {k: [] for k in "HAK"}, []
    keep = S.one
    S.one = lambda *a: a if len(a) == 5 else keep(*a)      # the control's run is stored as ready features
    for s in days:
        v, hr, rr = int(s), S.runs_hrrr(s), S.rrfs(s, True).get(1)
        if rr is None or {"18", "00"} - set(hr) or v not in AN or v not in H12 or v not in lab or v not in P or v not in W:
            continue
        f = lambda a, b: S.stage_a(bst, S.pair_feats(a, b), s, AN[v])[IY, IX]
        k12 = tuple(H12[v][k] for k in ("tot", "pk1", "pk1m", "pk3", "n1"))
        h = f(hr["18"], hr["00"])
        inv = lambda q: 1 / (1 + np.exp(-np.mean([S.lgt(x) for x in q], 0)))
        o["H"].append(h)
        o["A"].append(inv([h, f(hr["18"], rr), f(hr["00"], rr)]))
        o["K"].append(inv([h, f(hr["18"], k12), f(hr["00"], k12)]))
        V.append(v)
    o = {k: np.stack(x).astype(float) for k, x in o.items()}
    u = np.stack([(lab[v].astype(bool) | (fl[str(v)].astype(bool) if str(v) in fl.files else np.zeros_like(L)))[IY, IX] for v in V]).astype(float)
    w = np.stack([W[v][IY, IX] for v in V]).astype(float)
    cat, a, out = np.stack([P[v][IY, IX] for v in V]), np.array(V), []
    for n, k in (("all", a > 0), ("Jul 2023", a < 20240101), ("winter 2024", (a > 20240101) & (a < 20240401)), ("May 2024", a > 20240401)):
        vs = [int(x) for x in a[k]]
        out.append(f"{n}: {k.sum()} days; Brier skill vs UFVS with reports " + ", ".join(f"{q} {sk(x[k], u[k]):.4f}" for q, x in o.items()) + "; warnings " + ", ".join(f"{q} {sk(x[k], w[k]):.4f}" for q, x in o.items()))
        for q in "AK":
            c, pb = equal_area(o["H"][k], o[q][k], cat[k], vs, 7)
            e = boot(np.stack([((x[k] - u[k]) ** 2).sum(1) for x in (o["H"], o[q])], 1), vs, blk=7)
            out.append(f"      {'with RRFS' if q == 'A' else 'with 12Z HRRR'}: P(worse) {e:.0%}; PP v5.3 at the HRRR pair's area: MRGL+ {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f}, .40 {c[0, 2]:.3f} -> {c[1, 2]:.3f}, P(better) {pb:.0%}")
    print("\n".join(out))
    (C.OUTPUT / "s212b.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
