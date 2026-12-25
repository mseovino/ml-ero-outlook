"""Section 279: options for the East Day 3 Moderate rule outside the Northeast, scored on winters it was never scored on (VALIDATION.md 279, plan committed first).
    V2A_TAG=2run python -m scripts.s279_east_options copy | fields | score | rates"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from scripts import east_cool as EC, impact_overlay as IO
from scripts.s268_ceiling import L, PR, C, IX, IY, csi, day, place, sm, warm

D, E = PR / "s279", 1e-6
GEFS = ["qpf_mean24", "qpf_mean6max", "qpf_mem_std", "cape_max", "pwat_anom", "ivt_max", "soilw"]
FRESH = 20240402
put = lambda x: (lambda g: (g.__setitem__((IY, IX), x), g)[1])(np.zeros(L.shape))
lgt = lambda p: np.log(np.clip(p, .001, .95) / (1 - np.clip(p, .001, .95)))
OPT = ["L", "B", "K", "W", "U", "U5", "B5", "BR", "R2", "BR2", "M", "T", "A10", "BT", "BoT", "S"]


def copy(d=3):
    """A second copy of our Day 3 map (d: another lead, for 282) from the base prediction and GEFS fields only: fresh days by a copy trained on all later days, later days month by month."""
    import lightgbm as lgb
    import pyarrow.parquet as pq
    d, tag = int(d), "" if int(d) == 3 else f"_{d}"
    z = np.load(PR / "s273" / f"copy_{d}.npz")
    goal = {int(v): np.nan_to_num(c if o else f) for v, c, f, o in zip(z["v"], z["copy"], z["fin"], z["old"]) if v <= 20251231}
    pos = np.full(L.shape, -1)
    pos[L] = np.arange(L.sum())
    G = {}
    for f, cols in ((PR / "oof.parquet", ["prob"]), (PR / "dataset_d15m.parquet", GEFS)):
        t = pq.read_table(f, columns=["valid", "iy", "ix", *cols], filters=[("day", "==", d)])
        v, c = t["valid"].to_numpy(), pos[t["iy"].to_numpy(), t["ix"].to_numpy()]
        if "prob" in cols:
            V = np.array([x for x in np.unique(v).tolist() if x in goal or (x < FRESH and not warm(x))])
        k = np.isin(v, V) & (c >= 0)
        i = np.searchsorted(V, v[k])
        for m in cols:
            G[m] = np.full((len(V), L.sum()), np.nan, np.float32)
            G[m][i, c[k]] = t[m].to_numpy()[k]
    b, n = G.pop("prob"), len(V)
    np.savez(D / f"fields_old{tag}.npz", v=V, cape=G["cape_max"], soil=G["soilw"], rain=G["qpf_mean24"])
    soil = G.pop("soilw")
    s = lambda g, k: np.stack([sm(put(x), k)[L] for x in g]).astype(np.float32)
    reg = np.array(json.loads(IO.MODEL.read_text())["cell_region"], object).reshape(L.shape).astype(str)[L]
    p, q = place(), np.log1p(np.nan_to_num(G["qpf_mean24"]))
    X = [lgt(b), lgt(s(b, 1)), lgt(s(b, 2.5)), *G.values(), s(q, 1), s(q, 2)]
    X += [np.broadcast_to(x, (n, L.sum())) for x in (p["lat"], p["lon"], p["urb"], p["relief"], np.unique(reg, return_inverse=True)[1].astype(np.float32))]
    X.append(np.repeat(np.array([int(v) // 100 % 100 for v in V], np.float32)[:, None], L.sum(), 1))
    have = np.isfinite(b).all(1)
    old, wa, mo, use = V < FRESH, np.array([warm(int(v)) for v in V]), V // 100, np.isfinite(b) & (b > .004)
    y = np.stack([goal.get(int(v), np.zeros(L.sum())) for v in V])
    i, _ = np.where(use)
    Z, t = np.stack([x[use] for x in X], 1).astype(np.float32), lgt(y)[use]
    o, sc = np.full(len(i), -9., np.float32), np.full(b.shape, -9., np.float32)
    P = dict(objective="l2", learning_rate=.1, num_leaves=63, min_data_in_leaf=200, lambda_l2=10, feature_fraction=.7, bagging_fraction=.6, bagging_freq=1, max_bin=127, num_threads=6, verbose=-1, seed=0)
    for m in [None, *np.unique(mo[~old])]:
        tr, te = (~old if m is None else ~old & (mo != m))[i], (old if m is None else mo == m)[i]
        o[te] = lgb.train(P, lgb.Dataset(Z[tr], t[tr]), 120).predict(Z[te], num_threads=6)
    sc[use] = o
    w = np.zeros_like(b)
    for e in (True, False):
        ref, k = ~old & (wa == e), wa == e
        a, r = np.sort(sc[ref].ravel()), np.sort(y[ref].ravel())
        if k.any():
            w[k] = r[np.minimum((np.searchsorted(a, sc[k], "left") + np.searchsorted(a, sc[k], "right")) // 2, len(r) - 1)]
    np.savez_compressed(D / f"copy2{tag}.npz", v=V, copy=w.astype(np.float32), have=have)
    print("days", n, "fresh", old.sum(), "without a full base", (~have).sum(), "Moderate boxes a cool day: fresh", (w[old] >= .4 - E).sum() / old.sum(), "later", (w[~old & ~wa] >= .4 - E).sum() / (~old & ~wa).sum(), "goal", (y[~old & ~wa] >= .4 - E).sum() / (~old & ~wa).sum())


def fields():
    """The 276 fields (saved GEFS runs) for the 273 copy, our own maps and this fall; and how close the table fields of the older days are to them."""
    from concurrent.futures import ProcessPoolExecutor
    A = samples()
    V = sorted({v for s in ("copy", "ours") for v, g in A[s] if (g >= .40 - E).any()})
    with ProcessPoolExecutor(4) as ex:
        F = dict(zip(V, ex.map(_f, V, chunksize=4)))
    np.savez_compressed(D / "fields_new.npz", **{str(v): np.stack(f).astype(np.float32) for v, f in F.items() if f is not None})
    z = np.load(D / "fields_old.npz")
    k = [v for v in V if F[v] is not None and v in set(z["v"].tolist())]
    i = np.searchsorted(z["v"], k)
    for j, n in enumerate(("cape", "soil", "rain")):
        a, b = z[n][i], np.stack([F[v][j][L] for v in k])
        print(n, "table / saved run medians", np.nanmedian(a), np.nanmedian(b), "median ratio", np.nanmedian(a[b > 1e-3] / b[b > 1e-3]), "correlation", np.corrcoef(np.nan_to_num(a).ravel(), np.nan_to_num(b).ravel())[0, 1])
    print("days", len(V), "without fields", [v for v in V if F[v] is None])


def _f(v):
    from scripts.s276_two_winters import fields as f
    return f(v)


def samples(d=3):
    """{set: [(valid day, map of lead d (3) before the East rule)]}, cool months with PP."""
    from scripts.s200_score import REP
    from scripts.s201_score import day as vday
    from scripts.s206_unseen_fall import F
    from scripts.s253_ne_moderates import full_truth
    P, z = full_truth(), np.load(PR / "s273" / f"copy_{d}.npz")
    ok = lambda v: not warm(int(v)) and int(v) in P
    A = {"fresh": [], "copy": [(int(v), put(g)) for v, g, o in zip(z["v"], z["copy"], z["old"]) if o and ok(v)], "ours": [(int(v), put(np.nan_to_num(g))) for v, g, o in zip(z["v"], z["fin"], z["old"]) if not o and ok(v)]}
    c = np.load(D / ("copy2.npz" if d == 3 else f"copy2_{d}.npz"))
    A["fresh"] = [(int(v), put(g)) for v, g, h in zip(c["v"], c["copy"], c["have"]) if v < FRESH and h and ok(v)]
    A["copy2"] = [(int(v), put(g)) for v, g, h in zip(c["v"], c["copy"], c["have"]) if 20241001 <= v <= 20250531 and h and ok(v)]
    y, fa = np.load(F), {}
    for q in sorted(REP.iterdir()):
        f = q / f"day{d}_impactov.npz"
        if f.exists() and "20261001" <= q.name <= "20261221":
            with np.load(f) as x:
                fa[q.name] = np.nan_to_num(x["pre_ec"] if "pre_ec" in x.files else x["prob"])
    for m in y.files:
        if m.startswith("LIVE_impactov_") and m.endswith(f"_{d}"):
            fa.setdefault(m.split("_")[2], np.nan_to_num(y[m]))
    A["ours"] += [(int(vday(i, d - 1)), g) for i, g in sorted(fa.items()) if ok(vday(i, d - 1))]
    return A


def setup():
    from scripts.s253_ne_moderates import full_truth
    model = json.loads(IO.MODEL.read_text())
    reg = np.array(model["cell_region"], object).reshape(L.shape).astype(str)
    with np.load(EC.SOIL_Q80) as q:
        q80 = q["q80"].astype(float)
    return full_truth(), model, L & ~np.isin(reg, EC.WEST + ("NE",)), L & ~np.isin(reg, EC.WEST), float(IO.mdt_remap(np.array([.40]), IO.day_rules(model, 3)[0])[0]), q80


def logistic(X, y, l2=1.0):
    b = np.zeros(X.shape[1])
    R = l2 * np.eye(len(b))
    R[0, 0] = 0
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ b))
        b = b - np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + R, X.T @ (p - y) + R @ b)
    return b


def score():
    P, model, rest, east, edge, q80 = setup()
    A, fo, fn = samples(), np.load(D / "fields_old.npz"), np.load(D / "fields_new.npz")
    fo = {k: fo[k] for k in fo.files}
    at = {int(v): i for i, v in enumerate(fo["v"])}
    unit = 25.4 if np.nanpercentile(fo["rain"], 99.9) > 12 else 1.0
    yr = lambda v: v // 10000 - (v // 100 % 100 < 9)

    def ing(s, v):
        if s in ("copy", "ours"):
            return fn[str(v)].astype(float) if str(v) in fn.files else None
        g = [np.full(L.shape, np.nan) for _ in range(3)]
        for a, n, u in zip(g, ("cape", "soil", "rain"), (1, 1, unit)):
            a[L] = fo[n][at[v]] / u
        return np.stack(g)
    R, miss = [], {}
    for s, days in A.items():
        for v, n in days:
            c = rest & (n >= .40 - E) & (n < edge - E)
            f = ing(s, v) if (n >= .40 - E).any() else np.full((3, *L.shape), np.nan)
            if f is None:
                miss.setdefault(s, []).append((v, int(c.sum())))
                continue
            R.append(dict(s=s, v=v, n=n, c=c, f=f, y=P[v] >= 3))
    X, Y, S = [], [], []
    for r in R:                                                                              # the learned score, on the boxes in question
        cape, soil, rain = r["f"]
        k = r["c"]
        w = soil[k] >= q80[k]
        q = np.nan_to_num(np.log1p(cape[k]))
        r["x"] = np.stack([np.ones(k.sum()), lgt(r["n"][k]), q / 3, np.nan_to_num(soil[k] / q80[k], nan=1.), np.nan_to_num(rain[k]), w * q / 3], 1)
        X.append(r["x"]), Y.append(r["y"][k]), S.append(np.full(k.sum(), 0 if r["s"] == "copy2" else yr(r["v"])))
    X, Y, S = np.concatenate(X), np.concatenate(Y).astype(float), np.concatenate(S)
    W = {t: logistic(X[(S != t) & (S > 0)], Y[(S != t) & (S > 0)]) for t in {yr(r["v"]) for r in R}}
    for r in R:
        n, c, (cape, soil, rain) = r["n"], r["c"], r["f"]
        wet, u = soil >= q80, cape >= EC.CAPE_MIN
        lab = ndi.label(east & (n >= .40 - E), structure=np.ones((3, 3)))[0]
        size, core = np.bincount(lab.ravel()), np.zeros(lab.max() + 1, bool)
        core[np.unique(lab[east & (n >= edge - E)])] = True
        core[0] = False
        T, Bk = core[lab], wet & u
        S_ = np.zeros(L.shape, bool)
        S_[c] = 1 / (1 + np.exp(-r["x"] @ W[yr(r["v"])])) >= 1 / 3
        back = {"L": np.zeros(L.shape, bool), "B": Bk, "K": np.ones(L.shape, bool), "W": wet, "U": u, "U5": cape >= 500, "B5": wet & (cape >= 500), "BR": Bk & (rain >= 1.5), "R2": wet & (rain >= 2), "BR2": Bk | (wet & (rain >= 2)),
                "M": n >= (.40 + edge) / 2 - E, "T": T, "A10": size[lab] >= 10, "BT": Bk & T, "BoT": Bk | T, "S": S_}
        low = np.where(east & (n >= .40 - E) & (n < edge - E), .39, n)
        r["m"] = {o: (np.nan_to_num(EC.gate(np.where(c & back[o], n, low), cape, soil, rain, q80, r["v"], model, before=n)[0]) >= .40 - E) & rest for o in OPT}
    out = [f"line of 187 {edge:.4f}; rain unit {unit}; days " + ", ".join(f"{s} {sum(r['s'] == s for r in R)}" for s in A) + f"; left out for missing fields {miss}"]
    H = {o: np.array([[(r["m"][o] & r["y"]).sum(), r["m"][o].sum(), (r["y"] & rest).sum()] for r in R], float) for o in OPT}
    st, wk = np.array([r["s"] for r in R]), np.array([day(r["v"]).toordinal() // 7 for r in R])
    val = lambda h, w=.5: h[..., 0] - w * (h[..., 1] - h[..., 0])
    thr = lambda h: h[..., 0] / (h[..., 1] + h[..., 2] - h[..., 0])
    allw = st != "copy2"
    for name, k in (("FRESH 2021-01..2024-04-01", st == "fresh"), ("273 copy 2024-04..2025-05", st == "copy"), ("our own maps 2025-10..2026-12", st == "ours"), ("ALL WINTERS", allw), ("second copy on 2024-10..2025-05", st == "copy2")):
        i = np.unique(wk[k], return_inverse=True)[1]
        J = np.random.default_rng(0).integers(0, i.max() + 1, (4000, i.max() + 1))
        Q = {o: np.stack([np.bincount(i, H[o][k][:, j]) for j in range(3)], 1) for o in OPT}
        bs = {o: q[J].sum(1) for o, q in Q.items()}
        out.append(f"{name}: {k.sum()} days, PP Moderate boxes {H['L'][k][:, 2].sum():.0f}")
        for o in OPT:
            h, l = H[o][k].sum(0), H["L"][k].sum(0)
            d = h - l
            out.append(f"   {o:4s} boxes {h[1]:5.0f} right {h[0]:4.0f} ({h[0] / max(h[1], 1):.0%}) | back {d[1]:5.0f} right {d[0]:4.0f} ({d[0] / max(d[1], 1):.0%}) | score {val(h):7.1f} (weight 1/4 {val(h, .25):7.1f}, 1 {val(h, 1):7.1f}) | threat {thr(h):.3f} | score above live {np.mean(val(bs[o]) > val(bs['L'])):.0%}, above B {np.mean(val(bs[o]) > val(bs['B'])):.0%}")
    y4 = [f"{t}: " + ", ".join(f"{o} {H[o][k][:, 1].sum():.0f} ({H[o][k][:, 0].sum():.0f})" for o in ("K", "B", "T", "BT", "BoT", "R2", "S", "L")) + f", PP {H['L'][k][:, 2].sum():.0f}" for t in sorted({yr(r["v"]) for r in R}) for k in [allw & np.array([yr(r["v"]) == t for r in R])]]
    out += ["by season, boxes (right):"] + ["   " + x for x in y4]
    s = {o: {n: val(H[o][k].sum(0)) for n, k in (("fresh", st == "fresh"), ("all", allw), ("ours", st == "ours"))} for o in OPT}
    c2 = {n: H[n][st == "copy2"].sum(0) for n in ("K", "B", "L")}
    share = (c2["B"] - c2["L"])[0] / max((c2["B"] - c2["L"])[1], 1)
    out.append(f"second copy usable: order no rule (gate) {thr(c2['K']):.3f} > B {thr(c2['B']):.3f} > live {thr(c2['L']):.3f} {thr(c2['K']) > thr(c2['B']) > thr(c2['L'])}; B's boxes right {share:.0%} (43% +- 15) {abs(share - .43) <= .15}")
    i = np.unique(wk[allw], return_inverse=True)[1]
    J = np.random.default_rng(0).integers(0, i.max() + 1, (4000, i.max() + 1))
    b = {o: val(np.stack([np.bincount(i, H[o][allw][:, j]) for j in range(3)], 1)[J].sum(1)) for o in OPT}
    win = [o for o in OPT if o not in "LB" and s[o]["fresh"] > s["B"]["fresh"] and s[o]["all"] > s["B"]["all"] and s[o]["ours"] >= s["B"]["ours"] and np.mean(b[o] > b["B"]) >= .8]
    out.append(f"options that replace B: {win or 'none'}")
    print("\n".join(out))
    (C.OUTPUT / "s279.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    np.savez_compressed(D / "score.npz", v=[r["v"] for r in R], s=st, **{o: np.stack([r["m"][o][L] for r in R]) for o in OPT}, y=np.stack([r["y"][L] for r in R]))


def rates():
    """Support only: PP Moderate+ by ingredient class in the GEFS reforecast control, Day 3, 2007-2019, not Northeast, boxes with 1.5 in or more."""
    P, model, rest, *_ = setup()
    F = {}
    for f in sorted((PR / "s189_refcst").glob("*.npz")):
        with np.load(f) as z:
            for k in z.files:
                d, n = k.split("_")
                F.setdefault(int(d), {})[n] = z[k]
    V = sorted(d for d, x in F.items() if {"soil", "apcp", "cape"} <= set(x) and d in P)
    q80 = np.nanpercentile(np.stack([x["soil"] for x in F.values() if "soil" in x]), 80, axis=0)
    rows = []
    for v in V:
        x = F[v]
        k = rest & (x["apcp"] / 25.4 >= 1.5) & np.isfinite(x["soil"]) & np.isfinite(q80)
        rows.append(np.stack([x["soil"][k] >= q80[k], x["cape"][k], x["apcp"][k] / 25.4, P[v][k] >= 3, P[v][k] >= 2, np.full(k.sum(), v)], 1))
    a = np.concatenate(rows)
    w, c, r, y, y2, d = a.T
    w, y = w > 0, y > 0
    out = []
    for n, k in (("all", w | ~w), ("wet and CAPE 150+ (B)", w & (c >= 150)), ("wet, CAPE under 150", w & (c < 150)), ("not wet, CAPE 150+", ~w & (c >= 150)), ("not wet, CAPE under 150", ~w & (c < 150)), ("wet and CAPE 500+", w & (c >= 500)),
                 ("CAPE 500+, not wet", ~w & (c >= 500)), ("wet and CAPE 150+ and 2 in+", w & (c >= 150) & (r >= 2)), ("wet and 2 in+", w & (r >= 2)), ("wet and 2 in+, CAPE under 150", w & (r >= 2) & (c < 150)), ("not wet, 2 in+", ~w & (r >= 2))):
        out.append(f"{n}: {k.sum()} boxes, {len(np.unique(d[k]))} days, PP Moderate+ {y[k].mean():.1%}, Slight+ {y2[k].mean():.0%}, share of all Moderate boxes {y[k].sum() / y.sum():.0%}")
    print("\n".join(out))
    (C.OUTPUT / "s279_rates.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    D.mkdir(exist_ok=True)
    globals()[sys.argv[1]](*sys.argv[2:])
