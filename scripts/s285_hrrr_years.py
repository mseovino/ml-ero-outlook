"""Section 285: the 12Z HRRR f25-48 step on Day 2 (207 summer, 208 winter) on earlier years.
    V2A_TAG=2run python -m scripts.s285_hrrr_years stepa 0|1|2     (three parts, side by side)
    V2A_TAG=2run python -m scripts.s285_hrrr_years score [1]     (1 = 285b: added to the Day 1 first guess, 12 hours newer than the HRRR)"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts.s200_rrfs_d2 import ES_START, TRAIN_END, load, matrix
from scripts.s200_score import IX, IY, L, S, boot, fitb, lg
from scripts.s201_score import equal_area, sk
from scripts.s283_five_years import AREAS, areas, base, lgt, truths

D = C.PROCESSED / "s285"
SUM = {str(y): (lambda v, y=y: v // 10000 == y and 6 <= v // 100 % 100 <= 9, lambda v, y=y: v // 10000 != y) for y in (2022, 2023, 2024)}
WIN = {f"{y}-{y - 1999}": (lambda v, y=y: y * 10000 + 1000 < v < (y + 1) * 10000 + 600, lambda v, y=y: not y * 10000 + 700 < v < (y + 1) * 10000 + 700) for y in (2021, 2022, 2023, 2024)}
FOLDS = {**SUM, **WIN}
E = 1e-6


def stepa(part):
    import lightgbm as lgb
    from scripts.fit_v2a import PARAMS
    D.mkdir(exist_ok=True)
    H = {v: x for v, x in load("hrrr").items() if v <= TRAIN_END}
    z = np.load(C.PROCESSED / "labels_2024cal_masked.npz")
    li = {int(v): i for i, v in enumerate(z["dates"])}
    lab, n = z["labels"], lgb.Booster(model_file=str(S / "stepa.txt")).num_trees()
    M = {v: matrix(H[v], v) for v in H}
    for name in list(FOLDS)[int(part)::3]:
        te, tr = FOLDS[name]
        a, b = [v for v in H if tr(v) and v in li], [v for v in H if te(v)]
        assert not set(a) & set(b)
        m = lgb.train(dict(PARAMS, num_threads=3), lgb.Dataset(np.concatenate([M[v] for v in a]), np.concatenate([lab[li[v]][IY, IX] for v in a]).astype(np.int8)), n)
        np.savez(D / f"a_{name}.npz", v=np.array(b), p=np.stack([m.predict(M[v], num_threads=3) for v in b]).astype(np.float32))
        print(f"{name}: {len(a)} training days, {len(b)} test days {min(b)}..{max(b)}, {n} rounds", flush=True)


def near(a):
    g = np.zeros(L.shape, np.float32)
    g[IY, IX] = a
    return ndi.maximum_filter(g, 5, mode="nearest")[IY, IX]


def table(A, B, V, lag=0):
    """Step B columns: base, Step A, its 5 x 5 maximum (log-odds)."""
    from scripts.s200_score import day
    at = lambda v: int(f"{day(v, -lag):%Y%m%d}") if lag else v
    return {v: np.column_stack([lg(B[v]), lg(A[at(v)]), lg(near(A[at(v)]))]).astype(np.float32) for v in V if at(v) in A}


def byrank(q, p):
    o = np.empty(p.size, np.float32)
    o[np.argsort(q.ravel(), kind="stable")] = np.sort(p.ravel())
    return o.reshape(p.shape)


def score(lead=2):
    from scripts.s200_score import day
    (P, U, W), B, ar, out = truths(), base(lead), areas(), []
    pos = np.full(L.shape, -1)
    pos[L] = np.arange(L.sum())
    assert (pos[IY, IX] == np.arange(L.sum())).all()
    z = np.load(S / "stepa_pred.npz")
    late = {int(k[4:]): z[k][IY, IX] for k in z.files if k.startswith("H_p_")}
    mp = np.load(C.PROCESSED / "s283" / "maps_2.npz")
    fin = {int(v): g for v, g, r in zip(mp["v"], mp["copy"], mp["real"]) if not r}
    st = lambda T, V: np.stack([T[v] for v in V])
    wk = lambda V: np.array([day(v).toordinal() // 7 for v in V])
    csi = lambda c: c[..., 0] / np.maximum(c[..., 1] + c[..., 2] - c[..., 0], 1)
    for sea, F, months, need in (("SUMMERS", SUM, (6, 7, 8, 9), 3), ("WINTERS", WIN, (10, 11, 12, 1, 2, 3, 4, 5), 3)):
        ok = lambda v: v in B and v in P and v in U and v in W
        R = [v for v in sorted(late) if v // 100 % 100 in months and v < 20261001 and ok(v)]
        T = table(late, B, R)
        R = [v for v in R if v in T]
        yl, X, mo = st(U, R), st(T, R), np.array(R) // 100
        out.append(f"=== {sea}: Step B from {len(R)} days {R[0]}..{R[-1]}")
        b0, q = st(B, R), np.zeros((len(R), L.sum()), np.float32)
        for m in np.unique(mo):
            M = fitb(X[mo != m].reshape(-1, 3), yl[mo != m].ravel())
            q[mo == m] = np.stack([M.predict_proba(x)[:, 1] for x in X[mo == m]])
        s, pb = equal_area(b0, byrank(q, b0), st(P, R), np.array(R), 7)
        ref = s[1, 1] - s[0, 1]
        out.append(f"same arm on 2025-26: PP Marginal+ {s[0, 0]:.3f} -> {s[1, 0]:.3f}, Slight+ {s[0, 1]:.3f} -> {s[1, 1]:.3f}, .40 level {s[0, 2]:.3f} -> {s[1, 2]:.3f}")
        M = fitb(X.reshape(-1, 3), yl.ravel())
        out.append(f"Step B weights (base, HRRR, HRRR nearby): {np.round(M.coef_[0], 2).tolist()}")
        V, p, q, old, fd = [], [], [], [], []
        up = []
        for name in F:
            z = np.load(D / f"a_{name}.npz")
            A = {int(v): g for v, g in zip(z["v"], z["p"])}
            K = [v for v in A if ok(v)]
            T, G = table(A, B, K), table(A, B, K, 7)
            a = st(B, K)
            n = byrank(np.stack([M.predict_proba(T[v])[:, 1] for v in K]), a)
            g = byrank(np.stack([M.predict_proba(G[v])[:, 1] if v in G else B[v] for v in K]), a)
            s, pb = equal_area(a, n, st(P, K), np.array(K), 7)
            up.append(s[1, 1] > s[0, 1])
            line = f"{name} ({len(K)} days): PP Marginal+ {s[0, 0]:.3f} -> {s[1, 0]:.3f}, Slight+ {s[0, 1]:.3f} -> {s[1, 1]:.3f}, .40 level {s[0, 2]:.3f} -> {s[1, 2]:.3f}; UFVS {sk(a, st(U, K).astype(float)):.4f} -> {sk(n, st(U, K).astype(float)):.4f}, warnings {sk(a, st(W, K).astype(float)):.4f} -> {sk(n, st(W, K).astype(float)):.4f}"
            J = [i for i, v in enumerate(K) if v in fin]
            f0 = np.stack([fin[K[i]] for i in J])
            x = np.where((f0 >= .05 - E) & (f0 < .40 - E), lgt(f0) + lgt(n[J]) - lgt(a[J]), -99)
            k = int(((f0 >= .15 - E) & (f0 < .40 - E)).sum())
            new = (f0 >= .40 - E) | (x >= np.sort(x.ravel())[-k])
            y = st(P, [K[i] for i in J]) >= 2
            c = np.stack([np.stack([(m & y).sum(1), m.sum(1), y.sum(1)], 1) for m in (f0 >= .15 - E, new)], 1).astype(float)
            r = csi(c.sum(0))
            line += f" | stand-in finished map Slight+ {r[0]:.3f} -> {r[1]:.3f}, boxes {c.sum(0)[0, 1]:.0f} -> {c.sum(0)[1, 1]:.0f}"
            out.append(line)
            V += K
            p.append(a), q.append(n), old.append(g), fd.append((r, c, [K[i] for i in J]))
        p, q, old, V = np.concatenate(p), np.concatenate(q), np.concatenate(old), np.array(V)
        cat, u, w = st(P, V), st(U, V).astype(float), st(W, V).astype(float)
        s, pb = equal_area(p, q, cat, V, 7)
        so, _ = equal_area(p, old, cat, V, 7)
        t = np.sort(q.ravel())[-int((p >= .15).sum())]
        blk = np.unique(wk(V), return_inverse=True)[1]
        N = np.stack([np.stack([(m & (cat >= 2)).sum(1), m.sum(1), (cat >= 2).sum(1)], 1) for m in (p >= .15, q >= t)], 1).astype(float)
        Z = np.stack([N[blk == j].sum(0) for j in range(blk.max() + 1)])
        Y = csi(Z[np.random.default_rng(0).integers(0, len(Z), (4000, len(Z)))].sum(1))
        ps = (Y[:, 1] > Y[:, 0]).mean()
        pu, pw = (boot(np.column_stack([((x - y) ** 2).sum(1) for x in (p, q)]), V, blk=7) for y in (u, w))
        gain, reg, worst = s[1, 1] - s[0, 1], [], 0
        for k, an in enumerate(AREAS):
            m = ar == k
            r = [csi(np.array([(x[:, m] & (cat[:, m] >= 2)).sum(), x[:, m].sum(), (cat[:, m] >= 2).sum()], float)) for x in (p >= .15, q >= t)]
            n0 = int((p[:, m] >= .15).sum())
            reg.append(f"{an} {r[0]:.3f} -> {r[1]:.3f} ({n0} -> {int((q[:, m] >= t).sum())} boxes)")
            worst = min(worst, r[1] - r[0]) if n0 >= 300 else worst
        c = sum(f[1].sum(0) for f in fd)
        r = csi(c)
        out.append(f"POOLED ({len(V)} days): PP Marginal+ {s[0, 0]:.3f} -> {s[1, 0]:.3f}, Slight+ {s[0, 1]:.3f} -> {s[1, 1]:.3f} (P(better) {ps:.1%}), .40 level {s[0, 2]:.3f} -> {s[1, 2]:.3f}; UFVS {sk(p, u):.4f} -> {sk(q, u):.4f} P(worse) {pu:.0%}, warnings {sk(p, w):.4f} -> {sk(q, w):.4f} P(worse) {pw:.0%}")
        out.append(f"   gain {gain:+.4f}, on 2025-26 {ref:+.4f}; HRRR a week old {so[1, 1] - so[0, 1]:+.4f}; stand-in finished map Slight+ {r[0]:.3f} -> {r[1]:.3f}")
        out.append("   by area, Slight+: " + "; ".join(reg))
        m = [sum(up) >= need and ps >= .99, s[1, 0] >= s[0, 0] - .002 and s[1, 2] >= s[0, 2] - .010, pu < .5 and pw < .5, ref > 0 and gain >= ref / 2, so[1, 1] - so[0, 1] < gain / 3, worst >= -.010,
             sum(f[0][1] > f[0][0] for f in fd) >= (2 if sea == "SUMMERS" else 3) and r[1] > r[0]]
        out.append(f"   marks {[bool(x) for x in m]} -> {'PASS' if all(m) else 'FAIL'}")
    print("\n".join(out))
    (C.OUTPUT / ("s285.txt" if lead == 2 else "s285b.txt")).write_text("\n".join(out) + "\n", encoding="utf-8")


def fall():
    """Section 286: Step B fitted on the midday first guesses of Oct 2025-May 2026, scored once on this fall's midday updates; Pacific Northwest box unchanged."""
    from scripts.s200_score import day
    (P, U, W), ar, out = truths(), areas(), []
    z = np.load(S / "stepa_pred.npz")
    A = {int(k[4:]): z[k][IY, IX] for k in z.files if k.startswith("H_p_")}
    z = np.load(C.PROCESSED / "early_detect_preds_u20_T1.npz")
    m = (z["day"] == 2) & np.isfinite(z["p_v20"])
    pv, vv, iy, ix = z["p_v20"][m], z["valid"][m], z["iy"][m], z["ix"][m]
    B = {}
    for v in np.unique(vv):
        if v // 100 % 100 in (10, 11, 12, 1, 2, 3, 4, 5) and v < 20260601:
            g = np.zeros(L.shape, np.float32)
            g[iy[vv == v], ix[vv == v]] = pv[vv == v]
            B[int(v)] = g[IY, IX]
    z = np.load(C.PROCESSED / "s217" / "fields.npz")
    N = {int(k[3:]): z[k].astype(np.float32) for k in z.files if k.startswith("p2_") and int(k[3:]) > 20261010}
    st = lambda T, V: np.stack([T[v] for v in V])
    R = [v for v in sorted(B) if v in A and v in U]
    X = table(A, B, R)
    M = fitb(st(X, R).reshape(-1, 3), st(U, R).ravel())
    V = [v for v in sorted(N) if v in A and v in P and v in U and v in W]
    X, a = table(A, N, V), st(N, V)
    q = np.stack([M.predict_proba(X[v])[:, 1] for v in V]).astype(np.float32)
    n, keep = a.copy(), ar != 0
    n[:, keep] = byrank(q[:, keep], a[:, keep])
    cat, u, w = st(P, V), st(U, V).astype(float), st(W, V).astype(float)
    csi = lambda c: c[..., 0] / np.maximum(c[..., 1] + c[..., 2] - c[..., 0], 1)
    c = np.stack([np.stack([np.stack([((x >= t) & (cat >= k)).sum(1), (x >= t).sum(1), (cat >= k).sum(1)], 1) for x in (a, n)], 1) for k, t in ((1, .05), (2, .15), (3, .40))], 1).astype(float)
    r = csi(c.sum(0))
    blk = np.unique([day(v).toordinal() // 7 for v in V], return_inverse=True)[1]
    Z = np.stack([c[blk == j].sum(0) for j in range(blk.max() + 1)])
    Y = csi(Z[np.random.default_rng(0).integers(0, len(Z), (4000, len(Z)))].sum(1))
    pb = (Y[..., 1] > Y[..., 0]).mean(0)
    pu, pw = (boot(np.column_stack([((x - y) ** 2).sum(1) for x in (a, n)]), V, blk=7) for y in (u, w))
    act = [i for i in range(len(V)) if c[i, 1, :, 1].sum() + c[i, 1, 0, 2] > 0]
    o = np.array([day(V[i]).toordinal() for i in act])
    G = np.split(np.array(act), np.flatnonzero(np.diff(o) > 1) + 1)
    e = [csi(c[g].sum(0))[1] for g in G]
    up, dn = sum(x[1] > x[0] + 1e-9 for x in e), sum(x[1] < x[0] - 1e-9 for x in e)
    out.append(f"Step B from {len(R)} days {R[0]}..{R[-1]}, weights {np.round(M.coef_[0], 2).tolist()}; scored on {len(V)} days {V[0]}..{V[-1]}, {blk.max() + 1} weeks")
    out.append("; ".join(f"PP {k} {r[j, 0]:.3f} -> {r[j, 1]:.3f} (P(better) {pb[j]:.0%}), boxes {c.sum(0)[j, 0, 1]:.0f} ({c.sum(0)[j, 0, 0]:.0f}) -> {c.sum(0)[j, 1, 1]:.0f} ({c.sum(0)[j, 1, 0]:.0f}) of {c.sum(0)[j, 0, 2]:.0f}" for j, k in enumerate(("Marginal+", "Slight+", ".40 level"))))
    out.append(f"UFVS with reports {sk(a, u):.4f} -> {sk(n, u):.4f} P(worse) {pu:.0%}; warnings {sk(a, w):.4f} -> {sk(n, w):.4f} P(worse) {pw:.0%}; storms better {up}, worse {dn}")
    out += [f"   {V[g[0]]}-{V[g[-1]]}: Slight+ {x[0]:.3f} -> {x[1]:.3f}, drawn {c[g].sum(0)[1, 0, 1]:.0f} -> {c[g].sum(0)[1, 1, 1]:.0f}, right {c[g].sum(0)[1, 0, 0]:.0f} -> {c[g].sum(0)[1, 1, 0]:.0f}, PP {c[g].sum(0)[1, 0, 2]:.0f}" for g, x in zip(G, e)]
    k = [r[1, 1] > r[1, 0] and pb[1] >= .9, r[0, 1] >= r[0, 0] - .002, pu < .5 and pw < .5, up >= 2 * dn and up > 0]
    out.append(f"marks {[bool(x) for x in k]} -> {'PASS' if all(k) else 'FAIL'}")
    print("\n".join(out))
    (C.OUTPUT / "s286.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    stepa(sys.argv[2]) if sys.argv[1] == "stepa" else fall() if sys.argv[1] == "fall" else score(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
