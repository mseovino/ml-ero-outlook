"""Section 215: REFS exceedance probabilities as a re-ranking of the raw first guess (Days 1-2) and wider RRFS use on Day 3 (VALIDATION.md 215, pre-registered).
    V2A_TAG=2run python -m scripts.s215_prob feats | score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import s212_seats as S

IY, IX, L, COOL = S.IY, S.IX, S.L, 20261014
D = C.PROCESSED / "s215"
D.mkdir(exist_ok=True)
SM, SH = (1, 3, 5, 7), np.arange(0, 1.01, .1)
part = lambda v: f"{v // 100}{'c' if v >= COOL else 'w'}"


def feats():
    out, miss = {}, []
    for s in S.DAYS:
        f = C.PROCESSED / "refs" / f"refs_{s}00.npz"
        f = f if f.exists() else C.PROCESSED / "refs_s215" / f.name
        if not f.exists():
            miss.append(s)
            continue
        with np.load(f, allow_pickle=True) as z:
            K = set(z.files)
            for d, (a, b) in {1: (12, 36), 2: (36, 60)}.items():
                g = lambda n, h, t: [z[k] for x in range(a, b - h + 1, 3) if (k := f"ffri|{n}|{x}-{x + h}|{t}|max") in K]
                q = {"F": g("ppffg", 3, 3000) + g("ppffg", 6, 6000), "R": g("tp", 6, 5000)}
                if len(q["F"]) < 12 or len(q["R"]) < 6:
                    miss.append(f"{s} Day {d}: {len(q['F'])}/{len(q['R'])}")
                    continue
                for n, x in q.items():                       # percent; missing FFG is negative
                    out[f"{n}{d}_{S.vday(s, d)}"] = (np.clip(np.nan_to_num(np.nanmax(np.stack(x), 0)), 0, 100) / 100)[IY, IX].astype(np.float32)
    np.savez_compressed(D / "refs.npz", **out)
    print(f"{len(out)} fields; missing: {miss}")
    for n in "FR":
        for d in (1, 2):
            x = np.concatenate([a for k, a in out.items() if k.startswith(f"{n}{d}_")])
            print(n, d, f"mean {x.mean():.4f}, 99th {np.quantile(x, .99):.2f}, max {x.max():.2f}")


def day3():
    """D1 change in logit, and N, for Day 3."""
    from scripts.s201_score import base
    with np.load(C.PROCESSED / "st4_cell_daily.npz") as z:
        di, q4 = {int(v): i for i, v in enumerate(z["dates"])}, z["q"]
    ur = np.load(C.PROCESSED / "urban_frac.npz")
    un = [k for k in ur.files if ur[k].shape == L.shape][0]
    B, E, R = base(3), {d: {} for d in (2, 3)}, {}
    for s in S.DAYS:
        a, r = S.aifs(s), S.source("B", s)
        R[s] = a, r
        for d in (2, 3):
            i = di.get(S.vday(s, d))
            if a is None or d not in r or i is None:
                continue
            x = q4[i].reshape(L.shape)[IY, IX]
            ok = np.isfinite(x)
            o, A = S.l1(x)[ok].astype(float), a[d].sum(0)
            E[d][S.vday(s, d)] = np.array([[((S.l1((1 - w) * A + w * T)[IY, IX][ok] - o) ** 2).sum() for w in SH] for T in (S.smooth(r[d], n).sum(0) for n in SM)])
    out, used = {}, {}
    for s in S.DAYS:
        (a, r), v = R[s], S.vday(s, 3)
        fp, qp = (C.PROCESSED / n / f"ffg_{s}.npz" for n in ("ffg", "ffg_q05"))
        if a is None or 3 not in r or 2 not in r or v not in B or not fp.exists() or not qp.exists():
            continue
        mix = {}
        for d in (2, 3):
            t = sum(e for u, e in E[d].items() if part(u)[-1] == part(v)[-1] and part(u) != part(v))
            i, j = np.unravel_index(t.argmin(), t.shape)
            used.setdefault(f"Day {d} rain, {part(v)}", (SM[i], round(float(SH[j]), 1)))
            mix[d] = (1 - SH[j]) * a[d] + SH[j] * S.smooth(r[d], SM[i])
        f, q = dict(np.load(fp)), dict(np.load(qp))
        o, x = (S.ai_cols(3, t[3], t[2], f, q, ur[un]) for t in (a, mix))
        w = dict(zip(S.FE, S.MODEL["days"]["3"]["coef"]))
        out[f"dz_{v}"] = sum(w[k] * (x[k] - o[k]) for k in x)[IY, IX].astype(np.float32)
        out[f"N_{v}"] = ndi.uniform_filter(np.minimum(np.nan_to_num(r[3].max(0) / np.where(f["ffg6"] > 0, f["ffg6"], np.nan)), 1), 5, mode="nearest")[IY, IX].astype(np.float32)
    np.savez_compressed(D / "day3.npz", **out)
    print("Day 3 smoothing and share by left-out month:", used)


def adjust(z0, X, y, V, season, fix=None):
    """Offset logistic regression on centred signals; means by first-guess level and season, everything from the other months."""
    from scipy.optimize import minimize
    P = np.array([part(int(v)) for v in V])
    ed, out, B = S.lgt(np.array([.005, .01, .02, .05, .10, .15, .25, .40])), z0.copy(), {}
    lev = np.searchsorted(ed, z0)
    for m in np.unique(P):
        def center(k, own):
            c = np.zeros((*z0[k].shape, X.shape[-1]))
            for h in "wc":
                t, r = (P != m) & (np.char.endswith(P, h)), np.char.endswith(P[k], h)
                for b in range(len(ed) + 1):
                    q = lev[t] == b
                    mu = X[t][q].mean(0) if q.sum() > 30 else 0
                    w = (lev[k] == b) & r[:, None]
                    c[w] = X[k][w] - mu
            return c
        tr = (P != m) & (np.char.endswith(P, m[-1]) if season else True)
        c, o, t = center(tr, 0).reshape(-1, X.shape[-1]), z0[tr].ravel(), y[tr].ravel()

        def nll(b):
            e = o + c @ b
            p = 1 / (1 + np.exp(-e))
            return np.logaddexp(0, e).sum() - (t * e).sum() + .5 * (b ** 2).sum(), c.T @ (p - t) + b
        b = np.array(fix, float) if fix is not None else minimize(nll, np.zeros(X.shape[-1]), jac=True, method="BFGS").x
        out[P == m] = z0[P == m] + center(P == m, 1) @ b
        B[str(m)] = [round(float(x), 2) for x in b]
    return out, B


def score():
    from scripts.s200_score import boot, truth
    from scripts.s201_score import base, equal_area, sk
    _, UR, W = truth()
    ca, rf, d3 = np.load(C.PROCESSED / "s213" / "cand.npz"), np.load(D / "refs.npz"), np.load(D / "day3.npz")
    P, out = S.pp(sorted({int(k.split("_")[1]) for k in ca.files} | {int(k.split("_")[1]) for k in d3.files})), []
    ok = lambda v: v in P and v in UR and v in W and v <= 20261219
    for d in (1, 2, 3):
        if d < 3:
            V = [v for v in sorted(int(k.split("_")[1]) for k in ca.files if k.startswith("CAND") and k.endswith(f"_{d}")) if ok(v) and f"F{d}_{v}" in rf.files]
            p = np.stack([ca[f"CAND_{v}_{d}"][IY, IX] for v in V]).astype(float)
            live = np.stack([ca[f"LIVE_{v}_{d}"][IY, IX] for v in V]).astype(float)
            F, R = (np.stack([rf[f"{n}{d}_{v}"] for v in V]).astype(float) for n in "FR")
            todo = {"P1": ([F], False), "P2": ([R], False), "P3": ([F, R], False), "P4": ([F, R], True)}
        else:
            B3 = base(3)
            V = [v for v in sorted(int(k.split("_")[1]) for k in d3.files if k.startswith("N_")) if ok(v)]
            p = live = np.stack([B3[v] for v in V]).astype(float)
            N, dz = (np.stack([d3[f"{n}_{v}"] for v in V]).astype(float) for n in ("N", "dz"))
            todo = {"D1": (None, dz), "D2": ([N], False), "D3": ([N], dz)}
        y, w, cat = np.stack([UR[v][IY, IX] for v in V]).astype(float), np.stack([W[v][IY, IX] for v in V]).astype(float), np.stack([P[v][IY, IX] for v in V])
        cool, srt = np.array(V) >= COOL, np.sort(p.ravel())
        for n, (sig, opt) in todo.items():
            z, b = S.lgt(p) + (opt if d == 3 and n != "D2" else 0), None
            if sig is not None:
                z, b = adjust(z, np.stack(sig, -1), y, V, opt if d < 3 else False)
            z = z + 1e-6 * p
            q = np.empty_like(srt)
            q[np.argsort(z.ravel(), kind="stable")] = srt        # same distribution as the start
            q = q.reshape(p.shape)
            c, pb = equal_area(p, z, cat, V, 7)
            A = [equal_area(p[k], z[k], cat[k], [v for v, t in zip(V, k) if t], 7) for k in (~cool, cool)]
            l0 = [equal_area(live[k], live[k], cat[k], [v for v, t in zip(V, k) if t], 7)[0][0] for k in (cool >= 0, ~cool, cool)]
            pw, pu = (boot(np.stack([((a - t) ** 2).sum(1) for a in (p, q)], 1), V, blk=7) for t in (w, y))
            # cool Slight+ alone
            cs = slight_p(p[cool], z[cool], cat[cool], [v for v, t in zip(V, cool) if t])
            r = {"a": c[1, :2].mean() > c[0, :2].mean() and pb >= (.975 if d < 3 else .967), "b": c[1, 1] >= c[0, 1], "c": all(x[0][1, 1] >= x[0][0, 1] - .003 for x in A), "d": pw < .5}
            out += [f"{n} Day {d}: {len(V)} days ({(~cool).sum()} warm, {cool.sum()} cool): MRGL+ {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f} (live {l0[0][1]:.3f}), .40 {c[0, 2]:.3f} -> {c[1, 2]:.3f} (live {l0[0][2]:.3f}); P(better) {pb:.1%}",
                    "      " + "; ".join(f"{h} MRGL+ {x[0][0, 0]:.3f} -> {x[0][1, 0]:.3f}, SLGT+ {x[0][0, 1]:.3f} -> {x[0][1, 1]:.3f} (live {l[1]:.3f}), .40 {x[0][0, 2]:.3f} -> {x[0][1, 2]:.3f}" for h, x, l in zip(("warm", "cool"), A, l0[1:])) + f"; cool SLGT+ P(better) {cs:.0%}",
                    f"      skill vs warnings {sk(p, w):.4f} -> {sk(q, w):.4f}, P(worse) {pw:.0%}; vs UFVS with reports {sk(p, y):.4f} -> {sk(q, y):.4f}, P(worse) {pu:.0%}; slopes {b}",
                    f"      rules { {k: bool(x) for k, x in r.items()} } -> {'PASS' if all(r.values()) else 'FAIL'}"]
    print("\n".join(out))
    (C.OUTPUT / "s215.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def slight_p(p, z, cat, V):
    k = int((p >= .15).sum())
    s = np.sort(z.ravel())[::-1][k - 1]
    b = np.unique([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v in V], return_inverse=True)[1]
    A = np.stack([np.stack([(x & (cat >= 2)).sum(1), x.sum(1), (cat >= 2).sum(1)], 1) for x in (p >= .15, z >= s)], 1).astype(float)
    A = np.stack([A[b == i].sum(0) for i in range(b.max() + 1)])
    r = A[np.random.default_rng(0).integers(0, len(A), (4000, len(A)))].sum(1)
    r = r[..., 0] / (r[..., 1] + r[..., 2] - r[..., 0])
    return float((r[:, 1] > r[:, 0]).mean())


def final_sets():
    """Section 216: candidate maps for s213_final.py -> data/processed/s216x (P1 on Days 1-2) and s216y (P2 on Day 2)."""
    from scripts.s200_score import truth
    UR, ca, rf = truth()[1], np.load(C.PROCESSED / "s213" / "cand.npz"), np.load(D / "refs.npz")
    for name, sig in (("s216x", {1: "F", 2: "F"}), ("s216y", {2: "R"})):
        out = {k: ca[k] for k in ca.files if k[:4] == "LIVE" or int(k[-1]) not in sig}
        for d, n in sig.items():
            A = sorted(int(k.split("_")[1]) for k in ca.files if k.startswith("CAND") and k.endswith(f"_{d}"))
            V = [v for v in A if v in UR and f"{n}{d}_{v}" in rf.files]
            p = np.stack([ca[f"CAND_{v}_{d}"][IY, IX] for v in V]).astype(float)
            z, b = adjust(S.lgt(p), np.stack([rf[f"{n}{d}_{v}"] for v in V]).astype(float)[..., None], np.stack([UR[v][IY, IX] for v in V]).astype(float), V, False)
            q = np.empty(p.size)
            q[np.argsort((z + 1e-6 * p).ravel(), kind="stable")] = np.sort(p.ravel())
            for v, x in zip(V, q.reshape(p.shape)):
                g = np.zeros(L.shape, np.float32)
                g[IY, IX] = x
                out[f"CAND_{v}_{d}"] = g
            out.update({f"CAND_{v}_{d}": ca[f"CAND_{v}_{d}"] for v in A if v not in V})      # no REFS: the 212 winner
            print(name, "Day", d, len(V), "of", len(A), "days", b)
        o = C.PROCESSED / name
        o.mkdir(exist_ok=True)
        np.savez_compressed(o / "cand.npz", **out)
        np.savez_compressed(o / "cand_fall.npz", **{k: x for k, x in out.items() if k[:4] == "CAND" and k.split("_")[1] >= "20261110"})


if __name__ == "__main__":
    globals()[sys.argv[1]]()
