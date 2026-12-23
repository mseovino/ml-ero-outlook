"""Section 217: 12Z RRFS and REFS in the ~17Z Days 2-3 update (VALIDATION.md 217, pre-registered).
    V2A_TAG=2run python -m scripts.s217_midday cloud | build | score"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import json
import sys

import numpy as np

from ero import config as C
from scripts import s212_seats as S
from scripts.s215_prob import COOL, SH, SM, adjust, part, slight_p

IY, IX, L = S.IY, S.IX, S.L
D = C.PROCESSED / "s217"
D.mkdir(exist_ok=True)
M = json.loads((C.MODELS / "stack_u20t1.json").read_text())


def cloud():
    """The archived midday updates and their AIFS totals from the status-diag branch."""
    import base64
    import subprocess
    t = subprocess.run(["git", "show", "origin/status-diag:diag.txt"], capture_output=True, text=True, encoding="utf-8").stdout
    (D / "cloud.npz").write_bytes(base64.b64decode(t.split("NPZ_BEGIN\n")[1].split("\nNPZ_END")[0]))
    z = np.load(D / "cloud.npz")
    r = sorted({k.split("_")[1] for k in z.files if k.startswith("raw")})
    print(len(r), "updates", r[0], r[-1], "| AIFS totals for", len({k.split("_")[-2] for k in z.files if k.startswith("aifs")}), "runs")


def build():
    z = np.load(C.PROCESSED / "early_detect_preds_u20_T1.npz")
    cl = np.load(D / "cloud.npz")
    with np.load(C.PROCESSED / "st4_cell_daily.npz") as q:
        di, q4 = {int(v): i for i, v in enumerate(q["dates"])}, q["q"]
    ur = np.load(C.PROCESSED / "urban_frac.npz")
    un = [k for k in ur.files if ur[k].shape == L.shape][0]
    base = {}
    for d in (2, 3):
        m = (z["day"] == d) & np.isfinite(z["p_v20"]) & (z["valid"] >= 20260814)
        vv, a, y, x = z["valid"][m], z["p_v20"][m], z["iy"][m], z["ix"][m]
        for v in np.unique(vv):
            g = np.zeros(L.shape, np.float32)
            g[y[vv == v], x[vv == v]] = a[vv == v]
            base[d, int(v)] = g[IY, IX]
    for k in cl.files:
        if k.startswith("raw"):
            _, s, d = k.split("_")
            base.setdefault((int(d), S.vday(s, int(d))), cl[k][IY, IX])
    A, R, E = {}, {}, {2: {}, 3: {}}
    for s in S.DAYS:
        f, r = C.PROCESSED / "update20" / f"{s}.npz", C.PROCESSED / "rrfs_12z" / f"rrfs_{s}.npz"
        if f.exists():
            with np.load(f) as q:
                A[s] = {d: (q[f"{d}_aifs_tot_t1"], q[f"{d}_aifs_pk6_t1"]) for d in (2, 3)}
        elif f"aifs_tot_t1_{s}_3" in cl.files:
            A[s] = {d: (cl[f"aifs_tot_t1_{s}_{d}"], cl[f"aifs_pk6_t1_{s}_{d}"]) for d in (2, 3)}
        if r.exists():
            with np.load(r) as q:
                R[s] = {d: S.six(np.nan_to_num(q[f"d{d}_mean"].astype(np.float32))) for d in (2, 3) if (~np.isfinite(q[f"d{d}_mean"]).any((1, 2))).sum() <= 2}
        for d in (2, 3):
            i = di.get(S.vday(s, d))
            if s not in A or d not in R.get(s, {}) or i is None:
                continue
            x = q4[i].reshape(L.shape)[IY, IX]
            ok = np.isfinite(x)
            if ok.mean() > .5:
                o = S.l1(x)[ok].astype(float)
                E[d][S.vday(s, d)] = np.array([[((S.l1((1 - w) * A[s][d][0] + w * T)[IY, IX][ok] - o) ** 2).sum() for w in SH] for T in (S.smooth(R[s][d], n).sum(0) for n in SM)])
    out, used, why = {}, {}, {}
    for (d, v), p in sorted(base.items()):
        s = next((s for s in S.DAYS if S.vday(s, d) == v), None)
        if s is None or s not in A or d not in R.get(s, {}) or 2 not in R[s]:
            why[f"{d}_{v}"] = "no AIFS or RRFS"
            continue
        mix = {}
        for k in {2, d}:
            t = sum(e for u, e in E[k].items() if part(u)[-1] == part(v)[-1] and part(u) != part(v))
            i, j = np.unravel_index(t.argmin(), t.shape)
            used.setdefault(f"Day {k} rain, {part(v)}", (SM[i], round(float(SH[j]), 1)))
            x = S.smooth(R[s][k], SM[i])
            mix[k] = tuple((1 - SH[j]) * a + SH[j] * b for a, b in zip(A[s][k], (x.sum(0), x.max(0))))
        with np.load(C.PROCESSED / "ffg" / f"ffg_{s}.npz") as f, np.load(C.PROCESSED / "ffg_q05" / f"ffg_{s}.npz") as q:
            g, h = f["ffg6"], np.where(q["ffg6_q05"] > 0, q["ffg6_q05"], np.nan)

        def cols(t):
            r = S.clip5(t[d][1] / g)
            o = {"l_aifs_tot": S.l1(t[d][0]), "l_aifs_pk6": S.l1(t[d][1]), "r_aifs_pk6": r, "f_r_aifs_pk6_q05": S.clip5(t[d][1] / h), "u_x_r_aifs_pk6": ur[un] * r}
            return {**o, "a_aifs_prev": S.l1(t[2][0])} if d == 3 else o      # Day 2's previous-day rain stays as it is
        w, a, b = dict(zip(M["feats"], M["days"][str(d)]["coef"])), cols(A[s]), cols(mix)
        with np.errstate(all="ignore"):
            out[f"dz{d}_{v}"] = np.nan_to_num(sum(w[k] * (b[k] - a[k]) for k in b)[IY, IX]).astype(np.float32)
        f = C.PROCESSED / "refs" / f"refs_{s}12.npz"
        f = f if f.exists() else C.PROCESSED / "refs_s215" / f.name
        lo, hi = {2: (24, 48), 3: (48, 60)}[d]
        if f.exists():
            with np.load(f, allow_pickle=True) as q:
                K = set(q.files)
                x = [q[k] for n in (3, 6) for t in range(lo, hi - n + 1, 3) if (k := f"ffri|ppffg|{t}-{t + n}|{n * 1000}|max") in K]
            if len(x) >= (12 if d == 2 else 5):
                out[f"F{d}_{v}"] = (np.clip(np.nan_to_num(np.nanmax(np.stack(x), 0)), 0, 100) / 100)[IY, IX].astype(np.float32)
        out[f"p{d}_{v}"] = p
    np.savez_compressed(D / "fields.npz", **out)
    print({d: sum(k.startswith(f"p{d}_") for k in out) for d in (2, 3)}, "days; with REFS", {d: sum(k.startswith(f"F{d}_") for k in out) for d in (2, 3)}, "| smoothing, share", used, "| skipped", len(why))


def score():
    from scripts.s200_score import boot, truth
    from scripts.s201_score import equal_area, sk
    z, (_, UR, W) = np.load(D / "fields.npz"), truth()
    P, out = S.pp(sorted({int(k.split("_")[1]) for k in z.files})), []
    for d in (3, 2):
        V = [v for v in sorted(int(k.split("_")[1]) for k in z.files if k.startswith(f"p{d}_")) if v in P and v in UR and v in W and v <= 20261219 and f"F{d}_{v}" in z.files]
        p, F, dz = (np.stack([z[f"{n}{d}_{v}"] for v in V]).astype(float) for n in ("p", "F", "dz"))
        y, w, cat = np.stack([UR[v][IY, IX] for v in V]).astype(float), np.stack([W[v][IY, IX] for v in V]).astype(float), np.stack([P[v][IY, IX] for v in V])
        cool, srt = np.array(V) >= COOL, np.sort(p.ravel())
        for n in ("M1", "M2", "M3"):
            e = S.lgt(p) + (dz if n != "M2" else 0)
            if n != "M1":
                e = adjust(e, F[..., None], y, V, False, [2.3])[0]
            e = e + 1e-6 * p
            q = np.empty_like(srt)
            q[np.argsort(e.ravel(), kind="stable")] = srt
            q = q.reshape(p.shape)
            c, pb = equal_area(p, e, cat, V, 7)
            A = [(equal_area(p[k], e[k], cat[k], [v for v, t in zip(V, k) if t], 7)[0], slight_p(p[k], e[k], cat[k], [v for v, t in zip(V, k) if t])) for k in (~cool, cool)]
            pw, pu = (boot(np.stack([((a - t) ** 2).sum(1) for a in (p, q)], 1), V, blk=7) for t in (w, y))
            r = {"a": c[1, :2].mean() > c[0, :2].mean() and pb >= .967, "b": c[1, 1] >= c[0, 1], "c": all(x[1, 1] >= x[0, 1] - .003 for x, _ in A), "d": pw < .5}
            out += [f"{n} Day {d} midday: {len(V)} days ({(~cool).sum()} warm, {cool.sum()} cool): MRGL+ {c[0, 0]:.3f} -> {c[1, 0]:.3f}, SLGT+ {c[0, 1]:.3f} -> {c[1, 1]:.3f}, .40 {c[0, 2]:.3f} -> {c[1, 2]:.3f}; P(better) {pb:.1%}",
                    "      " + "; ".join(f"{h} MRGL+ {x[0, 0]:.3f} -> {x[1, 0]:.3f}, SLGT+ {x[0, 1]:.3f} -> {x[1, 1]:.3f} (P(better) {s:.0%}), .40 {x[0, 2]:.3f} -> {x[1, 2]:.3f}" for h, (x, s) in zip(("warm", "cool"), A)),
                    f"      skill vs warnings {sk(p, w):.4f} -> {sk(q, w):.4f}, P(worse) {pw:.0%}; vs UFVS with reports {sk(p, y):.4f} -> {sk(q, y):.4f}, P(worse) {pu:.0%}; rules { {k: bool(x) for k, x in r.items()} } -> {'PASS' if all(r.values()) else 'FAIL'}"]
    print("\n".join(out))
    (C.OUTPUT / "s217.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
