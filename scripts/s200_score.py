"""Section 200 scoring (VALIDATION.md 200, pre-registered rules); run through scripts/s200_rrfs_d2.py stepb | final."""
import base64
import datetime as dt
import io
import subprocess

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s200_rrfs_d2 import B_END, S, TEST, L, day, lines, log

IY, IX = np.nonzero(L)
lg = lambda p: np.log(np.clip(p, 1e-3, .999) / (1 - np.clip(p, 1e-3, .999)))
vd = lambda s, k: int(f"{day(s, k):%Y%m%d}")
REP = C.PROCESSED / "s198" / "replay" / "LIVE"


def cloud():
    """Nov-Dec inits rebuilt in the cloud with the live models (diag branches status-diag-g*), cached in cloud.npz."""
    p = S / "cloud.npz"
    if not p.exists():
        o = {}
        for i in range(13):
            t = subprocess.run(["git", "show", f"origin/status-diag-g{i:02d}:diag.txt"], capture_output=True, text=True).stdout
            with np.load(io.BytesIO(base64.b64decode(t.split("NPZ_BEGIN")[1].split("NPZ_END")[0].strip()))) as z:
                o.update({k: z[k] for k in z.files})
        np.savez_compressed(p, **o)
    return np.load(p)


def season_days():
    """{valid: (raw live Day 2 probability, {ffg1, ffg3})} for inits 10/14 on."""
    z, o = cloud(), {}
    for q in sorted(REP.iterdir()):
        if q.name >= "20261014" and (q / "day2_v20.npz").exists():
            with np.load(C.PROCESSED / "v20_inputs_live_2run" / f"{q.name}.npz") as f:
                o[vd(q.name, 1)] = np.load(q / "day2_v20.npz")["prob"], {k: f[f"2_{k}"] for k in ("ffg1", "ffg3") if f"2_{k}" in f.files}
    for k in z.files:
        if k.startswith("v20_") and k.endswith("_2"):
            s = k[4:12]
            o[vd(s, 1)] = z[k], {n: z[f"in_{s}_2_{n}"] for n in ("ffg1", "ffg3") if f"in_{s}_2_{n}" in z.files}
    return o


def cols(p, f, a, pk1, pk3):
    """Step B columns on land cells; missing FFG counts as ratio 0, as in the live stack."""
    n5 = ndi.maximum_filter(a, 5, mode="nearest")
    with np.errstate(all="ignore"):
        r = [np.clip(np.nan_to_num(x / f[k], nan=0, posinf=0), 0, 5) if k in f else np.zeros_like(a) for x, k in ((pk1, "ffg1"), (pk3, "ffg3"))]
    return np.column_stack([x[IY, IX] for x in (lg(p), lg(a), lg(n5), *r)]).astype(np.float32)


def fitb(X, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=500).fit(X, y)


def boot(E, v, n=2000, blk=3):
    """E: days x 2 squared-error sums (old, new) -> P(new worse), block bootstrap."""
    b = np.unique(np.array([day(x).toordinal() for x in v]) // blk, return_inverse=True)[1]
    B = np.stack([E[b == k].sum(0) for k in range(b.max() + 1)])
    s = B[np.random.default_rng(0).integers(0, len(B), (n, len(B)))].sum(1)
    return float((s[:, 1] >= s[:, 0]).mean())


def truth():
    fl = {int(k): g for k, g in np.load(S / "flash.npz").items()}
    u = {}
    q = np.load(C.PROCESSED / "ufvs_v2_masked.npz")
    u.update(zip(q["dates"].tolist(), q["obs"].astype(bool)))
    for f in [*sorted((C.PROCESSED / "s198" / "season").glob("ufvs_2026*.npz")), *sorted((S / "season").glob("ufvs_2026*.npz"))]:
        with np.load(f) as z:
            u.update({int(k): z[k].astype(bool) for k in z.files})
    w = {}
    for p in (C.PROCESSED / "ffw_truth.npz", S / "ffw.npz"):
        z = np.load(p)
        w.update(zip(z["dates"].tolist(), z["obs"].astype(bool)))
    return u, {v: g | fl.get(v, np.zeros_like(L)) for v, g in u.items()}, w


def stepb():
    A = np.load(S / "stepa_pred.npz")
    U, UR, W = truth()
    r = np.load(C.PROCESSED / "s198" / "rows2.npz")
    from scripts.early_detect import CACHE
    c = np.load(CACHE)
    iy, ix = c["iy"][r["k"]], c["ix"][r["k"]]
    oof = np.load(C.PROCESSED / "s198" / "oof2_a0_s0.npy")
    raw, ffg = {}, {}
    for v, i in __import__("pandas").DataFrame({"v": r["valid"]}).groupby("v").indices.items():
        g = np.zeros(L.shape, np.float32)
        g[iy[i], ix[i]] = np.nan_to_num(oof[i])
        q = C.PROCESSED / "v20_inputs_2run" / f"{vd(v, -1)}.npz"
        if q.exists():
            with np.load(q) as f:
                raw[int(v)], ffg[int(v)] = g, {k: f[f"2_{k}"] for k in ("ffg1", "ffg3")}
    # rule (a): HRRR stand-in, leave one month out
    fv = [v for v in sorted(raw) if v <= B_END and f"H_p_{v}" in A.files and v in U]
    X = np.stack([cols(raw[v], ffg[v], *(A[f"H_{k}_{v}"] for k in ("p", "pk1", "pk3"))) for v in fv])
    y = np.stack([U[v][IY, IX] for v in fv])
    yr = np.stack([UR[v][IY, IX] for v in fv]).astype(float)
    mo = np.array(fv) // 100
    P = {k: np.zeros(y.shape) for k in "BC"}
    for m in np.unique(mo):
        tr, te = mo != m, mo == m
        for k, j in (("B", slice(None)), ("C", slice(0, 1))):
            P[k][te] = fitb(X[tr][:, :, j].reshape(-1, X[..., j].shape[-1]), y[tr].ravel()).predict_proba(X[te][:, :, j].reshape(-1, X[..., j].shape[-1]))[:, 1].reshape(y[te].shape)
    sk = lambda p, t: 1 - ((p - t) ** 2).sum() / ((t.mean() - t) ** 2).sum()
    E = np.stack([((P[k] - yr) ** 2).sum(1) for k in "CB"], 1)
    pa = boot(E, fv, blk=7)
    Ra = E[:, 1].sum() < E[:, 0].sum() and pa < .10
    live = X[:, :, 0]
    log(f"(a) HRRR stand-in, {len(fv)} days: Brier skill live {sk(1 / (1 + np.exp(-live)), yr):.4f}, control {sk(P['C'], yr):.4f}, with HRRR {sk(P['B'], yr):.4f}; P(worse than control) {pa:.1%} -> {'PASS' if Ra else 'FAIL'}")
    mB, mC = fitb(X.reshape(-1, 5), y.ravel()), fitb(X[:, :, :1].reshape(-1, 1), y.ravel())
    log("Step B weights: " + ", ".join(f"{n} {w:+.2f}" for n, w in zip(("live", "stepA", "stepA 5x5", "pk1/FFG", "pk3/FFG"), mB.coef_[0])))

    def score(D, days, tag):
        days = [v for v in days if f"U_p_{v}" in A.files and v in UR]
        o = {n: [] for n in ("live", "C", "U", "M", "H")}
        for v in days:
            p, f = D[v]
            o["live"].append(p[IY, IX])
            o["C"].append(mC.predict_proba(lg(p)[IY, IX][:, None])[:, 1])
            for n in "UMH":
                o[n].append(mB.predict_proba(cols(p, f, *(A[f"{n}_{k}_{v}"] for k in ("p", "pk1", "pk3"))))[:, 1] if f"{n}_p_{v}" in A.files else o["C"][-1])
        o = {n: np.stack(x) for n, x in o.items()}
        t = np.stack([UR[v][IY, IX] for v in days]).astype(float)
        tw = np.stack([W[v][IY, IX] for v in days]).astype(float)
        log(f"{tag}: {len(days)} days {days[0]}..{days[-1]}, flooded {t.mean():.4f}; Brier skill vs UFVS with reports " + ", ".join(f"{n} {sk(x, t):.4f}" for n, x in o.items())
            + " | vs warnings " + ", ".join(f"{n} {sk(x, tw):.4f}" for n, x in o.items()) + " | mean prob " + ", ".join(f"{n} {x.mean():.4f}" for n, x in o.items()))
        return days, o, t
    D = {v: (raw[v], ffg[v]) for v in raw}
    _, o, t = score(D, [v for v in sorted(raw) if 20260814 <= v <= 20260930], "Choice days")
    pick = max("UM", key=lambda n: sk(o[n], t))
    log(f"candidate: {pick}")
    SD = season_days()
    days, o, t = score(SD, [v for v in sorted(SD) if TEST[0] <= v <= TEST[1]], "TEST days")
    E = {n: ((x - t) ** 2).sum(1) for n, x in o.items()}
    pl, pc = (boot(np.column_stack([E[n], E[pick]]), days) for n in ("live", "C"))
    m = np.array(days) // 100
    out = {int(k): float(E["live"][m != k].sum() - E[pick][m != k].sum()) for k in np.unique(m)}
    for k in np.unique(m):
        log(f"   {k}: live {sk(o['live'][m == k], t[m == k]):.4f}, control {sk(o['C'][m == k], t[m == k]):.4f}, {pick} {sk(o[pick][m == k], t[m == k]):.4f}")
    e = grid.LON2D[IY, IX] > -104
    for n, j in (("East", e), ("West", ~e)):
        log(f"   {n}: live {sk(o['live'][:, j], t[:, j]):.4f}, control {sk(o['C'][:, j], t[:, j]):.4f}, {pick} {sk(o[pick][:, j], t[:, j]):.4f}")
    Rb = pl < .2 and pc < .2 and min(out.values()) > 0
    log(f"(b) {pick}: P(worse than live) {pl:.1%}, P(worse than control) {pc:.1%}, better with each month left out {[x > 0 for x in out.values()]} -> {'PASS' if Rb else 'FAIL'}")
    G = {}
    for v, a, b, cc in zip(days, o[pick], o["C"], o["live"]):
        for n, x in (("CAND", a), ("CTRL", b), ("LIVE", cc)):
            g = np.zeros(L.shape, np.float32)
            g[IY, IX] = x
            G[f"{n}_{vd(v, -1)}"] = g
    np.savez_compressed(S / "day2.npz", **G)
    (C.OUTPUT / "s200b.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def final():
    """Rules (c)-(e) on the final Day 2 outlooks (local chain/ folders for October-early November, final_cloud.npz after)."""
    from ero.categories import cat_of
    U, UR, W = truth()
    z, F = cloud(), {}
    for q in sorted((S / "chain" / "CAND").glob("*/day2_impactov.npz")):
        s = q.parent.name
        F[vd(s, 1)] = [np.nan_to_num(np.load(S / "chain" / a / s / "day2_impactov.npz")["prob"]) for a in ("LIVE", "CAND")]
    if (S / "final_cloud.npz").exists():
        with np.load(S / "final_cloud.npz") as c:
            for k in c.files:
                if k.startswith("CAND_"):
                    F[vd(k[5:], 1)] = [c["LIVE_" + k[5:]], c[k]]
    PP = {int(k[3:]): z[k] for k in z.files if k.startswith("PP_")}
    vs = sorted(v for v in F if TEST[0] <= v <= TEST[1] and v in PP and v in UR)
    K = {v: [np.where(L, cat_of(g), 0) for g in F[v]] for v in vs}
    log(f"final Day 2 outlooks: {len(vs)} days {vs[0]}..{vs[-1]}")
    csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
    n = np.array([day(v).toordinal() for v in vs])
    E, WE = grid.LON2D > -104, grid.LON2D <= -104

    def test(T, lv, B=L):
        A = np.array([[[((k >= lv) & T(v) & B).sum(), ((k >= lv) & B).sum(), (T(v) & B).sum()] for k in K[v]] for v in vs], float)
        b = np.unique(n // 3, return_inverse=True)[1]
        Q = np.stack([A[b == k].sum(0) for k in range(b.max() + 1)])
        y = csi(Q[np.random.default_rng(0).integers(0, len(Q), (4000, len(Q)))].sum(1))
        t = A.sum(0)
        d3 = min(float(np.diff(csi(A[(n < k) | (n > k + 2)].sum(0)))[0]) for k in range(n.min(), n.max() + 1))
        return dict(c=csi(t), better=float((y[:, 1] > y[:, 0]).mean()), worse=float((y[:, 1] < y[:, 0]).mean()), d3=d3, t=t, bias=t[:, 1] / np.maximum(t[:, 2], 1))

    def show(nm, r):
        log(f"  {nm:34s} CSI {r['c'][0]:.3f} -> {r['c'][1]:.3f}, P(better) {r['better']:.0%}, P(worse) {r['worse']:.0%} | right/drawn {r['t'][0, 0]:.0f}/{r['t'][0, 1]:.0f} -> {r['t'][1, 0]:.0f}/{r['t'][1, 1]:.0f} of {r['t'][0, 2]:.0f}"
            f" | bias {r['bias'][0]:.2f} -> {r['bias'][1]:.2f} | 3 days out {r['d3']:+.3f}")
        return r
    s2 = show("SLGT+ vs PP v5.3", test(lambda v: PP[v] >= 2, 2))
    s1 = show("MRGL+ vs PP v5.3", test(lambda v: PP[v] >= 1, 1))
    show("MDT+ vs PP v5.3", test(lambda v: PP[v] >= 3, 3))
    w = show("SLGT+ vs warnings alone", test(lambda v: W[v], 2))
    show("SLGT+ vs UFVS with reports", test(lambda v: UR[v], 2))
    show("  East, SLGT+ vs PP", test(lambda v: PP[v] >= 2, 2, L & E))
    show("  West, SLGT+ vs PP", test(lambda v: PP[v] >= 2, 2, L & WE))
    fm = [sum(int(((K[v][i] >= 3) & (PP[v] < 2)).sum()) for v in vs) for i in (0, 1)]
    log(f"  false MDT+ cells {fm[0]} -> {fm[1]}")
    R = {"c": s2["c"][1] > s2["c"][0] and s2["better"] >= .8 and s2["d3"] >= 0 and s1["worse"] < .8, "d": w["worse"] < .5,
         "e": fm[1] <= 1.1 * fm[0] and s2["bias"][1] <= max(1.1, s2["bias"][0])}
    log(f"rules { {k: bool(x) for k, x in R.items()} }")
    (C.OUTPUT / "s200c.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
