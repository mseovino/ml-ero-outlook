"""Section 264: REFS / RRFS step with Moderates included, on top of the chain of 2026-12-24 (pre-registered in VALIDATION.md). Reads saved files only.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s264_refs_moderates          -> output/s264.txt, data/processed/s264/maps.npz
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s264_refs_moderates midday   -> section 265: the midday updates, output/s265.txt, data/processed/s264/maps_midday.npz
    ... [midday] weeks   -> sections 264b / 265b: tables without the scored week and its neighbours instead of the scored month; output/s264b.txt, s265b.txt"""
import datetime as dt
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np

from ero import config as C, grid
from scripts import refs_last as R

L, lo, D, E6 = R.L, grid.LON2D, C.PROCESSED / "s264", 1e-6
MID, WEEKS = "midday" in sys.argv, "weeks" in sys.argv
TAG = "_w" if WEEKS else ""
RUN = {1: "u1", 2: "m2", 3: "m3"} if MID else {1: "d1", 2: "o2", 3: "o3"}


def full(x):
    g = np.zeros(L.shape)
    g[L] = x
    return g


def arms(d):
    """{valid: (base before the step, A, B, C)} for one lead day; tables from the base, without the scored month."""
    run, out = RUN[d], {}
    z = np.load(R.PART / f"part_{run}.npz")
    N = np.load(C.PROCESSED / "s251g" / "maps_N.npz")
    V, F, X = [int(v) for v in z["V"]], z["F"].astype(float), z["R"].astype(float) if "R" in z.files else None
    new = [not MID and f"N_{v}_{d}" in N.files and v >= 20261001 for v in V]
    p = np.stack([np.nan_to_num(N[f"N_{v}_{d}"])[L].astype(float) if n else x for v, n, x in zip(V, new, z["P"].astype(float))])
    mo = np.array([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 if WEEKS else v // 100 for v in V])
    for m in np.unique(mo):
        k = np.abs(mo - m) > 1 if WEEKS else mo != m
        T = {f"{run}_{n}": x for n, x in R.tables(p[k], F[k], [v for v, t in zip(V, k) if t], None if X is None else X[k]).items()}
        for i in np.flatnonzero(mo == m):
            kw = dict(signal=full(X[i]), source="rrfs") if d == 3 and not MID else dict(signal=full(F[i]), source="refs")
            g = full(p[i])
            a, b = (np.nan_to_num(R.apply(run, g, valid=V[i], moderates=q, model=T, **kw)).astype(float) for q in (False, True))
            b = np.where(g >= .70 - E6, g, np.minimum(b, .69))
            c = np.where((a >= .40 - E6) & (a < .70 - E6) & (b < .40 - E6), .39, a)
            out[V[i]] = g, a, b, c
    return out, sum(new), len(V)


def main():
    from scripts.s200_score import truth
    from scripts.s225_scorecard import card
    from scripts.s253_ne_moderates import full_truth
    P, (_, UR, W), out, M = full_truth(), truth(), [], {}
    for d in RUN:
        q, n, t = arms(d)
        out.append(f"Day {d}: {t} days, {n} with the West Coast step in the base")
        M.update({(v, d): g for v, g in q.items() if v in P and v in UR and v in W})
    D.mkdir(exist_ok=True)
    if MID:                                                  # 265: the West Coast step was not replayed for the updates
        wc = np.load(C.PROCESSED / "s251d" / "area.npy") > 0
        for v in {v for v, _ in M if v >= 20261001}:
            P[v], W[v] = np.where(wc, 0, P[v]), np.where(wc, 0, W[v])
        M = {(v, d): tuple(np.where(wc & (v >= 20261001), 0, x) for x in g) for (v, d), g in M.items()}
    np.savez_compressed(D / (f"maps_midday{TAG}.npz" if MID else f"maps{TAG}.npz"), **{f"{a}_{v}_{d}": x.astype(np.float32) for (v, d), g in M.items() for a, x in zip("0ABC", g)})
    sel = {"all": lambda v: True, "Aug-Sep": lambda v: v < 20261001, "Oct-Dec": lambda v: v >= 20261001}
    S = {}
    for s, f in sel.items():
        for d in ("1-3", 1, 2, 3):
            K = [k for k in M if f(k[0]) and (d == "1-3" or k[1] == d)]
            for j, a in ((1, "A"), (2, "B"), (3, "C")):
                n = np.zeros(5)
                for k in K:
                    g, p = M[k][j] >= .40 - E6, P[k[0]]
                    n += [(g & L).sum(), (g & L & (p >= 3)).sum(), (L & (p >= 3)).sum(), (g & L & (p < 2)).sum(), (g & L & (W[k[0]] > 0)).sum()]
                S[s, d, a] = n
                out.append(f"{s:8s} Day {d} {a}: Moderate boxes {n[0]:5.0f}, right {n[1]:4.0f}, false (PP below Slight) {n[3]:4.0f}, warned {n[4] / max(n[0], 1):.0%}, threat score {n[1] / max(n[0] + n[2] - n[1], 1):.3f}")
    if MID:
        z = np.load(D / f"maps{TAG}.npz")
        wc = np.load(C.PROCESSED / "s251d" / "area.npy") > 0
        for j, a in ((1, "A"), (2, "B"), (3, "C")):
            n = np.zeros(3, int)
            for (v, d), g in M.items():
                if f"{a}_{v}_{d}" in z.files:
                    x, y = (L & ~(wc & (v >= 20261001)) & (q >= .40 - E6) for q in (z[f"{a}_{v}_{d}"], g[j]))
                    n += [x.sum(), y.sum(), (x != y).sum()]
            out.append(f"{a}: Moderate boxes overnight {n[0]}, midday {n[1]}, in only one of the two {n[2]} ({n[2] / max(n[0] + n[1], 1):.0%} of all)")
    ev = {}
    for (v, d), g in M.items():
        for side, w in (("W", L & (lo < -105)), ("E", L & (lo >= -105))):
            r = [(lambda m: 2 * (m & (P[v] >= 3)).sum() - m.sum())(w & (x >= .40 - E6)) for x in g[1:]]
            ch = [bool(((w & (g[1] >= .40 - E6)) != (w & (x >= .40 - E6))).any()) for x in g[1:]]
            q = ev.setdefault((v, side), np.zeros((2, 3)))
            q += [r, ch]
    csi = lambda s, a: S[s, "1-3", a][1] / (S[s, "1-3", a][0] + S[s, "1-3", a][2] - S[s, "1-3", a][1])
    ok = {}
    for j, a in ((1, "B"), (2, "C")):
        m1 = all(csi(s, a) > csi(s, "A") and S[s, "1-3", a][3] <= 1.10 * S[s, "1-3", "A"][3] for s in ("Aug-Sep", "Oct-Dec"))
        x = {s: [q[0][j] - q[0][0] for (v, _), q in ev.items() if f(v) and q[1][j]] for s, f in sel.items()}
        bw = {s: (int(sum(i > 0 for i in y)), int(sum(i < 0 for i in y)), len(y)) for s, y in x.items()}
        b, w, n = bw["Oct-Dec"]
        m2 = n >= 8 and b >= 1.5 * w
        m3 = S["all", "1-3", a][4] / max(S["all", "1-3", a][0], 1) >= S["all", "1-3", "A"][4] / S["all", "1-3", "A"][0]
        ok[a] = m1 and m2 and m3
        out.append(f"{a}: storm-days better / worse / changed {bw}; marks 1 {m1}, 2 {m2}, 3 {m3} => {'PASS' if ok[a] else 'FAIL'}")
    big = sorted(((int(q[0][1] - q[0][0]), v, s, int(q[0][0]), int(q[0][1])) for (v, s), q in ev.items() if q[1][1]))
    out.append("B, worst storm-days (change in right minus wrong, day, side, A, B): " + "; ".join(map(str, big[:6])))
    out.append("B, best storm-days: " + "; ".join(map(str, big[-6:])))
    for nm, j in (("B", 2), ("C", 3)):
        for h, s in (("all", "all"), ("Oct-Dec", "Oct-Dec")):
            card(f"scorecard 225, A -> {nm}, {h}", {k: g[1] for k, g in M.items() if sel[s](k[0])}, {k: g[j] for k, g in M.items() if sel[s](k[0])}, P, UR, W, out)
    (C.OUTPUT / (("s265" if MID else "s264") + ("b.txt" if WEEKS else ".txt"))).write_text("\n".join(map(str, out)) + "\n", encoding="utf-8")
    print("\n".join(map(str, out)))


if __name__ == "__main__":
    main()
