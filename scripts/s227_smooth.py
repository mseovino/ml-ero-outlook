"""Section 227: the added-last signal smoothed to the scale of an outlook (VALIDATION.md 227, pre-registered).
    V2A_TAG=2run python -m scripts.s227_smooth old 1 | old 2 | choose | refs d1|m2|o2|m3 | checks d1|m2|o2|m3"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts.s226_hrrr_last import D, END, IX, IY, L, load, sea, step

SIG, B23 = (0, .75, 1, 1.5, 2, 3), {"w": 2.3, "c": 2.3}


def smooth(F, V, s):
    """Signal days x land cells -> smoothed over land, mapped by rank back onto its own distribution per season."""
    if not s:
        return F
    w, o = ndi.gaussian_filter(L.astype(float), s, mode="constant")[IY, IX], np.zeros_like(F)
    for i, x in enumerate(F):
        g = np.zeros(L.shape)
        g[IY, IX] = x
        o[i] = ndi.gaussian_filter(g, s, mode="constant")[IY, IX] / w
    se = np.array([sea(v) for v in V])
    for h in np.unique(se):
        k = se == h
        r, t = np.sort(o[k].ravel()), np.sort(F[k].ravel())
        o[k] = np.interp(np.searchsorted(r, o[k]) / len(r), np.linspace(0, 1, len(t)), t)
    return o


tri = lambda a, b: np.array([(a & b).sum(), a.sum(), b.sum()], float)
csi = lambda q: q[..., 0] / (q[..., 1] + q[..., 2] - q[..., 0])


def old(d):
    """Hit counts per sigma for observed rain and HRRR on the days before REFS."""
    B, P, UR, W, RF, signal = load(int(d))
    res = {}
    for nm, X in (("OBS", signal("O")), ("HRRR", signal(f"H{d}"))):
        V = sorted(v for v in X if v in B and v <= END)
        p, F = np.stack([B[v] for v in V]), np.stack([X[v] for v in V]).astype(float)
        T = [np.stack([f(v)[IY, IX] for v in V]).astype(bool) for f in (lambda v: P[v] >= 2, lambda v: W[v].astype(bool), lambda v: UR[v].astype(bool))]
        cool = np.array([sea(v) == "c" for v in V])
        for s in ("live", *SIG):
            q = p if s == "live" else step(p, smooth(F, V, s), V, B23)[0]
            res[f"{nm}|{s}"] = [[tri(q[k] >= .15, t[k]).tolist() for t in T] for k in (~cool, cool)]
    (D / f"s227_old{d}.json").write_text(json.dumps(res))
    print(d, "done", len(res))


def choose():
    A, out, T = [json.loads((D / f"s227_old{d}.json").read_text()) for d in (1, 2)], [], {}
    for nm in ("OBS", "HRRR"):
        for s in ("live", *SIG):
            q = np.array([a[f"{nm}|{s}"] for a in A])                      # lead, season, truth, counts
            t = csi(q.sum((0, 1)))
            T[nm, s] = t
            out.append(f"{nm:4s} sigma {s!s:>4}: SLGT+ vs PP {t[0]:.4f}, warnings {t[1]:.4f}, UFVS+reports {t[2]:.4f} | vs PP Day 1 warm/cool {csi(q[0, 0])[0]:.3f}/{csi(q[0, 1])[0]:.3f}, midday Day 2 {csi(q[1, 0])[0]:.3f}/{csi(q[1, 1])[0]:.3f}")
    ok = [s for s in SIG if T["OBS", s][1] > T["OBS", "live"][1]]
    best = max(T["OBS", s][0] for s in ok)
    pick = min(s for s in ok if T["OBS", s][0] >= best - .002)
    out.append(f"chosen sigma {pick} (observed rain only)")
    print("\n".join(out))
    (C.OUTPUT / "s227_choose.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (D / "s227_pick.json").write_text(json.dumps(pick))


def blur(p, V, s):
    """Control: the live map itself smoothed below MDT, cell counts kept (no rain information)."""
    w, e = ndi.gaussian_filter(L.astype(float), s, mode="constant")[IY, IX], np.zeros_like(p)
    for i, x in enumerate(p):
        g = np.zeros(L.shape)
        g[IY, IX] = x
        e[i] = ndi.gaussian_filter(g, s, mode="constant")[IY, IX] / w
    k, q = p < .40, p.copy()
    se = np.repeat(np.array([sea(v) for v in V])[:, None], p.shape[1], 1)
    for h in np.unique(se):
        m = k & (se == h)
        r, t = np.sort(e[m]), np.sort(p[m])
        q[m] = np.interp(np.searchsorted(r, e[m]) / len(r), np.linspace(0, 1, len(t)), t)
    return q


def days(case):
    """Finished live maps and REFS signal of one run on the REFS days, with the truths."""
    if case in ("d1", "m2"):
        B, P, UR, W, RF, _ = load(int(case[1]))
    else:
        from scripts.s200_score import truth
        _, UR, W = truth()
        if case == "m3":
            from scripts import s224_midday_last as M
            G, P, RF = M.GS[3], M.P, {v: M.R[f"F3_{v}"] for v in M.GS[3]}
        else:
            from scripts import impact_overlay as IO, s212_seats as S
            from scripts.build_dryness import Dryness
            from scripts.s115i_sev import sev_grids
            from scripts.s222_last import finished
            Q = C.PROCESSED / "s216x"
            z, R = np.load(Q / "cand.npz"), np.load(C.PROCESSED / "s215" / "refs.npz")
            P = S.pp(sorted({int(k.split("_")[1]) for k in z.files}))
            model = json.loads(IO.MODEL.read_text())
            model["rules"].pop("guard_R", None)
            G = finished(z, np.load(Q / "fall.npz"), P, W, 2, model, Dryness(), sev_grids())
            RF = {v: R[f"F2_{v}"] for v in G if f"F2_{v}" in R.files}
        B = {v: g[IY, IX].astype(float) for v, g in G.items()}
    V = sorted(v for v in RF if v in B and v <= 20261219)
    p, F = np.stack([B[v] for v in V]), np.stack([RF[v] for v in V]).astype(float)
    return p, F, V, P, UR, W


def refs(case):
    """The REFS days, one case: d1 / m2 (overnight Day 1, midday Day 2), o2 / m3 (overnight Day 2, midday Day 3)."""
    from scripts.s225_scorecard import card
    pick, out = json.loads((D / "s227_pick.json").read_text()), []
    p, F, V, P, UR, W = days(case)

    def grid_(x):
        g = np.zeros(L.shape)
        g[IY, IX] = x
        return g
    a = {v: grid_(x) for v, x in zip(V, p)}
    for nm, q in ((f"sigma {pick}", step(p, smooth(F, V, pick), V, B23)[0]), ("sigma 0", step(p, F, V, B23)[0]), (f"control: live map smoothed, no REFS", blur(p, V, pick))):
        b = {v: grid_(x) for v, x in zip(V, q)}
        for h, k in (("all", "wc"), ("warm", "w"), ("cool", "c")):
            v = [u for u in V if sea(u) in k]
            card(f"{case} {nm}, {h}", {u: a[u] for u in v}, b, P, UR, W, out)
    (C.OUTPUT / f"s227_{case}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def checks(case):
    """227b (exploratory): the smoothed step with REFS from wrong days, and with Moderates included (arm Z1)."""
    from scripts.s225_scorecard import card
    pick, out = json.loads((D / "s227_pick.json").read_text()), []
    p, F, V, P, UR, W = days(case)
    X, se = smooth(F, V, pick), np.array([sea(v) for v in V])
    T = [np.stack([f(v)[IY, IX] for v in V]).astype(bool) for f in (lambda v: P[v] >= 2, lambda v: W[v].astype(bool), lambda v: UR[v].astype(bool))]
    gain = lambda q: [csi(tri(q[k] >= .15, t[k])) - csi(tri(p[k] >= .15, t[k])) for t in T for k in (slice(None), se == "w", se == "c")]
    real, R = gain(step(p, X, V, B23)[0]), []
    for n in range(2, (se == "w").sum() - 1, 3):
        i = np.arange(len(V))
        for h in "wc":
            i[se == h] = np.roll(np.flatnonzero(se == h), -n)
        R.append(gain(step(p, X[i], V, B23)[0]))
    R = np.array(R)
    for j, h in enumerate(f"{t} {s}" for t in ("PP", "warnings", "UFVS+reports") for s in ("all", "warm", "cool")):
        out.append(f"{case} {h:18s} real {real[j]:+.4f} | {len(R)} wrong-day shifts: mean {R[:, j].mean():+.4f}, highest {R[:, j].max():+.4f}, as good as real {(R[:, j] >= real[j]).mean():.0%}")
    q = step_all(p, X, V)
    g = lambda x: (lambda m: (m.__setitem__((IY, IX), x), m)[1])(np.zeros(L.shape))
    a, b = ({v: g(x) for v, x in zip(V, y)} for y in (p, q))
    for h, k in (("all", "wc"), ("warm", "w"), ("cool", "c")):
        card(f"{case} Z1 (Moderates too), {h}", {v: a[v] for v in V if sea(v) in k}, b, P, UR, W, out)
    (C.OUTPUT / f"s227b_{case}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:9] + [x for x in out if x.startswith("   MDT")]))


def step_all(p, F, V):
    """222 Z1: as step(), with every cell re-ranked, Moderates included."""
    from scripts import s212_seats as S
    mo, se = np.array([f"{v // 100}{sea(v)}" for v in V]), np.array([sea(v) for v in V])
    z0 = S.lgt(np.clip(p, .002, .995))
    lev, e, q = np.searchsorted(S.lgt(np.array([.005, .01, .02, .05, .10, .15, .25, .40])), z0), z0.copy(), np.zeros_like(p)
    for m in np.unique(mo):
        tr, own = (mo != m) & (se == m[-1]), mo == m
        c = np.zeros_like(z0[own])
        for l in range(9):
            t, k = lev[tr] == l, lev[own] == l
            c[k] = F[own][k] - (F[tr][t].mean() if t.sum() > 30 else 0)
        e[own] = z0[own] + 2.3 * c + 1e-6 * p[own]
    for m in np.unique(mo):
        tr, own = (mo != m) & (se == m[-1]), mo == m
        r, g = np.sort(e[tr].ravel()), np.sort(p[tr].ravel())
        q[own] = np.interp(np.searchsorted(r, e[own]) / len(r), np.linspace(0, 1, len(g)), g)
    return q


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
