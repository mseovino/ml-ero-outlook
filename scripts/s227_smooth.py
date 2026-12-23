"""Section 227: the added-last signal smoothed to the scale of an outlook (VALIDATION.md 227, pre-registered).
    V2A_TAG=2run python -m scripts.s227_smooth old 1 | old 2 | choose | refs"""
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


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
