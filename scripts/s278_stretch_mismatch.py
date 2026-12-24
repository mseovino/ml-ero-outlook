"""Section 278: the West Coast Moderate rule gets the calibrated map after the Days 2-3 Moderate stretch, its lines were fitted before it. What does that change?
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s278_stretch_mismatch [slights]"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import json

import numpy as np

from scripts import impact_overlay as IO, s251_west_coast as S, west_area as WA
from scripts.s268_ceiling import L, PR, C
from scripts.s277_west_check import unmap

E = 1e-6


def main():
    model, F = json.loads(IO.MODEL.read_text()), dict(np.load(WA.FIT))
    area, out, T = np.asarray(F["area"]).reshape(L.shape), [], {}
    w = (area > 0) & L
    fb = S.fallbase()[0]
    for d in (1, 2, 3):
        t = IO.day_rules(model, d)[0]
        a = b = n = 0
        for (v, k), (_, c, f) in fb.items():
            if k == d:
                q = (f >= .42) & (f < .69)
                a, b, n = a + np.abs(f - c)[q].sum(), b + np.abs(f - IO.mdt_remap(c, t))[q].sum(), n + q.sum()
        out.append(f"fall, Day {d}: mean |final - calibrated| {a / n:.4f} as saved, {b / n:.4f} if stretched again ({n} boxes)")
    for d in (1, 2, 3):
        t = IO.day_rules(model, d)[0]
        R, maps, P = S.prepare(d)
        for (v, _), (raw, cal, fin) in maps.items():
            r = np.flatnonzero(R["v"] == v)
            if not len(r) or v not in P or v > 20261219:
                continue
            fall = v >= 20261001
            pre = unmap(np.nan_to_num(cal), t) if fall else np.nan_to_num(cal)
            post = IO.mdt_remap(pre, t)
            G = np.full((3, L.size), np.nan)
            G[2, R["i"][r]] = R["La"][r]
            y, q = P[v] >= 3, T.setdefault(("this fall" if fall else "winter 2025-26", d), np.zeros((3, 3), int))
            m = []
            for j, c in enumerate((None, pre, post)):
                g = fin if c is None else WA.moderates(fin, WA.scores(fin, c, G, F[f"bars_{d}_0"], area), area, d, model, S.aifs_in(v, d))
                x = (np.nan_to_num(g) >= .40 - E) & w
                m.append(x)
                q[j] += (x.sum(), (x & y).sum(), (x | (y & w)).sum())
            if (m[1] != m[2]).any():
                out.append(f"      {v} Day {d}: as fitted {m[1].sum()} ({(m[1] & y).sum()}), as live {m[2].sum()} ({(m[2] & y).sum()})")
    for p in ("winter 2025-26", "this fall"):
        for d in ((1, 2, 3), (1,), (2,), (3,)):
            q = sum(T[p, k] for k in d)
            out.append(f"{p} Day {'s 1-3' if len(d) > 1 else d[0]}: Moderate boxes (right) " + ", ".join(f"{n} {q[j, 0]} ({q[j, 1]}) threat {q[j, 1] / max(q[j, 2], 1):.3f}" for j, n in enumerate(("no rule", "rule as fitted", "rule as live"))))
    print("\n".join(out))
    (C.OUTPUT / "s278.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def slights():
    """The Oregon / Washington Slight step (251g) on last winter's maps with the calibrated map before and after the stretch."""
    import datetime as dt
    model, F, G = json.loads(IO.MODEL.read_text()), dict(np.load(WA.FIT)), S._bases()
    z, t = np.load(S.D / "package.npz"), np.load(S.D / "truth.npz")
    P, q, miss = {int(v): c for v, c in zip(t["dates"], t["cat"])}, {}, 0
    from scipy import ndimage as ndi
    for v, d in sorted(G):
        if d not in (2, 3) or not 20251001 <= v <= 20260531 or f"MH_{v}_{d}" not in z.files:
            continue
        g = z[f"MH_{v}_{d}"].astype(float)
        sl = (g >= .15 - E) & (g < .40 - E) & (F["area"].reshape(L.shape) >= 6)
        if not sl.any():
            continue
        s = f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(d - 1):%Y%m%d}"
        f5 = next((p for p in (PR / "sev5_inputs" / f"{s}.npz", S.D / "sev5" / f"{s}.npz") if p.exists()), None)
        fi = PR / "gefs_refcst_ingr" / f"opi_{s}.npz"
        if f5 is None or not fi.exists():
            miss += 1
            continue
        X, ok = WA.features(d, v, dict(np.load(f5)), dict(np.load(fi)), WA.recent_rain(s, PR / "st4_cell_daily.npz"), F)
        near = ndi.maximum_filter(P[v] >= 2, 3)
        c = G[v, d][1]
        r = q.setdefault(d, np.zeros((3, 2), int))
        for j, x in enumerate((g, WA.ow_slights(g, c, d, X, ok, F)[0], WA.ow_slights(g, IO.mdt_remap(np.nan_to_num(c), IO.day_rules(model, d)[0]), d, X, ok, F)[0])):
            b = sl & (x >= .15 - E)
            r[j] += ((b & ~near).sum(), (b & near).sum())
    out = [f"Oregon / Washington Slights, last winter, Day {d}: false (right) boxes " + ", ".join(f"{n} {q[d][j, 0]} ({q[d][j, 1]})" for j, n in enumerate(("before the rule", "as fitted", "as live"))) for d in sorted(q)] + [f"maps without inputs {miss}"]
    print("\n".join(out))
    (C.OUTPUT / "s278_slights.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import sys
    slights() if "slights" in sys.argv else main()
