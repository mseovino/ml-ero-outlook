"""Section 251e: a West Coast Moderate that the step by area takes away stays when the previous run's finished map had one there (VALIDATION.md 251e).
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s251e_continuity   -> output/s251e.txt"""
import json

import numpy as np
from scipy import ndimage as ndi

from ero import config as C
from scripts import impact_overlay as IO, s251_west_coast as W, west_area as WA

E6 = 1e-6


def main():
    out = []
    say = lambda s="": (print(s, flush=True), out.append(s))
    z, model, AR = np.load(W.D / "package.npz"), json.loads(IO.MODEL.read_text()), np.load(W.D / "area.npy").reshape(53, 119)
    t, (_, PF) = np.load(W.D / "truth.npz"), W._falls()
    P = {**{int(v): c for v, c in zip(t["dates"], t["cat"]) if v < 20261014}, **PF}
    g = lambda n: {tuple(map(int, k.split("_")[1:])): z[k].astype(float) for k in z.files if k.split("_")[0] == n}
    L, M = g("live"), g("MH")
    N, kept = dict(M), []
    for d in (2, 1):                                   # Day 2 looks at the Day 3 map of the run before, Day 1 at the finished Day 2 map
        for (v, dd), x in M.items():
            if dd != d or (v, d + 1) not in N:
                continue
            f = L[v, d]
            k = (AR > 0) & (f >= .40 - E6) & (x < .40 - E6) & ndi.maximum_filter(N[v, d + 1] >= .40 - E6, 3)
            if k.any():
                y = np.where(k, np.minimum(f, .69), x)
                N[v, d] = WA.size(y, f, d, model, W.aifs_in(v, d))
                n = int(((N[v, d] >= .40 - E6) & (x < .40 - E6)).sum())
                if n:
                    b = (N[v, d] >= .40 - E6) & (x < .40 - E6)
                    kept.append((v, d, n, int((b & ndi.maximum_filter(P[v] >= 3, 3)).sum()) if v in P else -1))
    say("boxes kept by continuity (valid, lead, boxes, right): " + str(sorted(kept)))
    for lab, lo, hi in (("last winter", 20251001, 20260531), ("this fall", 20261014, 20261219)):
        sub = {n: {k: x for k, x in m.items() if lo <= k[0] <= hi} for n, m in (("live", L), ("251d", M), ("251e", N))}
        EV, r = W.compare(sub, P, say, lab)
        for h, e in enumerate(EV):
            say(f"    {e[0]}-{e[-1]}: " + " | ".join(f"{n} {' '.join(f'{v % 10000}D{d}' for v, d in r[n]['evd'][h]) or 'none'}" for n in sub))
    np.savez_compressed(W.D / "cont.npz", **{f"C_{v}_{d}": x.astype(np.float32) for (v, d), x in N.items()})
    (C.OUTPUT / "s251e.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
