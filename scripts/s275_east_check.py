"""Section 275: the live East Day 3 Moderate rule (187 / 189) on the 273 copy, cool months of 2024-04..2025-05 (VALIDATION.md 275, plan committed first).
    V2A_TAG=2run python -m scripts.s275_east_check"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import json

import numpy as np

from scripts import east_cool as EC, impact_overlay as IO
from scripts.s268_ceiling import L, PR, C, IX, IY, csi, day, warm

E = 1e-6


def main():
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from scripts.s253_ne_moderates import full_truth
    model = json.loads(IO.MODEL.read_text())
    reg = np.array(model["cell_region"], object).reshape(L.shape).astype(str)
    east, ne = L & ~np.isin(reg, EC.WEST), L & (reg == "NE")
    edge = float(IO.mdt_remap(np.array([.40]), IO.day_rules(model, 3)[0])[0])
    z, P = np.load(PR / "s273" / "copy_3.npz"), full_truth()
    k = z["old"] & np.array([not warm(int(v)) and int(v) in P for v in z["v"]])
    V, M = [int(v) for v in z["v"][k]], {}
    t = pq.read_table(PR / "dataset_d15m.parquet", columns=["day", "valid", "iy", "ix", "cape_max", "soilw", "qpf_mean24"], filters=[("day", "==", 3), ("valid", ">=", V[0]), ("valid", "<=", V[-1])])
    v, iy, ix = (t[c].to_numpy() for c in ("valid", "iy", "ix"))
    G = {c: np.full((len(V), *L.shape), np.nan) for c in ("cape_max", "soilw", "qpf_mean24")}
    i = np.searchsorted(V, v)
    m = np.isin(v, V)
    for c in G:
        G[c][i[m], iy[m], ix[m]] = t[c].to_numpy()[m]
    rain_in = float(np.nanpercentile(G["qpf_mean24"], 99.9))
    unit = 25.4 if rain_in > 12 else 1.0                                              # mm or inches
    with np.load(EC.SOIL_Q80) as q:
        q80 = q["q80"].astype(float)
    for j, d in enumerate(V):
        n = np.full(L.shape, np.nan)
        n[IY, IX] = z["copy"][k][j]
        r = np.where(east & (n >= .40 - E) & (n < .70) & (n < edge - E), .39, n)
        g, cut, back = EC.gate(r, G["cape_max"][j], G["soilw"][j], G["qpf_mean24"][j] / unit, q80, d, model, before=n)
        M[d] = {"N": np.nan_to_num(n), "R": np.nan_to_num(r), "L": np.nan_to_num(g)}
    cat = lambda g: (g >= .05 - E).astype(int) + (g >= .15 - E) + (g >= .40 - E) + (g >= .70 - E)
    out = [f"{len(V)} days {V[0]}..{V[-1]}; line for 187 {edge:.3f}; rain 99.9th percentile {rain_in / unit:.1f} in; boxes with CAPE and soil {np.isfinite(G['cape_max'][:, L] + G['soilw'][:, L]).mean():.1%}"]
    for name, reg_ in (("East", east), ("Northeast", ne), ("East without the Northeast", east & ~ne)):
        D = [d for d in V if ((M[d]["N"] >= .40 - E) & reg_).any()]
        ev = np.split(np.array(D), np.flatnonzero(np.diff([day(d).toordinal() for d in D]) > 1) + 1) if D else []
        S, bw = {a: [] for a in "NRL"}, {}
        rows = []
        for e in ev:
            c = {a: [] for a in "NRL"}
            q = np.zeros(8, int)
            for d in e.tolist():
                b, p = (M[d]["N"] >= .40 - E) & reg_, P[d]
                for a in "NRL":
                    c[a].append(np.abs(cat(M[d][a])[b] - p[b]).mean())
                for h, a in enumerate("NRL"):
                    x = (M[d][a] >= .40 - E) & reg_
                    q[2 * h] += x.sum()
                    q[2 * h + 1] += (x & (p >= 3)).sum()
                q[6] += (b & (p >= 2)).sum()
                q[7] += ((p >= 3) & reg_).sum()
            for a in "NRL":
                S[a].append(np.mean(c[a]))
            rows.append(f"   {e[0]}..{e[-1]}: Moderate boxes (right) N {q[0]} ({q[1]}), R {q[2]} ({q[3]}), L {q[4]} ({q[5]}); N on PP Slight+ {q[6]}; PP Moderate boxes {q[7]}; event score N {S['N'][-1]:.2f}, L {S['L'][-1]:.2f}")
        y = np.stack([P[d][reg_] >= 3 for d in V])
        X = {a: np.stack([M[d][a][reg_] >= .40 - E for d in V]) for a in "NRL"}
        for a in "RL":
            diff = np.array(S[a]) - np.array(S["N"])
            bw[a] = (int((diff < -1e-9).sum()), int((abs(diff) <= 1e-9).sum()), int((diff > 1e-9).sum()))
        out.append(f"{name}: {len(ev)} events, PP Moderate boxes {y.sum()}; " + "; ".join(f"{a}: boxes {X[a].sum()}, right {(X[a] & y).sum()} ({(X[a] & y).sum() / max(X[a].sum(), 1):.0%}), threat {csi(X[a], y):.3f}, event score {np.mean(S[a]):.2f}" for a in "NRL")
                   + f"; events better / same / worse R {bw['R']}, L {bw['L']}")
        if name == "East":
            mk = [np.mean(S["L"]) < np.mean(S["N"]), bw["L"][0] >= 2 / 3 * len(ev), len(ev) >= 5, csi(X["L"], y) >= csi(X["N"], y) - .010]
            out.append(f"marks {[bool(x) for x in mk]} => {'SUPPORTED' if all(mk) else 'NOT SUPPORTED'}")
        out += rows
    print("\n".join(out))
    (C.OUTPUT / "s275.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
