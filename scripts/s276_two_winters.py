"""Section 276 (descriptive): the East Day 3 Moderate rule, winter 2024-25 on the 273 copy against 2025-26 on our own maps and on the copy (VALIDATION.md 276).
    V2A_TAG=2run python -m scripts.s276_two_winters"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json

import numpy as np

from scripts import east_cool as EC, impact_overlay as IO
from scripts.s268_ceiling import L, PR, C, IX, IY, csi, day, warm

E = 1e-6


def fields(v):
    """GEFS-mean CAPE, soil and rain of the Day 3 run for one valid day, from saved runs only."""
    from ero import gefs
    t0 = day(v) - dt.timedelta(days=2)
    try:
        c = gefs.load_cycle(dt.datetime(t0.year, t0.month, t0.day), ext=True)
        fh = [int(f) for f in c["fhrs"]]
        i = [fh.index(f) for f in (60, 66, 72, 78, 84)]
        return np.nanmax(c["mean_cape"][i], 0).astype(float), c["mean_soilw"][i[0]].astype(float), c["mean_apcp"][i[1:]].sum(0) / 25.4
    except Exception:
        return None


def main():
    from scripts.s253_ne_moderates import full_truth
    model, P = json.loads(IO.MODEL.read_text()), full_truth()
    reg = np.array(model["cell_region"], object).reshape(L.shape).astype(str)
    ne, rest = L & (reg == "NE"), L & ~np.isin(reg, EC.WEST + ("NE",))
    edge = float(IO.mdt_remap(np.array([.40]), IO.day_rules(model, 3)[0])[0])
    with np.load(EC.SOIL_Q80) as q:
        q80 = q["q80"].astype(float)
    z, out, FLD = np.load(PR / "s273" / "copy_3.npz"), [], {}
    old, V = z["old"], z["v"]
    cool = np.array([not warm(int(v)) and int(v) in P for v in V])
    sets = {"2024-25 (and Apr-May 2024), copy": (V[old & cool], z["copy"][old & cool]), "2025-26, our map": (V[~old & cool], np.nan_to_num(z["fin"][~old & cool])), "2025-26, copy": (V[~old & cool], z["copy"][~old & cool])}
    pool = {}
    for name, (vs, g) in sets.items():
        T = {a: [] for a in "NKBL"}
        ye, yr, dd, miss = [], [], [], 0
        for v, x in zip(vs.tolist(), g):
            n = np.zeros(L.shape)
            n[IY, IX] = x
            m = (n >= .40 - E) & (n < .70) & (ne | rest)
            A = {a: n >= .40 - E for a in "NKBL"}
            if m.any():
                if v not in FLD:
                    FLD[v] = fields(v)
                if FLD[v] is None:
                    miss += 1
                    cape, soil, rain = (np.full(L.shape, np.nan) for _ in range(3))
                else:
                    cape, soil, rain = FLD[v]
                r = np.where(m & (n < edge - E), .39, n)
                live = np.nan_to_num(EC.gate(r, cape, soil, rain, q80, v, model, before=n)[0])
                gate = np.nan_to_num(EC.gate(n, cape, soil, rain, q80, v, model)[0])
                both = np.where((cape >= EC.CAPE_MIN) & (soil >= q80), n, live)
                A["L"], A["K"], A["B"] = live >= .40 - E, np.where(rest, gate, live) >= .40 - E, np.where(rest, both, live) >= .40 - E
            for a in T:
                T[a].append(A[a])
            ye.append(P[v] >= 3), dd.append(v)
        T, y, dd = {a: np.stack(t) for a, t in T.items()}, np.stack(ye), np.array(dd)
        for rn, rg in (("Northeast", ne), ("rest of the East", rest)):
            s = "; ".join(f"{a} {T[a][:, rg].sum()} ({(T[a] & y)[:, rg].sum()}) {csi(T[a][:, rg], y[:, rg]):.3f}" for a in ("NKBL" if rn != "Northeast" else "NL"))
            out.append(f"{name}, {rn}: {len(dd)} days, {miss} without fields, PP Moderate {y[:, rg].sum()} | boxes (right) threat: {s}")
        if "2025-26, copy" != name:
            for a in T:
                pool.setdefault(a, []).append(T[a][:, rest])
            pool.setdefault("y", []).append(y[:, rest])
            pool.setdefault("d", []).append(dd)
            for v in np.unique(dd // 100):
                k = dd // 100 == v
                t = {a: (int(T[a][k][:, rest].sum()), int((T[a] & y)[k][:, rest].sum())) for a in "NKBL"}
                if t["N"][0]:
                    out.append(f"      {v}: " + ", ".join(f"{a} {b} ({h})" for a, (b, h) in t.items()))
    Q = {a: np.concatenate(x) for a, x in pool.items()}
    w = np.array([day(int(v)).toordinal() // 7 for v in Q["d"]])
    i = np.unique(w, return_inverse=True)[1]
    H = {a: np.stack([np.bincount(i, (q & Q["y"] if j else q | Q["y"]).sum(1)) for j in (1, 0)], 1) for a, q in Q.items() if a in "NKBL"}
    R = np.random.default_rng(0).integers(0, i.max() + 1, (4000, i.max() + 1))
    s = {a: h[:, 0].sum() / h[:, 1].sum() for a, h in H.items()}
    b = {a: h[R].sum(1) for a, h in H.items()}
    out.append("both winters, rest of the East: " + ", ".join(f"{a} {s[a]:.3f}" + (f" (above live in {np.mean(b[a][:, 0] / b[a][:, 1] > b['L'][:, 0] / b['L'][:, 1]):.0%})" if a != "L" else "") for a in "NKBL"))
    noa = ~((Q["d"] >= 20250402) & (Q["d"] <= 20250406))
    out.append("the same without April 2-6, 2025: " + ", ".join(f"{a} {Q[a][noa].sum()} ({(Q[a] & Q['y'])[noa].sum()}) {csi(Q[a][noa], Q['y'][noa]):.3f}" for a in "NKBL"))
    print("\n".join(out))
    (C.OUTPUT / "s276.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
