"""Section 317, reading for a PP decision: California flood reports by label or by severity? PP on the archive (2021-09-01 to 2026-10-13) three ways.
  now    PP as it is: a report is serious by what it describes, whatever its label
  label  reports labeled FLOOD can only support a Slight in California, except in the Bay Area office's area (the rule talked about on 12-27)
  blind  the label counts nowhere: flood reports also count in the rule for very widespread days, as flash flood reports do
    V2A_TAG=2run python -m scripts.s317_ca_label        -> output/s317.txt (days and reports; local), data/processed/s307/s317.npz"""
import os

os.environ.setdefault("V2A_TAG", "2run")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts import pp_west, s124_pp as Q
from scripts.lsr_serious import why

L = Q.L
CAL = ("MTR", "STO", "EKA", "HNX", "LOX", "SGX")
pts = lambda g: (g.lat.values.astype(float), g.lon.values.astype(float))
cells = lambda g: grid.points_within(*pts(g)) & L if len(g) else np.zeros_like(L)


def inputs(g):
    s = g[g.sev == 2]
    return cells(g), cells(g[g.cause == "flash_rain"]), cells(s), pp_west.firm(*pts(s), s.remark.fillna("")) if len(s) else np.zeros_like(L), pts(s)


def job(a):
    v, ffw, con, cat, fa, full, less = a
    def pp(x, blind=False):
        rep, fl, s2, firm, spots = x
        strict = (ffw | fl) & L
        return Q.pp_v5((strict | rep) & L, strict | (rep & Q.WEST) if blind else strict, con & L, cat & L, rep, s2, firm=firm, areal=fa, spots=spots)[1].astype(np.uint8)
    now, low = pp(full), pp(less)
    return v, now, np.where((now >= 3) & (low < 3), 2, now).astype(np.uint8), pp(full, True)


def main():
    from scripts.s315_offices import offices
    w = np.full(L.shape, "", object)
    w[L] = offices()
    cal = np.isin(w.astype(str), CAL)
    z, y = np.load(C.PROCESSED / "s292" / "days.npz"), np.load(C.PROCESSED / "s293" / "days.npz")
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    r = r[r.cause.isin(["flash_rain", "flood_rain"])]
    by, V, new, jobs = {int(v): g for v, g in r.groupby("eroday")}, z["v"], y["new"], []
    hi = np.load(C.PROCESSED / "s299" / "high.npz")
    ref = {**dict(zip(V.tolist(), new)), **dict(zip(hi["v"].tolist(), hi["cat"]))}
    k = {n: z[n].astype(bool) for n in ("ffw", "con", "cat")}
    fa = y["fa"].astype(bool)
    for i, v in enumerate(V.tolist()):
        g = by.get(v)
        if g is not None and g.wfo.isin(CAL).any():
            drop = g.wfo.isin(CAL) & (g.wfo != "MTR") & (g.typetext == "FLOOD")
            jobs.append((v, k["ffw"][i], k["con"][i], k["cat"][i], fa[i], inputs(g), inputs(g[~drop])))
    Q.con_weight()
    with ProcessPoolExecutor(4) as ex:
        R = {v: x for v, *x in ex.map(job, jobs, chunksize=10)}
    out = [f"{len(R)} days with a rain-caused flood report in California; boxes where the rebuilt PP differs from the official one: {sum(int((R[v][0] != ref[v]).sum()) for v in R)}"]
    n = lambda c: int(((c >= 3) & cal).sum())
    s = {a: (sum(n(x[j]) > 0 for x in R.values()), sum(n(x[j]) >= 4 for x in R.values()), sum(n(x[j]) for x in R.values())) for j, a in enumerate(("now", "label", "blind"))}
    out += [f"California Moderate or higher, {a}: days {q[0]}, days with 4 or more boxes {q[1]}, boxes {q[2]}" for a, q in s.items()]
    for j, a in ((1, "label"), (2, "blind")):
        out.append(f"--- {a}: days that change (boxes now -> {a}), and what was reported next to the changed boxes")
        for v, x in sorted(R.items()):
            d = ((x[0] >= 3) != (x[j] >= 3)) & cal
            if d.any():
                g = by[v][by[v].wfo.isin(CAL)]
                near = np.array([(grid.points_within([a_], [o_]) & d).any() for a_, o_ in zip(*pts(g))])
                q = g[near]
                t = q[q.sev == 2]
                out.append(f"{v}: {n(x[0])} -> {n(x[j])} | offices {'/'.join(sorted(set(w[d])))} | reports {len(q)}, flash flood {int((q.typetext == 'FLASH FLOOD').sum())}, serious {len(t)} | " + " || ".join(f"[{a_}] {str(m)[:130]}".replace("\n", " ") for a_, m in zip(t.wfo[:3], t.remark[:3])))
    (C.OUTPUT / "s317.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    np.savez_compressed(C.PROCESSED / "s307" / "s317.npz", v=np.array(sorted(R)), now=np.array([R[v][0] for v in sorted(R)]), label=np.array([R[v][1] for v in sorted(R)]), blind=np.array([R[v][2] for v in sorted(R)]))
    print("\n".join(out)[:9000])


if __name__ == "__main__":
    main()
