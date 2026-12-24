"""Fall 2026 cases rerun with the live chain of 2026-12-24 (case study for AUDIT_CASES.md, no decision; nothing live is touched).
Start: the runs replayed with the chain of 12/22 (data/processed/s205/fall.npz). Added here, with the live code: the West Coast step (scripts/west_area.py) and the
REFS / RRFS step (scripts/live_refs.py), fed from files on disk. Those steps' tables were built with days that include these cases.
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s263_fall_cases build     -> data/processed/s263/now.npz (before / west / now per run and lead day)
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s263_fall_cases table
    S251_DIR=s251d V2A_TAG=2run python -m scripts.s263_fall_cases moderates  -> the same cases with the REFS step allowed to change Moderates (tables without the scored month)"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
import json
import sys

import numpy as np

from ero import config as C, grid

L, la, lo, D = grid.land_mask(), grid.LAT2D, grid.LON2D, C.PROCESSED / "s263"
init = lambda v, d: f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(d - 1):%Y%m%d}"
BOX = {"E-central / SE Florida": (25, 31, -83, -79), "California": (32.5, 41, -124.5, -115), "S / central California": (32.5, 38, -123, -115), "NC coast / SE Virginia": (33.6, 37.2, -79, -75.5),
       "Delaware - NJ - NYC": (38.5, 41.5, -75.8, -73), "SE Arizona": (31.2, 33.6, -112, -109), "Louisiana": (29, 33.1, -94, -89), "S / central Florida": (24.5, 28.5, -82.5, -80)}
CASES = [(20261118, "California"), (20261118, "E-central / SE Florida"), (20261119, "S / central California"), (20261119, "E-central / SE Florida"), (20261120, "E-central / SE Florida"),
         (20261125, "NC coast / SE Virginia"), (20261126, "Delaware - NJ - NYC"), (20261202, "SE Arizona"), (20261212, "Louisiana"), (20261213, "Louisiana"), (20261214, "S / central Florida")]


def build():
    from scripts import impact_overlay as IO, live_refs as T, refs_last as R, s251_west_coast as W, west_area as WA
    from scripts.s237_live_check import tested_refs, tested_rrfs
    f, G = np.load(C.PROCESSED / "s205" / "fall.npz"), W._falls()[0]
    model, out = json.loads(IO.MODEL.read_text()), {}
    T.START = "20260101"
    T.signal.__globals__["refs"] = lambda t, lo_, hi, need, end: tested_refs(f"{t:%Y%m%d}", f"{t:%H}", next(r for r, h in R.HOURS.items() if h == (lo_, hi, need)))
    T.signal.__globals__["rrfs"] = lambda t, f0, s, end: tested_rrfs(s, t.hour == 12, next(int(r[1]) for r, h in T.FIRST.items() if h == f0 and (r[0] == "m") == (t.hour == 12)))
    for s in sorted({init(v, d) for v, _ in CASES for d in range(1, 6)}):
        sh = {d: f[f"LIVE_impactov_{s}_{d}"].astype(np.float32) for d in range(1, 6) if f"LIVE_impactov_{s}_{d}" in f.files}
        val = {d: int(f"{dt.datetime.strptime(s, '%Y%m%d') + dt.timedelta(d - 1):%Y%m%d}") for d in sh}
        for d in sh:
            out[f"before_{s}_{d}"] = sh[d]
        f5 = next((p for p in (C.PROCESSED / "sev5_inputs" / f"{s}.npz", W.D / "sev5" / f"{s}.npz") if p.exists()), None)
        fi, west = C.PROCESSED / "gefs_refcst_ingr" / f"opi_{s}.npz", "no inputs"
        k3 = [d for d in (1, 2, 3) if d in sh and (val[d], d) in G]
        if f5 is not None and fi.exists() and k3:
            inp = (dict(np.load(f5)), dict(np.load(fi)), WA.recent_rain(s, C.PROCESSED / "st4_cell_daily.npz"))
            n, _, rec = WA.step(s, {d: sh[d] for d in k3}, {d: G[val[d], d][1] for d in k3}, {d: G[val[d], d][0] for d in k3}, {d: val[d] for d in k3}, model, None, inp, (True, False, False, True, True))
            west = [rec[str(d)].get("error", "ok") for d in k3]
            sh.update(n)
        n, _, rec = T.step(s, sh, val, None, None)
        print(s, "West Coast step", west, "| REFS step", [rec.get(str(d), {}).get("source") or rec.get(str(d), {}).get("reason") for d in (1, 2, 3)], flush=True)
        for d in n:
            out[f"west_{s}_{d}"], out[f"now_{s}_{d}"] = sh[d], n[d]
    D.mkdir(exist_ok=True)
    np.savez_compressed(D / "now.npz", **out)


def table():
    from scripts.s251_west_coast import _falls
    from scripts.s200_score import truth
    z, P, W = np.load(D / "now.npz"), _falls()[1], truth()[2]
    G = np.load(C.PROCESSED / "s251d" / "live_fall.npy", allow_pickle=True).item()   # the map's impact-scale outlook of each run, as on the site 12/23
    get = lambda w, i, d: G[i, d]["fg_imp"] if w == "site" else z[f"{w}_{i}_{d}"]
    for v, n in CASES:
        a, b, c, e = BOX[n]
        m = L & (la >= a) & (la <= b) & (lo >= c) & (lo <= e)
        p = P[v][m]
        print(f"{v} {n}: {m.sum()} boxes, PP Marginal/Slight/Moderate {[int((p == k).sum()) for k in (1, 2, 3)]}, warned {int((W[v][m] > 0).sum())}")
        for d in (5, 4, 3, 2, 1):
            o = []
            for w in ("site", "before", "now"):
                g = np.nan_to_num(np.asarray(get(w, init(v, d), d), float))[m]
                r, s, q = (g >= t - 1e-6 for t in (.05, .15, .40))
                o.append(f"{w} Mg {r.sum()}({(r & (p >= 1)).sum()}) S {s.sum()}({(s & (p >= 2)).sum()}) Md {q.sum()}({(q & (p >= 3)).sum()}) {g.max():.2f}")
            print(f"   Day {d}: ", " | ".join(o))


def moderates():
    """Arm Z1 of section 227 (Moderates included) on the cases: exploratory, the decision waits for days after these (HANDOFF: end of March 2027)."""
    from scripts import refs_last as R
    from scripts.s200_score import truth
    from scripts.s237_live_check import tested_refs, tested_rrfs
    from scripts.s251_west_coast import _falls
    z, P, W, tot = np.load(D / "now.npz"), _falls()[1], truth()[2], {}
    T = {}
    for run in ("d1", "o2", "o3"):
        q = np.load(R.PART / f"part_{run}.npz")
        V = [int(v) for v in q["V"]]
        for m in sorted({v // 100 for v, _ in CASES}):
            k = np.array([v // 100 != m for v in V])
            T[run, m] = {f"{run}_{n}": x for n, x in R.tables(q["P"][k].astype(float), q["F"][k].astype(float), [v for v, t in zip(V, k) if t], q["R"][k].astype(float)).items()}
    for v, n in CASES:
        a, b, c, e = BOX[n]
        m, o = L & (la >= a) & (la <= b) & (lo >= c) & (lo <= e), []
        for d, run in ((3, "o3"), (2, "o2"), (1, "d1")):
            s = init(v, d)
            r, f = tested_refs(s, "00", run) if d < 3 else None, tested_rrfs(s, False, d)
            kw = dict(signal=r, source="refs", fill=f) if r is not None else dict(signal=f, source="rrfs")
            new = np.nan_to_num(R.apply(run, z[f"west_{s}_{d}"], valid=v, moderates=True, model=T[run, v // 100], **kw))
            for w, g in (("now", np.nan_to_num(z[f"now_{s}_{d}"].astype(float))), ("REFS on Moderates", new)):
                k = m & (g >= .40 - 1e-6)
                i = np.array([k.sum(), (k & (P[v] >= 3)).sum(), (k & (P[v] >= 2)).sum(), (k & (W[v] > 0)).sum()])
                tot[w] = tot.get(w, 0) + i
                o.append(f"{'now' if w == 'now' else 'with'} {i[0]} ({i[1]} right)")
        print(f"{v} {n} (PP Moderate {(m & (P[v] >= 3)).sum()}): Day 3 {o[0]} -> {o[1]} | Day 2 {o[2]} -> {o[3]} | Day 1 {o[4]} -> {o[5]}")
    for w, i in tot.items():
        print(f"{w}: {i[0]} Moderate boxes, {i[1]} right, {i[2]} at least Slight in PP, {i[3]} warned")


if __name__ == "__main__":
    {"build": build, "table": table, "moderates": moderates}[sys.argv[1]]()
