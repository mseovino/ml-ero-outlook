"""Section 249: northern California cool-season Moderates only with a sign of serious flooding (VALIDATION.md 249, pre-registered).
    V2A_TAG=2run python -m scripts.s249_ca_moderates pull     GEFS-mean CAPE / soil / rain for the runs that drew one -> data/processed/s249/gate.npz
    V2A_TAG=2run python -m scripts.s249_ca_moderates score    -> output/s249.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ero import config as C, grid
from scripts import east_cool as EC
from scripts.impact_overlay import MODEL, day_rules
from scripts.s182_mdt_source import unremap

D = C.PROCESSED / "s249"
D.mkdir(exist_ok=True)
L = grid.land_mask()
CA = L & (grid.LAT2D >= 36.0) & (grid.LAT2D <= 41.5) & (grid.LON2D <= -120.0)
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
plus = lambda v, k: int((dt.datetime.strptime(str(v), "%Y%m%d") + dt.timedelta(days=k)).strftime("%Y%m%d"))
cat = lambda g: np.digitize(np.nan_to_num(g), [0.05, 0.15, 0.40 - 1e-6, 0.70])
mod = lambda g: CA & (np.nan_to_num(g) >= .40 - 1e-6) & (np.nan_to_num(g) < .70)


def maps():
    """{"a" / "b": {(valid, day): finished map}}, cool season only."""
    z = np.load(C.PROCESSED / "s238" / "maps_T_s0.npz")
    a = {tuple(map(int, k.split("_"))): z[k] for k in z.files}
    b = {}
    for q in sorted((C.PROCESSED / "s198" / "replay" / "LIVE").iterdir()):
        for d in range(1, 6):
            f = q / f"day{d}_impactov.npz"
            if f.exists() and q.name >= "20261014":
                b[plus(q.name, d - 1), d] = np.load(f)["prob"]
    y = np.load(C.PROCESSED / "s205" / "fall.npz")
    for m in y.files:
        if m.startswith("LIVE_impactov_"):
            i, d = m.split("_")[2:]
            b[plus(i, int(d) - 1), int(d)] = y[m]
    ok = lambda v, lo, hi: lo <= v <= hi and v // 100 % 100 in COOL
    return {"a": {k: g for k, g in a.items() if ok(k[0], 20251001, 20260531)}, "b": {k: g for k, g in b.items() if ok(k[0], 20261015, 20261219)}}


def one(k):
    from ero import gefs
    v, d = k
    i, f0 = plus(v, 1 - d), (d - 1) * 24 + 12
    key = {n: gefs.MEAN_FIELDS[n] for n in ("cape", "soilw", "apcp")}
    try:
        got = [gefs.fetch_fields(dt.datetime.strptime(str(i), "%Y%m%d"), "geavg", f, {n: key[n] for n in (("cape", "soilw") if f == f0 else ("cape", "apcp"))}) for f in (f0 + h for h in (0, 6, 12, 18, 24))]
        return k, np.stack([np.nanmax([np.asarray(g["cape"], float) for g in got], 0), np.asarray(got[0]["soilw"], float), sum(np.asarray(g["apcp"], float) for g in got[1:]) / 25.4])
    except Exception as e:
        print(k, str(e)[:120], flush=True)
        return k, None


def pull():
    M = maps()
    ks = sorted({k for p in M.values() for k, g in p.items() if mod(g).any()} | {(20261226, 3)})
    p = D / "gate.npz"
    o = dict(np.load(p)) if p.exists() else {}
    todo = [k for k in ks if f"{k[0]}_{k[1]}" not in o]
    with ThreadPoolExecutor(6) as ex:
        for k, x in ex.map(one, todo):
            if x is not None:
                o[f"{k[0]}_{k[1]}"] = x.astype(np.float32)
    np.savez_compressed(p, **o)
    print(f"{len(ks)} maps with a Moderate in scope, {len(o)} with inputs", flush=True)


def variants(g, d, x, t, q80):
    m, n = mod(g), {}
    keep_r = np.nan_to_num(unremap(np.asarray(g, float), t)) >= .40 - 1e-6
    keep_g = np.ones(L.shape, bool) if x is None else ~((x[0] < EC.CAPE_MIN) & (x[1] < q80))   # NaN -> unchanged
    for a, k in (("R", keep_r), ("G", keep_g), ("RG", keep_r & keep_g), ("CAP", np.zeros(L.shape, bool))):
        n[a] = np.where(m & ~k, .39, g)
    return n


def score():
    from scripts.s124_pp import pp_backtest
    from scripts.s200_score import truth
    from scripts.s206_unseen_fall import pps
    M, x, out = maps(), np.load(D / "gate.npz"), []
    _, UR, W = truth()
    model, q80 = json.loads(MODEL.read_text()), np.load(EC.SOIL_Q80)["q80"]
    P = {"a": {int(v): np.where(p > 4, 0, p) for v, p in pp_backtest(sorted({k[0] for k in M["a"]})).items()}, "b": pps()}
    A = ("live", "R", "G", "RG", "CAP")
    for s, lab in (("a", "BACKTEST Oct 2025 - May 2026"), ("b", "CHECK, fall 2026 (provisional PP)")):
        ks = sorted(k for k in M[s] if k[0] in P[s])
        T, rows = {n: np.zeros(5) for n in A}, []
        for k in ks:
            g, p = M[s][k], np.asarray(P[s][k[0]]).astype(int)
            gx = x[f"{k[0]}_{k[1]}"] if f"{k[0]}_{k[1]}" in x.files else None
            V = {"live": g, **variants(g, k[1], gx, day_rules(model, k[1])[0], q80)}
            m, w = mod(g), W.get(k[0], np.zeros_like(L))
            for n in A:
                f = CA & (np.nan_to_num(V[n]) >= .40 - 1e-6)
                T[n] += [(f & (p >= 3)).sum(), f.sum(), (CA & (p >= 3)).sum(), (f & w).sum(), (f & (p < 2)).sum()]
            if m.any():
                rows.append((k, int(m.sum()), {n: np.abs(cat(V[n]) - p)[m].mean() for n in A}, {n: (int(mod(V[n]).sum()), int((mod(V[n]) & (p >= 3)).sum())) for n in A},
                             int((CA & (p >= 3)).sum()), int((m & w).sum()), None if gx is None else (float(np.nanmax(gx[0][m])), float(np.nanmean(gx[1][m] >= q80[m])), float(np.nanmean(gx[2][m])))))
        days = sorted({r[0][0] for r in rows})
        od = [dt.datetime.strptime(str(v), "%Y%m%d").toordinal() for v in days]
        ev = np.cumsum([0] + [int(b - a > 1) for a, b in zip(od, od[1:])]) if days else []
        E = {n: np.array([np.mean([r[2][n] for r in rows if ev[days.index(r[0][0])] == e]) for e in range(ev[-1] + 1)]) for n in A} if days else {}
        out.append(f"{lab}: {len(ks)} maps, {len(rows)} with a Moderate in scope, {len(E.get('live', []))} events")
        for n in A:
            h, f, o, w, fa = T[n]
            e = E[n]
            out.append(f"  {n:4s} event score {e.mean():.2f} (better {int((e < E['live'] - 1e-9).sum())}, same {int((abs(e - E['live']) <= 1e-9).sum())}, worse {int((e > E['live'] + 1e-9).sum())}) | Moderate cells {f:.0f}, PP Moderate hits {h:.0f} ({h / max(f, 1):.0%}), kept {h / max(T['live'][0], 1):.0%}, CSI {h / max(f + o - h, 1):.3f}, PP below Slight {fa:.0f}, warned cells inside {w:.0f}")
        out.append("  valid / day: live cells -> R / G / RG | hits live -> R / G / RG | PP Moderate cells in scope | warned | CAPE max, share wet, rain in")
        for r in rows:
            c = r[3]
            out.append(f"   {r[0][0]} D{r[0][1]} ev{ev[days.index(r[0][0])]}: {c['live'][0]} -> {c['R'][0]} / {c['G'][0]} / {c['RG'][0]} | {c['live'][1]} -> {c['R'][1]} / {c['G'][1]} / {c['RG'][1]} | {r[4]} | {r[5]} | " + ("no inputs" if r[6] is None else "%.0f, %.0f%%, %.1f" % (r[6][0], 100 * r[6][1], r[6][2])))
    print("\n".join(out))
    (C.OUTPUT / "s249.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"pull": pull, "score": score}[sys.argv[1]]()
