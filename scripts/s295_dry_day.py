"""Section 295: no Day 1 Marginal or Slight where no model has rain in or next to the box (VALIDATION.md 295, plan committed first).
    V2A_TAG=2run python -m scripts.s295_dry_day gather | score | higher | replay     -> data/processed/s295/rain.npz, output/s295.txt, s295b.txt
    replay = the live step (scripts/dry_day.py) on our own past maps from the real inputs, against the scored boxes; writes nothing"""
import os
import sys

os.environ.setdefault("V2A_TAG", "2run")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s268_ceiling import IX, IY, L

PR, D = C.PROCESSED, C.PROCESSED / "s295"
T = (.05, .10, .15, .20, .25)
SEEN = 20251001   # the first look used our maps from here on


def wettest(v):
    """Largest 24-h amount (inches) of any model in the box and its eight neighbors, land boxes; None without the GEFS or the HRRR."""
    from scripts.s271_longset import hr
    from scripts.s273_copy import fields
    f, h = PR / "sev5_inputs" / f"{v}.npz", hr(v)[1]
    if not f.exists() or h is None:
        return v, None, 0
    with np.load(f) as z:
        if "1_g5_mean24_in" not in z.files:
            return v, None, 0
        x = [np.nan_to_num(z["1_g5_mean24_in"].astype(float)), np.nan_to_num(np.expm1(h[0].astype(float))) / 25.4]
    a = fields((v, 1))[1][0]
    if np.isfinite(a).any():
        g = np.zeros(L.shape)
        g[IY, IX] = np.nan_to_num(a) / 25.4
        x.append(g)
    return v, ndi.maximum_filter(np.max(x, 0), 3)[L].astype(np.float32), len(x)


def gather():
    from concurrent.futures import ProcessPoolExecutor
    D.mkdir(exist_ok=True)
    V = [int(v) for v in np.load(PR / "s292" / "days.npz")["v"]]
    with ProcessPoolExecutor(4) as ex:
        r = [q for q in ex.map(wettest, V, chunksize=20) if q[1] is not None]
    np.savez(D / "rain.npz", v=np.array([q[0] for q in r]), wet=np.stack([q[1] for q in r]), n=np.array([q[2] for q in r]))
    w = np.stack([q[1] for q in r])
    print("days", len(r), "of", len(V), "| models per day", np.unique([q[2] for q in r], return_counts=True), "| 50 / 90 / 99% of the wettest amount (in)", np.percentile(w, [50, 90, 99]).round(2))


def table():
    """Maps, wettest amount, warnings / flash flood reports, any flood report, weeks and groups on the days with everything."""
    z, m, y = np.load(D / "rain.npz"), np.load(PR / "s283" / "maps_1.npz"), np.load(PR / "s292" / "days.npz")
    at, yt = {int(v): i for i, v in enumerate(m["v"])}, {int(v): i for i, v in enumerate(y["v"])}
    V = [int(v) for v in z["v"] if int(v) in at and int(v) in yt]
    k, own, cp = [at[v] for v in V], m["own"], m["copy"]
    g = np.where(np.isfinite(own[k]), own[k], cp[k])
    wet = z["wet"][[i for i, v in enumerate(z["v"]) if int(v) in at and int(v) in yt]]
    yi = [yt[v] for v in V]
    hit = (y["ffw"][yi].astype(bool) | y["flash"][yi].astype(bool))[:, L]
    rep = y["rep"][yi].astype(bool)[:, L]
    V = np.array(V)
    on = (g >= .05 - 1e-6) & (g < .40 - 1e-6)
    mon, yr = V // 100 % 100, V // 10000 - (V // 100 % 100 < 7)
    wk = (np.array([np.datetime64(f"{v // 10000}-{v // 100 % 100:02d}-{v % 100:02d}") for v in V]).astype(int)) // 7
    cool, east = np.isin(mon, (10, 11, 12, 1, 2, 3, 4)), grid.LON2D[L] >= -95
    return V, g, on, wet, hit, rep, wk, yr, cool, east, int(np.isfinite(own[k][:, 0]).sum())


def score():
    out = []
    say = lambda s="": (print(s), out.append(str(s)))
    V, g, on, wet, hit, rep, wk, yr, cool, east, mine = table()
    say(f"Day 1 maps {len(V)} ({V[0]}-{V[-1]}), our own {mine}; Marginal / Slight boxes {int(on.sum())}, with a warning or flash flood report {int((on & hit).sum())}")
    rng = np.random.default_rng(295)
    for name, tm, sp in (("East, October-April", cool, east), ("East, May-September", ~cool, east), ("West, October-April", cool, ~east), ("West, May-September", ~cool, ~east)):
        G = on & tm[:, None] & sp
        say(f"\n{name}: Marginal / Slight boxes {int(G.sum())}, {100 * (G & hit).sum() / max(G.sum(), 1):.1f}% with a warning or report")
        for lab, keep in (("all days", V > 0), ("before 2025-10 (not seen)", V < SEEN)):
            for t in T:
                b = G & (wet < t) & keep[:, None]
                n, h = b.sum(1), (b & hit).sum(1)
                N, H = int(n.sum()), int(h.sum())
                u = np.unique(wk[keep])
                nn, hh = np.array([n[wk == w].sum() for w in u]), np.array([h[wk == w].sum() for w in u])
                i = rng.integers(0, len(u), (4000, len(u)))
                s, d = hh[i].sum(1), nn[i].sum(1)
                up = np.percentile(np.where(d > 0, s / np.maximum(d, 1), 0), 95) if N else np.nan
                by = {int(q): (int(n[yr == q].sum()), int(h[yr == q].sum())) for q in np.unique(yr)}
                lost = H / max((G & hit & keep[:, None]).sum(), 1)
                marks = [N >= 40 and (n > 0).sum() >= 10, up < .05, all(c / a < .05 for a, c in by.values() if a >= 20), lost < .005]
                say(f"  {lab:26s} <{t:.2f} in: {N:5d} boxes on {int((n > 0).sum()):3d} days ({int((b & (g >= .15 - 1e-6)).sum())} Slight) | warning / report {H} ({100 * H / max(N, 1):.1f}%, up to {100 * up:.1f}%) | any flood report {int((b & rep).sum())} | lost {100 * lost:.2f}% | "
                    f"years {' '.join(f'{q}:{c}/{a}' for q, (a, c) in by.items() if a)} | marks {''.join('Y' if q else 'n' for q in marks)}{'  PASS' if all(marks) else ''}")
                if name.startswith("East, O") and t == T[-1] and keep.all():
                    for j, c in zip(*np.where(b & hit)):
                        say(f"      hit {V[j]} {grid.LAT2D[L][c]} {grid.LON2D[L][c]} wettest {wet[j, c]:.2f} in, chance {g[j, c]:.2f}")
    (C.OUTPUT / "s295.txt").write_text("\n".join(out), encoding="utf-8")


def upper(h, n, wk, keep, rng):
    """95% upper bound of hits / boxes, whole weeks drawn 4000 times."""
    u = np.unique(wk[keep])
    nn, hh = np.array([n[wk == w].sum() for w in u]), np.array([h[wk == w].sum() for w in u])
    i = rng.integers(0, len(u), (4000, len(u)))
    a, b = hh[i].sum(1), nn[i].sum(1)
    return float(np.percentile(np.where(b > 0, a / np.maximum(b, 1), 0), 95))


def higher():
    """295b: the East from October to April at .30 to .70 in."""
    out = []
    say = lambda s="": (print(s), out.append(str(s)))
    V, g, on, wet, hit, rep, wk, yr, cool, east, mine = table()
    G, rng = on & cool[:, None] & east, np.random.default_rng(295)
    for lab, keep in (("all days", V > 0), ("before 2025-10", V < SEEN)):
        for t in np.arange(.25, .701, .05).round(2):
            b = G & (wet < t) & keep[:, None]
            a = b & (wet >= .25)
            n, h, na, ha = b.sum(1), (b & hit).sum(1), a.sum(1), (a & hit).sum(1)
            by = {int(q): (int(n[yr == q].sum()), int(h[yr == q].sum())) for q in np.unique(yr)}
            lost = h.sum() / (G & hit & keep[:, None]).sum()
            up, ua = upper(h, n, wk, keep, rng), upper(ha, na, wk, keep, rng) if na.sum() else 0.0
            marks = [n.sum() >= 40 and (n > 0).sum() >= 10, up < .05, all(c / k < .05 for k, c in by.values() if k >= 20), lost < .005, ua < .05]
            say(f"{lab:15s} <{t:.2f} in: {n.sum():5d} boxes on {(n > 0).sum():3d} days, {int((b & (g >= .15 - 1e-6)).sum())} Slight | warning / report {h.sum()} ({100 * h.sum() / n.sum():.1f}%, up to {100 * up:.1f}%) on {(h > 0).sum()} days | "
                f"added over .25: {ha.sum()} of {na.sum()} (up to {100 * ua:.1f}%) | lost {100 * lost:.2f}% | {' '.join(f'{q}:{c}/{k}' for q, (k, c) in by.items() if k)} | {''.join('Y' if q else 'n' for q in marks)}{'  PASS' if all(marks) else ''}")
    (C.OUTPUT / "s295b.txt").write_text("\n".join(out), encoding="utf-8")


def replay():
    from scripts import dry_day as DD
    V, g, on, wet, hit, rep, wk, yr, cool, east, mine = table()
    S = np.load(PR / "s251d" / "stages.npz")
    n = days = boxes = same = other = 0
    for k in S.files:
        if not (k.startswith("fin_") and k.endswith("_1")):
            continue
        v = int(k.split("_")[1])
        if v // 100 % 100 not in DD.MONTHS or v not in V or not (PR / "v20_inputs_2run" / f"{v}.npz").exists():
            continue
        i = int(np.flatnonzero(V == v)[0])
        m0 = S[k].astype(np.float32)
        w, _ = DD.rain(f"{v}", v20=PR / "v20_inputs_2run")
        g1, m = DD.clear(m0, w)
        a, b = np.nan_to_num(m0), np.nan_to_num(g1)
        n += 1
        days += bool(m.any())
        boxes += int(m.sum())
        same += int(np.array_equal(m[L], (on[i] & cool[i] & east & (wet[i] < DD.LIMIT))))
        other += int((a != b)[~m].sum() + (a[m] >= .40).sum() + (grid.LON2D[m] < -95).sum())
    print(f"own Day 1 maps October-April {n}: changed on {days} days, {boxes} boxes; the same boxes as scored on {same} of {n}; changes outside the rule {other}")


if __name__ == "__main__":
    {"gather": gather, "score": score, "higher": higher, "replay": replay}[sys.argv[1]]()
