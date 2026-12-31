"""Section 322: do low forecast 6-hour rates mark East cool-season Moderates that are only Slights (VALIDATION.md 322, plan committed first).
    V2A_TAG=2run python -m scripts.s322_steady_rain pull    -> data/processed/s322/rain.npz (GEFS Days 1-3, HRRR Day 1; East boxes)
    V2A_TAG=2run python -m scripts.s322_steady_rain         -> output/s322.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, gefs
from scripts.s306_storms import L, N8, REG

D, PR = C.PROCESSED / "s322", C.PROCESSED
LAST, MONTHS = 20261219, (10, 11, 12, 1, 2, 3, 4)
day = lambda t: dt.date(t // 10000, t // 100 % 100, t % 100)
num = lambda d: int(f"{d:%Y%m%d}")
DAYS = [t for k in range((day(LAST) - dt.date(2021, 10, 1)).days + 1) if (t := num(dt.date(2021, 10, 1) + dt.timedelta(k))) // 100 % 100 in MONTHS]


def one(t):
    """{source: (24-h rain, largest 6-h rain)} in inches on the East boxes, valid day t; g1-g3 GEFS by lead, h1 HRRR 00Z."""
    from scripts.build_sev_inputs import window
    o = {}
    for d in (1, 2, 3):
        i = day(t) - dt.timedelta(d - 1)
        try:
            c = gefs.load_cycle(dt.datetime(i.year, i.month, i.day), ext=True)
            w = window(c["mem_apcp"][:5], [int(f) for f in c["fhrs"]], d)
        except (FileNotFoundError, OSError, KeyError):
            w = None
        if w is not None:
            w = np.asarray(w, np.float32) / 25.4
            o[f"g{d}"] = np.stack([w.sum(1).mean(0), w.max(1).mean(0)])[:, REG]
    p = next((q for q in (PR / n / f"hrrr_d1_{t}.npz" for n in ("hrrr", "hrrr_s212", "hrrr_live")) if q.exists()), None)
    if p is not None:
        with np.load(p) as z:
            if f"{t}00_mean" in z.files:
                m = z[f"{t}00_mean"].astype(np.float32) / 25.4
                if np.isfinite(m[:, REG]).all():
                    o["h1"] = np.stack([m.sum(0), np.stack([m[k:k + 6].sum(0) for k in range(19)]).max(0)])[:, REG]
    return t, o


def pull():
    D.mkdir(exist_ok=True)
    A = {k: np.full((len(DAYS), 2, int(REG.sum())), np.nan, np.float32) for k in ("g1", "g2", "g3", "h1")}
    with ProcessPoolExecutor(4) as ex:
        for n, (_, o) in enumerate(ex.map(one, DAYS, chunksize=8)):
            for k, a in o.items():
                A[k][n] = a
    np.savez_compressed(D / "rain.npz", v=np.array(DAYS), **A)
    print({k: int(np.isfinite(a[:, 0, 0]).sum()) for k, a in A.items()}, "of", len(DAYS), "days")


def areas(g, least=4):
    lab, n = ndi.label(g, N8)
    return [m for h in range(1, n + 1) if (m := lab == h).sum() >= least]


def main():
    from scripts.s253_ne_moderates import full_truth
    from scripts.s279_east_options import samples
    out = []
    def say(s=""):
        out.append(s)
        print(s, flush=True)
        (C.OUTPUT / "s322.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    P, z = full_truth(), np.load(D / "rain.npz")
    at, R = {int(t): n for n, t in enumerate(z["v"])}, {k: z[k] for k in ("h1", "g1", "g2", "g3")}
    def field(k, t):
        g = np.zeros((2, *L.shape))
        if t not in at or not np.isfinite(R[k][at[t], 0]).all():
            return None
        g[:, REG] = R[k][at[t]]
        return g
    # A: storm days
    cuts = {}
    say("A. storm days (25+ East boxes with 1.25 in forecast): lowest 18% of the 6-hour rate against the rest, share with a PP Moderate (4+ boxes)")
    for k in R:
        S = []
        for t in at:
            f = field(k, t)
            if f is None or t not in P:
                continue
            m = REG & (f[0] >= 1.25)
            if m.sum() >= 25:
                S.append((f[1][m].mean(), f[0][m].mean(), ((P[t] >= 3) & ndi.binary_dilation(m, N8) & REG).sum() >= 4))
        S = np.array(S, float)
        c, q = np.quantile(S[:, 0], .18), np.quantile(S[:, 1], .18)
        cuts[k] = c
        s = lambda m: f"{S[m, 2].sum():.0f} of {m.sum()} ({S[m, 2].mean():.0%})"
        say(f"  {k}: {len(S)} days; rate under {c:.2f} in: {s(S[:, 0] < c)}, above: {s(S[:, 0] >= c)} | 24-h rain under {q:.2f} in: {s(S[:, 1] < q)}, above: {s(S[:, 1] >= q)}")
    # B: finished maps
    rows = []
    for d in (1, 2, 3):
        k = "h1" if d == 1 else f"g{d}"
        for n, days in samples(d).items():
            for v, g in days if n != "copy2" else []:
                f = field(k, v) if v <= LAST else None
                if f is None:
                    continue
                g, pp = np.nan_to_num(np.asarray(g, float)), (P[v] >= 3) & REG
                near = ndi.binary_dilation(pp, N8)
                for a in areas((g >= .40 - 1e-6) & REG):
                    w = ndi.binary_dilation(a, N8, iterations=3) & REG & (f[0] >= 1.25)
                    w = w if w.any() else a
                    rows.append((d, {"fresh": 0, "copy": 1, "ours": 2}[n], v, a.sum(), (a & pp).sum(), (a & near).any(), f[1][w].mean(), f[0][w].mean(), g[a].mean(), cuts[k]))
    A = np.array(rows, float)
    np.save(D / "areas.npy", A)
    lead, own, n, r, ok, rate = A[:, 0], A[:, 1] == 2, A[:, 3], A[:, 4], A[:, 5] > 0, A[:, 6]
    drop = rate < A[:, 9]
    def lowest(x):
        m = np.zeros(len(A), bool)
        for d in (1, 2, 3):
            q = np.flatnonzero(lead == d)
            m[q[np.argsort(x[q], kind="stable")[:drop[q].sum()]]] = True
        return m
    gain = lambda m: (n - r)[m].sum() - r[m].sum()
    def line(t, k, m):
        a, b = k & m, k & ~m
        say(f"  {t:26s} areas {k.sum()}, dropped {a.sum()}: right {ok[a].sum()} ({ok[a].mean() if a.any() else 0:.0%}) against {ok[b].mean() if b.any() else 0:.0%} of those kept; boxes gone: {(n - r)[a].sum():.0f} of {(n - r)[k].sum():.0f} wrong, {r[a].sum():.0f} of {r[k].sum():.0f} right")
    all_ = np.ones(len(A), bool)
    say(f"\nB. Moderate areas of 4+ boxes on finished maps, East, October-April; cutoffs {', '.join(f'{k} {c:.2f} in' for k, c in cuts.items())}")
    line("ALL LEADS", all_, drop)
    for d in (1, 2, 3):
        line(f"Day {d}", lead == d, drop)
    line("older maps", ~own, drop)
    line("our own maps", own, drop)
    say("\ncontrols, the same number of areas per lead")
    M = {"24-hour rain": lowest(A[:, 7]), "map probability": lowest(A[:, 8])}
    for k, m in M.items():
        line(k, all_, m)
    rng = np.random.default_rng(0)
    rand = np.array([gain(lowest(rng.random(len(A)))) for _ in range(2000)])
    say(f"\nwrong minus right boxes removed: rate {gain(drop):.0f}, " + ", ".join(f"{k} {gain(m):.0f}" for k, m in M.items()) + f", random {rand.mean():.0f} (95% range {np.quantile(rand, .025):.0f} to {np.quantile(rand, .975):.0f})")
    a, b = ok[drop].mean() if drop.any() else 1, ok[~drop].mean()
    w, x = (n - r)[drop].sum() / (n - r).sum(), r[drop].sum() / r.sum()
    say(f"mark 1 {'met' if a <= b / 2 else 'NOT met'} ({a:.0%} against {b:.0%}); mark 2 {'met' if w >= .15 and x <= .05 else 'NOT met'} ({w:.0%} of the wrong, {x:.0%} of the right boxes); mark 3 {'met' if gain(drop) > max(*(gain(m) for m in M.values()), rand.mean()) else 'NOT met'}; "
        f"mark 4 {'met' if all(gain(drop & (lead == d)) >= 0 for d in (1, 2, 3)) else 'NOT met'} ({', '.join(f'Day {d} {gain(drop & (lead == d)):.0f}' for d in (1, 2, 3))})")


if __name__ == "__main__":
    pull() if sys.argv[1:] == ["pull"] else main()
