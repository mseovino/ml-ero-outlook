"""Section 294: is the West too hot, too small or about right on PP v5.5, by area and lead; storm after storm; the parked Days 4-5 raise (VALIDATION.md 294, plan first).
    python -m scripts.s294_west_check maps | sizes | series | raise | leads | north"""
import os

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from scripts import impact_overlay as IO, s251_west_coast as S, west_area as WA
from scripts.s268_ceiling import L, PR, C, day, warm
from scripts.s277_west_check import unmap

D, E, LAST = PR / "s294", 1e-6, 20261217
NAMES = {1: "Los Angeles / San Diego", 2: "Bay Area", 3: "Rest of N California", 4: "Central coast / San Joaquin", 5: "Deserts", 6: "W Oregon / Washington", 7: "E Oregon / Washington", 8: "Interior West"}
GROUPS = [("California", (1, 2, 3, 4, 5)), ("Oregon / Washington", (6, 7)), *((NAMES[k], (k,)) for k in range(1, 9))]
LINES = {"Marginal+": (.05, 1), "Slight+": (.15, 2), "Moderate+": (.40, 3)}
SETS = {"W": "winter 2025-26, ours", "F": "this fall, ours", "C": "winter 2024-25, copy", "S": "winters 2021-24, stand-in"}


def area():
    """The seven areas of 251 and 8 for the rest of the West, on the 53 x 119 grid."""
    reg = np.array(json.loads(IO.MODEL.read_text())["cell_region"], object).reshape(L.shape).astype(str)
    a = np.asarray(np.load(WA.FIT)["area"]).reshape(L.shape).astype(int)
    return np.where((a == 0) & np.isin(reg, ("Pacific", "WEST other")) & L, 8, np.where(L, a, 0))


def maps():
    """Our own maps with the western rules as live, without the REFS step -> s294/own.npz ('<valid>_<day>')."""
    D.mkdir(exist_ok=True)
    model, F = json.loads(IO.MODEL.read_text()), dict(np.load(WA.FIT))
    ar, o = np.asarray(F["area"]).reshape(L.shape), {}
    for d in range(1, 6):
        if d >= 4:
            for (v, k), (_, _, f) in {**S._bases(), **S._falls()[0]}.items():
                if k == d and v <= LAST:
                    o[f"{v}_{d}"] = np.nan_to_num(f)
            continue
        t = IO.day_rules(model, d)[0]
        R, M, _ = S.prepare(d)
        for (v, _), (_, cal, fin) in M.items():
            if v > LAST:
                continue
            r, g = np.flatnonzero(R["v"] == v), np.nan_to_num(np.asarray(fin, float))
            if len(r):
                post = np.nan_to_num(cal) if v >= 20261001 else IO.mdt_remap(np.nan_to_num(cal), t)
                G = np.full((3, L.size), np.nan)
                G[2, R["i"][r]] = R["La"][r]
                g = WA.la_high(WA.moderates(g, WA.scores(g, post, G, F[f"bars_{d}_0"], ar), ar, d, model, S.aifs_in(v, d)), G[2], ar)
            o[f"{v}_{d}"] = g
    np.savez_compressed(D / "own.npz", **{k: g.astype(np.float32) for k, g in o.items()})
    print("saved", len(o), "maps", {d: sum(k.endswith(f"_{d}") for k in o) for d in range(1, 6)})


def rows():
    """[(set, valid, day, map on land boxes, PP, flood label or None, warned or None)], October-May."""
    from scripts.s283_five_years import truths
    P, U, W = truths()
    out, z = [], np.load(D / "own.npz")
    for k in z.files:
        v, d = map(int, k.split("_"))
        if v in P and not warm(v):
            out.append(("W" if v < 20260601 else "F", v, d, z[k][L], P[v], U.get(v), W.get(v)))
    for d in (1, 2, 3):
        q = np.load(PR / "s283" / f"maps_{d}.npz")
        for v, c, real in zip(q["v"].tolist(), q["copy"], q["real"]):
            if not real and v in P and not warm(v):
                s = "C" if 20241001 <= v <= 20250531 else "S" if v < 20240601 else None
                if s:
                    out.append((s, v, d, c, P[v], U.get(v), W.get(v)))
    return out


def near(m):
    g = np.zeros(L.shape, bool)
    g[L] = m
    return ndi.maximum_filter(g, 3)[L]


def sizes():
    R, A, out = rows(), area()[L], []
    say = lambda s="": (print(s), out.append(s))
    n = {s: (len({r[1] for r in R if r[0] == s}), sum(r[0] == s and r[5] is None for r in R)) for s in SETS}
    say("Sets: " + "; ".join(f"{SETS[s]} {a} days ({b} maps without the flood label)" for s, (a, b) in n.items()))
    for ln, days in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        for li, (t, c) in LINES.items():
            say(f"\n== {ln}, {li}: drawn/PP | right in the box, in or next to it | PP boxes caught (in or next to ours) | flood label, warned share")
            for gn, ks in GROUPS:
                m, o, ratio = np.isin(A, ks), [], {}
                for s in SETS:
                    if s == "S" and c == 3 or ln == "Days 4-5" and s in "CS":
                        continue
                    q = np.zeros(8)
                    for r in R:
                        if r[0] == s and r[2] in days:
                            f, y = r[3] >= t - E, r[4] >= c
                            q[:5] += (f[m].sum(), y[m].sum(), (f & y)[m].sum(), (f & near(y))[m].sum(), (y & near(f))[m].sum())
                            if r[5] is not None and r[6] is not None:
                                q[5:] += ((f & r[5])[m].sum(), (f & r[6])[m].sum(), f[m].sum())
                    ratio[s] = q[0] / q[1] if q[1] >= 15 else None
                    o.append(f"{s} {q[0]:.0f}/{q[1]:.0f}={q[0] / max(q[1], 1):.2f} | {q[2] / max(q[0], 1):.0%}, {q[3] / max(q[0], 1):.0%} | {q[4] / max(q[1], 1):.0%} | {q[5] / max(q[7], 1):.0%}, {q[6] / max(q[7], 1):.0%}")
                a, b = ratio.get("W"), ratio.get("F")
                w = "too few PP boxes" if a is None or b is None else "TOO HOT" if min(a, b) > 1.25 else "TOO SMALL" if max(a, b) < .8 else "about right" if .8 <= min(a, b) and max(a, b) <= 1.25 else "mixed"
                say(f"  {gn:28s} {w:16s} " + "  ||  ".join(o))
    ca = np.isin(A, (1, 2, 3, 4, 5))
    say("\n== California days counted once, Slights: busts (8+ boxes drawn, none in or next to a PP Slight) and misses (8+ PP boxes, none of ours near)")
    for d in range(1, 6):
        for s in SETS:
            X = [(r[1], ((r[3] >= .15 - E) & ca).sum(), ((r[4] >= 2) & ca).sum(), ((r[3] >= .15 - E) & near(r[4] >= 2) & ca).sum()) for r in R if r[0] == s and r[2] == d]
            if X and not (d >= 4 and s in "CS"):
                b, e = [x[0] for x in X if x[1] >= 8 and not x[3]], [x[0] for x in X if x[2] >= 8 and not x[3]]
                say(f"  Day {d} {SETS[s]:26s} days with 8+ Slight boxes {sum(x[1] >= 8 for x in X)}, busts {len(b)} {b[:8]}; PP days with 8+ {sum(x[2] >= 8 for x in X)}, misses {len(e)} {e[:8]}")
    (C.OUTPUT / "s294_sizes.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def series():
    """B: California Slights, Days 1-3, by the number of wet days before."""
    from scripts.s283_five_years import truths
    P, A, out, R = truths()[0], area()[L], [], rows()
    ca = np.isin(A, (1, 2, 3, 4, 5))
    big = {v for v, p in P.items() if ((p >= 2) & ca).sum() >= 10}
    import datetime as dt
    before = lambda v, d: sum(int(f"{day(v) - dt.timedelta(k):%Y%m%d}") in big for k in range(1, 15))
    say = lambda s="": (print(s), out.append(s))
    for gn, ks in (("California", (1, 2, 3, 4, 5)), ("N and central (Bay, rest of N, central coast)", (2, 3, 4)), ("South (LA / San Diego, deserts)", (1, 5))):
        m = np.isin(A, ks)
        say(f"== {gn}, Slights, Days 1-3, by days with 10+ PP Slight boxes in California in the 14 days before")
        for s in SETS:
            o = []
            for lab, lo, hi in (("0", 0, 0), ("1-2", 1, 2), ("3+", 3, 99)):
                q, n = np.zeros(4), set()
                for r in R:
                    if r[0] == s and r[2] <= 3 and lo <= before(r[1], r[2]) <= hi:
                        f, y = r[3] >= .15 - E, r[4] >= 2
                        q += (f[m].sum(), y[m].sum(), (f & y)[m].sum(), (y & f)[m].sum())
                        if y[m].any():
                            n.add(r[1])
                o.append(f"{lab}: {q[0]:.0f}/{q[1]:.0f}={q[0] / max(q[1], 1):.2f}, right {q[2] / max(q[0], 1):.0%}, caught {q[3] / max(q[1], 1):.0%} ({len(n)} PP days)")
            say(f"  {SETS[s]:26s} " + " | ".join(o))
    (C.OUTPUT / "s294_series.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def lift():
    """C: the 194 raise (x1.5 inside .05-.39) on Days 4-5, California."""
    R, A, out = [r for r in rows() if r[2] >= 4], area()[L], []
    say = lambda s="": (print(s), out.append(s))
    csi = lambda q: q[..., 0] / np.maximum(q[..., 1] + q[..., 2] - q[..., 0], 1)
    for gn, ks in (("California", (1, 2, 3, 4, 5)), ("N and central (areas 2-4)", (2, 3, 4)), ("South (areas 1, 5)", (1, 5)), *((NAMES[k], (k,)) for k in range(1, 6))):
        m, marks = np.isin(A, ks), []
        for s in "WF":
            r = [x for x in R if x[0] == s]
            wk = np.unique([day(x[1]).toordinal() // 7 for x in r], return_inverse=True)[1]
            H, add, bet = np.zeros((len(r), 2, 3)), np.zeros(4), {}
            for j, (_, v, d, g, p, u, w) in enumerate(r):
                a = g >= .15 - E
                b = a | ((g >= .10 - E) & (g < .40 - E))
                y = p >= 2
                for i, f in enumerate((a, b)):
                    H[j, i] = (f & y & m).sum(), (f & m).sum(), (y & m).sum()
                n = b & ~a & m
                add += (n.sum(), (n & y).sum(), 0 if u is None else (n & u).sum(), 0 if u is None else n.sum())
                bet.setdefault(v, []).append(csi(H[j]))
            q = H.sum(0)
            c = np.stack([np.bincount(wk, H[:, i, k]) for i in range(2) for k in range(3)], 1).reshape(-1, 2, 3)
            b = csi(c[np.random.default_rng(0).integers(0, len(c), (4000, len(c)))].sum(1))
            lo = np.percentile(b[:, 1] - b[:, 0], 2.5)
            z = np.array([np.mean(x, 0) for x in bet.values()])
            up, dn = int((z[:, 1] > z[:, 0] + 1e-9).sum()), int((z[:, 1] < z[:, 0] - 1e-9).sum())
            marks.append((lo > 0, q[1, 1] / max(q[1, 2], 1) <= 1.25, add[1] >= add[0] / 3 and add[2] >= .15 * add[3], up > dn))
            say(f"{gn:28s} {SETS[s]:22s} drawn/PP {q[0, 1]:.0f} -> {q[1, 1]:.0f} of {q[0, 2]:.0f} ({q[0, 1] / max(q[0, 2], 1):.2f} -> {q[1, 1] / max(q[1, 2], 1):.2f}); right {q[0, 0]:.0f} -> {q[1, 0]:.0f}; CSI {csi(q)[0]:.3f} -> {csi(q)[1]:.3f} (2.5% bound {lo:+.3f}); added right {add[1] / max(add[0], 1):.0%}, flood label {add[2] / max(add[3], 1):.0%}; days better / worse {up} / {dn}")
        say(f"{'':28s} marks 1-4: " + " ".join("yes" if a and b else "NO" for a, b in zip(*marks)))
    (C.OUTPUT / "s294_raise.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def leads():
    """After the plan (exploratory): California by single lead."""
    R, A, out = rows(), area()[L], []
    for gn, ks in (("California", (1, 2, 3, 4, 5)), ("LA / San Diego", (1,)), ("Bay + rest of N", (2, 3))):
        m = np.isin(A, ks)
        for nm, t, c in (("Slight+", .15, 2), ("Moderate+", .40, 3)):
            for d in range(1, 6):
                o = []
                for s in SETS:
                    if s == "S" and c == 3 or d > 3 and s in "CS":
                        continue
                    q = np.zeros(5)
                    for r in R:
                        if r[0] == s and r[2] == d:
                            f, y = r[3] >= t - E, r[4] >= c
                            q += (f[m].sum(), y[m].sum(), (f & y)[m].sum(), (f & near(y))[m].sum(), (y & near(f))[m].sum())
                    o.append(f"{s} {q[0]:.0f}/{q[1]:.0f}={q[0] / max(q[1], 1):.2f} right {q[2] / max(q[0], 1):.0%}, {q[3] / max(q[0], 1):.0%} caught {q[4] / max(q[1], 1):.0%}")
                out.append(f"{gn:16s} {nm:9s} Day {d}: " + " || ".join(o))
    print("\n".join(out))
    (C.OUTPUT / "s294_leads.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


def north(small=8):
    """After the plan (exploratory): Moderates in the Bay Area + rest of N California by day, and what a Day 3 minimum of `small` boxes there would remove."""
    m, q, out = np.isin(area()[L], (2, 3)), {}, []
    for s, v, d, g, p, _, _ in rows():
        if s in "WFC" and d <= 3:
            f, y = (g >= .40 - E) & m, p >= 3
            q.setdefault(d, []).append((s, v, int(f.sum()), int((f & y).sum()), int((f & near(y)).sum()), int(((p >= 2) & m).sum()), int((y & m).sum())))
    for d in (3, 2, 1):
        x = [r for r in q[d] if r[2]]
        out.append(f"Day {d}: Moderates on {len(x)} days, {sum(r[4] > 0 for r in x)} with a PP Moderate in or next to them, {sum(r[5] > 0 for r in x)} with a PP Slight in the region")
        for lab, y in ((f"fewer than {small} boxes", [r for r in x if r[2] < small]), (f"{small} or more", [r for r in x if r[2] >= small])):
            out.append(f"   {lab}: {len(y)} days, {sum(r[4] > 0 for r in y)} right; {sum(r[2] for r in y)} boxes, {sum(r[3] for r in y)} right, {sum(r[4] for r in y)} right or next to it; " + " ".join(f"{r[0]}{r[1]}:{r[2]}({r[4]})" for r in y))
    print("\n".join(out))
    (C.OUTPUT / "s294_north.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"maps": maps, "sizes": sizes, "series": series, "raise": lift, "leads": leads, "north": north}[sys.argv[1]]()
