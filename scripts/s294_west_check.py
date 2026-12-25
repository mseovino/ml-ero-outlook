"""Section 294: is the West too hot, too small or about right on PP v5.5, by area and lead; storm after storm; the parked Days 4-5 raise (VALIDATION.md 294, plan first).
    python -m scripts.s294_west_check maps | copy DAY | sizes | series | raise | leads | north | replay PART PARTS"""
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


def inputs(s, rain):
    """The live inputs of run s from disk (member rain, control-member fields, recent rain), or None."""
    f5 = next((p for p in (PR / "sev5_inputs" / f"{s}.npz", S.D / "sev5" / f"{s}.npz") if p.exists()), None)
    fi = PR / "gefs_refcst_ingr" / f"opi_{s}.npz"
    return None if f5 is None or not fi.exists() else (dict(np.load(f5)), dict(np.load(fi)), WA.recent_rain(s, rain))


def short_rain(name):
    """A short copy of the rain archive (it is read once per run)."""
    D.mkdir(exist_ok=True)
    with np.load(PR / "st4_cell_daily.npz") as z:
        k = z["dates"].astype(int) >= 20250801
        np.savez(D / name, dates=z["dates"][k], q=z["q"][k])
    return D / name


def maps():
    """Our own maps with the western Moderate rules exactly as live (west_area.step from the real inputs, without the Oregon / Washington Slight part and without the
    northern California minimum of 294), before the REFS step -> s294/own.npz ('<valid>_<day>')."""
    import datetime as dt
    rain, model, G = short_rain("rain_maps.npz"), json.loads(IO.MODEL.read_text()), {**S._bases(), **S._falls()[0]}
    o, runs, miss = {}, {}, []
    for (v, d), (_, cal, f) in G.items():
        if v > LAST:
            continue
        o[f"{v}_{d}"] = np.nan_to_num(f).astype(np.float32)
        if d <= 3 and not warm(v):
            runs.setdefault(f"{day(v) - dt.timedelta(d - 1):%Y%m%d}", {})[d] = v
    for s, val in sorted(runs.items()):
        inp = inputs(s, rain)
        if inp is None:
            miss += [f"{v}_{d}" for d, v in val.items()]
            continue
        cal = {d: np.nan_to_num(G[v, d][1]) if v >= 20261001 else IO.mdt_remap(np.nan_to_num(G[v, d][1]), IO.day_rules(model, d)[0]) for d, v in val.items()}
        sh, _, rec = WA.step(s, {d: o[f"{v}_{d}"] for d, v in val.items()}, cal, None, val, model, {d: S.aifs_in(v, d) for d, v in val.items()}, inp, (True, False, False, True, False, False))
        for d, v in val.items():
            assert "error" not in rec[str(d)], rec[str(d)]
            o[f"{v}_{d}"] = sh[d]
    rain.unlink()
    np.savez_compressed(D / "own.npz", **o)
    print("saved", len(o), "maps", {d: sum(k.endswith(f"_{d}") for k in o) for d in range(1, 6)}, "| without inputs, left as before the rule:", miss)


def copy(d):
    """The winter 2024-25 copy with the western Moderate rule, long record fitted before 10/2024 (mean of the versions with and without recent rain, as live) -> s294/copy_<d>.npz."""
    from scripts.s268_ceiling import IX, IY
    d, model, F, t = int(d), json.loads(IO.MODEL.read_text()), dict(np.load(WA.FIT)), np.load(S.D / "truth.npz")
    ar, P = np.asarray(F["area"]).reshape(L.shape), {int(v): c for v, c in zip(t["dates"], t["cat"])}
    v, i, a, X = S.loadx(d)
    ok = np.isin(v, list(P))
    v, i, a, X = v[ok], i[ok], a[ok], X[ok]
    nr = {int(x): ndi.maximum_filter(P[int(x)] >= 3, 3).ravel() for x in np.unique(v)}
    y = np.array([nr[int(x)][j] for x, j in zip(v, i)])
    tr, te, La = v < 20241001, (v >= 20241001) & (v <= 20250531), np.full(len(v), np.nan)
    full = S.SETS["G2"][0]
    for k in range(1, 8):
        m = a == k
        q = m if len(np.unique(v[m & tr & y])) >= 8 else ((a >= 6) if k == 7 else (a > 0))
        if (m & te).any():
            La[m & te] = sum(S.Logit().fit(S.design(X[q & tr], a[q & tr], c, False), y[q & tr]).lin(S.design(X[m & te], a[m & te], c, False)) for c in (full, [n for n in full if not n.startswith("wet")])) / 2
    z, o = np.load(PR / "s273" / f"copy_{d}.npz"), {}
    for x, g in zip(z["v"].tolist(), z["copy"]):
        if 20241001 <= x <= 20250531:
            f, r, G = np.zeros(L.shape), np.flatnonzero(v == x), np.full((3, L.size), np.nan)
            f[IY, IX] = g
            G[2, i[r]] = La[r]
            o[str(x)] = WA.la_high(WA.moderates(f, WA.scores(f, f, G, F[f"bars_{d}_0"], ar), ar, d, model, S.aifs_in(x, d)), G[2], ar)[L].astype(np.float32)
    np.savez_compressed(D / f"copy_{d}.npz", **o)
    print("copy, Day", d, len(o), "maps")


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
        q, cp = np.load(PR / "s283" / f"maps_{d}.npz"), dict(np.load(D / f"copy_{d}.npz"))
        for v, c, real in zip(q["v"].tolist(), q["copy"], q["real"]):
            if not real and v in P and not warm(v):
                s = "C" if 20241001 <= v <= 20250531 else "S" if v < 20240601 else None
                if s:
                    out.append((s, v, d, cp[str(v)] if s == "C" else c, P[v], U.get(v), W.get(v)))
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


def replay(part, parts):
    """The whole live western step (west_area.step) on our own past maps from the real inputs, with and without the northern California rule."""
    import datetime as dt
    model, G = json.loads(IO.MODEL.read_text()), {**S._bases(), **S._falls()[0]}
    A, q = np.asarray(np.load(WA.FIT)["area"]).reshape(L.shape), {}
    for v, d in G:
        if d <= 3 and v <= LAST and not warm(v):
            q.setdefault(f"{day(v) - dt.timedelta(d - 1):%Y%m%d}", {})[d] = v
    D.mkdir(exist_ok=True)
    rain = D / f"rain_{part}.npz"                                                       # a short copy of the rain archive, read only once per run otherwise
    with np.load(PR / "st4_cell_daily.npz") as z:
        k = z["dates"].astype(int) >= 20250801
        np.savez(rain, dates=z["dates"][k], q=z["q"][k])
    n = miss = bad = 0
    for s in sorted(q)[int(part)::int(parts)]:
        f5 = next((p for p in (PR / "sev5_inputs" / f"{s}.npz", S.D / "sev5" / f"{s}.npz") if p.exists()), None)
        fi = PR / "gefs_refcst_ingr" / f"opi_{s}.npz"
        if f5 is None or not fi.exists():
            miss += len(q[s])
            continue
        val, inp = q[s], (dict(np.load(f5)), dict(np.load(fi)), WA.recent_rain(s, rain))
        cal = {d: np.nan_to_num(G[v, d][1]) if v >= 20261001 else IO.mdt_remap(np.nan_to_num(G[v, d][1]), IO.day_rules(model, d)[0]) for d, v in val.items()}
        go = lambda north: WA.step(s, {d: np.nan_to_num(G[v, d][2]).astype(np.float32) for d, v in val.items()}, cal, {d: G[v, d][0] for d, v in val.items()}, val, model, {d: S.aifs_in(v, d) for d, v in val.items()}, inp, (True, False, False, True, True, north))
        (a, _, ra), (b, _, rb) = go(False), go(True)
        for d, v in val.items():
            if "error" in ra[str(d)] or "error" in rb[str(d)]:
                print("ERROR", s, d, ra[str(d)].get("error"), rb[str(d)].get("error"))
                bad += 1
                continue
            c, w, n = a[d] != b[d], (A == 2) | (A == 3), n + 1
            m = int(((a[d] >= .40 - E) & w).sum())
            right = (not c.any() or d == 3 and not (c & ~w).any() and c.sum() == m < 8 and (b[d][c] == np.float32(.399)).all() and (a[d][c] >= .40 - E).all()) and (c.any() or not (d == 3 and 0 < m < 8))
            bad += not right
            if c.any() or not right:
                print(f"changed {v} Day {d}: {int(c.sum())} boxes to Slight, {int((c & ~w).sum())} outside the region", "" if right else "WRONG")
    rain.unlink()
    print(f"part {part}: {n} maps replayed, {miss} without inputs, {bad} wrong")


if __name__ == "__main__":
    {"maps": maps, "sizes": sizes, "series": series, "raise": lift, "leads": leads, "north": north, "replay": replay, "copy": copy}[sys.argv[1]](*sys.argv[2:])
