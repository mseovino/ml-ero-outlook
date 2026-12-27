"""Section 300: what happened on every day of the case archive, by region (VALIDATION.md 300). One row per valid day, region and forecast day.
    V2A_TAG=2run S251_DIR=s251d python -m scripts.case_table rerun     -> data/processed/s300/rerun.npz (our maps of 2025-07-02..2026-09-30 with today's rules)
    V2A_TAG=2run python -m scripts.case_table pick SITE_MAP                  -> data/processed/s300/cases.json (SITE_MAP: folder with the site's map/<run>.json files)
    V2A_TAG=2run python -m scripts.case_table refresh SITE_MAP               -> the same cases after a change to the model or PP, then scripts/case_archive.py build"""
import base64
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("V2A_TAG", "2run")
os.environ.setdefault("S251_DIR", "s251d")
import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid

L, D = grid.land_mask(), C.PROCESSED / "s300"
G5 = np.ones((3, 3))
CUT = (.05 - 1e-6, .15 - 1e-6, .40 - 1e-6, .70 - 1e-6)
REG = np.array(json.loads((C.MODELS / "impact_overlay.json").read_text())["cell_region"], object).reshape(L.shape).astype(str)


def areas():
    west = grid.LON2D <= -104
    pnw = (grid.LAT2D >= 42) & (grid.LON2D <= -117)
    ca = west & (REG == "Pacific") & ~pnw
    a = {"California": ca, "Pacific Northwest": pnw, "Southwest": west & ~pnw & ~ca & (grid.LAT2D < 38), "Rockies": west & ~pnw & ~ca & (grid.LAT2D >= 38),
         "Southern Plains": ~west & (REG == "PLAINS") & (grid.LAT2D < 37), "Northern Plains": ~west & (REG == "PLAINS") & (grid.LAT2D >= 37),
         "Midwest": ~west & (REG == "MDWST"), "Southeast": ~west & (REG == "SE"), "Northeast": ~west & (REG == "NE")}
    return {k: v & L for k, v in a.items()}


def cats(p):
    p = np.nan_to_num(np.asarray(p, float))
    return np.where(L, sum((p >= c).astype(np.uint8) for c in CUT), 0).astype(np.uint8)


def rerun():
    """{(valid, day): probability 0-1}: today's rules on the backtest maps. Oct-May: Pacific Northwest cut (Days 4-5), East step (187 / 189, 281 on Day 3), West step
    (251d, 251g, 294a), dry-day step, each with the live function and the saved inputs of that run. June-September: none of these apply. No REFS step."""
    import datetime as dt
    from scripts import dry_day as DD, east_cool as EC, east_long as EL, impact_overlay as IO, s251_west_coast as S, s294_west_check as W4, west_area as WA
    from ero import gefs

    def no(*a, **k):
        raise RuntimeError("not saved here")
    gefs.fetch_fields = no
    model, z = json.loads(IO.MODEL.read_text()), np.load(C.PROCESSED / "s251d" / "stages.npz")
    with np.load(EC.SOIL_Q80) as q:
        q80 = q["q80"].astype(float)
    B, G, log = S._bases(), {}, {}
    for k in z.files:
        n, v, d = k.split("_")
        if n == "fin" and int(v) < 20261001:
            v, d = int(v), int(d)
            G[v, d] = [np.nan_to_num(z[f"{m}_{v}_{d}"].astype(float)) for m in ("raw", "cal", "fin")]
            if (v, d) in B:
                G[v, d][2] = np.nan_to_num(B[v, d][2])
    runs, out = {}, {}
    for v, d in G:
        runs.setdefault(f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(d - 1):%Y%m%d}", {})[d] = v
    D.mkdir(exist_ok=True)
    short = D / "rain_short.npz"
    with np.load(C.PROCESSED / "st4_cell_daily.npz") as q:
        k = q["dates"].astype(int) >= 20250801
        np.savez(short, dates=q["dates"][k], q=q["q"][k])
    miss = lambda what, v, d: log.setdefault(what, []).append((v, d))
    for s, val in sorted(runs.items()):
        sh = {d: G[v, d][2].astype(np.float32) for d, v in val.items()}
        cal = {d: IO.mdt_remap(G[v, d][1], IO.day_rules(model, d)[0]) for d, v in val.items()}
        cool = {d: v for d, v in val.items() if v // 100 % 100 in EC.COOL}
        inp, pre = None, {}
        if any(d <= 3 for d in cool):
            f5 = next((p for p in (C.PROCESSED / "sev5_inputs" / f"{s}.npz", S.D / "sev5" / f"{s}.npz") if p.exists()), None)
            fi = C.PROCESSED / "gefs_refcst_ingr" / f"opi_{s}.npz"
            inp = None if f5 is None or not fi.exists() else (dict(np.load(f5)), dict(np.load(fi)), WA.recent_rain(s, short))
        for d, v in cool.items():
            r = EC.apply(sh[d], cal[d], d, v, model)
            if r is None:
                continue
            pre[d], (sh[d], hatch) = sh[d], r
            if (np.nan_to_num(pre[d]) >= .40).any():
                g = EC.gate_inputs(s, [d])
                if d in g:
                    sh[d] = EC.gate(sh[d], *g[d], q80, v, model, before=pre[d] if d == 3 else None)[0]
                else:
                    miss("East gate inputs", v, d)
            if d == 3:
                if inp is None:
                    miss("East long record inputs", v, d)
                else:
                    sh[3] = EL.step(s, 3, v, sh[3], pre[3], hatch, inp)[0]
        w = {d: v for d, v in cool.items() if d <= 3}
        if w and inp is None:
            [miss("West inputs", v, d) for d, v in w.items()]
        elif w:
            new, _, rec = WA.step(s, {d: sh[d] for d in w}, cal, {d: G[v, d][0] for d, v in w.items()}, w, model, {d: S.aifs_in(v, d) for d, v in w.items()}, inp, (True, False, False, True, True, True))
            for d, v in w.items():
                if "error" in rec[str(d)]:
                    miss("West step " + rec[str(d)]["error"], v, d)
                sh[d] = new[d]
        if 1 in val and val[1] // 100 % 100 in DD.MONTHS:
            try:
                sh[1] = DD.clear(sh[1], DD.rain(s, v20=C.PROCESSED / "v20_inputs_2run")[0])[0]
            except Exception as e:
                miss("dry-day inputs", val[1], 1)
        for d, v in val.items():
            out[v, d] = np.nan_to_num(sh[d])
    short.unlink()
    np.savez_compressed(D / "rerun.npz", **{f"{v}_{d}": g.astype(np.float32) for (v, d), g in out.items()})
    ch = lambda t, d: sum(int(((g >= t - 1e-6) != (G[k][2] >= t - 1e-6)).sum()) for k, g in out.items() if k[1] == d)
    print(len(out), "maps; boxes changed against the backtest file, Slight / Moderate, Days 1-5:", [(ch(.15, d), ch(.40, d)) for d in range(1, 6)])
    print({k: (len(v), v[:6]) for k, v in log.items()})
    return out


def live(folder):
    """The site's own maps and truth since 2026-10-14: ({(valid, day): probability}, {(valid, day): WPC 08Z}, {valid: (PP, status, serious report points)})."""
    out, W, P, B = {}, {}, {}, {}
    for f in sorted(Path(folder).glob("2*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        for d, q in j["days"].items():
            v, d = int(q["valid"].replace("-", "")), int(d)
            dec = lambda g: np.frombuffer(base64.b64decode(g), np.uint8).reshape(L.shape)
            g = q["fields"].get("fg_imp")
            if g:
                a = dec(g["grid"]).astype(float)
                out[v, d] = np.where(a == 255, 0, a / 100)
            if "08Z" in q.get("wpc", {}):
                a = dec(q["wpc"]["08Z"]["grid"])
                W[v, d] = np.where(a > 4, 0, a).astype(np.uint8)
            if q.get("pp") and j["built"] >= B.get(v, ""):
                B[v] = j["built"]
                a = dec(q["pp"]["grid"])
                P[v] = np.where(a > 4, 0, a).astype(np.uint8), q["pp"]["status"], q["pp"]["s2"]
    if B.get(20261224, "9") < "2026-12-27 08:43Z":      # PP v5.6 (299): no High on this day; a copy of the site from before the change still has it
        P[20261224] = (np.minimum(P[20261224][0], 3), *P[20261224][1:])
    return out, W, P


def everything(folder):
    """(ours, kind, WPC, PP, status) for every day of the archive."""
    from scripts.s253_ne_moderates import full_truth
    z = np.load(D / "rerun.npz")
    O = {tuple(map(int, k.split("_"))): z[k] for k in z.files}
    K = dict.fromkeys(O, "rerun")
    n, W, Q = live(folder)
    O.update({k: g for k, g in n.items() if k[0] >= 20261014})
    K.update({k: "live" for k in n if k[0] >= 20261014})
    w = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {**{(int(v), int(d)): c for v, d, c in zip(w["valid"], w["day"], w["cat"]) if v < 20261014}, **{k: c for k, c in W.items() if k[0] >= 20261014}}
    P = {int(v): c for v, c in full_truth().items() if 20250701 < v < 20261014}
    S = dict.fromkeys(P, "final")
    P.update({v: q[0] for v, q in Q.items() if v >= 20261014})
    S.update({v: q[1] for v, q in Q.items() if v >= 20261014})
    return O, K, W, P, S


QUOTA, SHARE = {4: 12, 3: 20, 2: 18, 1: 10}, {"right level": .4, "too high": .3, "too low": .3}
HAND = {20251224: "California", 20261101: "Southwest", 20261201: "California", 20261223: "Southeast", 20261224: "Northeast"}
SEASON = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}


def top(c, a, least=3):
    """Highest category with `least` boxes at or above it inside a (High: 1 for PP)."""
    return max((k for k in (1, 2, 3, 4) if ((c >= k) & a).sum() >= (1 if k == 4 and least == 1 else 3)), default=0)


LIST = Path(__file__).with_name("case_list.json")   # the fixed list (day, region, how it was picked), in git


def early(X, a, v):
    """300a: (same category on Day 1, which of the two was closer to PP on Days 4 and 5 together), None when a map is not on file."""
    O, K, W, P, S = X
    if any((v, d) not in M for M in (O, W) for d in (1, 4, 5)):
        return None
    p, m, w = top(P[v], a, 1), [top(cats(O[v, d]), a) for d in (1, 4, 5)], [top(W[v, d], a) for d in (1, 4, 5)]
    gap = sum(abs(x - p) for x in w[1:]) - sum(abs(x - p) for x in m[1:])
    return m[0] == w[0] and max(p, *m[1:], *w[1:]) >= 2, "First guess closer" if gap >= 2 else "WPC closer" if gap <= -2 else "Similar"


def label(X, items):
    """Categories and labels of the listed cases with the maps and PP as they are now -> data/processed/s300/cases.json."""
    O, K, W, P, S = X
    A, res = areas(), []
    for v, r, how in sorted(items):
        a = A[r]
        lv = lambda M, d, f=lambda x: x: top(f(M[v, d]), a) if (v, d) in M else None
        c = dict(valid=v, region=r, how=how, early=(early(X, a, v) or (0, None))[1], status=S[v], kind=K[v, 1], pp=top(P[v], a, 1), ours=[lv(O, d, cats) for d in range(1, 6)], wpc=[lv(W, d) for d in range(1, 6)])
        c["outcome"] = "right level" if c["pp"] == c["ours"][0] else "too high" if c["ours"][0] > c["pp"] else "too low"
        res.append(c)
    f = D / "cases.json"
    old = {c["valid"]: c for c in json.loads(f.read_text())} if f.exists() else {}
    for c in res:
        if c["valid"] in old and any(c[k] != old[c["valid"]].get(k) for k in ("pp", "ours", "outcome", "early")):
            print("changed", c["valid"], c["region"], {k: (old[c["valid"]].get(k), c[k]) for k in ("pp", "ours", "outcome", "early") if c[k] != old[c["valid"]].get(k)})
    f.write_text(json.dumps(res, indent=1))
    return res


def refresh(folder):
    """After a change to the model or PP: the same cases, new categories and labels (run `rerun` first if a map rule changed)."""
    res = label(everything(folder), [tuple(x) for x in json.loads(LIST.read_text())])
    print(len(res), "cases,", sum(c["status"] != "final" for c in res), "with a provisional PP")


def pick(folder):
    """The cases of the plan (VALIDATION.md 300), once -> scripts/case_list.json and data/processed/s300/cases.json."""
    if LIST.exists():
        raise SystemExit("The list is fixed (scripts/case_list.json); use refresh.")
    O, K, W, P, S = X = everything(folder)
    A, U = areas(), []
    for (v, d), g in O.items():
        if d != 1 or v not in P or S[v] != "final" or v in HAND:
            continue
        c = cats(g)
        for r, a in A.items():
            p, m = top(P[v], a, 1), top(c, a)
            if max(p, m):
                U.append((max(p, m), "right level" if p == m else "too high" if m > p else "too low", r, v))
    rng = np.random.default_rng(300)
    U = [(*u, x) for u, x in zip(sorted(U), rng.random(len(U)))]
    print("regions x days to pick from", len(U), {(l, o): sum(u[0] == l and u[1] == o for u in U) for l in QUOTA for o in SHARE})
    day = lambda v: np.datetime64(f"{v // 10000}-{v // 100 % 100:02d}-{v % 100:02d}")
    left = {(l, o): round(q * s) for l, q in QUOTA.items() for o, s in SHARE.items()}
    for l, q in QUOTA.items():
        left[l, "right level"] += q - sum(left[l, o] for o in SHARE)
    got = [(None, None, r, v) for v, r in HAND.items()]
    while any(left.values()):
        l, o = max(left, key=lambda k: (left[k], k[0]))
        ok = [u for u in U if u[0] == l and u[1] == o and u[3] not in {g[3] for g in got} and all(abs((day(u[3]) - day(g[3])).astype(int)) >= 3 for g in got if g[2] == u[2])]
        if not ok:
            others = [k for k in left if k[0] == l and k[1] != o and left[k] > 0]
            n, left[l, o] = left[l, o], 0
            alt = others or [(l, x) for x in SHARE if x != o and any(u[0] == l and u[1] == x and u[3] not in {g[3] for g in got} for u in U)]
            if alt:
                left[alt[0]] += n
            print("group empty:", l, o, n, "to", alt[:1])
            continue
        nr = lambda r: sum(g[2] == r for g in got)
        ns = lambda v: sum(SEASON[g[3] // 100 % 100] == SEASON[v // 100 % 100] for g in got)
        u = min(ok, key=lambda u: (nr(u[2]), ns(u[3]), u[4]))
        got.append(u)
        left[l, o] -= 1
    # 300a: same category on Day 1, one of the two closer to PP on Days 4 and 5 together
    E = [("lead", e[1], r, v) for (v, d) in sorted(O) if d == 1 and v in P and S[v] == "final" for r in A for e in [early(X, A[r], v)] if e and e[0] and e[1] != "Similar"]
    E = [(*u, x) for u, x in zip(E, np.random.default_rng(300).random(len(E)))]
    print("lead-time cases to pick from", {k: sum(u[1] == k for u in E) for k in ("WPC closer", "First guess closer")}, "on", len({u[3] for u in E}), "days")
    for k in ("WPC closer", "First guess closer") * 6:
        new = [g for g in got if g[0] == "lead"]
        ok = [u for u in E if u[1] == k and u[3] not in {g[3] for g in got} and all(abs((day(u[3]) - day(g[3])).astype(int)) >= 3 for g in got if g[2] == u[2])]
        if ok:
            got.append(min(ok, key=lambda u: (sum(g[2] == u[2] for g in new), sum(SEASON[g[3] // 100 % 100] == SEASON[u[3] // 100 % 100] for g in new), u[4])))
    items = [(u[3], u[2], "hand" if u[0] is None else "lead" if u[0] == "lead" else "rule") for u in got]
    LIST.write_text(json.dumps(sorted(items), indent=0))
    res = label(X, items)
    for r in res:
        print(r["valid"], f"{r['region']:17s}", r["how"], r["status"], r["kind"], "PP", r["pp"], "ours D1-5", r["ours"], "WPC", r["wpc"], r["outcome"], "| Days 4-5:", r["early"])
    from collections import Counter
    for n in ("region", "outcome", "kind", "pp"):
        print(n, dict(Counter(r[n] for r in res)))
    print("months", dict(sorted(Counter(r["valid"] // 100 % 100 for r in res).items())))


if __name__ == "__main__":
    {"rerun": rerun, "pick": pick, "refresh": refresh}[sys.argv[1]](*sys.argv[2:])
