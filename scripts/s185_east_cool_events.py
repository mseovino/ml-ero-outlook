"""Section 185: East cool-season MDT at Days 3-5, event by event (VALIDATION.md 185).
    python -m scripts.s185_east_cool_events SITE_JSON_DIR   -> output/s185_east_cool_events.txt"""
import base64
import datetime as dt
import glob
import json
import os
import sys

import numpy as np

from ero import config as C
from scripts import impact_overlay as IO
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s164_two_tier import init_of
from scripts.s178_refit_below_mdt import chain, regime
from scripts.s182_mdt_source import unremap

OUTF = C.OUTPUT / "s185_east_cool_events.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


cat = lambda g: np.digitize(np.nan_to_num(g), [0.05, 0.15, 0.40, 0.70])


def variants(f, cal, pens, d, EAST):
    """{name: grid}; a candidate that does not apply at this lead or has no input is absent."""
    mdt = EAST & (np.nan_to_num(f) >= 0.40) & (np.nan_to_num(f) < 0.70)
    out = {"CAP": np.where(mdt, 0.39, f)}
    if d == 3:
        out["R"] = np.where(mdt & (np.nan_to_num(cal) < 0.40 - 1e-6), 0.39, f)
    elif pens is not None:
        out["AG"] = np.where(mdt & (np.nan_to_num(pens) < 0.80), 0.39, f)
    return out


def main(site):
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    model["rules"].pop("guard_R", None)
    ML, REG = S.ml_grids(), S.regions()
    EAST = L & ~np.isin(REG, ("Pacific", "WEST other"))
    z = np.load(C.PROCESSED / "s157_preds.npz")
    rw = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    GC, G1 = to_grids(rw, z["C0"], ML), to_grids(rw, z["C1"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and 3 <= k[1] <= 5 and k in GC and (k[0] // 100 % 100) in COOL)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids([k for k in keys if k[1] == 3]), sev_grids()
    t3 = IO.day_rules(model, 3)[0]
    R, today, ngrid = [], {}, {}

    def add(src, v, d, f, cal, pens, pp):
        ngrid[(src, d)] = ngrid.get((src, d), 0) + 1
        m = EAST & (np.nan_to_num(f) >= 0.40)
        if not m.any():
            return
        r = {"src": src, "v": v, "d": d, "n": int(m.sum()), "obs": int(((pp >= 3) & EAST).sum()), "hit": int((m & (pp >= 3)).sum()),
             "slgt": int((m & (pp >= 2)).sum()), "live": float(np.abs(cat(f) - pp)[m].mean())}
        for n, g in variants(f, cal, pens, d, EAST).items():
            k = m & (np.nan_to_num(g) >= 0.40)
            r[n] = (float(np.abs(cat(g) - pp)[m].mean()), int(k.sum()), int((k & (pp >= 3)).sum()))
        R.append(r)

    for v, d in keys:
        k = (v, d)
        c0 = GC[k]
        if d >= 4:
            f, h = shadow(c0, ML[k], None, None, d, model), c0
        else:
            h = np.where(np.isfinite(c0) & (c0 >= t3), c0, np.minimum(G1[k], t3 - 1e-6))
            f = chain(h, ML[k], AI.get(k), SV.get(k), d, model, regime(init_of(*k), d, L))
        add("B", v, d, f, h, None, np.asarray(PP[v]))
    u8 = lambda g: np.frombuffer(base64.b64decode(g), np.uint8).reshape(53, 119)

    def fld(J, dd, n):
        q = dd["fields"].get(n)
        if not q or not q.get("grid"):
            return None
        a = u8(q["grid"]).astype(float)
        return np.where(a == 255, np.nan, a * J["specs"][n]["s"] + J["specs"][n]["o"])
    runs = {os.path.basename(p)[:8]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(site, "2026*.json")))}
    PPL = {}
    for J in runs.values():
        for dd in J["days"].values():
            if dd.get("pp", {}).get("grid"):
                x = u8(dd["pp"]["grid"])
                PPL[int(dd["valid"].replace("-", ""))] = np.where(x == 255, 0, x).astype(int)
    for r, J in runs.items():
        for dk, dd in J["days"].items():
            v, d = int(dd["valid"].replace("-", "")), int(dk)
            if d < 3 or (v // 100 % 100) not in COOL:
                continue
            f, pre, pe = fld(J, dd, "fg_imp"), fld(J, dd, "fg_imp_pre"), fld(J, dd, "p_ens1")
            if f is None:
                continue
            cal = unremap(pre, t3) if d == 3 and pre is not None else f
            if r == "20261221":
                n0 = int((EAST & (np.nan_to_num(f) >= .40)).sum())
                today[d] = (n0, {n: int((EAST & (np.nan_to_num(g) >= .40)).sum()) for n, g in variants(f, cal, pe, d, EAST).items()})
            if v in PPL:
                add("L", v, d, f, cal, pe, PPL[v])
    log(f"Section 185: grids by (source, day) {ngrid}; with East MDT: {len(R)}")
    for lg, ds, cs in (("Day 3", (3,), ("R", "CAP")), ("Days 4-5", (4, 5), ("AG", "CAP"))):
        q = sorted((r for r in R if r["d"] in ds), key=lambda r: r["v"])
        ev = []
        for r in q:
            x = dt.datetime.strptime(str(r["v"]), "%Y%m%d")
            if ev and (x - ev[-1][0]).days <= 1:
                ev[-1][0] = x
                ev[-1][1].append(r)
            else:
                ev.append([x, [r]])
        log(f"\n=== {lg}: {len(ev)} events, {len(q)} grids, MDT cells {sum(r['n'] for r in q)}, hits {sum(r['hit'] for r in q)} ===")
        for _, e in ev:
            for r in e:
                log(f"  {r['src']} {r['v']} D{r['d']}: MDT {r['n']:3d}, hits {r['hit']:3d}, PP SLGT+ under {r['slgt']:3d}, PP MDT cells {r['obs']:3d} | score live {r['live']:.2f} | "
                    + " | ".join(f"{n} {r[n][0]:.2f} (MDT {r[n][1]}, hits {r[n][2]})" for n in cs if n in r))
        for n in cs:
            es = [(np.mean([r["live"] for r in e]), np.mean([r[n][0] for r in e])) for _, e in ev if all(n in r for r in e)]
            if not es:
                continue
            a, b = np.array(es).T
            c1, c2, c3 = b.mean() < a.mean(), (b < a).sum() >= 2 * len(a) / 3, len(a) >= 5
            log(f"  {n}: events {len(a)}, mean score {a.mean():.2f} -> {b.mean():.2f}; better {(b < a).sum()}, same {(b == a).sum()}, worse {(b > a).sum()} => "
                + ("not enough cases" if not c3 else "SUPPORTED" if c1 and c2 else "not supported"))
    log(f"\n12/21 run East MDT cells (live, candidates): {today}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
