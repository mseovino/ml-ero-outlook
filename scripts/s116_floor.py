"""VALIDATION.md section 116.4: long-lead SLGT floor on top of v3.3 (F25 / F30 / F25-45).
    python -m scripts.s116_floor SITE_DIR   -> output/s116_floor.txt
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows, to_grids
from scripts.s115c_rules import verdict_c
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s115l_rules import chain
from scripts.s116_highend import events, lead, sig_truth

OUTF = C.OUTPUT / "s116_floor.txt"
L = grid.land_mask()
VARIANTS = {"F30": ((3, 4, 5), 0.30), "F25-45": ((4, 5), 0.25), "F25": ((3, 4, 5), 0.25)}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def floor(g, raw, day, spec):
    days, t = spec
    if day not in days:
        return g
    m = np.isfinite(g) & (np.nan_to_num(raw, nan=0.0) >= t) & (g < 0.15)
    return np.where(m, 0.15, g)


def busts_lv(G, W, Yof, keys, REG, lv=2, days=(1, 2, 3)):
    regs = [r for r in np.unique(REG) if r]
    nmin, fmax = {2: (5, 0.05), 3: (3, 0.15)}[lv]
    mo = wo = 0
    for (v, d) in keys:
        if d not in days or (v, d) not in W or (v, d) not in G:
            continue
        y = Yof(v)
        if y is None:
            continue
        g = G[(v, d)]
        c = S.cat_of(np.nan_to_num(g, nan=0)); c[~np.isfinite(g)] = 0
        w = W[(v, d)]
        for r in regs:
            rm = (REG == r) & np.isfinite(g)
            bm = (rm & (c >= lv)).sum() >= nmin and y[rm & (c >= lv)].mean() < fmax
            bw = (rm & (w >= lv)).sum() >= nmin and y[rm & (w >= lv)].mean() < fmax
            mo += bm and not bw; wo += bw and not bm
    return mo, wo


def main():
    site = Path(sys.argv[1])
    dates, T, meta = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG, CWA = S.regions(), S.offices()
    R = rows(ML, dates, T, REG)
    GC = to_grids(R, np.load(C.PROCESSED / "s115_C.npz")["p"], ML)
    AI, SV = aifs_grids(list(GC)), sev_grids()
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    base = {k: chain(a, ML[k], AI.get(k), SV.get(k), k[1], model, "K2", False) for k, a in GC.items()}
    A14 = np.load(C.PROCESSED / "atlas14_100yr.npz")["ari100_24h"]
    SIG = sig_truth()
    di = {v: i for i, v in enumerate(dates)}
    Ybt = lambda v: T["I"][di[v]] if v in di else None
    log(f"Section 116.4, {dt.datetime.now():%Y-%m-%d %H:%M}")
    G = {"v3.3": base} | {n: {k: floor(g, ML[k], k[1], sp) for k, g in base.items()} for n, sp in VARIANTS.items()}
    res = {}
    for name, g in G.items():
        log(f"\n######## {name}")
        ok_tr = {}
        for tr in ("I", "I-strict", "I-rain0.5", "I-rain2.0"):
            R_ = S.score(g, W, dates, T, REG, CWA, tr, full=(tr == "I"))
            if tr == "I":
                S.lines.clear(); S.report(R_, meta, tr); lines.extend(S.lines); S.lines.clear()
                log(f"  Days 1-3 BSS {R_['Days 1-3']['bss_ML']:.4f}; Day 4 / 5 BSS {R_['Day 4']['bss_ML']:.4f} / {R_['Day 5']['bss_ML']:.4f}")
            ok, _ = verdict_c(R_)
            ok_tr[tr] = ok
            log(f"  rule on {tr}: " + "; ".join(f"{a} {b}: {'pass' if v else 'FAIL'}" for (a, b), v in ok.items()))
        okI = ok_tr["I"]
        rev = [tr for tr in ("I-strict", "I-rain0.5", "I-rain2.0") if any(ok_tr[tr][k] != okI[k] for k in okI if k[1].startswith(("P2", "P4")))]
        b45 = busts_lv(g, W, Ybt, list(g), REG, 2, (4, 5))
        ev = pd.DataFrame(events(Ybt, dates, {"shadow": g, "WPC": W}, REG, "bt", A14, SIG))
        hi = ev[(ev.sig >= 1) | (ev.ext >= 1)]
        a, b = lead(hi, "shadow", "s"), lead(hi, "WPC", "s")
        res[name] = dict(ok=all(okI.values()) and not rev, lead=a.mean(), miss=int(((a == 0) & (b > 0)).sum()), b45=b45)
        log(f"  reversals {rev or 'none'}; Days 4-5 SLGT+ busts ML-only/WPC-only {b45}; high-end ({len(hi)}) SLGT lead {a.mean():.2f} "
            f"(WPC {b.mean():.2f}), shadow-only misses {res[name]['miss']}")
    # out of sample: published v3.3 grids + the floor
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
    from scripts.s115l_truth import truth as truth_oos
    P0, FG, WO = {}, {}, {}
    for s in sorted(r["init"] for r in json.loads((site / "inits.json").read_text())["runs"]):
        if s > "20261124":
            continue
        rec = json.loads((site / f"{s}.json").read_text())
        for dd_, dd in rec["days"].items():
            d = int(dd_)
            v = int(f"{dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=d - 1):%Y%m%d}")
            if "fg_imp" in dd["fields"] and isinstance(dd.get("fg"), dict):
                P0[(v, d)], FG[(v, d)] = prob(dd["fields"]["fg_imp"]), prob(dd["fg"])
            w = dd.get("wpc", {}).get("08Z")
            if w:
                WO[(v, d)] = dec(w["grid"]).astype(np.uint8)

    def yo(v):
        y, tag = truth_oos(dt.date(v // 10000, v // 100 % 100, v % 100))
        return y if (y is not None and tag.startswith("final")) else None
    od = [int(f"{dt.date(2026, 10, 14) + dt.timedelta(days=k):%Y%m%d}") for k in range(42)]
    log("\n######## out of sample (published v3.3 + floor)")
    oos = {}
    for name in G:
        P = P0 if name == "v3.3" else {k: floor(g, FG[k], k[1], VARIANTS[name]) for k, g in P0.items()}
        ev = pd.DataFrame(events(yo, od, {"shadow": P, "WPC": WO}, REG, "oos", A14, SIG))
        hi = ev[(ev.sig >= 1) | (ev.ext >= 1)]
        a, b = lead(hi, "shadow", "s"), lead(hi, "WPC", "s")
        bs = busts_lv(P, WO, yo, list(P), REG, 2, (1, 2, 3, 4, 5))
        oos[name] = dict(lead=a.mean(), bs=bs)
        log(f"  {name:7s}: high-end ({len(hi)}) SLGT lead {a.mean():.2f} vs WPC {b.mean():.2f}; earlier {np.mean(a > b):.0%}, later {np.mean(a < b):.0%}; "
            f"SLGT+ busts Days 1-5 ML-only/WPC-only {bs}")
    log("\nVERDICT (116.4):")
    passers = []
    for name in VARIANTS:
        r, o = res[name], oos[name]
        g_bt = r["lead"] >= res["v3.3"]["lead"] + 0.10 and r["miss"] <= res["v3.3"]["miss"]
        g_oos = o["lead"] >= oos["v3.3"]["lead"] and o["bs"][0] <= oos["v3.3"]["bs"][0] + 3
        okk = r["ok"] and g_bt and g_oos
        log(f"  {name}: scorecard {'pass' if r['ok'] else 'FAIL'}; backtest lead +{r['lead'] - res['v3.3']['lead']:.2f}, misses {r['miss']} vs "
            f"{res['v3.3']['miss']} -> {'pass' if g_bt else 'FAIL'}; OOS lead {o['lead']:.2f} vs {oos['v3.3']['lead']:.2f}, SLGT busts {o['bs'][0]} vs "
            f"{oos['v3.3']['bs'][0]} -> {'pass' if g_oos else 'FAIL'} => {'PASS' if okk else 'FAIL'}")
        if okk:
            passers.append(name)
    if passers:
        best = max(res[n]["lead"] for n in passers)
        pick = next(n for n in VARIANTS if n in passers and res[n]["lead"] >= best - 0.05)
        log(f"SELECTION: {pick}")
        for sd in (1, 2):
            R_ = S.score(G[pick], W, dates, T, REG, CWA, "I", full=False, seed=sd)
            ok, _ = verdict_c(R_)
            log(f"  seed {sd}: {'PASS' if all(ok.values()) else 'FAIL'} " + "; ".join(f"{a} {b}" for (a, b), v in ok.items() if not v))
    else:
        log("SELECTION: none; v3.3 stays")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTF}")


if __name__ == "__main__":
    main()
