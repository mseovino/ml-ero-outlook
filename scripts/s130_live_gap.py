"""Section 130 (descriptive): live MDT gap. MDT+ area vs PP v5 MDT area per step (overlay before rules -> shadow; first guess, WPC),
live days vs backtest by season.  python -m scripts.s130_live_gap SITE_MAP_DIR"""
import json, sys, base64, datetime as dt
import numpy as np
from ero import grid, config as C
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows as srows, to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s115l_rules import chain
from scripts.s124_pp import L, pp_backtest, products_oos, catgrid
site = sys.argv[1]
from pathlib import Path
# live
od, Y, P = products_oos(Path(site))
from scripts.s124_pp import pp_oos, reports, tags_v5
TG, RP = tags_v5(), reports(); z0 = np.zeros_like(L)
dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
PRE = {}
for s in sorted(r["init"] for r in json.loads((Path(site) / "inits.json").read_text())["runs"]):
    rec = json.loads((Path(site) / f"{s}.json").read_text())
    for d, dd in rec["days"].items():
        d = int(d)
        if d <= 3 and "fg_imp_pre" in dd.get("fields", {}):
            v = int(f"{dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=d - 1):%Y%m%d}")
            PRE[(v, d)] = prob(dd["fields"]["fg_imp_pre"])
PPL = {}
for v in od:
    if v in TG and v <= max(RP):
        con, cat = TG[v]; rep, s2 = RP.get(v, (z0, z0))
        PPL[v] = pp_oos(Y(v) & L, con, cat, rep, s2)[1]
def area(G, PPd, keys):
    f = sum(int(((np.nan_to_num(G[k], nan=0) >= .40) & L).sum()) for k in keys)
    o = sum(int(((PPd[k[0]] >= 3) & L).sum()) for k in keys)
    days = np.mean([((np.nan_to_num(G[k], nan=0) >= .40) & L).any() for k in keys]) if keys else np.nan
    return f / max(o, 1), f / len(keys), days
print("MDT+ area ratio (forecast MDT+ cells / PP v5 MDT+ cells), cells/day, share of days with MDT")
for d in (1, 2, 3):
    K = [k for k in P["shadow"] if k[1] == d and k[0] in PPL and k in PRE and k in P["first_guess"]]
    WP = {k: np.where(catgrid(P["WPC"][k]) >= 3, .5, 0) for k in K if k in P["WPC"]}
    print(f" LIVE Day {d} ({len(K)} days {min(K)[0]}..{max(K)[0]}; PP MDT days {np.mean([(PPL[k[0]]>=3).any() for k in K]):.0%}):")
    for nm, G in (("overlay pre-rules", PRE), ("shadow", P["shadow"]), ("first guess", P["first_guess"]), ("WPC", WP)):
        kk = [k for k in K if k in G]; a = area(G, PPL, kk)
        print(f"    {nm:18s} ratio {a[0]:.2f}  cells/day {a[1]:5.1f}  MDT days {a[2]:.0%}")
# backtest
dates, T, _ = S.load_truth()
ML, W, REG = S.ml_grids(), S.wpc_grids(), S.regions()
R = srows(ML, dates, T, REG); zc = np.load(C.PROCESSED / "s115_C.npz")
GC = {k: a for k, a in to_grids(R, zc["p"], ML).items() if k[1] <= 3}
AI, SV = aifs_grids(list(GC)), sev_grids()
model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
PPB = pp_backtest({k[0] for k in GC})
SH = {k: chain(a, ML[k], AI.get(k), SV.get(k), k[1], model, "K2", False) for k, a in GC.items() if k[0] in PPB}
for lab, (a0, b0) in (("same dates 2025 (Oct 14-Nov 30)", (20251014, 20251130)), ("cool Oct-May", (20251001, 20260531)),
                      ("warm Jun-Sep 2026", (20260601, 20260930))):
    for d in (1, 2, 3):
        K = [k for k in SH if k[1] == d and a0 <= k[0] <= b0 and k in W]
        WP = {k: np.where(catgrid(W[k]) >= 3, .5, 0) for k in K}
        print(f" BACKTEST {lab} Day {d} ({len(K)} days; PP MDT days {np.mean([(PPB[k[0]]>=3).any() for k in K]):.0%}):")
        for nm, G in (("overlay pre-rules", GC), ("shadow", SH), ("first guess", ML), ("WPC", WP)):
            a = area(G, PPB, K)
            print(f"    {nm:18s} ratio {a[0]:.2f}  cells/day {a[1]:5.1f}  MDT days {a[2]:.0%}")
