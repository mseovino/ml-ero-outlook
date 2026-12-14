"""Section 174c (descriptive): why low-CAPE Mid-Atlantic / Northeast MRGL shrinks at Day 1 (VALIDATION.md 174c).
    python scripts/s174c_mrgl_line_lead.py SITE_JSON_DIR   -> stdout (copy in output/s174c_mrgl_line_lead.txt)
Part 1: MRGL+ / SLGT+ cells by lead per chain step, WPC and PP (valid 2026-10-16 .. 12-14). Part 2: MRGL cells the impact
rules add per lead (coverage guard vs the MRGL line at 2.5%).
"""
import sys
import json, base64, datetime as dt, os, numpy as np
from ero import grid
from scripts.s160_ingredients import ingredients
D = sys.argv[1].rstrip("/") + "/"
LIVE = "output/live/"
L = grid.land_mask()
BOX = L & (grid.LAT2D >= 35) & (grid.LAT2D <= 45.5) & (grid.LON2D >= -81.5) & (grid.LON2D <= -69)
def u8(g): return np.frombuffer(base64.b64decode(g), np.uint8).reshape(grid.NY, grid.NX)
J = {}
def site(run):
    if run not in J:
        p = D + run + ".json"; J[run] = json.load(open(p)) if os.path.exists(p) else None
    return J[run]
STEPS = ["v12", "v20", "mb_base", "mb_precap", "fg (published coverage)", "imp pre-rules", "imp (published)", "WPC 08Z", "PP (truth)"]
COMMON = False
def fields(run, d):
    out = {}
    lp = LIVE + run
    if os.path.isdir(lp):
        for nm, f, k in (("v12", f"day{d}_v12.npz", "prob"), ("v20", f"day{d}_v20.npz", "prob"), ("mb_base", f"day{d}_modelb20.npz", "base"), ("mb_precap", f"day{d}_modelb20.npz", "precap")):
            if os.path.exists(f"{lp}/{f}"):
                z = np.load(f"{lp}/{f}")
                if k in z.files and z[k].shape == (grid.NY, grid.NX): out[nm] = z[k].astype(float)
    S = site(run)
    if S and str(d) in S["days"]:
        dd = S["days"][str(d)]
        g = u8(dd["fg"]["grid"]).astype(float); out["fg (published coverage)"] = np.where(g == 255, np.nan, g / 100)
        for nm, k in (("imp pre-rules", "fg_imp_pre"), ("imp (published)", "fg_imp")):
            if k in dd["fields"]:
                g = u8(dd["fields"][k]["grid"]).astype(float); s = S["specs"][k]; out[nm] = np.where(g == 255, np.nan, g * s.get("s", .01) + s.get("o", 0))
        if "pp" in dd: out["PP (truth)"] = u8(dd["pp"]["grid"]).astype(float) / 20 + 0.0001 * 0
        if "08Z" in dd.get("wpc", {}):
            w = u8(dd["wpc"]["08Z"]["grid"]).astype(float); w[w == 255] = 0
            out["WPC 08Z"] = np.array([0, .05, .15, .40, .70])[w.astype(int)]
        if "pp" in dd:
            g = u8(dd["pp"]["grid"]).astype(int); g[g == 255] = 0
            out["PP (truth)"] = np.array([0, .05, .15, .40, .70])[g]
    return out
tot = {}   # (d, step, lvl) -> cells ; only valid dates where leads 1, 2, 3 all have that step
valid0, valid1 = dt.date(2026, 10, 16), dt.date(2026, 12, 14)
ndays = {}
v = valid0
while v <= valid1:
    per = {}
    for d in (1, 2, 3, 4, 5):
        run = (v - dt.timedelta(days=d - 1)).strftime("%Y%m%d")
        G = ingredients(int(run), d)
        F = fields(run, d)
        if G is None or not F: continue
        low = BOX & (np.nan_to_num(G["cape_max"], nan=9e9) < 250)
        per[d] = (F, low)
    allok = all(d in per and all(st in per[d][0] for st in ("v12", "v20", "mb_precap", "fg (published coverage)", "imp (published)", "PP (truth)")) for d in (1, 2, 3))
    for step in STEPS:
        ds = [d for d in (1, 2, 3, 4, 5) if d in per and step in per[d][0]]
        if not all(d in ds for d in (1, 2, 3)): continue
        if COMMON and not allok: continue
        ndays[step] = ndays.get(step, 0) + 1
        for d in ds:
            F, low = per[d]
            for lvl, t in ((1, .05), (2, .15)):
                tot[(d, step, lvl)] = tot.get((d, step, lvl), 0) + int((np.nan_to_num(F[step]) >= t)[low].sum())
    v += dt.timedelta(days=1)
for lvl, nm in ((1, "MRGL+"), (2, "SLGT+")):
    print(f"\n{nm} cells in low-CAPE (<250) Mid-Atlantic / Northeast cells, summed over valid dates with Days 1-3 present")
    print(f"  {'step':26s} {'n days':>6s} " + " ".join(f"{'Day '+str(d):>7s}" for d in (1, 2, 3, 4, 5)) + "   Day1/Day2")
    for step in STEPS:
        if step not in ndays: continue
        r = [tot.get((d, step, lvl)) for d in (1, 2, 3, 4, 5)]
        print(f"  {step:26s} {ndays[step]:6d} " + " ".join(f"{x if x is not None else '-':>7}" for x in r) + f"   {r[0] / max(r[1], 1):.2f}")

def dec(S, dd, k):
    g = u8(dd["fields"][k]["grid"]).astype(float); s = S["specs"][k]; return np.where(g == 255, np.nan, g * s.get("s", .01) + s.get("o", 0))


A = {}
v = dt.date(2026, 10, 16)
while v <= dt.date(2026, 12, 14):
    for d in (1, 2, 3, 4, 5):
        run = (v - dt.timedelta(days=d - 1)).strftime("%Y%m%d"); p = D + run + ".json"
        if not os.path.exists(p): continue
        S = json.load(open(p)); dd = S["days"].get(str(d))
        G = ingredients(int(run), d)
        if not dd or G is None or "fg_imp_pre" not in dd["fields"]: continue
        low = BOX & (np.nan_to_num(G["cape_max"], nan=9e9) < 250)
        pre, pub = np.nan_to_num(dec(S, dd, "fg_imp_pre")), np.nan_to_num(dec(S, dd, "fg_imp"))
        g = u8(dd["fg"]["grid"]).astype(float); fg = np.nan_to_num(np.where(g == 255, np.nan, g / 100))
        add = low & (pub >= .05) & (pre < .05)
        a = A.setdefault(d, np.zeros(5))
        a += [int((low & (pre >= .05)).sum()), int(add.sum()), int((add & (fg >= .15)).sum()), int((add & (fg < .15) & (pre >= .02)).sum()), int((add & (fg < .15) & (pre < .02)).sum())]
    v += dt.timedelta(days=1)
print("low-CAPE Mid-Atlantic / NE MRGL+ cells: pre-rules MRGL | added by rules: total, where coverage FG >= SLGT (guard), where pre .02-.05 (MRGL-line rule), other")
for d in sorted(A): print(f"  Day {d}: {int(A[d][0]):5d} | +{int(A[d][1]):4d}: guard {int(A[d][2]):4d}, MRGL line {int(A[d][3]):4d}, other {int(A[d][4]):4d}")
