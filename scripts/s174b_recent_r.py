"""Section 174b (descriptive): low-instability MRGL / SLGT this fall vs last fall, model and WPC vs PP (VALIDATION.md 174b).
    python scripts/s174b_recent_r.py SITE_JSON_DIR   -> stdout (copy in output/s174b_recent_r.txt)
2026: published impact layer (fg_imp), WPC 08Z and PP from the public map JSONs (runs 2026-10-14..); 2025: backtest chain.
Low-CAPE = GEFS c00 day-max CAPE < 250 J/kg (QPF / FFG inputs are not archived locally for every recent run).
"""
import sys
import json, glob, base64, numpy as np
from scipy import ndimage as ndi
from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s160_ingredients import ingredients
from scripts.s164_two_tier import init_of
D = sys.argv[1].rstrip("/") + "/"
K3 = np.ones((3, 3), bool); L = grid.land_mask(); REG = S.regions()
EAST = np.isin(REG, ["NE", "SE", "MDWST"])
def u8(g): return np.frombuffer(base64.b64decode(g), np.uint8).reshape(grid.NY, grid.NX)
acc = {}
def add(tag, f, w, pp, cape, final):
    ok = L & np.isfinite(cape)
    fc = np.searchsorted([0.05, 0.15, 0.40, 0.70], np.nan_to_num(f), "right")
    for lvl in (1, 2):
        near = ndi.binary_dilation(pp >= lvl, K3)
        for reg, rm in (("all", ok), ("East", ok & EAST)):
            for R, m in (("lowCAPE", rm & (cape < 250)), ("other", rm & (cape >= 250))):
                for src, x in (("model", fc), ("WPC", w)):
                    if x is None: continue
                    k = (tag, lvl, reg, R, src)
                    a = acc.setdefault(k, np.zeros(3))
                    a += [(m & (x >= lvl)).sum(), (m & (pp >= lvl)).sum(), (m & (x >= lvl) & near).sum()]
# recent: published
n = 0
for f in sorted(glob.glob(D + "2026*.json")):
    J = json.load(open(f)); init = int(J["init"]) if "init" in J else int(f[-13:-5])
    sp = J["specs"]["fg_imp"] if isinstance(J["specs"], dict) else None
    for d in ("1", "2", "3"):
        dd = J["days"].get(d)
        if not dd or "pp" not in dd or "fg_imp" not in dd["fields"]: continue
        pp = u8(dd["pp"]["grid"]).astype(int); pp[pp == 255] = 0
        g = u8(dd["fields"]["fg_imp"]["grid"]).astype(float); fimp = np.where(g == 255, np.nan, g * sp.get("s", .01) + sp.get("o", 0))
        w = u8(dd["wpc"]["08Z"]["grid"]).astype(int) if "08Z" in dd.get("wpc", {}) else None
        if w is not None: w[w == 255] = 0
        G = ingredients(init, int(d))
        if G is None: continue
        add("2026 Oct14-Dec", fimp, w, pp, G["cape_max"].astype(float), dd["pp"]["status"]); n += 1
print("recent grids", n)
# last year, same dates, backtest live chain
from scripts.s115_overlay import to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s124_pp import pp_backtest
from scripts.s133_d45 import shadow
model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
ML, WG = S.ml_grids(), S.wpc_grids()
z = np.load(C.PROCESSED / "s157_preds.npz")
GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
keys = sorted(k for k in ML if 20251014 <= k[0] <= 20251212 and k[1] <= 3 and k in GC)
PP = pp_backtest({k[0] for k in keys}); keys = [k for k in keys if k[0] in PP]
AI, SV = aifs_grids(keys), sev_grids(); m2 = 0
for k in keys:
    G = ingredients(init_of(*k), k[1])
    if G is None: continue
    f = shadow(GC[k], ML[k], AI.get(k), SV.get(k), k[1], model)
    add("2025 Oct14-Dec", f, np.asarray(WG[k]) if k in WG else None, np.asarray(PP[k[0]]), G["cape_max"].astype(float), "final"); m2 += 1
print("last-year grids", m2)
for lvl, nm in ((1, "MRGL+"), (2, "SLGT+")):
    print(f"\n{nm}  (size = forecast / PP cells; verified = share of forecast cells with PP at the level within 1 cell)")
    for reg in ("all", "East"):
        for R in ("lowCAPE", "other"):
            row = []
            for tag in ("2025 Oct14-Dec", "2026 Oct14-Dec"):
                for src in ("model", "WPC"):
                    a = acc.get((tag, lvl, reg, R, src))
                    row.append(f"{src} {a[0]/max(a[1],1):.2f}/{a[2]/max(a[0],1):.2f}" if a is not None else f"{src} -")
            a = acc[("2026 Oct14-Dec", lvl, reg, R, "model")]
            print(f"  {reg:4s} {R:7s} | 2025: {row[0]}  {row[1]} | 2026: {row[2]}  {row[3]}  (2026 PP cells {int(a[1])}, model cells {int(a[0])})")
