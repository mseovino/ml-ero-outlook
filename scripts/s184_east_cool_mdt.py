"""Section 184: higher MDT bar in the East cool season (VALIDATION.md 184).
    python -m scripts.s184_east_cool_mdt SITE_JSON_DIR   -> output/s184_east_cool_mdt.txt
B = backtest East cool (s157 C0 through the live chain, as s181); L = published runs 10/14-12/21 vs provisional PP."""
import base64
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

OUTF = C.OUTPUT / "s184_east_cool_mdt.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
TS = (0.45, 0.50, 0.55, 0.60)
NAMES = ["live"] + [f"t {t:.2f}" for t in TS]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)


def apply(f, EAST, t):
    fn = np.nan_to_num(f)
    m = EAST & (fn >= 0.40) & (fn < t)
    return np.where(m, 0.39, f), m


def rows_for(f, pp, EAST):
    """per candidate: (hits, fcst, obs, changed, removed PP>=MDT, removed PP>=SLGT)"""
    out = []
    o = (pp >= 3) & EAST
    for j in range(len(NAMES)):
        g, m = (f, np.zeros_like(EAST)) if j == 0 else apply(f, EAST, TS[j - 1])
        fm = (np.nan_to_num(g) >= 0.40) & EAST
        out.append([(fm & o).sum(), fm.sum(), o.sum(), m.sum(), (m & (pp >= 3)).sum(), (m & (pp >= 2)).sum()])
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
    rws = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    GC, G1 = to_grids(rws, z["C0"], ML), to_grids(rws, z["C1"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 5 and k in GC and (k[0] // 100 % 100) in COOL)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids([k for k in keys if k[1] <= 3]), sev_grids()
    R = []   # (source, valid, lead, rows)
    ok = True
    for k in keys:
        v, d = k
        if d >= 4:
            f = shadow(GC[k], ML[k], None, None, d, model)
        else:
            t = IO.day_rules(model, d)[0]
            c0 = GC[k]
            h = np.where(np.isfinite(c0) & (c0 >= t), c0, np.minimum(G1[k], t - 1e-6))
            f = chain(h, ML[k], AI.get(k), SV.get(k), d, model, regime(init_of(*k), d, L))
        R.append(("B", v, d, rows_for(f, np.asarray(PP[v]), EAST)))
        for t in TS:
            g, _ = apply(f, EAST, t)
            ok &= bool(((np.nan_to_num(g) >= .15) == (np.nan_to_num(f) >= .15)).all() and ((np.nan_to_num(g) >= .70) == (np.nan_to_num(f) >= .70)).all())
    u8 = lambda g: np.frombuffer(base64.b64decode(g), np.uint8).reshape(53, 119)
    runs = {os.path.basename(p)[:8]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(site, "2026*.json")))}
    PPL = {}
    for J in runs.values():
        for dd in J["days"].values():
            if dd.get("pp", {}).get("grid"):
                PPL[dd["valid"].replace("-", "")] = np.where(u8(dd["pp"]["grid"]) == 255, 0, u8(dd["pp"]["grid"])).astype(int)
    special = {}
    for r, J in runs.items():
        if not ("20261014" <= r <= "20261221"):
            continue
        for dk, dd in J["days"].items():
            v, d = dd["valid"].replace("-", ""), int(dk)
            fld = dd["fields"].get("fg_imp")
            if fld is None:
                continue
            a = u8(fld["grid"]).astype(float)
            f = np.where(a == 255, np.nan, a * J["specs"]["fg_imp"]["s"] + J["specs"]["fg_imp"]["o"])
            if (r, d) in (("20261202", 5), ("20261203", 4), ("20261221", 3), ("20261221", 4)):
                special[(r, d)] = [int(((np.nan_to_num(apply(f, EAST, t)[0] if t else f)) >= .40)[EAST].sum()) for t in (None,) + TS]
            if v in PPL and (int(v[4:6]) in COOL):
                R.append(("L", int(v), d, rows_for(f, PPL[v], EAST)))
    log(f"Section 184: B {sum(x[0] == 'B' for x in R)} grids, L {sum(x[0] == 'L' for x in R)} grids (with provisional PP); "
        f"MRGL+/SLGT+/HIGH unchanged: {ok}")
    A = np.array([x[3] for x in R], float)       # n x cand x 6
    src = np.array([x[0] for x in R]); vd = np.array([x[1] for x in R]); ld = np.array([x[2] for x in R])
    tot = A.sum(0)
    for s in ("B", "L"):
        for lg, lm in (("D1-3", ld <= 3), ("D4-5", ld >= 4)):
            a = A[(src == s) & lm].sum(0)
            log(f"  {s} {lg}: " + " | ".join(f"{n} CSI {csi(a[j, :3]):.3f} fcst {int(a[j, 1])} hits {int(a[j, 0])}" for j, n in enumerate(NAMES)))
    ud = np.unique(vd)
    pos = {u: np.flatnonzero(vd == u) for u in ud}
    passing = []
    log(f"\n=== pooled B + L (obs {int(tot[0, 2])}) ===")
    for j, n in enumerate(NAMES):
        a = tot[j]
        msg = f"  {n:7s} CSI {csi(a[:3]):.3f} ({csi(a[:3]) - csi(tot[0, :3]):+.3f}) fcst {int(a[1])} hits {int(a[0])}"
        if j:
            bB, bL = A[src == "B"].sum(0), A[src == "L"].sum(0)
            chd = len({vd[q] for q in np.flatnonzero(A[:, j, 3] > 0)})
            los = []
            for seed in (0, 1, 2):
                rng = np.random.default_rng(seed)
                bs = []
                for _ in range(1000):
                    idx = np.concatenate([pos[u] for u in rng.choice(ud, len(ud))])
                    s_ = A[idx].sum(0)
                    bs.append(csi(s_[j, :3]) - csi(s_[0, :3]))
                los.append(np.percentile(bs, 2.5))
            c1 = csi(a[:3]) - csi(tot[0, :3]) >= 0.005 and min(los) > 0
            c2 = csi(bB[j, :3]) >= csi(bB[0, :3]) - 0.005 and csi(bL[j, :3]) >= csi(bL[0, :3]) - 0.005
            c3 = chd >= 10
            if c1 and c2 and c3:
                passing.append(j)
            msg += (f"; removed {int(a[3])} (PP>=MDT {int(a[4])}, PP>=SLGT {int(a[5])}); B {csi(bB[j, :3]):.3f} vs {csi(bB[0, :3]):.3f}, "
                    f"L {csi(bL[j, :3]):.3f} vs {csi(bL[0, :3]):.3f}; days {chd}; lower bounds {', '.join(f'{q:+.4f}' for q in los)} "
                    f"-> {'ok' if c1 and c2 and c3 else 'fails'} ({int(c1)}{int(c2)}{int(c3)})")
        log(msg)
    if passing:
        best = max(csi(tot[j, :3]) for j in passing)
        ch = min(j for j in passing if csi(tot[j, :3]) >= best - 0.003)
        log(f"  => 184 PASS: {NAMES[ch]}")
    else:
        log("  => 184 FAIL: no candidate passes")
    log(f"\nEast MDT cells (live, then each t): {special}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
