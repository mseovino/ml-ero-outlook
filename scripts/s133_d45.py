"""Section 133 (descriptive): Days 4-5 categories vs PP v5, with Days 1-3 alongside (VALIDATION.md 133).
    python -m scripts.s133_d45 SITE_MAP_DIR   -> output/s133_d45.txt
SITE_MAP_DIR = published map data (for the live Days 4-5 MDT list and the parity check)."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import impact_overlay as IO
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows as srows, to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import TAU, sev_grids
from scripts.s124_pp import L, catgrid, pp_backtest

OUTF = C.OUTPUT / "s133_d45.txt"
LV = np.array([0.0, 0.05, 0.15, 0.40, 0.70])
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def shadow(c, raw, aifs, sev, d, model):
    """The live impact-scale chain (impact_overlay.apply_init_detail after calibration) for a calibrated grid c."""
    t, _ = IO.day_rules(model, d)
    cal = IO.mdt_remap(c, t)
    fin = IO.rules(cal, model, raw, aifs, d)
    if sev is not None and d in TAU:
        fin = IO.sev_override(fin, cal, sev, TAU[d])
    return fin


def cnt(g, pp):
    out = []
    for thr, t in ((0.05, 1), (0.15, 2), (0.40, 3)):
        f, o = (np.nan_to_num(g, nan=0.0) >= thr) & L, (pp >= t) & L
        out += [(f & o).sum(), f.sum(), o.sum()]
    return out


def csi(a, k):
    h, f, o = a[..., 3 * k], a[..., 3 * k + 1], a[..., 3 * k + 2]
    return h / np.maximum(f + o - h, 1)


def main(site):
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    dates, T, _ = S.load_truth()
    ML, W, REG = S.ml_grids(), S.wpc_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    assert (zc["v"] == R["v"]).all() and (zc["cell"] == R["cell"]).all()
    GC = to_grids(R, zc["p"], ML)
    AI, SV = aifs_grids([k for k in GC if k[1] <= 3]), sev_grids()
    PP = pp_backtest({k[0] for k in GC})
    log("Section 133: Days 1-5 categories vs PP v5 (descriptive). Backtest 2025-07-02..2026-09-30; shadow = live chain on the "
        "leave-one-month-out calibration (Days 4-5: no AIFS, no severity override, as live).")
    # ---- parity: the chain on the live 12/02 run's calibration-only grid equals the published Days 4-5 shadow
    site = Path(site)
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX).astype(float)
    pv = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]))
    rec = json.loads((site / "20261202.json").read_text())
    for d in (4, 5):
        dd = rec["days"][str(d)]
        pre, pub = pv(dd["fields"]["fg_imp_pre"]), pv(dd["fields"]["fg_imp"])
        raw = pv(dd["fg"])
        mine = shadow(pre, raw, None, None, d, model)
        a, b = np.searchsorted([.05, .15, .40, .70], np.nan_to_num(mine), "right"), np.searchsorted([.05, .15, .40, .70], np.nan_to_num(pub), "right")
        log(f"parity Day {d} (12/02 run, published pre-rule grid through the backtest chain): category cells differing {int((a != b)[L].sum())} "
            f"(values are 1% steps in the published grid)")
    seas = {"warm": lambda v: (v // 100 % 100) in (6, 7, 8, 9), "cool": lambda v: (v // 100 % 100) not in (6, 7, 8, 9)}
    for d in (1, 2, 3, 4, 5):
        K = sorted(k for k in GC if k[1] == d and k[0] in PP and k in W and k[0] <= 20260930)
        A = {"WPC": [], "first_guess": [], "shadow": []}
        mdt_list = []
        for k in K:
            sh = shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model)
            pp = PP[k[0]]
            A["shadow"].append(cnt(sh, pp))
            A["first_guess"].append(cnt(ML[k], pp))
            A["WPC"].append(cnt(LV[np.clip(catgrid(W[k]), 0, 4)], pp))
            if d >= 4 and (np.nan_to_num(sh) >= .40)[L].any():
                m = (np.nan_to_num(sh) >= .40) & L
                near = ndi.binary_dilation(m, np.ones((3, 3)), iterations=4) & L
                mdt_list.append((k[0], int(m.sum()), int(pp[m].max()), int(pp[near].max()), int(catgrid(W[k])[near].max())))
        A = {n: np.array(a, float) for n, a in A.items()}
        vday = np.array([k[0] for k in K])
        log(f"\n=== Day {d}: {len(K)} days ===")
        for sname, fn in (("all", lambda v: True), *seas.items()):
            sel = np.array([fn(v) for v in vday])
            for n, a in A.items():
                s = a[sel].sum(0)
                days_mdt = float((a[sel][:, 7] > 0).mean())
                log(f"  {sname:4s} {n:12s} CSI MRGL+ {csi(s, 0):.3f} SLGT+ {csi(s, 1):.3f} MDT+ {csi(s, 2):.3f} | bias SLGT+ "
                    f"{s[4] / max(s[5], 1):.2f} MDT+ {s[7] / max(s[8], 1):.2f} | days with MDT {days_mdt:.0%}")
        days = np.unique(vday)
        idx = [np.where(vday == v)[0] for v in days]
        for n in ("first_guess", "shadow"):
            for k_, lab in ((1, "SLGT+"), (2, "MDT+")):
                X, Y = A[n], A["WPC"]
                cis = []
                for seed in (133, 2):
                    rng, bs = np.random.default_rng(seed), []
                    for _ in range(1000):
                        j = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                        bs.append(csi(X[j].sum(0), k_) - csi(Y[j].sum(0), k_))
                    cis.append(np.percentile(bs, [2.5, 97.5]))
                log(f"  {n:12s} {lab} CSI minus WPC {csi(X.sum(0), k_) - csi(Y.sum(0), k_):+.3f}  CI [{cis[0][0]:+.3f}, {cis[0][1]:+.3f}] / [{cis[1][0]:+.3f}, {cis[1][1]:+.3f}]")
        if d >= 4:
            log(f"  shadow MDT days {len(mdt_list)} of {len(K)}; (valid, MDT cells, PP v5 max on the MDT cells, PP v5 max within ~200 km, WPC max within ~200 km):")
            for x in mdt_list:
                log(f"    {x}")
            if mdt_list:
                arr = np.array([x[3] for x in mdt_list])
                log(f"  PP v5 within ~200 km of a Day {d} shadow MDT: HIGH {int((arr >= 4).sum())}, MDT {int((arr == 3).sum())}, SLGT {int((arr == 2).sum())}, "
                    f"MRGL {int((arr == 1).sum())}, none {int((arr == 0).sum())}")
    # ---- live Days 4-5 MDT since 10/14 (published shadow) vs PP v5 (pp_live)
    log("\n=== Live runs since 10/14: every Days 4-5 shadow MDT ===")
    for f in sorted(site.glob("2026*.json")):
        r = json.loads(f.read_text())
        for d in ("4", "5"):
            x = r["days"].get(d)
            if not x or "fg_imp" not in x.get("fields", {}):
                continue
            g = np.nan_to_num(pv(x["fields"]["fg_imp"]))
            m = (g >= .40) & L
            if not m.any():
                continue
            v = x["valid"].replace("-", "")
            pf = C.PROCESSED / "pp_live" / f"{v}.npz"
            near = ndi.binary_dilation(m, np.ones((3, 3)), iterations=4) & L
            pp = np.load(pf)["cat"] if pf.exists() else None
            log(f"  run {f.stem} Day {d} valid {v}: {int(m.sum())} MDT cells, peak {g[L].max():.2f}; PP v5 "
                + ("not built yet" if pp is None else f"max on cells {int(pp[m].max())}, within ~200 km {int(pp[near].max())}"))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
