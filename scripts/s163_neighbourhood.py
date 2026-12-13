"""Section 163: MDT / HIGH must hold at neighbourhood scale (VALIDATION.md 163; pre-registered before any number).
    python -m scripts.s163_neighbourhood [SITE_JSON_DIR]   -> output/s163_neighbourhood.txt
Demote-only: where the live chain f >= .40, category = min(cat(f), cat(fs)) with fs = the chain on the land-normalized
Gaussian-smoothed calibrated grid (sigma 1 / 1.5 / 2.5 cells); floor SLGT (.39), MDT top .69. Areas scored as 162.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s158_layer_audit import boot, counts, csi

OUTF = C.OUTPUT / "s163_neighbourhood.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
SIGMAS = (1.0, 1.5, 2.5)
K3 = np.ones((3, 3), bool)
THR = np.array([0.05, 0.15, 0.40, 0.70])
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def smooth(c, s, L):
    m = (np.isfinite(c) & L).astype(float)
    num = ndi.gaussian_filter(np.nan_to_num(c) * m, s, mode="constant")
    den = ndi.gaussian_filter(m, s, mode="constant")
    return np.where(np.isfinite(c), num / np.maximum(den, 1e-6), np.nan)


def demote(f, fs):
    f0, s0 = np.nan_to_num(f, nan=0.0), np.nan_to_num(fs, nan=0.0)
    cf, cs = np.searchsorted(THR, f0, "right"), np.searchsorted(THR, s0, "right")
    new = np.maximum(np.minimum(cf, cs), 2)
    out = np.where((f0 >= 0.40) & (new < cf), np.where(new == 3, np.minimum(f0, 0.69), np.minimum(f0, 0.39)), f)
    return out


def areas(f, pp, L):
    """(MDT areas, verified, wrong), (HIGH areas, PP-HIGH verified, wrong)."""
    out = []
    for thr, ok in ((0.40, 3), (0.70, 4)):
        lab, n = ndi.label((np.nan_to_num(f) >= thr) & L, K3)
        v = w = 0
        for j in range(1, n + 1):
            near = ndi.binary_dilation(lab == j, K3, iterations=2) & L
            mx = pp[near].max()
            v += mx >= ok
            w += mx <= 2
        out += [n, v, w]
    return out


def main(site=None):
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    GC = to_grids({"v": z["v"], "d": z["d"], "cell": z["cell"]}, z["C0"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    arms = ["live"] + [f"N{s:g}" for s in SIGMAS]
    CNT = {a: [] for a in arms}
    AR = {a: [] for a in arms}
    for i, k in enumerate(keys):
        v, d = k
        pp = np.asarray(PP[v])
        f = shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, model)
        for a in arms:
            g = f if a == "live" else demote(f, shadow(smooth(GC[k], float(a[1:]), L), ML[k], AI.get(k), SV.get(k), d, model))
            CNT[a].append(counts(g, pp, L))
            AR[a].append(areas(g, pp, L))
        if i % 200 == 0:
            print(f"  {i}/{len(keys)}", flush=True)
    CNT = {a: np.array(x, float) for a, x in CNT.items()}
    AR = {a: np.array(x, float) for a, x in AR.items()}
    kd = np.array([k[1] for k in keys])
    cool = np.isin(np.array([k[0] // 100 % 100 for k in keys]), COOL)
    log(f"Section 163: {len(keys)} Days 1-3 grids. Areas: MDT+ (n / verified / wrong) | HIGH (n / PP-HIGH verified / wrong) | "
        f"cool MDT+ wrong | cell CSI MDT+ D1/D2/D3, HIGH D1/D2/D3")
    for a in arms:
        s = AR[a].sum(0)
        cs = AR[a][cool].sum(0)
        cm = [csi(CNT[a][kd == d].sum(0), 2) for d in (1, 2, 3)]
        ch = [csi(CNT[a][kd == d].sum(0), 3) for d in (1, 2, 3)]
        log(f"  {a:5s} MDT+ {int(s[0]):4d} / {int(s[1]):4d} / {int(s[2]):4d} | HIGH {int(s[3]):4d} / {int(s[4]):3d} / {int(s[5]):3d} | "
            f"cool wrong {int(cs[2]):3d} | CSI " + " ".join(f"{x:.3f}" for x in cm) + " | " + " ".join(f"{x:.3f}" for x in ch))
    for d in (1, 2, 3):
        log(f"  Day {d}: " + " | ".join(f"{a} MDT+ wrong {int(AR[a][kd == d].sum(0)[2])}, verified {int(AR[a][kd == d].sum(0)[1])}, "
                                         f"HIGH wrong {int(AR[a][kd == d].sum(0)[5])}" for a in arms))
    log("\n=== Pre-registered rule (each arm vs live) ===")
    L0, Lc = AR["live"].sum(0), AR["live"][cool].sum(0)
    passed = {}
    for a in arms[1:]:
        s, sc = AR[a].sum(0), AR[a][cool].sum(0)
        r = [s[2] <= 0.7 * L0[2], s[5] <= 0.6 * L0[5], s[1] >= 0.9 * L0[1], s[4] >= 0.8 * L0[4]]
        ok5 = True
        msg = []
        for d in (1, 2, 3):
            m = kd == d
            b = boot(CNT[a][m], CNT["live"][m], seeds=(163, 2))
            lo = min(b[sd][0][2] for sd in b)
            ok5 &= lo >= -0.01
            msg.append(f"D{d} MDT+ {csi(CNT[a][m].sum(0), 2) - csi(CNT['live'][m].sum(0), 2):+.3f} (lo {lo:+.3f})")
        hs = sum(csi(CNT[a][kd == d].sum(0), 3) for d in (1, 2, 3)) - sum(csi(CNT["live"][kd == d].sum(0), 3) for d in (1, 2, 3))
        X = np.concatenate([CNT[a][kd == d] for d in (1, 2, 3)])
        Y = np.concatenate([CNT["live"][kd == d] for d in (1, 2, 3)])
        b = boot(X, Y, seeds=(163, 2))
        hlo = min(b[sd][0][3] for sd in b)
        ok5 &= hlo >= -0.02
        r += [ok5, sc[2] <= 0.5 * Lc[2]]
        passed[a] = all(r)
        log(f"  {a}: (1) wrong MDT+ {int(s[2])} vs {int(L0[2])} {'ok' if r[0] else 'FAIL'}; (2) wrong HIGH {int(s[5])} vs {int(L0[5])} "
            f"{'ok' if r[1] else 'FAIL'}; (3) verified MDT+ {int(s[1])} vs {int(L0[1])} {'ok' if r[2] else 'FAIL'}; (4) PP-HIGH HIGH "
            f"{int(s[4])} vs {int(L0[4])} {'ok' if r[3] else 'FAIL'}; (5) {'; '.join(msg)}; HIGH summed {hs:+.3f} (pooled lo {hlo:+.3f}) "
            f"{'ok' if ok5 else 'FAIL'}; (6) cool wrong {int(sc[2])} vs {int(Lc[2])} {'ok' if r[5] else 'FAIL'}")
    ps = [a for a in arms[1:] if passed[a]]
    if not ps:
        log("=> NONE PASS: recorded, no live change")
    else:
        best = max(AR[a].sum(0)[1] for a in ps)
        pick = max((a for a in ps if AR[a].sum(0)[1] >= 0.98 * best), key=lambda a: float(a[1:]))
        log(f"=> PASS: {ps}; selected {pick}")
    if site:
        log("\n=== Descriptive: published grids (fg_imp_pre through the chain without AIFS / severity) ===")
        dec = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(np.frombuffer(base64.b64decode(f["grid"]), np.uint8)
                                                                        .reshape(grid.NY, grid.NX).astype(float))
        for p in sorted(Path(site).glob("*.json")):
            rec = json.loads(p.read_text())
            for d in (1, 2, 3):
                dd = rec["days"][str(d)]
                pre, raw, pub = dec(dd["fields"]["fg_imp_pre"]), dec(dd["fg"]), dec(dd["fields"]["fg_imp"])
                f = shadow(pre, raw, None, None, d, model)
                parts = [f"published HIGH {int((np.nan_to_num(pub) >= .7).sum())} MDT+ {int((np.nan_to_num(pub) >= .4).sum())}",
                         f"approx chain HIGH {int((np.nan_to_num(f) >= .7).sum())} MDT+ {int((np.nan_to_num(f) >= .4).sum())}"]
                for s in SIGMAS:
                    g = np.nan_to_num(demote(f, shadow(smooth(pre, s, L), raw, None, None, d, model)))
                    parts.append(f"N{s:g} HIGH {int((g >= .7).sum())} MDT+ {int((g >= .4).sum())}")
                log(f"  run {p.stem} Day {d} (valid {dd['valid']}): " + " | ".join(parts))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
