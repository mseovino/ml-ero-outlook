"""Section 143: SLGT small-area minimum (rules.S_n) vs PP v5 (VALIDATION.md 143).
    python -m scripts.s143_slgt_small   -> output/s143_slgt_small.txt
"""
import copy
import json

import numpy as np

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows as srows, to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s124_pp import L, pp_backtest
from scripts.s133_d45 import shadow

OUTF = C.OUTPUT / "s143_slgt_small.txt"
SNS = (15, 10, 5, 0)
SEAS = {"choose": (20250702, 20250930), "confirm": (20260601, 20260930), "cool": (20251001, 20260531)}
WEST = grid.LON2D <= -104
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def cnt(g, pp):
    """[h, f, o] for MRGL+, SLGT+, MDT+ (land), then the same for West and East."""
    out = []
    for reg in (L, L & WEST, L & ~WEST):
        for thr, t in ((0.05, 1), (0.15, 2), (0.40, 3)):
            f, o = (np.nan_to_num(g, nan=0.0) >= thr) & reg, (pp >= t) & reg
            out += [(f & o).sum(), f.sum(), o.sum()]
    return out


def csi(a, k):   # k: 0 MRGL+, 3 SLGT+, 6 MDT+ (+9 West, +18 East)
    h, f, o = a[..., k], a[..., k + 1], a[..., k + 2]
    return h / np.maximum(f + o - h, 1)


def bias(a, k):
    return a[..., k + 1] / np.maximum(a[..., k + 2], 1)


def main():
    dates, T, _ = S.load_truth()
    ML, REG = S.ml_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    GC = {k: a for k, a in to_grids(R, np.load(C.PROCESSED / "s115_C.npz")["p"], ML).items() if k[1] <= 3}
    AI, SV = aifs_grids(list(GC)), sev_grids()
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    cur = model["rules"]["S_n"]
    assert cur == 15
    PP = pp_backtest({k[0] for k in GC})
    models = {}
    for sn in SNS:
        m = copy.deepcopy(model)
        m["rules"]["S_n"] = sn
        models[sn] = m
    log("Section 143: SLGT small-area minimum S_n vs PP v5; deployed chain otherwise. Seasons: " +
        ", ".join(f"{k} {a}..{b}" for k, (a, b) in SEAS.items()))
    for d in (1, 2, 3):
        K = sorted(k for k in GC if k[1] == d and k[0] in PP)
        A = {sn: np.array([cnt(shadow(GC[k], ML[k], AI.get(k), SV.get(k), d, models[sn]), PP[k[0]]) for k in K], float) for sn in SNS}
        vday = np.array([k[0] for k in K])
        sel = {s: (vday >= a) & (vday <= b) for s, (a, b) in SEAS.items()}
        log(f"\n================ Day {d} ({len(K)} grids; choose {sel['choose'].sum()}, confirm {sel['confirm'].sum()}, cool {sel['cool'].sum()}) ================")
        for sn in SNS:
            r = []
            for s in SEAS:
                a = A[sn][sel[s]].sum(0)
                r.append(f"{s} SLGT+ {csi(a, 3):.3f} (bias {bias(a, 3):.2f}) MDT+ {csi(a, 6):.3f} MRGL+ {csi(a, 0):.3f} | "
                         f"West SLGT+ {csi(a, 12):.3f} East {csi(a, 21):.3f}")
            log(f"  S_n {sn:2d}: " + "\n          ".join(r))
        ch = {sn: A[sn][sel["choose"]].sum(0) for sn in SNS}
        ok = [sn for sn in SNS if csi(ch[sn], 6) >= csi(ch[cur], 6) - 0.005]
        top = max(csi(ch[sn], 3) for sn in ok)
        tied = [sn for sn in ok if csi(ch[sn], 3) >= top - 0.002]
        pick = max(tied)
        log(f"  SELECTION (choose): eligible {ok}; best SLGT+ CSI {top:.3f}; tied {tied}; picked S_n {pick}")
        if pick == cur:
            log(f"  => Day {d}: current chosen; no change")
            continue
        X, Y = A[pick][sel["confirm"]], A[cur][sel["confirm"]]
        vc = vday[sel["confirm"]]
        days = np.unique(vc)
        idx = [np.where(vc == v)[0] for v in days]
        cis = []
        for seed in (127, 2):
            rng = np.random.default_rng(seed)
            bs = []
            for _ in range(1000):
                j = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                bs.append(csi(X[j].sum(0), 3) - csi(Y[j].sum(0), 3))
            cis.append(np.percentile(bs, [2.5, 97.5]))
        p1 = all(ci[0] > 0 for ci in cis)
        p2 = csi(X.sum(0), 6) >= csi(Y.sum(0), 6) - 0.005
        Xc, Yc = A[pick][sel["cool"]].sum(0), A[cur][sel["cool"]].sum(0)
        p3 = csi(Xc, 3) >= csi(Yc, 3) - 0.005 and csi(Xc, 6) >= csi(Yc, 6) - 0.01
        log(f"  confirm SLGT+ CSI {csi(Y.sum(0), 3):.3f} -> {csi(X.sum(0), 3):.3f} (CI seed 127 [{cis[0][0]:+.3f}, {cis[0][1]:+.3f}], "
            f"seed 2 [{cis[1][0]:+.3f}, {cis[1][1]:+.3f}]) -> (1) {'pass' if p1 else 'FAIL'}")
        log(f"  confirm MDT+ CSI {csi(Y.sum(0), 6):.3f} -> {csi(X.sum(0), 6):.3f} -> (2) {'pass' if p2 else 'FAIL'}")
        log(f"  cool SLGT+ {csi(Yc, 3):.3f} -> {csi(Xc, 3):.3f}, MDT+ {csi(Yc, 6):.3f} -> {csi(Xc, 6):.3f} -> (3) {'pass' if p3 else 'FAIL'}")
        log(f"  => Day {d}: S_n {pick} {'PASS' if p1 and p2 and p3 else 'FAIL (keep current)'}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
