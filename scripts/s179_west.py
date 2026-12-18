"""Section 179: West lead consistency (Days 4-5 scale) and West MDT intensity check (VALIDATION.md 179).
    python -m scripts.s179_west [SITE_JSON_DIR]   -> output/s179_west.txt
Backtest: s157 C0 through the live chain (Days 1-3 with 176 regime line and 178 H1, as s178; Days 4-5 as s133).
SITE_JSON_DIR (optional): published run JSONs (<init>.json or v_<init>.json) for the live check against provisional PP.
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import impact_overlay as IO
from scripts import s114_scorecard as S
from scripts.s115_overlay import to_grids
from scripts.s164_two_tier import init_of
from scripts.s178_refit_below_mdt import chain, regime

OUTF = C.OUTPUT / "s179_west.txt"
VDIR = C.PROCESSED / "v20_inputs_2run"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
KS = [0.5, 0.6, 0.7, 0.8, 0.9]
SETS = {"Pacific": ("Pacific",), "West": ("Pacific", "WEST other")}
XS = [0.25, 0.35, 0.50]
LEV = ((0.05, 1), (0.15, 2), (0.40, 3))
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)
bias = lambda a: a[..., 1] / np.maximum(a[..., 2], 1)
pod = lambda a: a[..., 0] / np.maximum(a[..., 2], 1)


def counts(f, pp, m):
    f = np.nan_to_num(f, nan=0.0)
    return [[((f >= t) & (pp >= lv) & m).sum(), ((f >= t) & m).sum(), ((pp >= lv) & m).sum()] for t, lv in LEV]


def ratio_of(ini, d):
    vf = VDIR / f"{ini}.npz"
    if not vf.exists():
        return None
    with np.load(vf) as zv:
        if f"{d}_r_aifs_pk6" not in zv.files:
            return None
        return np.fmax(zv[f"{d}_r_aifs_pk6"].astype(float), zv[f"{d}_r_ag_pk6"].astype(float))


def mdt_cap(f, r, W, x):
    return np.where(W & (np.nan_to_num(f) >= 0.40) & (np.nan_to_num(r, nan=0.0) < x), 0.39, f)


def boot(A, days, j, base_j=0, score=None, seeds=(0, 1, 2)):
    ud = np.unique(days)
    pos = {u: np.flatnonzero(days == u) for u in ud}
    los = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(1000):
            idx = np.concatenate([pos[u] for u in rng.choice(ud, len(ud))])
            a = A[idx].sum(0)
            bs.append(score(a[j]) - score(a[base_j]))
        los.append(np.percentile(bs, 2.5))
    return los


def main(site=None):
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s124_pp import L, pp_backtest
    from scripts.s133_d45 import shadow
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    model["rules"].pop("guard_R", None)
    ML, REG = S.ml_grids(), S.regions()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    rows = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    GC, G1 = to_grids(rows, z["C0"], ML), to_grids(rows, z["C1"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 5 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids([k for k in keys if k[1] <= 3]), sev_grids()
    WM = {n: np.isin(REG, s) & L for n, s in SETS.items()}
    W = WM["West"]
    log(f"Section 179: {len(keys)} grids; by lead " + " ".join(f"D{d} {sum(k[1] == d for k in keys)}" for d in range(1, 6)))

    def live(k):
        d = k[1]
        if d >= 4:
            return shadow(GC[k], ML[k], None, None, d, model)
        t = IO.day_rules(model, d)[0]
        c0 = GC[k]
        h = np.where(np.isfinite(c0) & (c0 >= t), c0, np.minimum(G1[k], t - 1e-6)) if d in model["rules"].get("H1_days", []) else c0
        return chain(h, ML[k], AI.get(k), SV.get(k), d, model, regime(init_of(*k), d, L))

    # ---- 179a + 179b + 179c in one pass
    names_b = ["live"] + [f"{sn} k{kk:.1f}" for sn in SETS for kk in KS]
    names_c = ["live"] + [f"x {x:.2f}" for x in XS]
    A = np.zeros((len(keys), 3, 3))                      # West, live: level x (h, f, o)
    B = {d: [] for d in (4, 5)}                          # per Day 4-5 grid: cand x level x 3 (West)
    Bk = {d: [] for d in (4, 5)}
    Cc, Ck, mdt_rows, noratio, c_ok = [], [], [], 0, True
    for i, k in enumerate(keys):
        v, d = k
        pp = np.asarray(PP[v])
        f = live(k)
        A[i] = counts(f, pp, W)
        if d >= 4:
            row = [counts(f, pp, W)]
            for sn in SETS:
                for kk in KS:
                    m = WM[sn]
                    fk = shadow(np.where(m, GC[k] * kk, GC[k]), np.where(m, ML[k] * kk, ML[k]), None, None, d, model)
                    row.append(counts(fk, pp, W))
            B[d].append(row)
            Bk[d].append(v)
        else:
            r = ratio_of(init_of(v, d), d)
            if r is None:
                noratio += 1
            row = [counts(f, pp, W)]
            for x in XS:
                fc = f if r is None else mdt_cap(f, r, W, x)
                c_ok &= bool(((np.nan_to_num(fc) >= .15) == (np.nan_to_num(f) >= .15)).all())
                row.append(counts(fc, pp, W))
            Cc.append(row)
            Ck.append(k)
            mm = W & (np.nan_to_num(f) >= 0.40)
            if mm.any():
                near = ndi.binary_dilation(mm, np.ones((3, 3), bool), iterations=2) & L
                mdt_rows.append((v, d, int(mm.sum()), None if r is None else float(np.nanmax(np.where(mm, r, np.nan))),
                                 int(pp[mm].max()), int(pp[near].max())))
    kd = np.array([k[1] for k in keys])
    cool = np.array([(k[0] // 100 % 100) in COOL for k in keys])
    log("\n=== 179a: West (Pacific + WEST other), live chain, by lead: MRGL+ | SLGT+ | MDT+ as CSI / bias / POD (fcst cells, obs cells) ===")
    for sl, sel0 in (("all", np.ones(len(keys), bool)), ("cool", cool), ("warm", ~cool)):
        log(f" {sl}:")
        for d in range(1, 6):
            a = A[sel0 & (kd == d)].sum(0)
            log(f"  Day {d}: " + " | ".join(f"{csi(a[li]):.3f}/{bias(a[li]):.2f}/{pod(a[li]):.2f} ({int(a[li, 1])}, {int(a[li, 2])})" for li in range(3)))
    # ---- 179b
    log("\n=== 179b: West Days 4-5 scale (West cells; score = mean of MRGL+ and SLGT+ CSI pooled over Days 4-5) ===")
    Bd = np.concatenate([np.array(B[4]), np.array(B[5])])     # n x cand x level x 3
    bdays = np.array(Bk[4] + Bk[5])
    blead = np.array([4] * len(B[4]) + [5] * len(B[5]))
    bcool = np.array([(v // 100 % 100) in COOL for v in bdays])
    score = lambda a: (csi(a[..., 0, :]) + csi(a[..., 1, :])) / 2
    tot = Bd.sum(0)
    base = score(tot[0])
    passing = []
    for j, n in enumerate(names_b):
        sc = score(tot[j])
        d4, d5 = Bd[blead == 4].sum(0), Bd[blead == 5].sum(0)
        cl = Bd[bcool].sum(0)
        msg = (f"  {n:14s} score {sc:.4f} ({sc - base:+.4f}); MRGL+ {csi(tot[j, 0]):.3f}/{bias(tot[j, 0]):.2f}, SLGT+ {csi(tot[j, 1]):.3f}/"
               f"{bias(tot[j, 1]):.2f}, MDT+ {csi(tot[j, 2]):.3f}/{bias(tot[j, 2]):.2f}; D4 M/S {csi(d4[j, 0]):.3f}/{csi(d4[j, 1]):.3f}, "
               f"D5 M/S {csi(d5[j, 0]):.3f}/{csi(d5[j, 1]):.3f}; cool gain {score(cl[j]) - score(cl[0]):+.4f}")
        if j:
            los = boot(Bd, bdays, j, score=score)
            c2 = all(csi(dd[j, li]) >= csi(dd[0, li]) - 0.005 for dd in (d4, d5) for li in (0, 1))
            ok = sc - base >= 0.005 and min(los) > 0 and c2 and score(cl[j]) - score(cl[0]) >= 0
            if ok:
                passing.append(j)
            msg += f"; lower bounds {', '.join(f'{x:+.4f}' for x in los)}; per-lead ok {c2} -> {'ok' if ok else 'fails'}"
        log(msg)
    chosen_b = None
    if passing:
        best = max(score(tot[j]) for j in passing)
        near_ = [j for j in passing if score(tot[j]) >= best - 0.002]
        kof = lambda j: float(names_b[j].split("k")[-1])
        chosen_b = sorted(near_, key=lambda j: (-kof(j), 0 if names_b[j].startswith("Pacific") else 1))[0]
        log(f"  => 179b PASS: {names_b[chosen_b]}")
    else:
        log("  => 179b FAIL: no candidate passes")
    # ---- 179c
    log(f"\n=== 179c: West MDT needs peak 6-h ratio >= x (Days 1-3); grids without ratio inputs (unchanged): {noratio}; SLGT+ unchanged: {c_ok} ===")
    Cd = np.array(Cc)
    cdays = np.array([k[0] for k in Ck])
    tc = Cd.sum(0)
    for j, n in enumerate(names_c):
        log(f"  {n:8s} West MDT+ CSI {csi(tc[j, 2]):.3f} bias {bias(tc[j, 2]):.2f} POD {pod(tc[j, 2]):.2f} (fcst {int(tc[j, 2, 1])}, obs {int(tc[j, 2, 2])}, hits {int(tc[j, 2, 0])})")
    mdays = sorted({(r[0]) for r in mdt_rows})
    log(f"  West MDT forecast days (any of Days 1-3): {len(mdays)}; rows (valid, lead, cells, peak ratio on cells, PP max on cells, PP max within 2 cells):")
    for r in mdt_rows:
        log(f"    {r}")
    pc = [j for j in range(1, len(names_c)) if csi(tc[j, 2]) >= csi(tc[0, 2]) and tc[j, 2, 1] < tc[0, 2, 1]]
    if pc:
        best = max(csi(tc[j, 2]) for j in pc)
        ch = max(j for j in pc if csi(tc[j, 2]) >= best - 0.005)
        log(f"  => 179c PASS: {names_c[ch]}" + ("; fewer than 10 West MDT days: descriptive, deploy is a judgment call" if len(mdays) < 10 else ""))
    else:
        log("  => 179c FAIL: no candidate keeps West MDT+ CSI while removing MDT cells")
    # ---- live check (provisional PP; not used for selection)
    if site:
        live_check(Path(site), model, WM, shadow, L)
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


def live_check(site, model, WM, shadow, L):
    def load(run):
        for p in (site / f"v_{run}.json", site / f"{run}.json"):
            if p.exists():
                return json.loads(p.read_text())
    u8 = lambda g: np.frombuffer(base64.b64decode(g), np.uint8).reshape(grid.NY, grid.NX)
    pv = lambda g: (lambda e: np.where(e == 255, np.nan, e / 100.0))(u8(g).astype(float))
    W = WM["West"]
    # PP by valid date (provisional), taken from any run that carries it
    PPL = {}
    runs = {}
    d0 = dt.date(2026, 10, 14)
    while d0 <= dt.date(2026, 12, 18):
        s = d0.strftime("%Y%m%d")
        J = load(s)
        if J:
            runs[s] = J
            for dk, dd in J["days"].items():
                if dd.get("pp", {}).get("grid"):
                    PPL[dd["valid"].replace("-", "")] = u8(dd["pp"]["grid"]).astype(int)
        d0 += dt.timedelta(days=1)
    log(f"\n=== Live check, runs 10/14-12/18 vs provisional PP ({len(PPL)} valid days with PP); not used for selection ===")
    cand = [("live", None)] + [(f"{sn} k{kk:.1f}", (sn, kk)) for sn in WM for kk in KS]
    T = {d: np.zeros((len(cand), 3, 3)) for d in range(1, 6)}
    par = 0
    for run, J in runs.items():
        for dk, dd in J["days"].items():
            d, v = int(dk), dd["valid"].replace("-", "")
            if v not in PPL or "fg_imp" not in dd.get("fields", {}):
                continue
            pp = np.where(PPL[v] == 255, 0, PPL[v])
            pub = pv(dd["fields"]["fg_imp"]["grid"])
            for j, (n, c) in enumerate(cand):
                if c is None:
                    T[d][j] += counts(pub, pp, W)
                elif d >= 4 and "fg_imp_pre" in dd["fields"]:
                    m = WM[c[0]]
                    pre, raw = pv(dd["fields"]["fg_imp_pre"]["grid"]), pv(dd["fg"]["grid"])
                    if j == 1:
                        mine = shadow(pre, raw, None, None, d, model)
                        cat = lambda g: np.searchsorted([.05, .15, .40, .70], np.nan_to_num(g), "right")
                        par += int((cat(mine) != cat(pub))[W].sum())
                    T[d][j] += counts(shadow(np.where(m, pre * c[1], pre), np.where(m, raw * c[1], raw), None, None, d, model), pp, W)
    log(f"  Days 4-5 parity (chain on published pre-rule grid vs published, West category cells differing, all runs): {par}")
    for d in range(1, 6):
        a = T[d][0]
        log(f"  Day {d} live: MRGL+ {csi(a[0]):.3f}/{bias(a[0]):.2f} ({int(a[0, 1])}, {int(a[0, 2])}) | SLGT+ {csi(a[1]):.3f}/{bias(a[1]):.2f} "
            f"({int(a[1, 1])}, {int(a[1, 2])}) | MDT+ fcst {int(a[2, 1])} obs {int(a[2, 2])}")
    for d in (4, 5):
        log(f"  Day {d} candidates: " + "; ".join(f"{n} M {csi(T[d][j][0]):.3f}/{bias(T[d][j][0]):.2f} S {csi(T[d][j][1]):.3f}/{bias(T[d][j][1]):.2f}"
                                             for j, (n, _) in enumerate(cand)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
