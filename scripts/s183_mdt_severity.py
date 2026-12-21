"""Section 183: MDT needs a Model B severity signal; Days 2-3 remap (VALIDATION.md 183).
    python -m scripts.s183_mdt_severity [SITE_JSON_DIR LIVE_DIR]   -> output/s183_mdt_severity.txt
Backtest: s157 C0 through the live chain exactly as s181 (Days 1-3). Optional live check: published run JSONs (for
provisional PP) and archived run folders <LIVE_DIR>/<init>/day{d}_modelb20.npz + day{d}_impactov.npz."""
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
from scripts.s182_mdt_source import unremap

OUTF = C.OUTPUT / "s183_mdt_severity.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
KS = (0.25, 0.50, 1.0)
NAMES = ["live"] + [f"S({k:.2f})" for k in KS] + ["R", "R+S(0.50)"]
STRATA = ("East cool", "East warm", "West cool", "West warm")
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


csi = lambda a: a[..., 0] / np.maximum(a[..., 1] + a[..., 2] - a[..., 0], 1)


def cands(f, pre_cal, sev, tau, L):
    """Candidate grids (in NAMES order after live). pre_cal = calibrated value before the MDT remap."""
    fn = np.nan_to_num(f)
    mdt = L & (fn >= 0.40) & (fn < 0.70)
    out = []
    for k in KS:
        m = mdt & np.isfinite(sev) & (np.nan_to_num(sev) < k * tau) if sev is not None else np.zeros_like(mdt)
        out.append((np.where(m, 0.39, f), m))
    r = mdt & np.isfinite(pre_cal) & (pre_cal < 0.40 - 1e-9)
    out.append((np.where(r, 0.39, f), r))
    s5 = mdt & np.isfinite(sev) & (np.nan_to_num(sev) < 0.5 * tau) if sev is not None else np.zeros_like(mdt)
    out.append((np.where(r | s5, 0.39, f), r | s5))
    return out


def main(site=None, livedir=None):
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import TAU, sev_grids
    from scripts.s124_pp import L, pp_backtest
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    model["rules"].pop("guard_R", None)
    ML, REG = S.ml_grids(), S.regions()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    rows = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    GC, G1 = to_grids(rows, z["C0"], ML), to_grids(rows, z["C1"], ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3 and k in GC)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP]
    AI, SV = aifs_grids(keys), sev_grids()
    WEST = np.isin(REG, ("Pacific", "WEST other")) & L
    EAST = L & ~WEST
    log(f"Section 183: {len(keys)} grids (Days 1-3); with severity {sum(k in SV for k in keys)}")
    nc = len(NAMES)
    A = np.zeros((len(keys), 2, nc, 3))
    CH = np.zeros((len(keys), 2, nc), int)
    RM3 = np.zeros((len(keys), 2, nc), int)
    RM2 = np.zeros((len(keys), 2, nc), int)
    ok_s = True
    for i, k in enumerate(keys):
        v, d = k
        pp = np.asarray(PP[v])
        t = IO.day_rules(model, d)[0]
        c0 = GC[k]
        h = np.where(np.isfinite(c0) & (c0 >= t), c0, np.minimum(G1[k], t - 1e-6)) if d in model["rules"].get("H1_days", []) else c0
        f = chain(h, ML[k], AI.get(k), SV.get(k), d, model, regime(init_of(*k), d, L))
        grids = [(f, np.zeros_like(L))] + cands(f, h, SV.get(k), TAU[d], L)
        for j, (g, m) in enumerate(grids):
            ok_s &= bool(((np.nan_to_num(g) >= .15) == (np.nan_to_num(f) >= .15)).all())
            for ri, Rm in enumerate((EAST, WEST)):
                fm = (np.nan_to_num(g) >= 0.40) & Rm
                A[i, ri, j] = [(fm & (pp >= 3)).sum(), fm.sum(), ((pp >= 3) & Rm).sum()]
                CH[i, ri, j] = (m & Rm).sum()
                RM3[i, ri, j] = (m & Rm & (pp >= 3)).sum()
                RM2[i, ri, j] = (m & Rm & (pp >= 2)).sum()
    log(f"MRGL+/SLGT+ unchanged: {ok_s}")
    vd = np.array([k[0] for k in keys]); ld = np.array([k[1] for k in keys])
    cool = np.array([(v // 100 % 100) in COOL for v in vd])
    decided = {}
    for sn in STRATA:
        ri = 0 if sn.startswith("East") else 1
        sel = cool if sn.endswith("cool") else ~cool
        As, CHs, days, lds = A[sel, ri], CH[sel, ri], vd[sel], ld[sel]
        tot = As.sum(0)
        ud = np.unique(days)
        pos = {u: np.flatnonzero(days == u) for u in ud}
        log(f"\n=== {sn}: {sel.sum()} grids; MDT+ vs PP pooled Days 1-3 (CSI, fcst, hits, obs) | per-lead CSI ===")
        passing = []
        for j, n in enumerate(NAMES):
            a = tot[j]
            pl = " ".join(f"D{d} {csi(As[lds == d].sum(0)[j]):.3f}/{int(As[lds == d].sum(0)[j][1])}" for d in (1, 2, 3))
            msg = f"  {n:10s} CSI {csi(a):.3f} ({csi(a) - csi(tot[0]):+.3f}) fcst {int(a[1]):5d} hits {int(a[0]):4d} obs {int(a[2]):5d} | {pl}"
            if j:
                chd = len({days[q] for q in np.flatnonzero(CHs[:, j] > 0)})
                rem = int(CHs[:, j].sum())
                r3, r2 = int(RM3[sel, ri, j].sum()), int(RM2[sel, ri, j].sum())
                los = []
                for seed in (0, 1, 2):
                    rng = np.random.default_rng(seed)
                    bs = []
                    for _ in range(1000):
                        idx = np.concatenate([pos[u] for u in rng.choice(ud, len(ud))])
                        s = As[idx].sum(0)
                        bs.append(csi(s[j]) - csi(s[0]))
                    los.append(np.percentile(bs, 2.5))
                c1 = csi(a) >= csi(tot[0]) - 0.002 and min(los) > -0.010
                c2 = a[1] <= 0.75 * tot[0][1]
                c3 = chd >= 10
                if c1 and c2 and c3:
                    passing.append(j)
                msg += (f"; removed {rem} (PP>=MDT {r3}, PP>=SLGT {r2}), days {chd}; lower bounds "
                        f"{', '.join(f'{q:+.4f}' for q in los)} -> {'ok' if c1 and c2 and c3 else 'fails'} ({int(c1)}{int(c2)}{int(c3)})")
            log(msg)
        if passing:
            best = max(csi(tot[j]) for j in passing)
            ch = min([j for j in passing if csi(tot[j]) >= best - 0.002], key=lambda j: tot[j][1])
            decided[sn] = NAMES[ch]
            log(f"  => {sn} PASS: {NAMES[ch]}")
        else:
            log(f"  => {sn} FAIL: no candidate passes")
    log(f"\nDecision (union of passing strata): {decided if decided else 'none; no change'}")
    if site and livedir:
        live_check(site, livedir, EAST, WEST, L, TAU)
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


def live_check(site, livedir, EAST, WEST, L, TAU):
    u8 = lambda g: np.frombuffer(base64.b64decode(g), np.uint8).reshape(53, 119)
    PP = {}
    for p in sorted(glob.glob(os.path.join(site, "2026*.json"))):
        J = json.load(open(p))
        for dd in J["days"].values():
            if dd.get("pp", {}).get("grid"):
                PP[dd["valid"].replace("-", "")] = u8(dd["pp"]["grid"]).astype(int)
    T = {r: np.zeros((len(NAMES), 4), int) for r in ("East", "West")}   # fcst, hits(PP>=MDT), PP>=SLGT under, scored fcst
    today = {}
    n = 0
    for run in sorted(os.listdir(livedir)):
        if not ("20261014" <= run <= "20261221"):
            continue
        for d in (1, 2, 3):
            fb, fi = os.path.join(livedir, run, f"day{d}_modelb20.npz"), os.path.join(livedir, run, f"day{d}_impactov.npz")
            if not (os.path.exists(fb) and os.path.exists(fi)):
                continue
            with np.load(fb) as zb, np.load(fi) as zi:
                sev = zb["severity"].astype(float) if zb["severity"].dtype != object else None
                f, pre = zi["prob"].astype(float), zi["pre"].astype(float)
            n += 1
            import datetime as dt
            v = (dt.datetime.strptime(run, "%Y%m%d") + dt.timedelta(days=d - 1)).strftime("%Y%m%d")
            pp = PP.get(v)
            pp = None if pp is None else np.where(pp == 255, 0, pp)
            pc = unremap(pre, {1: .40, 2: .35, 3: .30}[d])
            grids = [f] + [g for g, _ in cands(f, pc, sev, TAU[d], L)]
            for j, g in enumerate(grids):
                for rn, Rm in (("East", EAST), ("West", WEST)):
                    fm = (np.nan_to_num(g) >= 0.40) & Rm
                    T[rn][j, 0] += fm.sum()
                    if pp is not None:
                        T[rn][j, 1] += (fm & (pp >= 3)).sum(); T[rn][j, 2] += (fm & (pp >= 2)).sum(); T[rn][j, 3] += fm.sum()
                    if run == "20261221" and d == 3 and rn == "East":
                        today[NAMES[j]] = int(fm.sum())
    log(f"\n=== Live check (descriptive): {n} archived Days 1-3 grids 10/14-12/21 vs provisional PP ===")
    for rn, t in T.items():
        for j, nm in enumerate(NAMES):
            log(f"  {rn} {nm:10s} MDT fcst {t[j, 0]:4d}; scored {t[j, 3]:4d}: PP>=MDT {t[j, 1]:4d} ({t[j, 1] / max(t[j, 3], 1):.0%}), PP>=SLGT {t[j, 2]:4d} ({t[j, 2] / max(t[j, 3], 1):.0%})")
    log(f"  12/21 Day 3 East MDT cells: {today}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
