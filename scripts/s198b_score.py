"""Section 198 scoring (VALIDATION.md 198; pre-registered rules).
    V2A_TAG=2run python -m scripts.s198b_score first   -> rule (a): first guess vs Flash Flood Warnings
    V2A_TAG=2run python -m scripts.s198b_score maps    -> live-chain grids per arm (data/processed/s198/maps.npz)
    V2A_TAG=2run python -m scripts.s198b_score end     -> rules (b)-(e) vs PP v5.3
    ... maps2, end2: the same for the 198b candidates"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
import json
import sys

import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts.s198_flash_refit import COOL, D, ml_grids

ARMS = {"LIVE": (0, "old"), "A": (0, "clean"), "B": (1, "clean")}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def blocks(v):
    u = np.unique(v)
    return u, np.searchsorted(u, v) // 7


def first():
    from scripts import fit_v20
    from scripts.fit_v12_addons import bss
    z = np.load(C.PROCESSED / "early_detect_preds_s198_a0_s0.npz")
    day, valid = z["day"], z["valid"]
    df = pd.DataFrame({"day": day, "valid": valid, "clim": np.load(D / "clim.npy")})
    F = np.load(C.PROCESSED / "ffw_truth.npz")
    lost = np.load(C.PROCESSED / "ffw_timing_lost.npz")
    LO = dict(zip(lost["dates"].tolist(), lost["lost"].astype(bool)))
    fi = {int(v): i for i, v in enumerate(F["dates"])}
    cell = z["iy"].astype(int) * grid.NX + z["ix"]
    y = {"warnings": np.zeros(len(df))}
    for v, i in df.groupby("valid").indices.items():
        o = F["obs"][fi[int(v)]].astype(bool) & ~LO.get(int(v), np.zeros((grid.NY, grid.NX), bool))
        y["warnings"][i] = o.ravel()[cell[i]]
    lab = np.load(D / "labels.npz")
    y["UFVS as served"], y["UFVS with the reports"] = lab["ufvs_v2_masked"].astype(float), lab["ufvs_v2c_masked"].astype(float)
    ok = True
    for s in range(3):
        for nm, pre, key, lo, hi in (("Days 1-3", "s198", "p_v20", 1, 3), ("Days 4-5", "s198d45", "p_v12", 4, 5)):
            p = [np.load(C.PROCESSED / f"early_detect_preds_{pre}_a{a}_s{s}.npz")[key].astype(float) for a in (0, 1)]
            m = (day >= lo) & (day <= hi) & np.isfinite(p[0]) & np.isfinite(p[1]) & (valid <= 20260930)
            for t, yy in y.items():
                T = [fit_v20.cat_table(q, yy, df, m).groupby("valid").sum() for q in p]
                e, ec = np.column_stack([x.e.to_numpy() for x in T]), T[0].ec.to_numpy()
                v, b = blocks(T[0].index.to_numpy())
                S = np.array([[*e[b == i].sum(0), ec[b == i].sum()] for i in range(b.max() + 1)])
                r = np.random.default_rng(s).integers(0, len(S), (1000, len(S)))
                g = S[r].sum(1)
                pw = float((g[:, 1] > g[:, 0]).mean())
                log(f"seed {s} {nm} vs {t}: fair BSS {1 - e[:, 0].sum() / ec.sum():.4f} -> {1 - e[:, 1].sum() / ec.sum():.4f}, P(worse) {pw:.0%}")
                if t == "warnings":
                    ok &= pw < .5
    log(f"rule (a): {'PASS' if ok else 'FAIL'}")


def maps():
    from scripts import impact_overlay as IO, s114_scorecard as S
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s133_d45 import shadow
    from scripts.s164_two_tier import init_of
    from scripts.s178_refit_below_mdt import chain, regime
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    L, out = grid.land_mask(), {}
    MLs = {a: ml_grids(a) for a in (0, 1)}
    ks = sorted(k for k in MLs[0] if 20250702 <= k[0] <= 20260930 and k in MLs[1])
    AI, SV = aifs_grids([k for k in ks if k[1] <= 3]), sev_grids()
    RG = {k: regime(init_of(*k), k[1], L) for k in ks if k[1] <= 3}
    for nm, (a, t) in ARMS.items():
        G = {}
        for d in range(1, 6):
            z = np.load(D / f"cal{d}_a{a}_{t}.npz")
            r, ML = {c: z[c] for c in ("v", "d", "cell")}, {k: g for k, g in MLs[a].items() if k[1] == d}
            G[d] = [to_grids(r, z[c], ML) for c in (("C0", "C1") if d <= 3 else ("C0",))]
        for k in ks:
            d, raw = k[1], MLs[a][k]
            c0 = G[d][0].get(k)
            if c0 is None:
                continue
            if d <= 3:
                t0 = IO.day_rules(model, d)[0]
                h = np.where(np.isfinite(c0) & (c0 >= t0), c0, np.minimum(G[d][1][k], t0 - 1e-6)) if d in model["rules"].get("H1_days", []) else c0
                f = chain(h, raw, AI.get(k), SV.get(k), d, model, RG[k])
            else:
                f = shadow(c0, raw, None, None, d, model)
            out[f"{nm}_{k[0]}_{d}"] = np.nan_to_num(f).astype(np.float32)
        print(nm, "done", flush=True)
    np.savez_compressed(D / "maps.npz", **out)


def maps2():
    """198b candidates B3 (remap points matched to LIVE's calibrated MDT+ count), B2 and A2 (LIVE's MDT+ cells kept)."""
    from scripts import impact_overlay as IO
    from scripts.s115_overlay import to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s164_two_tier import init_of
    from scripts.s178_refit_below_mdt import chain, regime
    model = json.loads(IO.MODEL.read_text())
    model["rules"].pop("guard_R", None)
    L, z = grid.land_mask(), np.load(D / "maps.npz")
    ML = ml_grids(1)
    ks = sorted((int(n.split("_")[1]), int(n.split("_")[2])) for n in z.files if n.startswith("B_"))
    out, T = {}, {}
    for d in (1, 2, 3):
        t0 = IO.day_rules(model, d)[0]
        a, b = np.load(D / f"cal{d}_a0_old.npz"), np.load(D / f"cal{d}_a1_clean.npz")
        n = int((a["C0"][a["v"] <= 20260930] >= t0).sum())
        x = np.sort(b["C0"][b["v"] <= 20260930])[::-1]
        T[d] = max(t0, round(float((x[n - 1] + x[n]) / 2), 4))
        log(f"Day {d}: remap point {t0} -> {T[d]} (calibrated MDT+ cells LIVE {n}, B before {int((x >= t0).sum())}, after {int((x >= T[d]).sum())})")
    model["rules"]["mdt_t"] = {str(d): t for d, t in T.items()}
    k3 = [k for k in ks if k[1] <= 3]
    AI, SV = aifs_grids(k3), sev_grids()
    for d in range(1, 6):
        if d <= 3:
            q = np.load(D / f"cal{d}_a1_clean.npz")
            M = {k: g for k, g in ML.items() if k[1] == d}
            G0, G1 = (to_grids({c: q[c] for c in ("v", "d", "cell")}, q[c1], M) for c1 in ("C0", "C1"))
        for k in [k for k in ks if k[1] == d]:
            v = k[0]
            live, a, b = (z[f"{n}_{v}_{d}"] for n in ("LIVE", "A", "B"))
            for n, g in (("A2", a), ("B2", b)):
                out[f"{n}_{v}_{d}"] = np.where(live >= .40, live, np.minimum(g, .39)).astype(np.float32)
            out[f"LIVE_{v}_{d}"] = live
            if d <= 3:
                c0 = G0[k]
                h = np.where(np.isfinite(c0) & (c0 >= T[d]), c0, np.minimum(G1[k], T[d] - 1e-6))
                b = np.nan_to_num(chain(h, ML[k], AI.get(k), SV.get(k), d, model, regime(init_of(*k), d, L))).astype(np.float32)
            out[f"B3_{v}_{d}"] = b
    np.savez_compressed(D / "maps2.npz", **out)


def end(src="maps.npz", arms=("A", "B")):
    ARMS = ("LIVE", *arms)
    from scripts import s114_scorecard as S
    from scripts.s124_pp import pp_backtest
    z = np.load(D / src)
    ks = sorted((int(n.split("_")[1]), int(n.split("_")[2])) for n in z.files if n.startswith("LIVE_"))
    P = pp_backtest({k[0] for k in ks})
    ks = [k for k in ks if k[0] in P]
    L, REG = grid.land_mask(), S.regions().astype(str)
    regs = [r for r in np.unique(REG) if r]
    U = np.load(C.PROCESSED / "ufvs_v2c_masked.npz")
    U = dict(zip(U["dates"].tolist(), U["obs"].astype(bool)))
    TH = ((.05, 1), (.15, 2), (.40, 3))
    # N[arm][grid, region, level] = hits, forecast, observed, false (PP below SLGT)
    N = {a: np.zeros((len(ks), len(regs), 3, 4)) for a in ARMS}
    SL = {a: np.zeros((len(ks), 2)) for a in ARMS}
    for i, (v, d) in enumerate(ks):
        pp = np.asarray(P[v])
        pp = np.where(pp > 4, 0, pp)
        for a in ARMS:
            f = z[f"{a}_{v}_{d}"]
            for j, (t, lv) in enumerate(TH):
                fm, o = (f >= t) & L, (pp >= lv) & L
                for q, r in enumerate(regs):
                    m = REG == r
                    N[a][i, q, j] = (fm & o & m).sum(), (fm & m).sum(), (o & m).sum(), (fm & m & (pp < 2)).sum()
            s = (f >= .15) & (f < .40) & L
            SL[a][i] = (s & U.get(v, np.zeros_like(L))).sum(), s.sum()
    v, d = np.array([k[0] for k in ks]), np.array([k[1] for k in ks])
    cool = np.isin(v // 100 % 100, COOL)
    csi = lambda s: s[..., 0] / np.maximum(s[..., 1] + s[..., 2] - s[..., 0], 1)
    _, b = blocks(v)

    def boot(m, a, q, j, seed):
        X = [N[n][:, q, j][:, :, :3].sum(1) * m[:, None] for n in ("LIVE", a)]
        X = [np.column_stack([np.bincount(b, x[:, c], b.max() + 1) for c in range(3)]) for x in X]
        r = np.random.default_rng(seed).integers(0, b.max() + 1, (1000, b.max() + 1))
        e = csi(X[1][r].sum(1)) - csi(X[0][r].sum(1))
        return csi(X[1].sum(0)) - csi(X[0].sum(0)), e
    A_ = np.arange(len(regs))
    al = np.ones(len(ks), bool)
    log(f"{len(ks)} grids, valid {v.min()}..{v.max()}")
    for a in ARMS:
        log(f"{a:4s} CSI (bias) MRGL+ / SLGT+ / MDT+: " + " | ".join(
            f"{n} " + " / ".join(f"{csi(N[a][m][:, :, j].sum((0, 1))):.3f} ({N[a][m][:, :, j, 1].sum() / max(N[a][m][:, :, j, 2].sum(), 1):.2f})" for j in range(3))
            for n, m in [("D1-5", al)] + [(f"D{x}", d == x) for x in range(1, 6)]) + f" | SLGT cells flooded (UFVS with reports) {SL[a][:, 0].sum() / SL[a][:, 1].sum():.0%}")
    for a in arms:
        R = {}
        o = [boot(al, a, A_, 1, s) for s in range(3)]
        m0 = boot(al, a, A_, 0, 0)[0]
        log(f"\n{a}: SLGT+ pooled {o[0][0]:+.4f}, P(better) " + " ".join(f"{(e > 0).mean():.0%}" for _, e in o) + f"; MRGL+ pooled {m0:+.4f}")
        R["b"] = o[0][0] > 0 and all((e > 0).mean() >= .9 for _, e in o) and m0 >= -.002
        R["c"] = True
        for x in range(1, 6):
            for j in (0, 1):
                g, e = boot(d == x, a, A_, j, 0)
                lo, hi = np.percentile(e, [2.5, 97.5])
                R["c"] &= lo >= -.01
                log(f"  D{x} {'MRGL+' if j == 0 else 'SLGT+'} {g:+.4f} ({lo:+.4f}..{hi:+.4f})")
        R["d"] = True
        for q, r in enumerate(regs):
            row = []
            for n, m in (("Oct-May", cool), ("Jun-Sep", ~cool)):
                g, e = boot(m, a, np.array([q]), 1, 0)
                bad = g < -.02 and (e < 0).mean() >= .9
                R["d"] &= not bad
                x = [N[k][m][:, q, 1].sum(0) for k in ("LIVE", a)]
                row.append(f"{n} {csi(x[0]):.3f} -> {csi(x[1]):.3f} (bias {x[0][1] / max(x[0][2], 1):.2f} -> {x[1][1] / max(x[1][2], 1):.2f}, P(worse) {(e < 0).mean():.0%}){' LOSS' if bad else ''}")
            log(f"  {r:10s} SLGT+ " + " | ".join(row))
        g, e = boot(al, a, A_, 2, 0)
        fa = [N[k][:, :, 2, 3].sum() for k in ("LIVE", a)]
        R["e"] = np.percentile(e, 2.5) >= -.01 and fa[1] <= 1.05 * fa[0]
        log(f"  MDT+ {g:+.4f} ({np.percentile(e, 2.5):+.4f}..{np.percentile(e, 97.5):+.4f}), false MDT+ cells {fa[0]:.0f} -> {fa[1]:.0f}")
        log(f"  rules {R} -> {'PASS' if all(R.values()) else 'FAIL'}" + (" (rule a separately)" if a[0] == "B" else ""))


if __name__ == "__main__":
    {"first": first, "maps": maps, "end": end, "maps2": maps2, "end2": lambda: end("maps2.npz", ("B3", "B2", "A2"))}[sys.argv[1]]()
    if lines:
        (C.OUTPUT / f"s198_{sys.argv[1]}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
