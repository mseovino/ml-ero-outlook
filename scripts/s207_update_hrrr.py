"""Section 207: 12Z HRRR f25-48 added to the ~17Z Day 2 update, Jun-Sep (VALIDATION.md 207).
    V2A_TAG=2run python -m scripts.s207_update_hrrr
Section 208: S207_COOL=1 runs the same test on Oct-May days.
Section 209: S207_ARM=night uses the overnight Day 2 and 00Z HRRR f37-48; 209b: also S207_LINE=1 (matched Moderate line)."""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json

import numpy as np

from ero import config as C
from ero.categories import cat_of
from scripts import impact_overlay as IO
from scripts.build_dryness import OUT, Dryness
from scripts.early_detect_smallarea import small_rule
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s124_pp import pp_backtest
from scripts.s164_two_tier import init_of
from scripts.s178_refit_below_mdt import chain, regime
from scripts.s200_score import IX, IY, L, S, boot, cols, fitb, truth, vd
from scripts.s201_score import equal_area, sk

COOL = os.environ.get("S207_COOL") == "1"
MONTHS = (10, 11, 12, 1, 2, 3, 4, 5) if COOL else (6, 7, 8, 9)
NIGHT = os.environ.get("S207_ARM") == "night"
A, (U, UR, W), out = np.load(C.PROCESSED / "s209" / "pred.npz" if NIGHT else S / "stepa_pred.npz"), truth(), []
z = np.load(C.PROCESSED / "early_detect_preds_u20_T1.npz")
m = (z["day"] == 2) & np.isfinite(z["p_v20"])
pv, vv, iy, ix = z["p_v20"][m], z["valid"][m], z["iy"][m], z["ix"][m]
B, F = {}, {}
for v in np.unique(vv):
    q = C.PROCESSED / "v20_inputs_2run" / f"{vd(int(v), -1)}.npz"
    if v // 100 % 100 in MONTHS and f"H_p_{v}" in A.files and int(v) in U and int(v) in W and q.exists():
        i, g = vv == v, np.zeros(L.shape, np.float32)
        g[iy[i], ix[i]] = pv[i]
        B[int(v)] = g
        with np.load(q) as f:
            F[int(v)] = {k: f[f"2_{k}"] for k in ("ffg1", "ffg3")}
if NIGHT:   # the live raw overnight Day 2 on the same days
    from scripts.s201_score import base
    b0 = base(2)
    B = {v: np.zeros(L.shape, np.float32) for v in B if v in b0}
    for v, g in B.items():
        g[IY, IX] = b0[v]
P = {int(k): np.where(x > 4, 0, x) for k, x in pp_backtest(sorted(B)).items()}
V = [v for v in sorted(B) if v in P]
X = np.stack([cols(B[v], F[v], *(A[f"H_{k}_{v}"] for k in ("p", "pk1", "pk3"))) for v in V])
y, mo = np.stack([U[v][IY, IX] for v in V]), np.array(V) // 100
p, q = np.stack([B[v][IY, IX] for v in V]).astype(float), np.zeros((len(V), len(IY)))
for u in np.unique(mo):
    M = fitb(X[mo != u].reshape(-1, X.shape[-1]), y[mo != u].ravel())
    r = [M.predict_proba(x)[:, 1] for x in X]
    ref = np.sort(np.concatenate([r[i] for i in np.flatnonzero(mo != u)]))
    tgt = np.sort(p[mo != u].ravel())
    for i in np.flatnonzero(mo == u):
        q[i] = np.interp(np.searchsorted(ref, r[i]) / len(ref), np.linspace(0, 1, len(tgt)), tgt)
vs = np.array(V)
cat, ur, w = np.stack([P[v][IY, IX] for v in V]), np.stack([UR[v][IY, IX] for v in V]).astype(float), np.stack([W[v][IY, IX] for v in V]).astype(float)
s, pb = equal_area(p, q, cat, vs, 7)
pw = boot(np.column_stack([((x - w) ** 2).sum(1) for x in (p, q)]), vs, blk=7)
out.append(f"raw, {len(V)} days {V[0]}..{V[-1]}, cells >= .15 {(p >= .15).sum()} -> {(q >= .15).sum()}, >= .40 {(p >= .4).sum()} -> {(q >= .4).sum()}; equal area MRGL+ {s[0, 0]:.3f} -> {s[1, 0]:.3f}, SLGT+ {s[0, 1]:.3f} -> {s[1, 1]:.3f}, "
           f".40 level {s[0, 2]:.3f} -> {s[1, 2]:.3f}, P(better) {pb:.0%} | UFVS with reports {sk(p, ur):.4f} -> {sk(q, ur):.4f} | warnings {sk(p, w):.4f} -> {sk(q, w):.4f}, P(worse) {pw:.0%}")
model = json.loads(IO.MODEL.read_text())
model["rules"].pop("guard_R", None)
dry, AI, SV = Dryness(), aifs_grids([(v, 2) for v in V]), sev_grids()


def calib(x, v):
    g = np.zeros(L.shape, np.float32)
    g[IY, IX] = x
    g, si = small_rule(g), init_of(v, 2)
    f = OUT / f"{si}.npz"
    d30 = np.load(f)["d30"] if f.exists() else dry.grids(dt.datetime.strptime(str(si), "%Y%m%d"))["d30"]
    return IO.calibrate(g, 2, v, d30, model), g, regime(si, 2, L)


def final(x, v, mod=None):
    c, g, rg = calib(x, v)
    return np.where(L, cat_of(np.nan_to_num(chain(c, g, AI.get((v, 2)), SV.get((v, 2)), 2, mod or model, rg))), 0)


MC = json.loads(json.dumps(model))   # the candidate's rules
if os.environ.get("S207_LINE") == "1":
    t0 = IO.day_rules(model, 2)[0]
    a, c = (np.sort(np.concatenate([np.nan_to_num(calib(x[i], v)[0][L]) for i, v in enumerate(V)]))[::-1] for x in (p, q))
    n0 = int((a >= t0).sum())
    MC["rules"].setdefault("mdt_t", {})["2"] = t1 = round(float((c[n0 - 1] + c[n0]) / 2), 4)
    out.append(f"Moderate line {t0} -> {t1} (calibrated cells at or above it: {n0})")


csi = lambda c: c[..., 0] / np.maximum(c[..., 1] + c[..., 2] - c[..., 0], 1)
N = np.array([[[((k >= c) & (P[v] >= c) & L).sum(), ((k >= c) & L).sum(), ((P[v] >= c) & L).sum(), ((k >= c) & (P[v] < 2) & L).sum()] for c in (1, 2, 3)] for i, v in enumerate(V) for k in (final(p[i], v), final(q[i], v, MC))], float).reshape(len(V), 2, 3, 4)
o = np.array([dt.datetime.strptime(str(v), "%Y%m%d").toordinal() // 7 for v in V])
b = np.unique(o, return_inverse=True)[1]
Y = csi(np.stack([N[b == j].sum(0) for j in range(b.max() + 1)])[np.random.default_rng(0).integers(0, b.max() + 1, (4000, b.max() + 1))].sum(1))
P2, T, yr = (Y[:, 1] > Y[:, 0]).mean(0), N.sum(0), vs // 10000
PARTS = {"Oct-Dec": vs // 100 % 100 >= 10, "Jan-May": vs // 100 % 100 <= 5} if COOL else {"2025": yr == 2025, "2026": yr == 2026}
for nm, k in (("all", yr > 0), *PARTS.items()):
    c = N[k].sum(0)
    out.append(f"final {nm} ({k.sum()} days): " + " | ".join(f"{n} {csi(c)[0, j]:.3f} -> {csi(c)[1, j]:.3f}, drawn {c[0, j, 1]:.0f} -> {c[1, j, 1]:.0f} (observed {c[0, j, 2]:.0f})" for j, n in enumerate(("MRGL+", "SLGT+", "MDT+"))) + f" | false MDT+ {c[0, 2, 3]:.0f} -> {c[1, 2, 3]:.0f}")
c = csi(T)
R = {"a": c[1, 1] > c[0, 1] and P2[1] >= .9, "b": c[1, 0] >= c[0, 0] - .002 and c[1, 2] >= c[0, 2] - .010, "c": T[1, 2, 3] <= 1.1 * T[0, 2, 3],
     "d": all(np.diff(csi(N[k].sum(0))[:, 1])[0] >= 0 for k in PARTS.values()), "e": pw < .5}
out.append(f"P(better) MRGL+ {P2[0]:.0%}, SLGT+ {P2[1]:.0%}, MDT+ {P2[2]:.0%}; { {k: bool(x) for k, x in R.items()} } -> {'PASS' if all(R.values()) else 'FAIL'}")
print("\n".join(out))
(C.OUTPUT / (("s209b.txt" if os.environ.get("S207_LINE") == "1" else "s209.txt") if NIGHT else "s208.txt" if COOL else "s207.txt")).write_text("\n".join(out) + "\n", encoding="utf-8")
