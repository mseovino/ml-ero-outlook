"""Section 127: shadow MDT, small-area rule at Days 2-3 (A) x impact-scale MDT threshold (B) vs PP v4 (VALIDATION.md 127).
    python -m scripts.s127_mdt_tune   -> output/s127_mdt_tune.txt
"""
import json

import numpy as np

from ero import config as C
from scripts import s114_scorecard as S
from scripts.impact_overlay import _small, guard_cap
from scripts.s115_overlay import rows as srows, to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s115l_rules import chain, keep_corroborated, rule_v
from scripts.s124_pp import L, catgrid, pp_v4, reports, tags

OUTF = C.OUTPUT / "s127_mdt_tune.txt"
TS = (0.40, 0.35, 0.30, 0.25, 0.20)
DNS = (20, 15, 10, 5, 0)
SEAS = {"choose": (20250702, 20250930), "confirm": (20260601, 20260930), "cool": (20251001, 20260531)}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def remap(c, t):
    """Impact-scale MDT: t -> .40, with .15 and .70 fixed, piecewise linear."""
    if t == 0.40:
        return c
    q = c.copy()
    lo = np.isfinite(c) & (c >= 0.15) & (c < t)
    hi = np.isfinite(c) & (c >= t) & (c < 0.70)
    q[lo] = 0.15 + (c[lo] - 0.15) * (0.25 / (t - 0.15))
    q[hi] = 0.40 + (c[hi] - t) * (0.30 / (0.70 - t))
    return q


def chain_v(c, raw, aifs, sev, day, model, dn):
    """s115l chain (K2, warm), with D_n = dn (0 = MDT small-area rule off)."""
    r = model["rules"]
    c1 = _small(c, 0.15, 0.40, 0.149, r["S_n"], r["buf_km"])
    c2 = _small(c1, 0.40, 0.70, 0.399, dn, r["buf_km"]) if dn else c1
    c2 = keep_corroborated(c2, c1, aifs, raw, "K2", False)
    c3 = np.where(np.isfinite(c2) & (c2 >= r["M_t"]) & (c2 < 0.05), 0.05, c2)
    c3 = guard_cap(c3, raw)
    if aifs is not None:
        mq = np.isfinite(c3) & (np.nan_to_num(raw, nan=0.0) >= r["Q_r"]) & (np.nan_to_num(aifs, nan=0.0) >= r["Q_in"]) & (c3 < 0.15)
        c3 = np.where(mq, 0.15, c3)
    return rule_v(c3, c, sev, day)


def cnt(g, pp):
    out = []
    for thr, t in ((0.15, 2), (0.40, 3)):
        f, o = (np.nan_to_num(g, nan=0.0) >= thr) & L, (pp >= t) & L
        out += [(f & o).sum(), f.sum(), o.sum()]
    return out                                    # SLGT h f o, MDT h f o


def csi(a, k):                                    # k = 0 SLGT, 3 MDT
    h, f, o = a[..., k], a[..., k + 1], a[..., k + 2]
    return h / np.maximum(f + o - h, 1)


def stats(a):
    return (f"MDT+ CSI {csi(a, 3):.3f} bias {a[4] / max(a[5], 1):.2f} POD {a[3] / max(a[5], 1):.2f} "
            f"FAR {1 - a[3] / max(a[4], 1):.2f} | SLGT+ CSI {csi(a, 0):.3f}")


def main():
    dates, T, _ = S.load_truth()
    ML, W, REG = S.ml_grids(), S.wpc_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = {k: a for k, a in to_grids(R, zc["p"], ML).items() if k[1] <= 3}
    AI, SV = aifs_grids(list(GC)), sev_grids()
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    assert model["rules"]["D_n"] == 20
    TG, RP = tags(), reports()
    di = {v: i for i, v in enumerate(dates)}
    z0 = np.zeros_like(L)
    PP = {}
    for v in {k[0] for k in GC}:
        if v in TG and v in di:
            con, cat = TG[v]
            rep, s2 = RP.get(v, (z0, z0))
            PP[v] = pp_v4(T["I"][di[v]].astype(bool) & L, con, cat, rep, s2)[1]
    log("Section 127: shadow MDT candidates vs PP v4. Seasons: " + ", ".join(f"{k} {a}..{b}" for k, (a, b) in SEAS.items()))
    log("variant = (t, D_n): t = overlay value mapped to MDT (.40 = current); D_n = MDT small-area minimum (20 = current, 0 = off)")
    dchk = 0.0
    cur = (0.40, 20)
    for d in (1, 2, 3):
        K = sorted(k for k in GC if k[1] == d and k[0] in PP)
        dns = DNS if d > 1 else (20,)
        V = [(t, dn) for t in TS for dn in dns]
        A = {var: [] for var in V}
        Wc = []
        for k in K:
            for t in TS:
                c = remap(GC[k], t)
                for dn in dns:
                    g = chain_v(c, ML[k], AI.get(k), SV.get(k), d, model, dn)
                    A[(t, dn)].append(cnt(g, PP[k[0]]))
                    if (t, dn) == cur and k[0] % 9 == 0:
                        ref = chain(GC[k], ML[k], AI.get(k), SV.get(k), d, model, "K2", False)
                        dchk = max(dchk, float(np.nanmax(np.abs(np.nan_to_num(ref) - np.nan_to_num(g)))))
            w = W.get(k)
            if w is None:
                Wc.append([np.nan] * 6)
            else:
                cw = catgrid(w)
                Wc.append(cnt(np.where(cw >= 3, 0.5, np.where(cw >= 2, 0.2, 0.0)), PP[k[0]]))
        A = {var: np.array(a, float) for var, a in A.items()}
        Wc = np.array(Wc, float)
        vday = np.array([k[0] for k in K])
        sel = {s: (vday >= a) & (vday <= b) for s, (a, b) in SEAS.items()}
        log(f"\n================ Day {d} ({len(K)} grids; choose {sel['choose'].sum()}, confirm {sel['confirm'].sum()}, cool {sel['cool'].sum()}) ================")
        log(f"  {'variant':12s} " + "   ".join(f"{s:>7s}: MDT CSI / bias, SLGT CSI" for s in SEAS))
        for var in V:
            r = []
            for s in SEAS:
                a = A[var][sel[s]].sum(0)
                r.append(f"{csi(a, 3):.3f} / {a[4] / max(a[5], 1):.2f}, {csi(a, 0):.3f}")
            log(f"  {str(var):12s} " + "            ".join(r))
        ch = {var: A[var][sel["choose"]].sum(0) for var in V}
        c0 = ch[cur]
        ok = [var for var in V if csi(ch[var], 0) >= csi(c0, 0) - 0.005 and ch[var][4] / max(ch[var][5], 1) <= 1.0]
        top = max(csi(ch[var], 3) for var in ok)
        tied = [var for var in ok if csi(ch[var], 3) >= top - 0.002]
        pick = sorted(tied, key=lambda v: (-v[0], -v[1]))[0]
        log(f"  SELECTION (choose season): eligible {len(ok)} of {len(V)}; best MDT CSI {top:.3f}; tied {tied}; picked {pick}")
        if pick == cur:
            log(f"  => Day {d}: current chosen; no change")
            continue
        X, Y = A[pick][sel["confirm"]], A[cur][sel["confirm"]]
        vc = vday[sel["confirm"]]
        days = np.unique(vc)
        idx = [np.where(vc == v)[0] for v in days]
        diff = csi(X.sum(0), 3) - csi(Y.sum(0), 3)
        cis = []
        for seed in (127, 2):
            rng = np.random.default_rng(seed)
            bs = []
            for _ in range(1000):
                j = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                bs.append(csi(X[j].sum(0), 3) - csi(Y[j].sum(0), 3))
            cis.append(np.percentile(bs, [2.5, 97.5]))
        p1 = all(ci[0] > 0 for ci in cis)
        p2 = csi(X.sum(0), 0) >= csi(Y.sum(0), 0) - 0.005
        Xc, Yc = A[pick][sel["cool"]].sum(0), A[cur][sel["cool"]].sum(0)
        p3 = csi(Xc, 3) >= csi(Yc, 3) - 0.01 and csi(Xc, 0) >= csi(Yc, 0) - 0.005
        log(f"  confirm: MDT CSI {csi(Y.sum(0), 3):.3f} -> {csi(X.sum(0), 3):.3f} ({diff:+.3f}; CI seed 127 [{cis[0][0]:+.3f}, {cis[0][1]:+.3f}], "
            f"seed 2 [{cis[1][0]:+.3f}, {cis[1][1]:+.3f}]) -> (1) {'pass' if p1 else 'FAIL'}")
        log(f"  confirm: SLGT CSI {csi(Y.sum(0), 0):.3f} -> {csi(X.sum(0), 0):.3f} -> (2) {'pass' if p2 else 'FAIL'}")
        log(f"  cool: MDT CSI {csi(Yc, 3):.3f} -> {csi(Xc, 3):.3f}; SLGT {csi(Yc, 0):.3f} -> {csi(Xc, 0):.3f} -> (3) {'pass' if p3 else 'FAIL'}")
        for s in SEAS:
            m = sel[s] & np.isfinite(Wc[:, 0])
            for nm, a in (("current", A[cur][m].sum(0)), ("chosen", A[pick][m].sum(0)), ("WPC", Wc[m].sum(0))):
                log(f"    {s:7s} {nm:8s} {stats(a)}")
        log(f"  => Day {d}: {pick} {'PASS' if p1 and p2 and p3 else 'FAIL (keep current)'}")
    log(f"\ncheck: current variant vs chain() on every 9th-date grid: max |diff| {dchk:.2e}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
