"""Section 158: layer audit of the impact-scale chain (VALIDATION.md 158; pre-registered before any number).
    python -m scripts.s158_layer_audit   -> output/s158_layer_audit.txt (+ data/processed/s158_preds.npz)
Add-one ladder (raw fg -> calibration -> office factor -> remap -> rules -> V) and remove-one from the live chain, Days
1-3 vs PP v5.3, with a paired day-block bootstrap; pre-registered per-layer verdict and decision rule. Descriptive.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from ero import config as C
from scripts import impact_overlay as IO
from scripts import s114_scorecard as S
from scripts.s115_overlay import iso_fit, rows as srows, to_grids

OUTF = C.OUTPUT / "s158_layer_audit.txt"
PRED = C.PROCESSED / "s158_preds.npz"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
LEV = ((0.05, 1, "MRGL+"), (0.15, 2, "SLGT+"), (0.40, 3, "MDT+"), (0.70, 4, "HIGH"))
SW_ALL = dict(remap=True, S=True, D=True, K=True, M=True, G=True, Q=True, V=True)
NOSW = {k: False for k in SW_ALL}
LAYERS = ("office", "remap", "S", "D", "K", "M", "G", "Q", "V")
TARGET = {"office": (1, 2, 3), "remap": (2,), "S": (1,), "D": (2,), "K": (2,), "M": (0,), "G": (0, 1), "Q": (1,), "V": (2,)}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def fit_no_office(R):
    """Candidate C (s148 candidate_c) with the office-factor column dropped; LOMO by month; Days 1-3 only."""
    out = np.full(len(R["p"]), np.nan, np.float32)
    strata = np.array([f"{a}|{b}" for a, b in zip(R["reg"], R["season"])], object)
    oh = (strata[:, None] == np.unique(strata)[None, :]).astype(np.float32)
    lp = np.log(np.clip(R["p"], 1e-3, 0.999) / (1 - np.clip(R["p"], 1e-3, 0.999)))
    X = lambda s: np.column_stack([lp[s], R["u"][s], R["d30"][s], oh[s]])
    for d in (1, 2, 3):
        md = R["d"] == d
        for mth in np.unique(R["month"]):
            te, tr = md & (R["month"] == mth), md & (R["month"] != mth)
            if not te.any():
                continue
            lr = LogisticRegression(C=1.0, max_iter=1000)
            xtr = X(tr)
            lr.fit(xtr, R["y"][tr])
            rc = iso_fit(lr.predict_proba(xtr)[:, 1], R["y"][tr])
            out[te] = rc.predict(lr.predict_proba(X(te))[:, 1])
        log(f"  no-office calibration Day {d} done")
    return out


def rules_sw(c, model, raw, aifs_in, day, sw):
    """impact_overlay.rules with per-rule switches (all on == rules exactly; checked)."""
    r = model["rules"]
    dn = IO.day_rules(model, day)[1]
    if sw["S"]:
        c = IO._small(c, 0.15, 0.40, 0.149, r["S_n"], r["buf_km"])
    c1 = c
    if sw["D"]:
        c = IO._small(c, 0.40, 0.70, 0.399, dn, r["buf_km"])
        if sw["K"] and r.get("K"):
            c = IO.keep_corroborated(c, c1, aifs_in, r["K"]["q_in"], dn, r["buf_km"])
    if sw["M"]:
        c = np.where(np.isfinite(c) & (c >= r["M_t"]) & (c < 0.05), 0.05, c)
    if sw["G"]:
        c = IO.guard_cap(c, raw)
    if sw["Q"] and aifs_in is not None and "Q_r" in r:
        m = np.isfinite(c) & (np.nan_to_num(raw, nan=0.0) >= r["Q_r"]) & (np.nan_to_num(aifs_in, nan=0.0) >= r["Q_in"]) & (c < 0.15)
        c = np.where(m, 0.15, c)
    return c


def chain(c, raw, aifs, sev, d, model, sw, tau):
    cal = IO.mdt_remap(c, IO.day_rules(model, d)[0]) if sw["remap"] else c
    fin = rules_sw(cal, model, raw, aifs, d, sw)
    if sw["V"] and sev is not None and d in tau:
        fin = IO.sev_override(fin, cal, sev, tau[d])
    return fin


def counts(f, pp, L):
    f = np.nan_to_num(f, nan=0.0)
    row = []
    for thr, lv, _ in LEV:
        fm, om = (f >= thr) & L, (pp >= lv) & L
        row += [(fm & om).sum(), fm.sum(), om.sum()]
    return row + [((f >= 0.40) & L & (pp < 2)).sum(), ((f >= 0.70) & L & (pp < 3)).sum()]


def csi(s, j):
    h, f, o = s[..., 3 * j], s[..., 3 * j + 1], s[..., 3 * j + 2]
    return h / np.maximum(f + o - h, 1)


def boot(X, Y, seeds=(158, 2)):
    """Paired day-block bootstrap of CSI(X) - CSI(Y) per level -> {seed: (lo, hi) arrays over levels}."""
    n, out = len(X), {}
    for seed in seeds:
        idx = np.random.default_rng(seed).integers(0, n, (1000, n))
        W = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)
        dx = np.stack([csi(W @ X, j) - csi(W @ Y, j) for j in range(4)], 1)
        out[seed] = np.percentile(dx, [2.5, 97.5], axis=0)
    return out


def sig(b):
    """-> per level: +1 CI > 0 both seeds, -1 CI < 0 both seeds, else 0."""
    lo = np.max([b[s][0] for s in b], 0)
    hi = np.min([b[s][1] for s in b], 0)
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def main():
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import TAU, sev_grids
    from scripts.s124_pp import FLASH_SRC, L, PPV, pp_backtest
    from scripts.s133_d45 import shadow
    assert PPV == "v5" and FLASH_SRC == "iem", "PP v5.3 expected"
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    ML = S.ml_grids()
    z = np.load(C.PROCESSED / "s157_preds.npz")
    if PRED.exists():
        p1 = np.load(PRED)["L1"]
        log("Section 158: no-office calibration loaded from s158_preds.npz")
    else:
        dates, T, _ = S.load_truth()
        R = srows(ML, dates, T, S.regions())
        assert (R["v"] == z["v"]).all() and (R["cell"] == z["cell"]).all() and (R["d"] == z["d"]).all()
        log("Section 158: fitting the calibration without the office factor (LOMO, Days 1-3)")
        p1 = fit_no_office(R)
        np.savez_compressed(PRED, L1=p1)
    Rk = {"v": z["v"], "d": z["d"], "cell": z["cell"]}
    G2, G1 = to_grids(Rk, z["C0"], ML), to_grids(Rk, p1, ML)
    keys = sorted(k for k in ML if 20250702 <= k[0] <= 20260930 and k[1] <= 3)
    PP = pp_backtest({k[0] for k in keys})
    keys = [k for k in keys if k[0] in PP and k in G2 and k in G1]
    AI, SV = aifs_grids(keys), sev_grids()
    arms = {"L0": None, "L1": ("G1", NOSW), "L2": ("G2", NOSW), "L3": ("G2", {**NOSW, "remap": True}),
            "L4": ("G2", {**SW_ALL, "V": False}), "L5": ("G2", SW_ALL), "-office": ("G1", SW_ALL)}
    for ly in LAYERS[1:]:
        sw = {**SW_ALL, ly: False}
        arms["-" + ly] = ("G2", sw)
    A = {a: [] for a in arms}
    chk_shadow = chk_rules = 0
    for i, k in enumerate(keys):
        pp, d = np.asarray(PP[k[0]]), k[1]
        for a, spec in arms.items():
            if spec is None:
                f = ML[k]
            else:
                f = chain((G1 if spec[0] == "G1" else G2)[k], ML[k], AI.get(k), SV.get(k), d, model, spec[1], TAU)
            if a == "L5":
                ref = shadow(G2[k], ML[k], AI.get(k), SV.get(k), d, model)
                chk_shadow = max(chk_shadow, float(np.nanmax(np.abs(np.nan_to_num(f, nan=-9) - np.nan_to_num(ref, nan=-9)))))
                cal = IO.mdt_remap(G2[k], IO.day_rules(model, d)[0])
                r0 = IO.rules(cal, model, ML[k], AI.get(k), d)
                r1 = rules_sw(cal, model, ML[k], AI.get(k), d, SW_ALL)
                chk_rules = max(chk_rules, float(np.nanmax(np.abs(np.nan_to_num(r0, nan=-9) - np.nan_to_num(r1, nan=-9)))))
            A[a].append(counts(f, pp, L))
        if i % 200 == 0:
            print(f"  {i}/{len(keys)}", flush=True)
    A = {a: np.array(v, float) for a, v in A.items()}
    log(f"  {len(keys)} Days 1-3 grids; L5 vs s133_d45.shadow max |diff| {chk_shadow:.2e}; rules_sw vs rules max |diff| {chk_rules:.2e}")
    if chk_shadow > 1e-6 or chk_rules > 1e-6:
        log("STOP: reproduction check failed (pre-registered)")
        OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    kd = np.array([k[1] for k in keys])
    mon = np.array([(k[0] // 100) % 100 for k in keys])
    seas = {"full": np.ones(len(keys), bool), "cool": np.isin(mon, COOL), "warm": ~np.isin(mon, COOL)}

    for sn, sm in seas.items():
        log(f"\n=== {sn}: CSI MRGL+ / SLGT+ / MDT+ / HIGH | forecast cells SLGT+ MDT+ HIGH | false MDT+ | false HIGH ===")
        for d in (1, 2, 3):
            m = sm & (kd == d)
            log(f" Day {d} ({int(m.sum())} days)")
            for a in arms:
                s = A[a][m].sum(0)
                log(f"  {a:8s} {csi(s, 0):.3f} / {csi(s, 1):.3f} / {csi(s, 2):.3f} / {csi(s, 3):.3f} | "
                    f"{int(s[4]):6d} {int(s[7]):5d} {int(s[10]):4d} | {int(s[12]):5d} | {int(s[13]):4d}")
            s = A["L5"][m].sum(0)
            log(f"  PP cells: MRGL+ {int(s[2])}, SLGT+ {int(s[5])}, MDT+ {int(s[8])}, HIGH {int(s[11])}")

    log("\n=== Add-one ladder: CSI change per step, Days 1-3 (full); * = CI excludes 0 both seeds ===")
    lad = ("L0", "L1", "L2", "L3", "L4", "L5")
    nm = {"L1": "calibration (no office) vs raw fg", "L2": "+ office factor", "L3": "+ mdt_remap", "L4": "+ area / guard / floor rules",
          "L5": "+ severity override V"}
    for a, b in zip(lad[:-1], lad[1:]):
        parts = []
        for d in (1, 2, 3):
            m = kd == d
            X, Y = A[b][m], A[a][m]
            sg = sig(boot(X, Y))
            dd = [csi(X.sum(0), j) - csi(Y.sum(0), j) for j in range(4)]
            parts.append(f"D{d} " + " ".join(f"{v:+.3f}{'*' if g else ''}" for v, g in zip(dd, sg)))
        log(f"  {nm[b]:36s} " + " | ".join(parts))

    log("\n=== Remove-one: CSI(live) - CSI(without layer), MRGL+ SLGT+ MDT+ HIGH; * = CI excludes 0 both seeds ===")
    verdict, sflag = {}, {}
    for ly in LAYERS:
        res = {}
        for sn, sm in seas.items():
            gains, losses, parts = False, False, []
            for d in (1, 2, 3):
                m = sm & (kd == d)
                X, Y = A["L5"][m], A["-" + ly][m]
                sg = sig(boot(X, Y))
                dd = [csi(X.sum(0), j) - csi(Y.sum(0), j) for j in range(4)]
                gains |= any(sg[j] == 1 for j in TARGET[ly])
                losses |= any(sg == -1)
                parts.append(f"D{d} " + " ".join(f"{v:+.3f}{'*' if g else ''}" for v, g in zip(dd, sg)))
            v = "MIXED" if gains and losses else "EARNS" if gains else "HARMS" if losses else "NEUTRAL"
            res[sn] = v
            if sn == "full":
                fm = sum(A["L5"][:, 12]) - sum(A["-" + ly][:, 12])
                fh = sum(A["L5"][:, 13]) - sum(A["-" + ly][:, 13])
                log(f"  {ly:7s} {' | '.join(parts)}  -> {v} (false MDT+ {int(fm):+d}, false HIGH {int(fh):+d} from the layer)")
        verdict[ly] = res["full"]
        sflag[ly] = (res["cool"], res["warm"])
    log("\n=== Season check (remove-one verdict within season: cool / warm) ===")
    for ly in LAYERS:
        c, w = sflag[ly]
        dep = (c == "EARNS" and w in ("HARMS", "MIXED")) or (w == "EARNS" and c in ("HARMS", "MIXED"))
        log(f"  {ly:7s} cool {c:8s} warm {w:8s}{'  season-dependent' if dep else ''}")

    earn = [ly for ly in LAYERS if verdict[ly] == "EARNS"]
    log("\n=== Pre-registered decision ===")
    log("  verdicts: " + ", ".join(f"{ly} {verdict[ly]}" for ly in LAYERS))
    log(f"  layers that EARN: {len(earn)} of 9 ({', '.join(earn) or 'none'})")
    if len(earn) <= 4:
        log("=> 4 or fewer earn: recommend rebuilding the upper end (MDT / HIGH) as its own model at the pre-June refit, "
            "keeping only the earning layers. No live change from this section.")
    else:
        log("=> 5 or more earn: keep the earners; remove HARMS / NEUTRAL layers at the refit. No live change from this section.")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
