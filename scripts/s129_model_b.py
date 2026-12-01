"""Section 129: learned category layer (Model B) trained on PP v5, vs the current shadow chain (VALIDATION.md 129).
    python -m scripts.s129_model_b   -> output/s129_model_b.txt, data/processed/s129_preds.npz
Never uses WPC outlooks as input (WPC is scored only)."""
import json

import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s115_overlay import rows as srows, to_grids
from scripts.s115g_rules import aifs_grids
from scripts.s115i_sev import sev_grids
from scripts.s115l_rules import chain
from scripts.s124_pp import L, PPV, WEST, catgrid, pp_backtest

assert PPV == "v5"
OUTF = C.OUTPUT / "s129_model_b.txt"
TRAIN_END, CONF = 20260531, (20260601, 20260930)
COOL = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605]
SEEDS = (129, 2)
CAP = 2.0
LV = np.array([0.0, 0.05, 0.15, 0.40, 0.70])          # category -> probability-scale value for counting
FEATS = ["overlay", "fg", "aifs", "sev", "ov_max1", "ov_max3", "fg_max1", "fg_max3", "west", "msin", "mcos"]
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def feats(ov, fg, ai, sv, v):
    z = lambda a: np.nan_to_num(a, nan=0.0) if a is not None else np.zeros(L.shape)
    o, f = z(ov), z(fg)
    m = (v // 100 % 100) * 2 * np.pi / 12
    cols = [o, f, z(ai), z(sv), ndi.maximum_filter(o, 3), ndi.maximum_filter(o, 7), ndi.maximum_filter(f, 3),
            ndi.maximum_filter(f, 7), WEST.astype(float), np.full(L.shape, np.sin(m)), np.full(L.shape, np.cos(m))]
    return np.stack(cols, -1)


def cnt(g, pp):
    """[h, f, o] for MRGL+, SLGT+, MDT+, HIGH+ (12 numbers) on land."""
    out = []
    for thr, t in ((0.05, 1), (0.15, 2), (0.40, 3), (0.70, 4)):
        f, o = (np.nan_to_num(g, nan=0.0) >= thr) & L, (pp >= t) & L
        out += [(f & o).sum(), f.sum(), o.sum()]
    return out


def csi(a, k):                                         # k: 0 MRGL, 1 SLGT, 2 MDT, 3 HIGH
    h, f, o = a[..., 3 * k], a[..., 3 * k + 1], a[..., 3 * k + 2]
    return h / np.maximum(f + o - h, 1)


def fit(X, y, seed):
    return HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.1, min_samples_leaf=200,
                                          random_state=seed).fit(X, y)


def categories(P, tau):
    c = np.zeros(len(P), np.int8)
    c[P[:, 0] >= 0.5] = 1
    c[P[:, 1] >= 0.5] = 2
    c[P[:, 2] >= tau] = 3
    return c


def tau_for(P, kid, wpc_share):
    """Smallest MDT threshold (from .5, step .05) whose share of training days with any MDT <= CAP x WPC's share."""
    days = np.unique(kid)
    for tau in np.round(np.arange(0.5, 0.951, 0.05), 2):
        has = np.zeros(kid.max() + 1, bool)
        has[kid[P[:, 2] >= tau]] = True
        if has[days].mean() <= CAP * wpc_share:
            return float(tau)
    return 0.95


def main():
    dates, T, _ = S.load_truth()
    ML, W, REG = S.ml_grids(), S.wpc_grids(), S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = {k: a for k, a in to_grids(R, zc["p"], ML).items() if k[1] <= 3}
    AI, SV = aifs_grids(list(GC)), sev_grids()
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    PP = pp_backtest({k[0] for k in GC})
    log(f"Section 129: learned category layer vs current shadow, target PP {PPV}. Train ..{TRAIN_END}, confirm {CONF}, "
        f"cool LOMO {COOL[0]}..{COOL[-1]}, seeds {SEEDS}, MDT-day cap {CAP}x WPC")
    save = {}
    for d in (1, 2, 3):
        K = sorted(k for k in GC if k[1] == d and k[0] in PP and k in W)
        Xs, Ys, kid, cells = [], [], [], []
        cur = {}
        for i, k in enumerate(K):
            m = L & np.isfinite(GC[k])
            F = feats(GC[k], ML[k], AI.get(k), SV.get(k), k[0])
            Xs.append(F[m]); Ys.append(PP[k[0]][m]); kid.append(np.full(m.sum(), i)); cells.append(np.flatnonzero(m))
            cur[k] = chain(GC[k], ML[k], AI.get(k), SV.get(k), d, model, "K2", False)
        X, Y, kid = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(kid)
        vday = np.array([k[0] for k in K])
        vrow = vday[kid]
        wmdt = np.array([(catgrid(W[k]) >= 3).any() for k in K])
        tr = vrow <= TRAIN_END
        log(f"\n================ Day {d}: {len(K)} grids, {len(X)} cells; train {tr.sum()} cells ================")
        res = {}
        for seed in SEEDS:
            Pc = np.full((len(X), 3), np.nan)
            Pt = np.full((len(X), 3), np.nan)
            ms = [fit(X[tr], Y[tr] >= j, seed + j) for j in (1, 2, 3)]
            for j, mdl in enumerate(ms):
                Pt[:, j] = mdl.predict_proba(X)[:, 1]
            trd = np.unique(kid[tr])
            tau = tau_for(Pt[tr], kid[tr], wmdt[trd].mean())
            ct = categories(Pt, tau)
            for mon in COOL:                                                     # LOMO cool
                ho = (vrow // 100) == mon
                if not ho.any():
                    continue
                tri = tr & ~ho
                mm = [fit(X[tri], Y[tri] >= j, seed + j) for j in (1, 2, 3)]
                Ph = np.stack([mdl.predict_proba(X[ho])[:, 1] for mdl in mm], -1)
                Ptr = np.stack([mdl.predict_proba(X[tri])[:, 1] for mdl in mm], -1)
                tm = tau_for(Ptr, kid[tri], wmdt[np.unique(kid[tri])].mean())
                Pc[ho] = Ph
                Pc[ho, 2] = np.where(Ph[:, 2] >= tm, 1.0, 0.0)                  # MDT decided by the fold's tau
            cc = categories(np.where(np.isnan(Pc), 0, Pc), 0.5)
            res[seed] = (tau, ct, cc, ms)
            log(f"  seed {seed}: MDT tau {tau:.2f} (training MDT-day share capped at {CAP:.0f}x WPC {wmdt[trd].mean():.0%})")
        # grids and counts
        A = {}
        for nm in ("current", "learned", "learned_s2", "learned_cool", "WPC"):
            A[nm] = []
        for i, k in enumerate(K):
            rows_i = kid == i
            g0 = cur[k]
            hi = np.nan_to_num(g0, nan=0) >= 0.70
            for nm, (cat_rows) in (("learned", res[SEEDS[0]][1][rows_i]), ("learned_s2", res[SEEDS[1]][1][rows_i]),
                                   ("learned_cool", res[SEEDS[0]][2][rows_i])):
                g = np.full(L.shape, np.nan)
                g.flat[cells[i]] = LV[cat_rows]
                g = np.where(hi, 0.70, g)
                A[nm].append(cnt(g, PP[k[0]]))
                if nm == "learned":
                    save[(k[0], d)] = g
            A["current"].append(cnt(g0, PP[k[0]]))
            cw = catgrid(W[k])
            A["WPC"].append(cnt(LV[np.clip(cw, 0, 4)], PP[k[0]]))
        A = {n: np.array(a, float) for n, a in A.items()}
        conf = (vday >= CONF[0]) & (vday <= CONF[1])
        cool = np.isin(vday // 100, COOL)
        mdt_day = lambda nm, sel: float((A[nm][sel][:, 7] > 0).mean())          # any forecast MDT+ cell
        for nm, sel, lab in (("current", conf, "confirm"), ("learned", conf, "confirm"), ("learned_s2", conf, "confirm"),
                             ("WPC", conf, "confirm"), ("current", cool, "cool"), ("learned_cool", cool, "cool"), ("WPC", cool, "cool")):
            a = A[nm][sel].sum(0)
            log(f"  {lab:7s} {nm:13s} MRGL+ {csi(a, 0):.3f}  SLGT+ {csi(a, 1):.3f}  MDT+ {csi(a, 2):.3f} "
                f"(bias {a[7] / max(a[8], 1):.2f} POD {a[6] / max(a[8], 1):.2f} FAR {1 - a[6] / max(a[7], 1):.2f})  "
                f"HIGH {csi(a, 3):.3f}  MDT days {mdt_day(nm, sel):.0%}")
        # criteria
        days = np.unique(vday[conf])
        idx = [np.where(conf & (vday == v))[0] for v in days]
        ok1 = True
        for nm, seed in (("learned", SEEDS[0]), ("learned_s2", SEEDS[1])):
            X1, Y1 = A[nm], A["current"]
            diff = csi(X1[conf].sum(0), 2) - csi(Y1[conf].sum(0), 2)
            rng, bs = np.random.default_rng(seed), []
            for _ in range(1000):
                j = np.concatenate([idx[i] for i in rng.integers(0, len(days), len(days))])
                bs.append(csi(X1[j].sum(0), 2) - csi(Y1[j].sum(0), 2))
            ci = np.percentile(bs, [2.5, 97.5])
            ok1 &= ci[0] > 0
            log(f"  (1) seed {seed}: confirm MDT+ CSI gain {diff:+.3f}, 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        a, b = A["learned"][conf].sum(0), A["current"][conf].sum(0)
        ok2 = csi(a, 1) >= csi(b, 1) - 0.005
        ac, bc = A["learned_cool"][cool].sum(0), A["current"][cool].sum(0)
        ok3 = csi(ac, 2) >= csi(bc, 2) - 0.01 and csi(ac, 1) >= csi(bc, 1) - 0.005
        ok4 = mdt_day("learned", conf) <= CAP * mdt_day("WPC", conf) and mdt_day("learned_s2", conf) <= CAP * mdt_day("WPC", conf)
        log(f"  (2) confirm SLGT+ {csi(b, 1):.3f} -> {csi(a, 1):.3f}: {'pass' if ok2 else 'FAIL'}")
        log(f"  (3) cool MDT+ {csi(bc, 2):.3f} -> {csi(ac, 2):.3f}, SLGT+ {csi(bc, 1):.3f} -> {csi(ac, 1):.3f}: {'pass' if ok3 else 'FAIL'}")
        log(f"  (4) confirm MDT days learned {mdt_day('learned', conf):.0%} / {mdt_day('learned_s2', conf):.0%} vs cap "
            f"{CAP:.0f}x WPC {mdt_day('WPC', conf):.0%}: {'pass' if ok4 else 'FAIL'}")
        log(f"  => Day {d}: criteria 1-4 {'PASS (map review next)' if ok1 and ok2 and ok3 and ok4 else 'FAIL'}"
            f" [1 {'ok' if ok1 else 'x'}, 2 {'ok' if ok2 else 'x'}, 3 {'ok' if ok3 else 'x'}, 4 {'ok' if ok4 else 'x'}]")
    ks = sorted(save)
    np.savez_compressed(C.PROCESSED / "s129_preds.npz", valid=np.array([k[0] for k in ks]), day=np.array([k[1] for k in ks]),
                        cat=np.array([save[k] for k in ks], np.float32))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
