"""Section 140: live-form "HIGH possible" outline, Days 2-3 (VALIDATION.md 140).
    python -m scripts.s140_highposs fit    -> data/processed/research/high_possible.json (frozen 138 refit)
    python -m scripts.s140_highposs test   -> output/s140_highposs.txt
    outline(m, mx, d, v, P) -> (flag grid, [(score, n_extent)]) for one lead's GEFS mean / member-max 24-h QPF
The live area comes from the GEFS alone (no truth): model-climate 90th-percentile cells, grouped into regions.
"""
import datetime as dt
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts.s137_highsep import SEV5, SEV5Q, VARS, K3, L, feats_b, pct, qgrid

PARAMS = C.PROCESSED / "research" / "high_possible.json"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def _tr(x):
    x = np.atleast_2d(np.asarray(x, float))
    return np.column_stack([np.log(x[:, 0]), np.log1p(x[:, 1]), np.log(x[:, 2])])


def fit():
    """The 138 refit, exactly as scripts.s137_highsep.run_hist (development part), saved."""
    from sklearn.linear_model import LogisticRegression
    zh = np.load(C.PROCESSED / "pp_v5hist.npz")
    HIST = {int(v): c for v, c in zip(zh["dates"], zh["cat"]) if 20080101 <= int(v) <= 20191231}
    out = {"section": 140, "fit": "138 refit, v5-hist 2008-2019 big-event days", "days": {}}
    for d in (2, 3):
        rows = []
        for v, c in sorted(HIST.items()):
            if not (c >= 3).any():
                continue
            x = feats_b(v, d, (c >= 3) & L)
            if x is not None:
                rows.append((int((c >= 4).any()), *x))
        D = np.array(rows, float)
        X, y = _tr(D[:, 1:]), D[:, 0].astype(bool)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        lr = LogisticRegression(C=1.0).fit((X - mu) / sd, y.astype(int))
        s = lr.predict_proba((X - mu) / sd)[:, 1]
        out["days"][str(d)] = {"mu": mu.tolist(), "sd": sd.tolist(), "coef": lr.coef_[0].tolist(),
                               "intercept": float(lr.intercept_[0]), "threshold": float(np.quantile(s[y], 0.40)),
                               "n_dev": int(len(y)), "n_dev_high": int(y.sum())}
        print(f"Day {d}: {len(y)} dev days ({int(y.sum())} HIGH); coef {np.round(lr.coef_[0], 2)}; thr {out['days'][str(d)]['threshold']:.3f}", flush=True)
    PARAMS.parent.mkdir(parents=True, exist_ok=True)
    PARAMS.write_text(json.dumps(out, indent=1))


def score(x, p):
    z = (_tr(x)[0] - np.array(p["mu"])) / np.array(p["sd"])
    return float(1 / (1 + np.exp(-(z @ np.array(p["coef"]) + p["intercept"]))))


def outline(m, mx, d, v, P):
    """Flag grid (bool) and per-region (score, extent cells, flagged) for GEFS mean m / member max mx at lead d, valid v."""
    p = P["days"][str(d)]
    m, mx = np.nan_to_num(m), np.nan_to_num(mx)
    q998, q99, r998 = qgrid(d, VARS[0], v, 0.998), qgrid(d, VARS[0], v, 0.99), qgrid(d, VARS[1], v, 0.998)
    clim = np.isfinite(q998) & np.isfinite(q99) & np.isfinite(r998)
    A = (pct(m, d, VARS[0], v) >= 0.90) & L & clim
    flag, regs = np.zeros_like(L), []
    if not A.any():
        return flag, regs
    lab, n = ndi.label(ndi.binary_dilation(A, K3, iterations=4))
    for j in range(1, n + 1):
        a = A & (lab == j)
        ext = a & (m > np.maximum(q99, 0.01))
        x = [max(float(np.max((m / np.maximum(q998, 0.01))[a])), 1e-3), float(ext.sum()),
             max(float(np.max((mx / np.maximum(r998, 1e-3))[a])), 1e-3)]
        s = score(x, p)
        f = s >= p["threshold"]
        regs.append((s, int(ext.sum()), bool(f)))
        if f:
            flag |= ndi.binary_dilation(ext if ext.any() else a, K3) & L
    return flag, regs


def _inputs(v, d):
    init = int(f"{dt.datetime.strptime(str(v), '%Y%m%d') - dt.timedelta(days=d - 1):%Y%m%d}")
    f = (SEV5Q if init < 20200101 else SEV5) / f"{init}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        if f"{d}_{VARS[0]}" not in z.files:
            return None
        return z[f"{d}_{VARS[0]}"], z[f"{d}_{VARS[1]}"]


def test():
    from scripts.s124_pp import pp_backtest
    P = json.loads(PARAMS.read_text())
    ze = np.load(C.PROCESSED / "pp_v5ext.npz")
    TEST = {int(v): c for v, c in zip(ze["dates"], ze["cat"]) if 20210901 <= int(v) < 20250702}
    TEST.update(pp_backtest([int(v) for v in ze["dates"] if 20250702 <= int(v) <= 20260930]))
    log("Section 140: live-form HIGH-possible outline (area from the GEFS alone), frozen 138 refit; test 2021-09..2026-09.")
    res = {}
    for d in (2, 3):
        n = nh = caught = fl = fl_mdt = fl_high = 0
        miss, flagged = [], []
        for v, c in sorted(TEST.items()):
            x = _inputs(v, d)
            if x is None:
                continue
            n += 1
            f, _ = outline(x[0], x[1], d, v, P)
            near = ndi.binary_dilation(f, K3, iterations=2) & L
            hi = (c >= 4).any()
            nh += hi
            if hi:
                if (near & (c >= 4)).any():
                    caught += 1
                else:
                    miss.append(v)
            if f.any():
                fl += 1
                fl_mdt += bool((near & (c >= 3)).any())
                fl_high += bool((near & (c >= 4)).any())
                flagged.append((v, int((c[near]).max()) if near.any() else 0))
        r1, r2, r3 = caught / max(nh, 1), fl_mdt / max(fl, 1), fl <= 3 * nh
        log(f"\n=== Day {d}: {n} days with inputs, {nh} PP HIGH days ===")
        log(f"  (1) PP HIGH days caught: {caught}/{nh} = {r1:.0%} [>= 45%]")
        log(f"  (2) flagged days with PP MDT+ near the outline: {fl_mdt}/{fl} = {r2:.0%} [>= 60%]")
        log(f"  (3) flagged days {fl} vs 3x PP HIGH days {3 * nh} [<=]")
        log(f"  descriptive: flagged days that are PP HIGH near the outline {fl_high}/{fl} = {fl_high / max(fl, 1):.0%}; "
            f"flagged days per year {fl / (n / 365.25):.1f}")
        log(f"  PP max near flagged outlines: HIGH {sum(k == 4 for _, k in flagged)}, MDT {sum(k == 3 for _, k in flagged)}, "
            f"SLGT {sum(k == 2 for _, k in flagged)}, MRGL {sum(k == 1 for _, k in flagged)}, none {sum(k == 0 for _, k in flagged)}")
        log("  missed PP HIGH days: " + " ".join(str(v) for v in miss))
        res[d] = r1 >= 0.45 and r2 >= 0.60 and r3
        log(f"  => Day {d} {'PASS' if res[d] else 'FAIL'}")
    (C.OUTPUT / "s140_highposs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"fit": fit, "test": test}[sys.argv[1]]()
