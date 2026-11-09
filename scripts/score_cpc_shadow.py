"""Section 97 CPC shadow endpoint, scored as VALIDATION.md section 103 (frozen 8555d35): S2E (and S1E, information)
vs the live first guess on the two-truth scorecard, Days 1-3. Before >= 21 counted inits it reports counts only.
    python -m scripts.score_cpc_shadow              -> counts, or the scorecard once the gate is met (output/cpc_shadow_score.txt)
    python -m scripts.score_cpc_shadow --selftest   -> live vs live on earlier finished runs (machinery check; reads no shadow file)
"""
import datetime as dt
import sys

import numpy as np

from ero import config as C, grid

LIVE = C.OUTPUT / "live"
START = "20261107"
GATE = 21
THR = [0.05, 0.15, 0.40, 0.70]
NREP = 2000
CAND = {"S2E": "modelb20cpc", "S1E": "modelb20cpc1"}
MEAS = ["res_skill", "SLGT+ POD", "SLGT+ precision", "MDT+ POD", "MDT+ precision"]


def truth_for(v, cache):
    from ero import provisional
    if v not in cache:
        t = provisional.truth(v)
        cache[v] = None if t is None or "MRMS" in t["source"] else (t["obs"] & grid.land_mask(), bool(t["final"]), t["source"][:40])
    return cache[v]


def inits(start=START, end=None):
    return sorted(p.name for p in LIVE.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 8
                  and p.name >= start and (end is None or p.name <= end))


def collect(keys, start=START, end=None):
    """Counted inits: every product file for Days 1-3 present, every valid day non-Jun-Sep with a non-MRMS truth."""
    cache, rows, skipped = {}, [], {}
    for s in inits(start, end):
        init = dt.datetime.strptime(s, "%Y%m%d").date()
        ok, recs = True, []
        for d in (1, 2, 3):
            v = init + dt.timedelta(days=d - 1)
            fs = {k: LIVE / s / f"day{d}_{suf}.npz" for k, suf in keys.items()}
            if v.month in (6, 7, 8, 9):
                ok, why = False, "Jun-Sep"
                break
            if not all(f.exists() for f in fs.values()):
                ok, why = False, "product file missing"
                break
            t = truth_for(v, cache)
            if t is None:
                ok, why = False, "no truth yet"
                break
            recs.append((s, d, v, fs, t))
        if ok:
            rows += recs
        else:
            skipped[s] = why
    return rows, skipped


def block_tables(rows, keys):
    """Per 3-day valid block and category: cell counts and observed sums, per product and truth."""
    from scripts.live_twotruth import ffw_grids, report_grid
    L = grid.land_mask()
    valids = sorted({r[2] for r in rows})
    ffw = ffw_grids(valids)
    d0 = min(valids).toordinal()
    nb = (max(valids).toordinal() - d0) // 3 + 1
    T = {}
    for prod in keys:
        for tr in ("coverage", "impacts"):
            T[(prod, tr)] = (np.zeros((nb, 5)), np.zeros((nb, 5)))
    for s, d, v, fs, (cov, final, src) in rows:
        rp = report_grid(v)
        imp = (ffw[v] | (rp if rp is not None else False)) & L
        b = (v.toordinal() - d0) // 3
        for prod, f in fs.items():
            cat = np.searchsorted(THR, np.load(f)["prob"], side="right")[L]
            for tr, y in (("coverage", cov[L]), ("impacts", imp[L])):
                n, o = T[(prod, tr)]
                n[b] += np.bincount(cat, minlength=5)
                o[b] += np.bincount(cat, weights=y.astype(float), minlength=5)
    return T, nb


def measures(n, o):
    """n, o: (..., 5) category counts / observed sums -> dict of measures (vectorized over leading axes)."""
    N, Y = n.sum(-1), o.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        oc = o / n
        within = np.nansum(n * oc * (1 - oc), -1)
        ybar = Y / N
        res = 1 - within / (N * ybar * (1 - ybar))
        s2, s3 = n[..., 2:].sum(-1), n[..., 3:].sum(-1)
        h2, h3 = o[..., 2:].sum(-1), o[..., 3:].sum(-1)
        return {"res_skill": res, "SLGT+ POD": h2 / Y, "SLGT+ precision": h2 / s2, "MDT+ POD": h3 / Y, "MDT+ precision": h3 / s3}


def scorecard(T, nb, cand, base="live", log=print):
    rng = np.random.default_rng(9191)
    W = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(NREP)]).astype(float)
    fails = []
    for tr in ("coverage", "impacts"):
        nc, oc = T[(cand, tr)]
        nl, ol = T[(base, tr)]
        mc, ml = measures(nc.sum(0), oc.sum(0)), measures(nl.sum(0), ol.sum(0))
        bc = measures(np.einsum("rb,bc->rc", W, nc), np.einsum("rb,bc->rc", W, oc))
        bl = measures(np.einsum("rb,bc->rc", W, nl), np.einsum("rb,bc->rc", W, ol))
        log(f"  {tr}: cells per category live {nl.sum(0).astype(int).tolist()} / {cand} {nc.sum(0).astype(int).tolist()}; observed {int(ol.sum())}")
        for m in MEAS:
            dd = bc[m] - bl[m]
            dd = dd[np.isfinite(dd)]
            p = float(np.mean(dd < 0)) if len(dd) else np.nan
            q = np.quantile(dd, [.05, .5, .95]) if len(dd) else [np.nan] * 3
            f = bool(p >= 0.80)
            fails += [f"{tr} {m}"] if f else []
            log(f"    {m:16s} live {ml[m]:.4f}  {cand} {mc[m]:.4f}  delta {mc[m] - ml[m]:+.4f}  5/50/95% {q[0]:+.4f} / {q[1]:+.4f} / {q[2]:+.4f}  "
                f"P(delta<0) {p:.0%}{'  FAIL' if f else ''}")
    return fails


def run(selftest=False):
    out = []

    def log(s=""):
        out.append(s); print(s, flush=True)
    if selftest:
        keys = {"live": "modelb20", "S2E": "modelb20"}  # live vs itself: every delta must be exactly 0
        rows, skipped = collect(keys, start="20261010", end="20261031")
        log(f"SELFTEST (live vs live, inits 20261010-20261031): counted inits {len({r[0] for r in rows})}")
        T, nb = block_tables(rows, keys)
        fails = scorecard(T, nb, "S2E", log=log)
        log(f"selftest 1 {'OK' if not fails else 'FAILED'} (expected no fails and all deltas 0)")
        # 2: a degraded candidate (every Moderate+ cell demoted to Slight) must fail MDT+ POD on both truths
        for tr in ("coverage", "impacts"):
            n, o = (a.copy() for a in T[("live", tr)])
            for a in (n, o):
                a[:, 2] += a[:, 3:].sum(1); a[:, 3:] = 0
            T[("BAD", tr)] = (n, o)
        f2 = scorecard(T, nb, "BAD", log=log)
        ok2 = {"coverage MDT+ POD", "impacts MDT+ POD"} <= set(f2)
        log(f"selftest 2 {'OK' if ok2 else 'FAILED'} (degraded candidate must fail MDT+ POD on both truths): fails {f2}")
        # 3: the vectorized resolution skill equals live_twotruth.res_skill on random cells
        from scripts.live_twotruth import res_skill
        r = np.random.default_rng(1)
        cat = r.integers(0, 5, 20000)
        y = (r.random(20000) < np.array([.01, .08, .2, .45, .7])[cat]).astype(float)
        a = res_skill(cat, y)
        b = measures(np.bincount(cat, minlength=5).astype(float), np.bincount(cat, weights=y, minlength=5))["res_skill"]
        log(f"selftest 3 {'OK' if abs(a - b) < 1e-12 else 'FAILED'}: res_skill {a:.10f} vs vectorized {b:.10f}")
        return
    keys = {"live": "modelb20", **CAND}
    rows, skipped = collect(keys)
    counted = sorted({r[0] for r in rows})
    finals = sum(1 for r in rows if r[4][1])
    log(f"CPC shadow (section 97 / 103): counted inits {len(counted)} of the {GATE} needed; day-leads with final UFVS "
        f"{finals} / {len(rows)} (rest provisional, flagged)")
    for s, why in sorted(skipped.items()):
        log(f"  not counted {s}: {why}")
    if len(counted) < GATE:
        log("Gate not met: counts only, no score (section 103.1).")
        return
    T, nb = block_tables(rows, keys)
    log(f"inits {counted[0]}-{counted[-1]}, valid days {len({r[2] for r in rows})}, 3-day blocks {nb}")
    verdict = {}
    for cand in CAND:
        log(f"\n## {cand} vs live{' (information only)' if cand == 'S1E' else ''}")
        verdict[cand] = scorecard(T, nb, cand, log=log)
    f = verdict["S2E"]
    log(f"\nS2E: {'PASS (not worse on either truth) -> forecaster OK needed' if not f else 'FAIL: ' + ', '.join(f)}")
    (C.OUTPUT / "cpc_shadow_score.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(selftest="--selftest" in sys.argv)
