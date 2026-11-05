"""Section 98 part A: live record (first guess as issued, runs from 2026-10-07) vs WPC 08Z and vs the Oct-Nov 2025
backtest on the same viewer-style truth. Discovery; nothing goes live.
    V2A_TAG=2run python -m scripts.s98a   -> output/s98a.txt
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt

import numpy as np

from ero import config as C, grid

REPORT = C.OUTPUT / "s98a.txt"
THR = [0.05, 0.15, 0.40, 0.70]
NAMES = ["none", "MRGL", "SLGT", "MDT", "HIGH"]


def boot(valid, a, b, seed=9898):
    """sum(a)/sum(b) with a 14-day block bootstrap 5-95% (per valid day sums)."""
    u, inv = np.unique(valid, return_inverse=True)
    A, Bb = np.bincount(inv, a, len(u)), np.bincount(inv, b, len(u))
    bl = [np.arange(i, min(i + 14, len(u))) for i in range(0, len(u), 14)]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(1000):
        p = np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
        bs.append(A[p].sum() / max(Bb[p].sum(), 1e-12))
    return A.sum() / max(Bb.sum(), 1e-12), np.quantile(bs, .05), np.quantile(bs, .95), len(u)


def table(log, title, recs):
    """recs: list of dict(valid, cat, cov, imp) arrays per day-lead."""
    log(title)
    if not recs:
        log("  (no data)")
        return {}
    cat = np.concatenate([r["cat"] for r in recs]); cov = np.concatenate([r["cov"] for r in recs]).astype(float)
    imp = np.concatenate([r["imp"] for r in recs]).astype(float)
    val = np.concatenate([np.full(len(r["cat"]), int(f"{r['valid']:%Y%m%d}")) for r in recs])
    out = {}
    for lv in (1, 2, 3, 4):
        m = cat == lv
        if m.sum() == 0:
            continue
        c = boot(val[m], cov[m], np.ones(m.sum()))
        i = boot(val[m], imp[m], np.ones(m.sum()))
        y = imp[m & (cov > 0)].mean() if (m & (cov > 0)).any() else np.nan
        log(f"  {NAMES[lv]:5s} cells {m.sum():6d} ({c[3]} valid days): coverage {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}], "
            f"impacts {i[0]:.3f} [{i[1]:.3f}, {i[2]:.3f}], impact yield {y:.3f}")
        out[lv] = (c, i)
    m = cat >= 3
    if m.any():
        c = boot(val[m], cov[m], np.ones(m.sum()))
        i = boot(val[m], imp[m], np.ones(m.sum()))
        log(f"  MDT+  cells {m.sum():6d} ({c[3]} valid days): coverage {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}], impacts {i[0]:.3f} [{i[1]:.3f}, {i[2]:.3f}]")
        out["MDT+"] = (c, i)
    pod = [cov[cat >= lv].sum() / max(cov.sum(), 1) for lv in (2, 3)]
    ipod = [imp[cat >= lv].sum() / max(imp.sum(), 1) for lv in (2, 3)]
    log(f"  POD coverage SLGT+ {pod[0]:.3f} MDT+ {pod[1]:.3f}; POD impacts SLGT+ {ipod[0]:.3f} MDT+ {ipod[1]:.3f}; "
        f"SLGT+ area share {np.mean(cat >= 2):.4f}, MDT+ {np.mean(cat >= 3):.4f}")
    return out


def main():
    from ero import provisional
    from scripts.impact_gate import impact_labels
    from scripts.live_twotruth import ffw_grids, report_grid
    from scripts.viewer import wpc_for
    import pandas as pd
    out = open(REPORT, "w", encoding="utf-8")

    def log(s=""):
        out.write(s + "\n"); out.flush(); print(s, flush=True)
    log("Section 98 A (VALIDATION.md section 98): live record vs WPC 08Z vs Oct-Nov 2025 backtest, viewer-style truth.")
    L = grid.land_mask()
    LIVE = C.OUTPUT / "live"
    runs = sorted(p.name for p in LIVE.iterdir() if p.is_dir() and p.name.isdigit() and len(p.name) == 8 and p.name >= "20261007")
    truth, srcs = {}, {}

    def tr(v):
        if v not in truth:
            t = provisional.truth(v)
            truth[v] = None if t is None or "MRMS" in t["source"] else t["obs"] & L
            srcs[v] = None if t is None else t["source"][:22]
        return truth[v]
    live, wpcr, lead = [], [], {}
    valids = set()
    for s in runs:
        init = dt.datetime.strptime(s, "%Y%m%d")
        for day in (1, 2, 3):
            v = (init + dt.timedelta(days=day - 1)).date()
            if tr(v) is None:
                continue
            fp = [LIVE / s / f"day{day}_modelb20_fixed.npz", LIVE / s / f"day{day}_modelb20.npz"]
            fp = next((p for p in fp if p.exists()), None)
            if fp is None:
                continue
            valids.add(v)
            with np.load(fp) as zf:
                cat = np.searchsorted(THR, zf["prob"], side="right")
            lead.setdefault(day, []).append((v, cat))
            w = wpc_for(s)
            live.append(dict(valid=v, day=day, cat=cat[L], wcat=None if w is None or w.get(day) is None else w[day][L]))
    ffw = ffw_grids(sorted(valids))
    imp = {}
    for v in sorted(valids):
        rp = report_grid(v)
        imp[v] = (ffw[v] | (rp if rp is not None else False)) & L
    log(f"live runs {runs[0]}-{runs[-1]}: {len(live)} day-leads with a non-MRMS truth, valid {min(valids)} - {max(valids)}; "
        f"truth sources: " + ", ".join(f"{k}: {sum(1 for v in valids if srcs[v] and srcs[v].startswith(k))}" for k in ("UFVS final", "UFVS provisional")))
    both = [r for r in live if r["wcat"] is not None]
    mk = lambda rs, key: [dict(valid=r["valid"], cat=r[key], cov=truth[r["valid"]][L], imp=imp[r["valid"]][L]) for r in rs]
    A = table(log, "\nLive first guess (Days 1-3, as issued; all day-leads)", mk(live, "cat"))
    table(log, f"\nLive first guess on the {len(both)} day-leads with WPC 08Z", mk(both, "cat"))
    table(log, "WPC 08Z on the same day-leads", mk(both, "wcat"))
    for day in (1, 2, 3):
        table(log, f"\nLive first guess Day {day}", [dict(valid=r["valid"], cat=r["cat"], cov=truth[r["valid"]][L], imp=imp[r["valid"]][L]) for r in live if r["day"] == day])

    # backtest, same truth definition, Oct-Nov 2025 valid days (section 95 "current" grid)
    zc = np.load(C.PROCESSED / "early_detect_preds_s95_current.npz")
    p, va, dy, iy, ix = zc["p_v20"], zc["valid"], zc["day"], zc["iy"], zc["ix"]
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(a), int(b)): c for a, b, c in zip(wz["valid"], wz["day"], wz["cat"])}
    from scripts.impact_gate import impact_labels as _il
    bt, btw = [], []
    for v in sorted(set(va[(va >= 20251001) & (va <= 20251130)].tolist())):
        vd = dt.date(v // 10000, v // 100 % 100, v % 100)
        t = tr(vd)
        if t is None:
            continue
        df = pd.DataFrame({"valid": np.full(L.sum(), v), "iy": np.where(L)[0], "ix": np.where(L)[1]})
        im = np.zeros(grid.NY * grid.NX, bool).reshape(grid.NY, grid.NX)
        lab, _, _ = _il(df)
        im[df.iy.values, df.ix.values] = lab.astype(bool)
        for day in (1, 2, 3):
            m = (va == v) & (dy == day) & np.isfinite(p)
            if m.sum() == 0:
                continue
            g = np.zeros((grid.NY, grid.NX)); g[iy[m], ix[m]] = p[m]
            have = np.zeros((grid.NY, grid.NX), bool); have[iy[m], ix[m]] = True
            sel = L & have
            cat = np.searchsorted(THR, g, side="right")
            bt.append(dict(valid=vd, cat=cat[sel], cov=t[sel], imp=im[sel]))
            if (v, day) in W:
                btw.append(dict(valid=vd, cat=np.asarray(W[(v, day)])[sel], cov=t[sel], imp=im[sel]))
    Bk = table(log, f"\nBacktest first guess, Oct-Nov 2025 valid days ({len(bt)} day-leads, final UFVS, same truth)", bt)
    table(log, "WPC (backtest archive) on the same 2025 day-leads", btw)
    if "MDT+" in A and "MDT+" in Bk:
        (c, _), (cb, _) = A["MDT+"], Bk["MDT+"]
        hot = c[0] < 0.5 * cb[0] and c[2] < cb[0]
        log(f"\nReading A: live MDT+ coverage {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}] vs backtest Oct-Nov 2025 {cb[0]:.3f} -> "
            + ("live hot on coverage at MDT+" if hot else "not hot on coverage by the fixed reading"))
    out.close()


if __name__ == "__main__":
    main()
