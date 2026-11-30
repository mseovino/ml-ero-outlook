"""Section 120 look (no rule change): what REFS (data/processed/refs, 00Z cycles from 2026-08-13) says about the impact-scale
shadow's MDT groups, above all the ones the D20 small-area rule removes, and how REFS ranks impacts cell by cell next to
the shadow. Days 1-2 only (00Z REFS f12-36 = Day 1, f36-60 = Day 2, same init date as the ML run).
Backtest = 115 C grids valid 2026-08-13..2026-10-04 (REFS exists from 08-13); out of sample = the published map files
(hindcast / corrected shadows) valid 10/14..11/24 with the 115k.1 truth.
    python -m scripts.s120_refs_look SITE_DIR   -> output/s120_refs_look.txt, data/processed/s120_groups.parquet
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ero import config as C, grid

L = grid.land_mask()
OUTF = C.OUTPUT / "s120_refs_look.txt"
GOUT = C.PROCESSED / "s120_groups.parquet"
REFS = C.PROCESSED / "refs"
WIN = {1: (12, 36), 2: (36, 60)}
ARI = (2, 5, 10, 100)
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def refs_feats(init, day):
    """{name: 2-D cell-max field} from the 00Z REFS of the init date for lead day 1 or 2, or None."""
    f = REFS / f"refs_{init:%Y%m%d}00.npz"
    if not f.exists() or day not in WIN:
        return None
    a, b = WIN[day]
    out = {}
    with np.load(f, allow_pickle=True) as z:
        keys = set(z.files)
        for k in ARI:
            key = f"ffri|tp|{a}-{b}|{k * 1000}|max"
            if key in keys:
                out[f"r24_{k}"] = z[key].astype(np.float32)
            w6 = [z[f"ffri|tp|{s}-{s + 6}|{k * 1000}|max"] for s in range(a, b - 5, 3) if f"ffri|tp|{s}-{s + 6}|{k * 1000}|max" in keys]
            if w6:
                out[f"r6_{k}"] = np.nanmax(np.stack(w6), axis=0).astype(np.float32)
        for h in (1, 3, 6):
            w = [z[k_] for k_ in keys if k_.startswith("ffri|ppffg|") and k_.endswith(f"|{h * 1000}|max")
                 and a <= int(k_.split("|")[2].split("-")[0]) and int(k_.split("|")[2].split("-")[1]) <= b]
            if w:
                out[f"ffg{h}"] = np.nanmax(np.stack(w), axis=0).astype(np.float32)
    if not out:
        return None
    for k in out:  # probabilities in percent in the GRIB -> fraction
        if np.nanmax(out[k]) > 1.5:
            out[k] = out[k] / 100.0
    return out


FEATS = [f"r24_{k}" for k in ARI] + [f"r6_{k}" for k in ARI] + ["ffg1", "ffg3", "ffg6"]


def group_rows(c, rf, truth, meta):
    from scripts.impact_overlay import _small
    from scripts.s115l_groups import groups
    c1 = _small(c, 0.15, 0.40, 0.149, 15, 60.0)
    q = np.where(np.isfinite(c1), c1, 0.0)
    lab, m, n = groups(c1, 0.40)
    rows = []
    for k in range(1, n + 1):
        g = (lab == k) & m
        if not g.any():
            continue
        ns, pk = int(g.sum()), float(q[g].max())
        r = dict(meta, n=ns, peak=pk, removed=ns < 20 and pk < 0.70, lat=float(grid.LAT2D[g].mean()), lon=float(grid.LON2D[g].mean()),
                 imp_freq=float(truth[g].mean()), imp_any=bool(truth[g].any()))
        for f in FEATS:
            r[f] = float(np.nanmax(rf[f][g])) if f in rf else np.nan
        rows.append(r)
    return rows


def auc(s, y):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    return roc_auc_score(y[ok], s[ok]) if ok.any() and 0 < y[ok].sum() < ok.sum() else np.nan


def main():
    from scripts import s114_scorecard as S
    from scripts.s115_overlay import rows as srows, to_grids
    from scripts.s115l_truth import truth as truth_oos
    site = Path(sys.argv[1])
    dates, T, _ = S.load_truth()
    ML = S.ml_grids()
    REG = S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids(R, zc["p"], ML)
    di = {v: i for i, v in enumerate(dates)}
    log(f"Section 120 REFS look, {dt.datetime.now():%Y-%m-%d %H:%M}; REFS 00Z cycles: {len(list(REFS.glob('refs_*00.npz')))}")
    G, cellrows = [], []
    from scripts.impact_overlay import rules
    model = json.loads((C.MODELS / "impact_overlay.json").read_text())

    def add(c, final, raw, y, v, d, smp):
        init = dt.date(v // 10000, v // 100 % 100, v % 100) - dt.timedelta(days=d - 1)
        rf = refs_feats(init, d)
        if rf is None:
            return
        G.extend(group_rows(c, rf, y, dict(sample=smp, valid=v, day=d)))
        land = L & np.isfinite(final)
        cellrows.append(pd.DataFrame({"sample": smp, "valid": v, "day": d, "y": y[land].astype(np.int8), "shadow": final[land],
                                      **{f: rf[f][land] for f in FEATS if f in rf}}))
    for (v, d), a in GC.items():
        if d > 2 or v not in di or v < 20260813:
            continue
        fin = rules(a, model, ML[(v, d)], None)
        add(a, fin, ML[(v, d)], T["I"][di[v]], int(v), d, "backtest")
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
    for s in sorted(r["init"] for r in json.loads((site / "inits.json").read_text())["runs"]):
        rec = json.loads((site / f"{s}.json").read_text())
        for d_, dd in rec["days"].items():
            d = int(d_)
            f = dd["fields"]
            if d > 2 or "fg_imp_pre" not in f or "fg_imp" not in f:
                continue
            v = dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=d - 1)
            if v > dt.date(2026, 11, 24):
                continue
            y, tag = truth_oos(v)
            if y is None or not tag.startswith("final"):
                continue
            add(prob(f["fg_imp_pre"]), prob(f["fg_imp"]), None, y, int(f"{v:%Y%m%d}"), d, "oos")
    df = pd.DataFrame(G)
    df.to_parquet(GOUT)
    cr = pd.concat(cellrows, ignore_index=True)
    for smp in ("backtest", "oos"):
        c = cr[cr["sample"] == smp]
        log(f"\n## {smp}: {c.groupby(['valid', 'day']).ngroups} grids, {len(c)} land cells, impact rate {c.y.mean():.3f}")
        y = c.y.to_numpy()
        log("  cell AUC vs impact I: shadow " + f"{auc(c.shadow.to_numpy(), y):.3f}; " +
            ", ".join(f"{f} {auc(c[f].to_numpy(), y):.3f}" for f in FEATS if f in c))
        for lo, hi, nm in ((0.15, 0.40, "shadow SLGT"), (0.40, 1.01, "shadow MDT+"), (0.05, 0.15, "shadow MRGL")):
            s = c[(c.shadow >= lo) & (c.shadow < hi)]
            if len(s) < 50:
                continue
            log(f"  within {nm} ({len(s)} cells, impact {s.y.mean():.3f}): AUC " +
                ", ".join(f"{f} {auc(s[f].to_numpy(), s.y.to_numpy()):.3f}" for f in ("r24_10", "r24_100", "r6_10", "ffg3") if f in s))
            for f in ("r24_10", "r6_10"):
                t = s.groupby(pd.cut(s[f], [-.01, .05, .15, .30, .50, 1.01]), observed=True).y.agg(["mean", "size"])
                log(f"    {f} bins: " + "; ".join(f"{i}: {r['mean']:.3f} (n {int(r['size'])})" for i, r in t.iterrows()))
        x = df[(df["sample"] == smp)]
        for nm, sel in (("D20-removed", x.removed), ("kept", ~x.removed)):
            g = x[sel]
            log(f"  MDT groups {nm}: {len(g)}, impact freq {g.imp_freq.mean():.2f}")
            for f in ("r24_10", "r24_100", "r6_10", "ffg3"):
                t = g.groupby(pd.cut(g[f], [-.01, .10, .25, .50, 1.01]), observed=True).imp_freq.agg(["mean", "size"])
                log(f"    {f}: " + "; ".join(f"{i}: {r['mean']:.2f} (n {int(r['size'])})" for i, r in t.iterrows()))
    fl = df[(df.valid >= 20261118) & (df.valid <= 20261120) & (df.lon > -83) & (df.lat < 31)]
    log("\nFlorida 11/18-11/20 MDT groups: " + (fl[["valid", "day", "n", "peak", "removed", "imp_freq", "r24_10", "r24_100", "r6_10", "ffg3"]].round(2).to_string() if len(fl) else "none"))
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
