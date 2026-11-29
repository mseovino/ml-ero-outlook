"""Section 116: high-end events. Are we missing them, beating WPC, and earlier? (look-only scorecard)

Events = valid day x region (the 114 regions) with >= 3 impact cells (truth I), split into classes, none defined from
any outlook:
  all   every event (as 114 P3);
  H1    widespread: impact cells >= the 90th percentile of backtest event sizes;
  H2    damage-tagged: >= 1 cell with a CONSIDERABLE / CATASTROPHIC FFW (NWS damage tag);
  H3    extreme rain: >= 1 cell with Stage IV 24-h cell max >= Atlas 14 100-yr (cell mean).
Products: impact-scale shadow v3.3, the first guess (coverage scale, reference), WPC 08Z. Per event and lead day:
  SLGT detection = >= 25% of the event's impact cells inside SLGT+; MDT detection = any impact cell inside MDT+.
Lead = earliest lead (5..1) with detection; 0 = never. Samples: backtest (valid 2025-07-02..2026-10-04, shadow =
115 leave-one-month-out C grids + v3.3 rules) and out of sample (valid 10/14..11/24, the published hindcast grids).
    python -m scripts.s116_highend SITE_DIR   -> output/s116_highend.txt, data/processed/s116_events.parquet
"""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ero import config as C, grid
from scripts import s114_scorecard as S

L = grid.land_mask()
OUT = C.OUTPUT / "s116_highend.txt"
EV = C.PROCESSED / "s116_events.parquet"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def cat(a):
    c = S.cat_of(np.nan_to_num(a, nan=0.0))
    c[~np.isfinite(a)] = 0
    return c


_IDX = None


def st4_cellmax(v):
    """Stage IV 24-h max per 0.5-deg cell (mm) for valid date v (int), or None."""
    global _IDX
    from scripts.build_dryness import _cell_index
    p = C.PROCESSED / "stage4" / f"st4_{v}.npz"
    if not p.exists():
        return None
    if _IDX is None:
        _IDX = _cell_index()
    q = np.load(p)["q24"].astype(np.float32).ravel()
    ok = (_IDX >= 0) & np.isfinite(q) & (q < 2000)
    out = np.full(grid.NY * grid.NX, -1.0, np.float32)
    np.maximum.at(out, _IDX[ok], q[ok])
    return out.reshape(grid.NY, grid.NX)


def sig_truth():
    out = {}
    for f in ("ffw_truth.npz", "ffw_truth_ext.npz"):
        z = np.load(C.PROCESSED / f)
        for v, s in zip(z["dates"], z["sig"]):
            out[int(v)] = s.astype(bool)
    return out


def events(Y_of, dates, products, REG, sample, A14, SIG, h1_cut=None):
    regs = [r for r in np.unique(REG) if r]
    rows = []
    for v in dates:
        y = Y_of(v)
        if y is None:
            continue
        y = y & L
        mx = st4_cellmax(v)
        ext = (mx >= A14) & np.isfinite(A14) & L if mx is not None else np.zeros_like(L)
        sg = SIG.get(v, np.zeros_like(L)) & L
        cats = {name: {d: (cat(P[(v, d)]) if P[(v, d)].dtype.kind == "f" else P[(v, d)]) for d in range(1, 6) if (v, d) in P}
                for name, P in products.items()}
        for r in regs:
            ev = y & (REG == r)
            n = int(ev.sum())
            if n < 3:
                continue
            row = dict(sample=sample, valid=v, region=r, n=n, sig=int((sg & (REG == r)).sum()),
                       ext=int((ext & (REG == r)).sum()), mon=v // 100 % 100)
            for name, cs in cats.items():
                for d in range(1, 6):
                    c = cs.get(d)
                    if c is None:
                        row[f"{name}_s{d}"] = row[f"{name}_m{d}"] = np.nan
                        continue
                    row[f"{name}_s{d}"] = float((c[ev] >= 2).mean())
                    row[f"{name}_m{d}"] = float((c[ev] >= 3).any())
            rows.append(row)
    return rows


def lead(df, name, kind):
    """Earliest lead with detection (5..1), 0 = never; kind 's' (SLGT >= 25% coverage) or 'm' (MDT+ touches)."""
    out = np.zeros(len(df), int)
    for d in (1, 2, 3, 4, 5):
        col = df[f"{name}_{kind}{d}"].to_numpy(float)
        det = (col >= 0.25) if kind == "s" else (col >= 1)
        out = np.where(det, d, out)  # later loops overwrite with larger d (earlier lead)
    return out


def summary(df, label):
    log(f"\n--- {label}: {len(df)} events ---")
    if not len(df):
        return
    names = [c[:-3] for c in df.columns if c.endswith("_s1")]
    for kind, kl in (("s", "SLGT+ covering >= 25% of impact cells"), ("m", "MDT+ over any impact cell")):
        log(f"  {kl}:")
        for nm in names:
            det = {d: float(np.nanmean((df[f"{nm}_{kind}{d}"] >= (0.25 if kind == "s" else 1)).astype(float))) for d in (1, 2, 3, 4, 5)}
            ld = lead(df, nm, kind)
            log(f"    {nm:12s} detected Day1 {det[1]:.0%}  Day2 {det[2]:.0%}  Day3 {det[3]:.0%}  Day4 {det[4]:.0%}  Day5 {det[5]:.0%}"
                f" | mean lead {ld.mean():.2f} d, never {np.mean(ld == 0):.0%}")
        a, b = lead(df, "shadow", kind), lead(df, "WPC", kind)
        log(f"    shadow vs WPC: earlier {np.mean(a > b):.0%}, same {np.mean(a == b):.0%}, later {np.mean(a < b):.0%}; "
            f"shadow-only misses (WPC caught) {int(((a == 0) & (b > 0)).sum())}, WPC-only misses {int(((b == 0) & (a > 0)).sum())}, "
            f"both miss {int(((a == 0) & (b == 0)).sum())}")


def main():
    site = Path(sys.argv[1])
    from scripts.s115_overlay import rows as srows, to_grids
    from scripts.s115g_rules import aifs_grids
    from scripts.s115i_sev import sev_grids
    from scripts.s115l_rules import chain
    from scripts.s115l_truth import truth as truth_oos
    A14 = np.load(C.PROCESSED / "atlas14_100yr.npz")["ari100_24h"]
    SIG = sig_truth()
    REG = S.regions()
    dates, T, _ = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids(R, zc["p"], ML)
    AI, SV = aifs_grids(list(GC)), sev_grids()
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    G = {k: chain(a, ML[k], AI.get(k), SV.get(k), k[1], model, "K2", False) for k, a in GC.items()}
    di = {v: i for i, v in enumerate(dates)}
    bt = events(lambda v: T["I"][di[v]], dates, {"shadow": G, "first_guess": ML, "WPC": W}, REG, "backtest", A14, SIG)
    # out of sample: published grids
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
    P = {"shadow": {}, "first_guess": {}, "WPC": {}}
    for s in sorted(r["init"] for r in json.loads((site / "inits.json").read_text())["runs"]):
        rec = json.loads((site / f"{s}.json").read_text())
        for d, dd in rec["days"].items():
            d = int(d)
            v = int(f"{dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=d - 1):%Y%m%d}")
            if "fg_imp" in dd["fields"]:
                P["shadow"][(v, d)] = prob(dd["fields"]["fg_imp"])
            if isinstance(dd.get("fg"), dict):
                P["first_guess"][(v, d)] = prob(dd["fg"])
            w = dd.get("wpc", {}).get("08Z")
            if w:
                P["WPC"][(v, d)] = dec(w["grid"]).astype(np.uint8)
    od = [int(f"{dt.date(2026, 10, 14) + dt.timedelta(days=k):%Y%m%d}") for k in range(42)]

    def yo(v):
        y, tag = truth_oos(dt.date(v // 10000, v // 100 % 100, v % 100))
        return y if (y is not None and tag.startswith("final")) else None
    oo = events(yo, od, P, REG, "oos", A14, SIG)
    df = pd.DataFrame(bt + oo)
    cut = int(np.percentile(df[df["sample"] == "backtest"].n, 90))
    df["H1"], df["H2"], df["H3"] = df.n >= cut, df.sig >= 1, df.ext >= 1
    df.to_parquet(EV)
    log(f"Section 116 high-end scorecard, {dt.datetime.now():%Y-%m-%d %H:%M}; H1 cut = {cut} impact cells (backtest 90th pct)")
    for smp in ("backtest", "oos"):
        x = df[df["sample"] == smp]
        log(f"\n=========== {smp} ({len(x)} events; H1 {int(x.H1.sum())}, H2 {int(x.H2.sum())}, H3 {int(x.H3.sum())}, "
            f"H2 & H3 {int((x.H2 & x.H3).sum())}) ===========")
        summary(x, "all events")
        for h, lab in (("H1", "H1 widespread"), ("H2", "H2 damage-tagged FFW"), ("H3", "H3 >= 100-yr rain")):
            summary(x[x[h]], lab)
        summary(x[x.H2 & x.H3], "H2 & H3 (damage-tagged and >= 100-yr)")
        summary(x[(x.H1 | x.H2 | x.H3) & x.mon.isin([10, 11, 12, 1, 2, 3, 4, 5])], "any high-end, cool season")
        summary(x[(x.H1 | x.H2 | x.H3) & x.mon.isin([6, 7, 8, 9])], "any high-end, warm season")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
