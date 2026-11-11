"""VALIDATION.md section 111 (descriptive): numbers for the training-target choice (DESIGN_TARGET.md).
    python -m scripts.s111_target   -> output/s111_target.txt
"""
import os

if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"
os.environ.setdefault("V2A_TAG", "2run")

import datetime as dt

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ero import config as C, grid

THR = np.array([0.05, 0.15, 0.40, 0.70])
OUT = []


def log(s=""):
    OUT.append(s)
    print(s, flush=True)


def fair_bss(p, y, day):
    cat = np.searchsorted(THR, p, side="right")
    best = pd.Series(y).groupby(cat).transform("mean").to_numpy()
    ref = pd.Series(y).groupby(day).transform("mean").to_numpy()
    return 1 - ((best - y) ** 2).sum() / ((ref - y) ** 2).sum()


def plain_bss(p, y, day):
    ref = pd.Series(y).groupby(day).transform("mean").to_numpy()
    return 1 - ((p - y) ** 2).sum() / ((ref - y) ** 2).sum()


def main():
    from scripts.early_detect import CACHE
    from scripts.fit_v12r import group_of
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    z = np.load(CACHE)
    p_all = np.load(C.PROCESSED / "early_detect_preds_s71_D2b.npz")["p_v20"].astype(float)
    L = np.load(C.PROCESSED / "ufvs_layers79.npz")
    ldates = L["dates"].tolist()
    Z = L["Z"].astype(bool)  # layers: 0 ST4 > FFG, 1 ST4 > ARI, 2 LSR flash, 3 LSR regular, 4 USGS
    li = {d: i for i, d in enumerate(ldates)}
    fr = frame()
    k = fr.k.values
    keep = np.isfinite(p_all[k]) & np.isin(fr.valid.values, ldates) & (fr.day.values <= 3)
    fr, k = fr[keep].reset_index(drop=True), k[keep]
    imp, _, _ = impact_labels(fr)
    ti = np.array([li[v] for v in fr.valid.values])
    iy, ix = fr.iy.values, fr.ix.values
    lay = Z[ti, :, iy, ix]
    d = pd.DataFrame({"valid": fr.valid.values, "day": fr.day.values, "iy": iy, "ix": ix, "p": p_all[k],
                      "off": z["label"][k].astype(float)})
    d["A"] = (lay[:, 0] | lay[:, 2] | lay[:, 3] | lay[:, 4]).astype(float)
    d["B"] = imp.astype(float)
    d["C"] = np.maximum(d.B, 0.5 * d.A)
    rec = lay.any(1)
    log(f"Section 111, {dt.datetime.now():%Y-%m-%d %H:%M}: rows {len(d):,} (Days 1-3, live chain finite, layer days {len(ldates)}), "
        f"valid days {d.valid.nunique()}; layer union vs official label agree on {np.mean(rec == (d.off.values > 0)):.4f} of rows")
    log("Truths: official (UFVS); A = UFVS without recurrence-only hits (Stage IV > FFG, LSR flash / regular, USGS); "
        "B = impact (FFW or report); C = B, else 0.5 for an A hit")
    lon = grid.LON2D[iy, ix]
    reg = group_of(grid.LATS[iy], grid.LONS[ix]).astype(object)
    d["region"] = np.where((reg == "WEST") & (lon < -117), "Pacific", np.where(reg == "WEST", "WEST other", reg))
    mon = d.valid // 100 % 100
    d["season"] = np.where(mon.isin([10, 11, 12, 1, 2, 3, 4, 5]), "cool", "warm")
    d["month"] = d.valid // 100
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(dd)): c for v, dd, c in zip(wz["valid"], wz["day"], wz["cat"])}
    wc = np.full(len(d), -1)
    for (v, dd), g in d.groupby(["valid", "day"]).indices.items():
        c = W.get((int(v), int(dd)))
        if c is not None:
            wc[g] = c[iy[g], ix[g]]
    d["wpc"] = wc
    known = d.wpc >= 0
    log(f"WPC category known on {known.mean():.1%} of rows")

    # (2) recalibration proxy: isotonic per day x region x season, leave-one-month-out
    targets = {"official": "off", "A": "A", "B": "B", "C": "C"}
    q = {}
    for tn, col in targets.items():
        out = np.full(len(d), np.nan)
        for _, g in d.groupby(["day", "region", "season"]).indices.items():
            sub = d.iloc[g]
            for mo in sub.month.unique():
                tr, te = g[(sub.month != mo).to_numpy()], g[(sub.month == mo).to_numpy()]
                if len(tr) < 200:
                    out[te] = d.p.values[te]
                    continue
                iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(d.p.values[tr], d[col].values[tr])
                out[te] = iso.predict(d.p.values[te])
        q[tn] = out
    prods = {"live": d.p.values, **{f"cal->{t}": v for t, v in q.items()}}

    # (1) glaring disagreements
    log("\n### (1) Glaring disagreements: first guess >= 40% where WPC had no category (WPC known)")
    for nm, pp in prods.items():
        g = known.values & (pp >= 0.40) & (d.wpc.values == 0)
        n40 = int((known.values & (pp >= 0.40)).sum())
        mir = known.values & (d.wpc.values >= 2) & (pp < 0.05)
        log(f"  {nm:12s}: {int(g.sum()):6,} cells on {d.valid[g].nunique():3d} days ({g.sum() / max(n40, 1):.1%} of its 40%+ cells); "
            f"verified official {d.off[g].mean():.2f} A {d.A[g].mean():.2f} impact {d.B[g].mean():.2f} | mirror (WPC SLGT+, ours < 5%): "
            f"{int(mir.sum()):,} cells, impact {d.B[mir].mean():.2f}")
    g = known.values & (d.p.values >= 0.40) & (d.wpc.values == 0)
    t = d[g].groupby(["region", "day"]).agg(cells=("p", "size"), days=("valid", "nunique"), off=("off", "mean"),
                                             A=("A", "mean"), impact=("B", "mean"))
    log("  live, by region and day:\n" + t.round(2).to_string())

    # (2) target x truth table
    log("\n### (2) Recalibration proxy: each product scored on each truth (plain BSS / fair BSS; reference = lead-day base rate)")
    day = d.day.values
    hdr = "  product      | " + " | ".join(f"{tn:^17s}" for tn in targets)
    log(hdr)
    for nm, pp in prods.items():
        cells = []
        for tn, col in targets.items():
            y = d[col].values
            cells.append(f"{plain_bss(pp, y, day):+.4f} / {fair_bss(pp, y, day):+.4f}")
        log(f"  {nm:12s} | " + " | ".join(cells))
    case = (d.region == "Pacific").values & (d.season == "cool").values & (day == 3) & (d.p.values >= 0.55) & (d.p.values < 0.70)
    log(f"\n  11/11-type cells (Pacific, cool, Day 3, live 55-69%): n {int(case.sum()):,} on {d.valid[case].nunique()} days; "
        f"verified official {d.off[case].mean():.2f} A {d.A[case].mean():.2f} impact {d.B[case].mean():.2f}")
    log("  mean value under each product: " + ", ".join(f"{nm} {pp[case].mean():.2f}" for nm, pp in prods.items()))

    # (3) early detection of impact events
    log("\n### (3) Impact events (valid day x region group with >= 3 impact cells): caught at >= 15% in an impact cell")
    ev = d[d.B > 0].groupby(["valid", "region"]).size()
    ev = ev[ev >= 3]
    log(f"  events: {len(ev)}")
    for dd in (3, 2, 1):
        m = ((d.day == dd) & (d.B > 0)).to_numpy()
        key = pd.MultiIndex.from_arrays([d.valid.values[m], d.region.values[m]])
        inev = key.isin(ev.index)
        key = key[inev]
        row = []
        for nm, pp in prods.items():
            row.append(f"{nm} {pd.Series(pp[m][inev], index=key).groupby(level=[0, 1]).max().ge(0.15).mean():.0%}")
        w = pd.Series(d.wpc.values[m][inev], index=key)
        w = w[w >= 0]
        wp = w.groupby(level=[0, 1]).max().ge(2).mean() if len(w) else np.nan
        log(f"  Day {dd}: events {key.unique().size}; " + ", ".join(row) + f"; WPC SLGT+ {wp:.0%} (events with WPC known {w.index.unique().size})")
    (C.OUTPUT / "s111_target.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
