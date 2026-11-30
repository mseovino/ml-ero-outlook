"""Section 124.7 report: IEM flood reports vs FFW, tags and PP-IS v2 (VALIDATION.md 124.7). Descriptive.
    python -m scripts.s124_lsr_report   -> output/s124_lsr.txt
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.s124_lsr import CELLS, REPS
from scripts.s124_pp import L, pp_v2, tags

OUTF = C.OUTPUT / "s124_lsr.txt"
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    df = pd.read_parquet(REPS)
    z = np.load(CELLS)
    cd = {int(v): i for i, v in enumerate(z["dates"])}
    log("Section 124.7 IEM flood reports (descriptive)")
    log(f"reports after de-duplication: {len(df)}; ERO days {df.eroday.min()}..{df.eroday.max()}")
    log("by type: " + ", ".join(f"{k} {v}" for k, v in df.typetext.value_counts().items()))
    log("by cause: " + ", ".join(f"{k} {v}" for k, v in df.cause.value_counts().items()))
    imp = df[df.cause.isin(["flash_rain", "flood_rain"])]
    log(f"rain-driven impact reports: {len(imp)}; S2 {int((imp.sev == 2).sum())}, S1 {int((imp.sev == 1).sum())}, S0 {int((imp.sev == 0).sum())}")
    log(f"timing flags (impact reports): entered > 72 h after the event {imp.late.mean():.1%}; time estimated {imp.estimated.mean():.1%}; "
        f"lag median {imp.lag_h.median():.1f} h, 95th pct {imp.lag_h.quantile(.95):.0f} h; negative lag (issued before valid) {(imp.lag_h < -1).mean():.1%}")
    yr = imp.eroday // 10000
    log("rain-driven impact reports by year: " + ", ".join(f"{y} {n}" for y, n in yr.value_counts().sort_index().items()))
    log("FLOOD-type split: " + ", ".join(f"{k} {v}" for k, v in df[df.typetext == "FLOOD"].cause.value_counts().items()))
    rng = np.random.default_rng(1247)
    log("spot check, 8 random FLOOD reports per class (remark start, for the reader to judge the classifier):")
    for c in ("river", "flood_rain", "flood_lowrain"):
        g = df[(df.typetext == "FLOOD") & (df.cause == c)]
        for _, r in g.iloc[rng.choice(len(g), size=min(8, len(g)), replace=False)].iterrows():
            log(f"  [{c}] {r.eroday} {r.wfo} st4 {r.st4_mm if pd.notna(r.st4_mm) else -1:.0f} mm | {r.remark[:110]}")
    log("spot check, 6 random S2 flash reports:")
    g = imp[imp.sev == 2]
    for _, r in g.iloc[rng.choice(len(g), size=6, replace=False)].iterrows():
        log(f"  {r.eroday} {r.wfo} | {r.remark[:110]}")

    # FFW cells with a rain-driven report within 40 km, by region and year (backtest + all FFW years)
    F = np.load(C.PROCESSED / "ffw_truth.npz")
    REG = S.regions()
    acc = {}
    for v, o in zip(F["dates"], F["obs"]):
        v = int(v)
        if v not in cd:
            continue
        o = o.astype(bool) & L
        rep = z["rain_driven"][cd[v]].astype(bool)
        for r in np.unique(REG[o]):
            k = (r, v // 10000)
            a = acc.setdefault(k, [0, 0])
            m = o & (REG == r)
            a[0] += int((m & rep).sum())
            a[1] += int(m.sum())
    log("share of FFW cells with a rain-driven IEM report within 40 km, by region (2021-09..2026-10) and by year:")
    for r in sorted({k[0] for k in acc}):
        tot = [sum(acc[(r, y)][j] for y in range(2021, 2027) if (r, y) in acc) for j in (0, 1)]
        log(f"  {r:12s}: {tot[0] / max(tot[1], 1):.2f} of {tot[1]}; " + " ".join(
            f"{y} {acc[(r, y)][0] / max(acc[(r, y)][1], 1):.2f}" for y in range(2021, 2027) if (r, y) in acc))

    # PP-IS v2 MDT zones on the backtest: evidence inside each zone
    dates, T, _ = S.load_truth()
    TG = tags()
    zs = []
    for i, v in enumerate(dates):
        if v not in TG or v not in cd:
            continue
        con, cat = TG[v]
        I = T["I"][i].astype(bool) & L
        p, c = pp_v2(I, con, cat)
        lab, n = ndi.label(c >= 3, structure=np.ones((3, 3)))
        rep, s2 = z["rain_driven"][cd[v]].astype(bool), z["s2"][cd[v]].astype(bool)
        for k in range(1, n + 1):
            m = lab == k
            west = grid.LON2D[m].mean() < -104
            zs.append(dict(v=v, cells=int(m.sum()), west=west, imp=int((I & m).sum()), rep=int((rep & m).sum()),
                           s2=int((s2 & m).sum()), tag=int(((con | cat) & L & m).sum()), cat=int((cat & L & m).sum()),
                           high=bool((c[m] == 4).any())))
    Z = pd.DataFrame(zs)
    log(f"PP-IS v2 MDT+ zones on the backtest: {len(Z)} on {Z.v.nunique()} days")
    for nm, g in (("all", Z), ("west of 104W", Z[Z.west]), ("east", Z[~Z.west]), ("with HIGH", Z[Z.high])):
        log(f"  {nm:12s} n {len(g):4d}: any rain-driven report {np.mean(g.rep > 0):.0%}; any S2 report {np.mean(g.s2 > 0):.0%}; "
            f"any damage tag {np.mean(g.tag > 0):.0%}; reports + tags both 0: {np.mean((g.rep == 0) & (g.tag == 0)):.0%}; "
            f"median share of zone cells with a report {np.median(g.rep / g.cells):.2f}")

    # cases
    for v, nm, box in ((20250704, "TX Hill Country", (-101, -97.5, 29, 31.5)), (20250731, "NM / far W TX", (-110, -103, 31, 37.5)),
                       (20260813, "West (NV/AZ/UT)", (-118, -109, 33, 40)), (20260618, "LA / MS", (-94, -88, 29, 33))):
        g = df[(df.eroday == v) & df.lon.between(box[0], box[1]) & df.lat.between(box[2], box[3])]
        log(f"case {v} {nm}: reports by cause {g.cause.value_counts().to_dict()}; rain-driven S2 {int(((g.sev == 2) & g.cause.isin(['flash_rain', 'flood_rain'])).sum())}, "
            f"S1 {int(((g.sev == 1) & g.cause.isin(['flash_rain', 'flood_rain'])).sum())}; late entries {int(g.late.sum())}, estimated {int(g.estimated.sum())}")
    OUTF.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
