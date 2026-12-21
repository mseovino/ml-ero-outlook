"""Section 197e (audit): FLOOD reports filed as river floods because of loose words. Refile them (still with the 1 in rain check) and measure
the change in PP v5.3 on the backtest. Nothing is saved to the truth files.
    python -m scripts.s197e_river_words"""
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ero import config as C, grid, stage4
from scripts import s124_pp as PP
from scripts.s124_lsr import NONRAIN, RIVER, S2

# strict: the text must describe a river stage / gauge / crest, not only "minor flooding" or a river's name in a location
STRICT = re.compile(r"\bgauge\b|\bgage\b|flood stage|\bcrest|\bstage of\b|backwater|lake level|reservoir|mainstem|"
                    r"\briver (?:is |was |has |had |remains |remained |still )?(?:out of|above|over|at|near|flood|rose|rising|overflow|reached)|"
                    r"(?:minor|moderate|major) flood(?:ing)? (?:stage|on|of|along|at) (?:the )?[\w' ]{0,30}\briver\b", re.I)


def main():
    r = pd.read_parquet(C.PROCESSED / "iem_lsr_reports.parquet")
    q = r[(r.cause == "river") & (r.eroday >= 20250701) & (r.eroday <= 20260930)].copy()
    t = q.remark.fillna("").astype(str)
    q = q[~t.str.contains(STRICT) & ~t.str.contains(NONRAIN)]
    print("river class", len(t), "-> loosely worded", len(q))
    g = np.load(stage4.GEO_PATH)
    lon = g["lon"].ravel()
    tree = cKDTree(grid.to_xyz(g["lat"].ravel(), np.where(lon > 180, lon - 360, lon)))
    mm = pd.Series(np.nan, q.index)
    for d, x in q.groupby("eroday"):
        p = C.PROCESSED / "stage4" / f"st4_{d}.npz"
        if p.exists():
            with np.load(p) as z:
                a = z["q24"].ravel()
            mm[x.index] = [np.nanmax(a[j]) if len(j) else np.nan for j in tree.query_ball_point(grid.to_xyz(x.lat.values.astype(float), x.lon.values.astype(float)), 25 / 6371.)]
    q = q[mm >= 25.4]
    print("with 1 in+ of rain within 25 km:", len(q), "on", q.eroday.nunique(), "days; severity words", int(q.remark.str.contains(S2).sum()))
    for a in q.sample(8, random_state=4).itertuples():
        print("   ", a.state, "|", str(a.remark)[:150].replace("\n", " "))
    days = sorted(int(d) for d in q.eroday.unique())
    base = PP.pp_backtest(days)
    f0 = PP.reports
    z0 = np.zeros(PP.L.shape, bool)

    def more():
        o = f0()
        for d, x in q.groupby("eroday"):
            a, b = o.get(int(d), (z0, z0))
            s = x[x.remark.str.contains(S2)]
            o[int(d)] = (a | grid.points_within(x.lat.values.astype(float), x.lon.values.astype(float)),
                         b | (grid.points_within(s.lat.values.astype(float), s.lon.values.astype(float)) if len(s) else z0))
        return o
    PP.reports = more
    new = PP.pp_backtest(days)
    PP.reports = f0
    for k, n in ((1, "MRGL+"), (2, "SLGT+"), (3, "MDT+")):
        a, b = (sum(int(((x[d] >= k) & (x[d] <= 4)).sum()) for d in x) for x in (base, new))
        print(f"{n} cells on those {len(base)} days: {a} -> {b} ({b / max(a, 1) - 1:+.1%})")


if __name__ == "__main__":
    main()
