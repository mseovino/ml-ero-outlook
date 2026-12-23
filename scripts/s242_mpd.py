"""Section 242: which reasons in WPC's mesoscale discussions (MPDs) go with floods our outlook missed? Ideas for inputs only; the texts are never a model input.
    V2A_TAG=2run python -m scripts.s242_mpd pull     data/raw/mpd/<year>_<number>.txt from WPC's public archive pages (git-ignored)
    ... join      each MPD with our Day 1 map in its area and what happened
    ... count     stated reasons by outcome -> output/s242_count.txt"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import html
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from ero import config as C

RAW = C.RAW / "mpd"
RAW.mkdir(parents=True, exist_ok=True)
URL = "https://www.wpc.ncep.noaa.gov/metwatch/metwatch_mpd_multi.php"


def _one(k):
    y, n = k
    p = RAW / f"{y}_{n:04d}.txt"
    if p.exists():
        return 0
    for a in range(3):
        try:
            r = requests.get(URL, params={"md": f"{n:04d}", "yr": y}, headers={"User-Agent": "ero-briefing-client"}, timeout=30)
            m = re.search(r"<pre[^>]*>(.*?)</pre>", r.text, re.S | re.I)
            x = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))) if m else ""
            if r.status_code == 200 and "Mesoscale Precipitation Discussion" in x:
                p.write_text(x, encoding="utf-8")
                time.sleep(.2)
                return 1
            if r.status_code == 200:
                return 0
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * a)
    return 0


def pull():
    K = [(2025, n) for n in range(520, 1360)] + [(2026, n) for n in range(1, 1440)]
    with ThreadPoolExecutor(3) as ex:
        n = sum(ex.map(_one, K))
    print(n, "new;", len(list(RAW.glob("*.txt"))), "MPDs on disk")


def when(x):
    """(start, end) of an MPD in UTC; the issue line gives month and year."""
    import datetime as dt
    m = re.search(r"Valid (\d{2})(\d{4})Z - (\d{2})(\d{4})Z", x)
    y = re.search(r"\d{3,4} [AP]M \w{3} \w{3} (\w{3}) (\d{1,2}) (\d{4})", x)
    t = dt.datetime.strptime(f"{y[1]} {y[2]} {y[3]}", "%b %d %Y")
    near = lambda d, h: min((dt.datetime(a.year, a.month, a.day, int(h[:2]), int(h[2:])) for a in (t + dt.timedelta(days=k) for k in range(-2, 4)) if a.day == int(d)), key=lambda q: abs(q - t), default=None)
    return near(m[1], m[2]), near(m[3], m[4])


def area(x):
    from shapely.geometry import Polygon
    from shapely.validation import make_valid
    q = re.findall(r"\b(\d{4})(\d{4})\b", x[x.index("LAT...LON"):])
    pt = [(-(int(b) / 100 + (100 if int(b) < 5500 else 0)), int(a) / 100) for a, b in q]
    return make_valid(Polygon(pt)) if len(pt) > 2 else None


def join():
    """One row per MPD: our Day 1 map in its area and what happened from its start to 3 h after its end -> data/processed/s242/mpd.parquet"""
    import datetime as dt
    import numpy as np
    import pandas as pd
    from shapely import STRtree, box, points
    from shapely.geometry import shape
    from shapely.validation import make_valid
    from ero import grid
    from scripts.build_ffw_truth import records
    from scripts.s124_lsr import REPS
    L = grid.land_mask()
    cells = STRtree([box(lo - .25, la - .25, lo + .25, la + .25) for la, lo in zip(grid.LAT2D.ravel(), grid.LON2D.ravel())])
    cen = STRtree(points(grid.LON2D.ravel(), grid.LAT2D.ravel()))
    only = type("F", (), {"glob": lambda self, _: [C.RAW / "ffw_iem" / f"ffw_{k}.zip" for k in (2025, 2026)]})()
    W = [(dt.datetime.strptime(r["POLY_BEG"], "%Y%m%d%H%M"), str(r.get("DAMAGTAG") or "").upper(), make_valid(shape(g.__geo_interface__))) for r, g in records(only) if r["POLY_BEG"] >= "202507"]
    wt, tree = np.array([w[0] for w in W]), STRtree([w[2] for w in W])
    R = pd.read_parquet(REPS)
    R = R[(R.eroday >= 20250701) & R.cause.isin(["flash_rain", "flood_rain"])]
    rt, rs, rf, rtree = pd.to_datetime(R.valid, utc=True).dt.tz_localize(None).to_numpy(), R.sev.to_numpy(), (R.cause == "flash_rain").to_numpy(), STRtree(points(R.lon.astype(float), R.lat.astype(float)))
    z, out = np.load(C.PROCESSED / "s238" / "maps_T_s0.npz"), []
    for f in sorted(RAW.glob("*.txt")):
        x = f.read_text(encoding="utf-8")
        try:
            (a, b), g = when(x), area(x)
        except (TypeError, ValueError):
            a = g = None
        if g is None or a is None or b is None:
            print("not read:", f.name)
            continue
        v = int(f"{(a - dt.timedelta(hours=12)).date():%Y%m%d}")
        i = cen.query(g, predicate="contains")
        i = i if len(i) else cells.query(g, predicate="intersects")
        i = i[L.ravel()[i]]
        if f"{v}_1" not in z.files or not len(i):
            continue
        p, e = z[f"{v}_1"].ravel()[i], b + dt.timedelta(hours=3)
        k = [j for j in tree.query(g, predicate="intersects") if a <= wt[j] <= e]
        r = rtree.query(g, predicate="contains")
        r = r[(rt[r] >= np.datetime64(a)) & (rt[r] <= np.datetime64(e))] if len(r) else r
        big = sum(W[j][1] in ("CONSIDERABLE", "CATASTROPHIC") for j in k)
        out.append(dict(file=f.stem, v=v, start=a, end=b, cells=len(i), lon=float(grid.LON2D.ravel()[i].mean()), lat=float(grid.LAT2D.ravel()[i].mean()), pmax=float(p.max()), pmean=float(p.mean()), slgt=float((p >= .15).mean()),
                        mdt=float((p >= .40).mean()), warn=len(k), big=big, rep=int(rf[r].sum()), s2=int((rs[r] >= 2).sum()), likely="flooding likely" in " ".join(x.lower().split())))
    d = pd.DataFrame(out)
    d["out"] = np.where((d.big > 0) | (d.s2 > 0), "impactful", np.where((d.warn > 0) | (d.rep > 0), "minor", "nothing"))
    d["lev"] = np.where(d.slgt >= .5, "HIGH", "LOW")
    d["sea"] = np.where((d.v // 100 % 100).isin([6, 7, 8, 9]), "warm", "cool")
    (C.PROCESSED / "s242").mkdir(exist_ok=True)
    d.to_parquet(C.PROCESSED / "s242" / "mpd.parquet")
    print(len(d), "MPDs joined", d.v.min(), d.v.max())
    print(pd.crosstab([d.sea, d.lev], d.out, margins=True))


# Reasons, written from the vocabulary of the first 581 MPDs before any outcome was seen
WHY = {
    "training / repeating": r"\btrain(ing|s)?\b|repeat|successive|multiple rounds",
    "backbuilding / upwind growth": r"back-?build|upwind|upstream (develop|propag|redevelop)|corfidi|anti-?parallel|regenerat",
    "slow or stationary storms": r"slow[- ]?(moving|er|ly)?\b.{0,25}(cell|storm|motion|convection|shower)|stationary (cell|storm|convection)|(cell|storm) motions? (is|are|remain|will be|around|near|of|under|less).{0,30}(slow|weak|\b[0-9] ?-|\b(5|10) ?k)|weak (steering|mean)|slow (cell|storm|moving)",
    "mergers": r"merg(e|er|ers|ing)\b|collision",
    "outflow / cold pool": r"outflow|cold pool",
    "stationary or slow front": r"(stationary|quasi-?stationary|stalled|wavy|slow[- ]moving) (surface )?(front|boundary)",
    "terrain / upslope": r"terrain|upslope|orograph|foothill|canyon|mountain",
    "burn scars": r"burn (scar|area)",
    "urban": r"\burban|metro\b|metropolitan|\bcity\b|poor drainage",
    "wet soil / recent rain": r"(saturat|wet|moist|above normal|well above|elevated).{0,40}\b(soil|ground|antecedent)|(soil|ground|antecedent).{0,60}(saturat|wet|moist(?!ure)|above (normal|average)|well above|9\d(\.\d)?th|8\dth)|sensitive (soil|ground)|recent (heavy )?rain|already (received|fallen|seen)",
    "dry soil / drought": r"dry (soil|ground|antecedent)|(soil|ground|antecedent).{0,50}(\bdry\b|below (normal|average))|drought|high(er)? FFG",
    "soil percentile quoted": r"(SPoRT|LIS\b|NASA|0-?\d+ ?cm).{0,120}(soil|percentile)",
    "stream levels": r"streamflow|stream flow|river levels|\bUSGS\b",
    "low FFG / compromised": r"(low|lower|lowered|compromised|reduced|diminished) (\w+ )?(FFG|flash flood guidance)|FFGs?.{0,40}(low\b|lower|compromis|reduced|as low as)|FFGs? exceed|exceed.{0,30}FFG",
    "record or anomalous moisture": r"standard deviation|\bSTDs?\b|sigma|anomal|\brecords?\b(?! ?ed)|percentile.{0,60}(PW|precipitable|climatolog)|PWs?.{0,120}percentile|above normal.{0,40}PW",
    "warm cloud / efficient rain": r"warm[- ]cloud|warm rain|efficien|freezing level|wet[- ]bulb zero|tropical moisture",
    "strong instability": r"(strong|large|extreme|robust|very) (\w+ )?instab|\b[2-6],?[05]00\+? ?(-|to)? ?[\d,+]* ?J|very unstable|strongly unstable",
    "weak instability": r"(limited|weak|meager|modest|marginal|lack of) (\w+ )?(instab|MUCAPE|MLCAPE|CAPE|SBCAPE)|\b[1-9]00 ?(-|to)? ?([1-9]00|1,?000)? ?J/kg",
    "supercells / rotation": r"supercell|rotat|mesocyclone|updraft organi",
    "low-level jet": r"low[- ]level jet|\bLLJ|nocturnal jet",
    "upper jet / divergence": r"jet (streak|entrance|max)|right[- ]entrance|left[- ]exit|upper[- ]level diverg|diffluen|divergen(ce|t) aloft",
    "MCV / shortwave": r"\bMCV|mesoscale convective vort|short[- ]?wave|vort(icity)? max|mid-?level (energy|low|circulation)",
    "organised complex (MCS)": r"\bMCS|convective system|\bQLCS|squall|linear",
    "tropical system": r"tropical (storm|depression|cyclone|remnant)|hurricane|remnants of",
    "atmospheric river": r"atmospheric river|\bIVT\b|vapor transport",
    "sea breeze / coast": r"sea[- ]?breeze|coastal (convergence|front|trough|boundary)|onshore|frictional",
    "low / inverted trough": r"inverted trough|closed low|surface low|cut-?off",
    "snowmelt": r"snow ?melt|rain[- ]on[- ]snow|snow ?pack",
    "guidance too low or missing it": r"(guidance|HRRR|CAMs?|models?|HREF|solutions).{0,80}(under-?(done|doing|est|repres|perform|predict)|poor(ly)?|struggl|not (hand|captur|initializ|captured)|too (low|light|slow|weak|progressive)|miss(ed|ing)|fail|out to lunch)",
    "warnings already out / flooding under way": r"flash flood warnings? (have|are|in effect|has|were|was)|(numerous|several|multiple) flash flood warning|reports of (flash )?flood|flash flooding (is )?(already|ongoing|occurring)|ongoing flash flood",
    "isolated / localized only": r"isolated|localized|spotty|very local",
    "uncertain / conditional": r"uncertain|low(er)? confidence|conditional|remains to be seen|unclear",
}


def numbers(x):
    """Largest rain rate (in/hr), PW (in), slowest storm speed (kt) and soil percentile quoted."""
    f = lambda pat, g=1: [float(m[g]) for m in re.finditer(pat, x, re.I)]
    r = [q for q in f(r"(\d(?:\.\d+)?)\+?\s*(?:\"|in(?:ch)?(?:es)?)?\s*(?:/|per|an)\s*(?:hr|hour)") if .25 <= q <= 7]
    w = [q for m in re.finditer(r"\bPWA?T?s?\b.{0,70}|precipitable water.{0,70}", x, re.I) for q in map(float, re.findall(r"\b([0-3]\.\d+)", m[0])) if .4 <= q <= 3.2]
    k = [q for m in re.finditer(r"(cell|storm) motions?.{0,60}|(steering|mean) (flow|wind|layer).{0,60}", x, re.I) for q in map(float, re.findall(r"\b(\d{1,2}) ?-? ?(?:\d{1,2})? ?(?:kt|knot|mph)", m[0]))]
    s = [q for m in re.finditer(r"soil.{0,140}|0-?\d+ ?cm.{0,140}", x, re.I) for q in map(float, re.findall(r"\b(\d{2})(?:\.\d)?(?:th|st|nd|rd|%| ?percent)", m[0]))]
    return dict(rate=max(r, default=float("nan")), pw=max(w, default=float("nan")), kt=min(k, default=float("nan")), soil=max(s, default=float("nan")))


def tag():
    import pandas as pd
    d, out = pd.read_parquet(C.PROCESSED / "s242" / "mpd.parquet"), []
    for f in d.file:
        x = (RAW / f"{f}.txt").read_text(encoding="utf-8").split("ATTN...")[0]
        x = " ".join(x[x.find("SUMMARY") if "SUMMARY" in x else 0:].split())
        out.append({**{k: bool(re.search(p, x, re.I)) for k, p in WHY.items()}, **numbers(x)})
    d = pd.concat([d, pd.DataFrame(out)], axis=1)
    d.to_parquet(C.PROCESSED / "s242" / "tags.parquet")
    return d


def count():
    """Share of MPDs with each reason, impactful against nothing, where our Day 1 map was low and where it was high."""
    import numpy as np
    import pandas as pd
    d, rng, L = tag(), np.random.default_rng(0), []
    d["wk"] = pd.to_datetime(d.v.astype(str)).dt.strftime("%G%V")
    P = lambda *a: L.append(" ".join(map(str, a)))
    P(len(d), "MPDs", d.v.min(), d.v.max())
    P(pd.crosstab([d.sea, d.lev], d.out, margins=True).to_string())

    def diff(q, k):
        a, b = q[q.out == "impactful"], q[q.out == "nothing"]
        w = sorted(set(q.wk))
        ga, gb = (g.groupby("wk")[k].agg(["sum", "count"]).reindex(w).fillna(0).to_numpy(float) for g in (a, b))
        n = rng.multinomial(len(w), np.ones(len(w)) / len(w), 1000)
        A, B = n @ ga, n @ gb
        z = A[:, 0] / np.maximum(A[:, 1], 1) - B[:, 0] / np.maximum(B[:, 1], 1)
        return a[k].mean(), b[k].mean(), *np.quantile(z, [.05, .95])
    P("\nshare of MPDs with each reason: impactful / minor / nothing [90% interval of impactful - nothing]")
    for k in WHY:
        t = []
        for lev in ("LOW", "HIGH"):
            q = d[d.lev == lev]
            a, b, lo, hi = diff(q, k)
            t.append((a, q[q.out == "minor"][k].mean(), b, lo, hi))
        a, h = t
        lead = "LEAD" if a[3] * a[4] > 0 and np.sign(a[0] - a[2]) == np.sign(h[0] - h[2]) else ""
        P(f"{k:42s} all {d[k].mean():4.0%} | LOW {a[0]:4.0%} /{a[1]:4.0%} /{a[2]:4.0%} [{a[3]:+.0%}, {a[4]:+.0%}] | HIGH {h[0]:4.0%} /{h[1]:4.0%} /{h[2]:4.0%} [{h[3]:+.0%}, {h[4]:+.0%}] {lead}")
    P("\nLOW areas by season, impactful / nothing")
    for k in WHY:
        P(f"{k:42s} " + " | ".join(f"{s} {q[q.out == 'impactful'][k].mean():4.0%} /{q[q.out == 'nothing'][k].mean():4.0%}" for s in ("warm", "cool") for q in [d[(d.lev == "LOW") & (d.sea == s)]]))
    P("\nnumbers quoted, median (n): impactful / minor / nothing")
    for k in ("rate", "pw", "kt", "soil"):
        P(f"{k:6s} " + " | ".join(f"{s} {lev} " + " / ".join(f"{q[k].median():.2f} ({q[k].notna().sum()})" for o in ("impactful", "minor", "nothing") for q in [d[(d.lev == lev) & (d.sea == s) & (d.out == o)]]) for s in ("warm", "cool") for lev in ("LOW", "HIGH")))
    (C.OUTPUT / "s242_count.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def pick():
    """Events to read in depth, from our Day 1 maps and what happened only (never from the texts): 6 missed, 4 caught, 4 overdone, 2 small."""
    import numpy as np
    import pandas as pd
    from scipy import ndimage as ndi
    from ero import grid
    from scripts import s114_scorecard as G7
    PR, L, rg = C.PROCESSED, grid.land_mask(), G7.regions().astype(str)
    w, r, z = np.load(PR / "ffw_truth.npz"), np.load(PR / "iem_lsr_cells.npz"), np.load(PR / "s238" / "maps_T_s0.npz")
    wi, ri = ({int(v): i for i, v in enumerate(q["dates"])} for q in (w, r))
    obs, sig, rain, s2 = w["obs"], w["sig"], r["rain_driven"], r["s2"]
    S8, out = np.ones((3, 3)), []
    for v in sorted(int(k[:-2]) for k in z.files if k.endswith("_1")):
        if v not in wi or v not in ri:
            continue
        p, big = z[f"{v}_1"], (sig[wi[v]] > 0) | (s2[ri[v]] > 0)
        any_ = (obs[wi[v]] > 0) | (rain[ri[v]] > 0) | big
        se = "warm" if v // 100 % 100 in (6, 7, 8, 9) else "cool"

        def add(kind, m, size):
            c = np.argwhere(m).mean(0).round().astype(int)
            g = pd.Series(rg[m]).mode()[0]
            out.append(dict(kind=kind, v=v, season=se, region=g, size=float(size), pmax=float(p[m].max()), pmean=float(p[m].mean()), cells=int(m.sum()), lat=float(grid.LAT2D[c[0], c[1]]), lon=float(grid.LON2D[c[0], c[1]])))
        lab, n = ndi.label(ndi.binary_dilation(big & L, S8), S8)
        for k in range(1, n + 1):
            m = (lab == k) & big & L
            sh = (p[m] >= .15).mean()
            if sh == 0:
                add("missed", m, m.sum())
            elif sh >= .8:
                add("caught", m, m.sum())
        lab, n = ndi.label((p >= .15) & L, S8)
        for k in range(1, n + 1):
            m = (lab == k)
            if any_[m].mean() <= .02 and m.sum() >= 10:
                add("overdone", m, p[m].sum())
        lab, n = ndi.label(any_ & L, S8)
        for k in range(1, n + 1):
            m = lab == k
            if m.sum() == 1 and not big[m].any() and p[m].max() < .05:
                add("small", m, 1)
    d, keep = pd.DataFrame(out), []
    print(d.groupby(["season", "kind"]).agg(n=("v", "size"), cells=("cells", "median"), biggest=("cells", "max")).to_string())
    d["r"] = np.random.default_rng(0).random(len(d))
    for kind, n in (("missed", 3), ("caught", 2), ("overdone", 2), ("small", 1)):
        for se in ("warm", "cool"):
            q, used, days = d[(d.kind == kind) & (d.season == se)].sort_values(["size", "r"], ascending=False), set(), []
            for _, x in q.iterrows():
                if x.region in used or any(abs((pd.Timestamp(str(x.v)) - pd.Timestamp(str(y))).days) < 7 for y in days):
                    continue
                used.add(x.region)
                days.append(x.v)
                keep.append(x)
                if len(days) == n:
                    break
    k = pd.DataFrame(keep).drop(columns="r").reset_index(drop=True)
    k.to_csv(C.PROCESSED / "s242" / "cases.csv", index=False)
    print(k.round(2).to_string())


def texts():
    """The AFDs of the office at the middle of each picked event, one request at a time -> data/raw/discussions/s242/ (git-ignored)"""
    import datetime as dt
    import numpy as np
    import pandas as pd
    from ero import grid
    from scripts.fetch_discussions import get
    of, d = np.load(C.PROCESSED / "s241" / "index.npz")["office"], C.RAW / "discussions" / "s242"
    d.mkdir(parents=True, exist_ok=True)
    k = pd.read_csv(C.PROCESSED / "s242" / "cases.csv")
    o = [of[int(np.abs(grid.LAT2D[:, 0] - a).argmin()), int(np.abs(grid.LON2D[0] - b).argmin())] for a, b in zip(k.lat, k.lon)]
    for v, w in zip(k.v, o):
        f = d / f"{v}_AFD{w}.txt"
        if not f.exists():
            t = dt.datetime.strptime(str(v), "%Y%m%d")
            try:
                f.write_text(get(f"AFD{w}", t + dt.timedelta(hours=6), t + dt.timedelta(hours=23)), encoding="utf-8")
            except requests.RequestException as e:
                print(v, w, type(e).__name__)
            time.sleep(1.5)
        print(v, w, f.stat().st_size if f.exists() else "missing", flush=True)


if __name__ == "__main__":
    {"pull": pull, "join": join, "count": count, "pick": pick, "texts": texts}[sys.argv[1]]()
