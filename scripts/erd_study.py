"""WPC ERO discussion (ERD) study (2026-10-23; descriptive, no live decision): what WPC's stated reasoning says about
the areas where WPC and the first guess disagreed, and which reasons verified.

ERDs: IEM AFOS archive, PIL QPFERD (files under data/raw/erd/erd_<YYYY-MM>.txt, fetched by fetch()). The 08Z issuance
of each date (Day 1 valid 12Z) is split into Day 1-3 sections and regional subsections ("...Southwest..."); each
subsection gets the states it names and reasoning tags (regex, below). Disagreement objects at SLGT (15%), Days 1-3,
out of sample 2025-07-02..2026-10-04: WPC-only (WPC 08Z >= SLGT, first guess < 15%) and ML-only (first guess >= 15%,
WPC < SLGT); first guess = deployed v2.0 chain (section 49 "current") after the small-area rule; 8-connected, >= 3 land
cells. Each object is joined to the subsections (same issuance and day) naming any of its states. Verification =
fraction of the object's cells verifying on official masked UFVS, v2w and impact (FFW + UFVS reports).
    V2A_TAG=2run python -m scripts.erd_study [fetch]   -> output/erd_study.txt, output/erd_objects.csv
"""
import os

os.environ.setdefault("V2A_TAG", "2run")
if __name__ == "__main__":
    os.environ["ERO_TRUTH"] = "ufvs_v2w_masked"

import datetime as dt
import re
import sys

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid

ERD_DIR = C.RAW / "erd"
REPORT = C.OUTPUT / "erd_study.txt"
OBJ_CSV = C.OUTPUT / "erd_objects.csv"
L = grid.land_mask()
TAGS = {
    "hires/CAMs": r"\bHREF\b|\bREFS\b|\bCAMs?\b|hi-?res|high-?res|\bHRRR\b|NAM ?nest|\bARW\b|\bFV3\b|convection.allowing",
    "burn scar": r"burn scar|burn area|burned area",
    "urban": r"\burban|metro|\bcit(y|ies)\b",
    "training/backbuilding": r"train|back-?build|repeat(ing|ed)? (rounds|cells|convection)|cell merg",
    "soil/antecedent": r"\bsoil|saturat|antecedent|wet ground|recent (heavy )?rain|prim(e|ed|ing)\b|streamflow|river",
    "low FFG": r"\bFFGs?\b|flash flood guidance",
    "tropical": r"tropical|remnant|hurricane|\bTC\b|post-?tropical",
    "IVT/AR": r"\bIVT\b|atmospheric river|vapor transport",
    "moisture anomaly": r"standard deviation|sigma|anomal|record|percentile|above normal|high for (the|this)",
    "terrain": r"terrain|upslope|orograph|canyon|arroyo|dry wash|slot",
    "high rates": r"(\d(\.\d+)?|half|one)\"?\s*(-\s*\d(\.\d+)?\"?)?\s*(inch(es)?)?\s*(/|per)\s*(hr|hour)|hourly (rain|amounts|totals|rates)|rain(fall)? rates",
    "conditional/uncertain": r"conditional|uncertain|low confidence|spread|disagree|questionable|tempered",
    "snow/freezing level": r"\bsnow|freezing level",
    "WFO coordination": r"coordinat|forecast office|\bWFO\b",
    "observations": r"\bradar|observ|ongoing|satellite|\bMRMS\b|stage ?iv",
    "instability": r"\bCAPE\b|instabilit",
    "MCS/outflow": r"\bMCS|mesoscale convective|outflow|cold pool|bow",
    "front/boundary": r"\bfront|boundary|stationary|convergence",
}
STATE_NAMES = {"Alabama": "AL", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO", "Connecticut": "CT",
               "Delaware": "DE", "Florida": "FL", "Georgia": "GA", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
               "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
               "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE",
               "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
               "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
               "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
               "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
               "District of Columbia": "DC"}
CODES = set(STATE_NAMES.values())
REGION_WORDS = {  # regional names WPC uses -> states
    r"four corners": "AZ NM UT CO", r"desert southwest": "AZ NM", r"great basin": "NV UT", r"mogollon": "AZ",
    r"socal|southern california": "CA", r"sierra": "CA", r"pacific northwest": "WA OR", r"northern rockies": "MT ID WY",
    r"central rockies": "CO WY", r"southern rockies": "CO NM", r"front range": "CO", r"high plains": "CO KS NE NM TX OK WY",
    r"southern plains": "TX OK", r"central plains": "KS NE", r"northern plains": "ND SD", r"ozarks": "MO AR",
    r"mid-?south": "AR TN MS", r"tennessee valley": "TN AL", r"ohio valley": "OH KY IN WV", r"mid-?mississippi": "MO IL",
    r"upper midwest": "MN WI IA", r"great lakes": "MI OH IN IL WI", r"gulf coast": "TX LA MS AL FL",
    r"carolinas": "NC SC", r"appalachian": "WV VA KY TN NC PA", r"mid-?atlantic": "VA MD DE NJ PA",
    r"new england": "NY PA NJ CT MA VT NH ME RI", r"hill country|big bend|rio grande|west texas|permian": "TX",
    r"\bpeninsula\b": "FL", r"gold coast|south florida|keys": "FL", r"black hills": "SD", r"wasatch": "UT", r"san juan": "CO NM",
}
REGION_CAPS = {  # case-sensitive: capitalised region names only ("southwest CO" is a direction, "the Southwest" a region)
    r"\bSouthwest\b(?! [A-Z][a-z])": "AZ NM", r"\bSoutheast\b(?! [A-Z][a-z])": "GA SC AL FL",
    r"\bNortheast\b(?! [A-Z][a-z])": "NY PA NJ CT MA VT NH ME RI", r"\bMidwest\b": "IA IL MO",
}


def fetch():
    import requests
    ERD_DIR.mkdir(parents=True, exist_ok=True)
    m = dt.date(2025, 6, 1)
    while m <= dt.date.today():
        nm = (m.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        p = ERD_DIR / f"erd_{m:%Y-%m}.txt"
        if not p.exists() or nm > dt.date.today():
            r = requests.get("https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py",
                             params=dict(pil="QPFERD", sdate=f"{m}T00:00Z", edate=f"{nm}T00:00Z", limit=9999, fmt="text",
                                         order="asc"), timeout=600)
            r.raise_for_status()
            p.write_text(r.text, encoding="utf-8")
        m = nm


def states_in(text):
    s = set()
    for name, code in STATE_NAMES.items():
        if re.search(r"\b" + name + r"\b", text, re.I):
            s.add(code)
    for tok in re.findall(r"\b[A-Z]{2}\b", text):
        if tok in CODES and tok not in ("OR", "IN", "ME", "OK", "DE", "HI", "AL", "LA", "PA", "MA", "CO", "ID"):
            s.add(tok)
    for tok in re.findall(r"\b(OR|IN|ME|OK|DE|AL|LA|PA|MA|CO|ID)\b(?=[\s,./)-])", text):  # ambiguous codes: only next to another code or comma lists
        if re.search(r"\b[A-Z]{2}\b\s*(,|/|and)\s*\b" + tok + r"\b|\b" + tok + r"\b\s*(,|/|and)\s*\b[A-Z]{2}\b", text):
            s.add(tok)
    for rx, codes in REGION_WORDS.items():
        if re.search(rx, text, re.I):
            s.update(codes.split())
    for rx, codes in REGION_CAPS.items():
        if re.search(rx, text):
            s.update(codes.split())
    return s


def parse():
    """{(issue date, day): [(header, text), ...]} for the 08Z (Day 1 'Valid 12Z') issuance of each date."""
    out = {}
    for p in sorted(ERD_DIR.glob("erd_*.txt")):
        raw = p.read_text(encoding="utf-8", errors="replace")
        for prod in re.split(r"Excessive Rainfall Discussion\s*\n", raw)[1:]:
            m = re.search(r"\n(\d{3,4}) (AM|PM) (E[DS]T) \w{3} (\w{3}) (\d{1,2}) (\d{4})", "\n" + prod[:400])
            if not m:
                continue
            day_blocks = re.split(r"\n\s*Day (\d)(?: and Day \d)?\s*\n", "\n" + prod)
            blocks = {int(day_blocks[i]): day_blocks[i + 1] for i in range(1, len(day_blocks) - 1, 2)}
            if 1 not in blocks:
                continue
            vm = re.search(r"Valid (\d\d)Z \w{3} (\w{3}) (\d{1,2}) (\d{4})", blocks[1])
            if not vm or vm.group(1) != "12":
                continue
            d0 = dt.datetime.strptime(f"{vm.group(2)} {vm.group(3)} {vm.group(4)}", "%b %d %Y").date()
            for day in (1, 2, 3):
                b = blocks.get(day)
                if b is None:
                    continue
                b = b.split("\n\n\nDay ")[0]
                secs, head, buf = [], "summary", []
                for ln in b.splitlines():
                    s = ln.strip()
                    hm = re.match(r"^(?:\.\.\.)?([A-Za-z][^.]{2,90}?)\.{2,3}\s*$", s)  # "...Southwest..." or "South Florida..."
                    if hm and not re.search(r"THERE (IS|ARE)|RISK OF|NO SIGNIFICANT|NOT EXPECTED", hm.group(1), re.I):
                        secs.append((head, " ".join(buf)))
                        head, buf = hm.group(1).strip(), []
                    else:
                        buf.append(s)
                secs.append((head, " ".join(buf)))
                out[(d0, day)] = [(h, t) for h, t in secs if t.strip()]
    return out


def cell_states():
    import cartopy.io.shapereader as shpreader
    from shapely import STRtree, points
    recs = [r for r in shpreader.Reader(shpreader.natural_earth("50m", "cultural", "admin_1_states_provinces_lakes")).records()
            if r.attributes.get("iso_a2") == "US"]
    geoms = [r.geometry for r in recs]
    codes = [r.attributes["postal"] for r in recs]
    tree = STRtree(geoms)
    pts = points(grid.LON2D.ravel(), grid.LAT2D.ravel())
    out = np.full(L.size, "", object)
    hit = tree.query(pts, predicate="within")
    out[hit[0]] = [codes[k] for k in hit[1]]
    near = (out == "") & L.ravel()
    if near.any():
        idx = tree.query_nearest(pts[near])
        out[np.flatnonzero(near)[idx[0]]] = [codes[k] for k in idx[1]]
    return out.reshape(L.shape)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "fetch":
        fetch()
    from scripts import fit_v12
    from scripts.early_detect import CACHE
    from scripts.early_detect_smallarea import small_rule
    from scripts.impact_gate import impact_labels
    from scripts.ne_analogs import frame
    from scripts.truth_v2w_maps import truth_labels
    E = parse()
    ST = cell_states()
    z = np.load(CACHE)
    cur = np.load(C.PROCESSED / "early_detect_preds_s49_current.npz")["p_v20"].astype(float)
    yw, _ = truth_labels("ufvs_v2w_masked", z)
    fr = frame()
    df, _ = fit_v12.load("v10")
    lab, _, _ = impact_labels(fr)
    imp = np.zeros(len(df)); imp[fr.k.values] = lab
    wz = np.load(C.PROCESSED / "wpc_ero_d15.npz")
    W = {(int(v), int(d)): c for v, d, c in zip(wz["valid"], wz["day"], wz["cat"])}
    sel = np.flatnonzero((z["day"] <= 3) & np.isfinite(cur))
    rows_out, agree = [], []
    for (v, d), j in pd.Series(sel).groupby([z["valid"][sel], z["day"][sel]]).indices.items():
        v, d = int(v), int(d)
        w = W.get((v, d))
        if w is None:
            continue
        rows = sel[j]
        iy, ix = z["iy"][rows], z["ix"][rows]
        g = np.zeros(L.shape); g[iy, ix] = cur[rows]
        g = small_rule(g)
        yo = np.zeros(L.shape, bool); yo[iy, ix] = z["label"][rows] > 0
        yv = np.zeros(L.shape, bool); yv[iy, ix] = yw[rows] > 0
        yi = np.zeros(L.shape, bool); yi[iy, ix] = imp[rows] > 0
        issue = dt.datetime.strptime(str(v), "%Y%m%d").date() - dt.timedelta(days=d - 1)
        secs = E.get((issue, d))
        both = L & (w >= 2) & (g >= 0.15)
        if both.any():
            agree.append((d, int(both.sum()), int((both & yo).sum()), int((both & yv).sum()), int((both & yi).sum())))
        for kind, m in (("WPC-only", L & (w >= 2) & (g < 0.15)), ("ML-only", L & (g >= 0.15) & (w < 2))):
            lb, n = ndi.label(m, structure=np.ones((3, 3)))
            for k in range(1, n + 1):
                o = lb == k
                if o.sum() < 3:
                    continue
                sts = set(ST[o]) - {""}
                txt, heads = "", []
                if secs:
                    for h, t in secs:
                        if states_in(h + " " + t) & sts:
                            txt += " " + t
                            heads.append(h)
                rec = dict(kind=kind, valid=v, day=d, issue=str(issue), cells=int(o.sum()), states=" ".join(sorted(sts)),
                           lat=float(grid.LAT2D[o].mean()), lon=float(grid.LON2D[o].mean()), month=(v // 100) % 100,
                           ml_mean=float(g[o].mean()), wpc_max=int(w[o].max()), off=float(yo[o].mean()), v2w=float(yv[o].mean()),
                           imp=float(yi[o].mean()), erd=secs is not None, matched=bool(txt), heads=" | ".join(heads))
                for tg, rx in TAGS.items():
                    rec[tg] = bool(re.search(rx, txt, re.I)) if txt else False
                rows_out.append(rec)
    O = pd.DataFrame(rows_out)
    O.to_csv(OBJ_CSV, index=False)
    A = np.array(agree)
    lines = ["ERD study (descriptive). Disagreement objects at SLGT, Days 1-3, 2025-07..2026-10 (>= 3 cells).",
             f"ERD 08Z issuances parsed: {len({k[0] for k in E})} dates; objects: {len(O)} "
             f"(WPC-only {int((O.kind == 'WPC-only').sum())}, ML-only {int((O.kind == 'ML-only').sum())}); "
             f"matched to an ERD subsection: {O.matched.mean():.0%}",
             f"Reference - agreed SLGT+ cells (both >= SLGT): {A[:, 1].sum()} cells, verified official {A[:, 2].sum() / A[:, 1].sum():.2f}, "
             f"v2w {A[:, 3].sum() / A[:, 1].sum():.2f}, impact {A[:, 4].sum() / A[:, 1].sum():.2f}"]

    def wavg(s, c):
        return float(np.average(s[c], weights=s.cells)) if len(s) else float("nan")
    for kind in ("WPC-only", "ML-only"):
        S = O[(O.kind == kind) & O.matched]
        lines.append(f"\n{kind} objects matched to ERD text: {len(S)} ({S.cells.sum()} cells); cell-weighted verification "
                     f"official {wavg(S, 'off'):.2f}, v2w {wavg(S, 'v2w'):.2f}, impact {wavg(S, 'imp'):.2f}")
        lines.append(f"  {'reason tag':24s} {'objects':>8s} {'cells':>7s} | with tag: off / v2w / imp | without tag: off / v2w / imp")
        for tg in TAGS:
            a, b = S[S[tg]], S[~S[tg]]
            if len(a) < 5:
                continue
            lines.append(f"  {tg:24s} {len(a):8d} {a.cells.sum():7d} | {wavg(a, 'off'):.2f} / {wavg(a, 'v2w'):.2f} / {wavg(a, 'imp'):.2f}"
                         f"       | {wavg(b, 'off'):.2f} / {wavg(b, 'v2w'):.2f} / {wavg(b, 'imp'):.2f}")
    for kind in ("WPC-only", "ML-only"):
        S = O[O.kind == kind]
        S = S.assign(region=np.where(S.lon < -104, "West", np.where(S.lat < 37, "South/SE", "North/NE")),
                     season=np.where(S.month.isin([6, 7, 8, 9]), "warm", "cool"))
        lines.append(f"\n{kind} by region x season: objects, cells, verification official / v2w / impact")
        for (r, s), q in S.groupby(["region", "season"]):
            lines.append(f"  {r:9s} {s:5s} {len(q):5d} {q.cells.sum():6d} | {wavg(q, 'off'):.2f} / {wavg(q, 'v2w'):.2f} / {wavg(q, 'imp'):.2f}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
