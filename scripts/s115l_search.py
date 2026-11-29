"""Section 115l search: which D20-removed MDT groups can be kept, and at what cost in P4 MDT+ busts?

Base = the deployed v3.2 chain on the 115 C grids (S15 -> D20 -> M -> guard -> QPF floor -> V'). For every MDT group
D20 removes (and V' does not restore) we record features and, per region-day (Days 1-3), the base ML / WPC MDT
cells and impacts, so the P4 MDT+ tally of any "keep" rule is computed exactly by re-aggregating (no rescoring).
The full 114.4 scorecard is run only for finalists (s115l_rules.py).
    python -m scripts.s115l_search   -> data/processed/s115l_cand.parquet, output/s115l_search.txt
"""
import datetime as dt
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ero import config as C, grid
from scripts import s114_scorecard as S
from scripts.impact_overlay import _small, guard_cap, sev_override

L = grid.land_mask()
OUTP = C.PROCESSED / "s115l_cand.parquet"
OUTRD = C.PROCESSED / "s115l_regday.parquet"
TXT = C.OUTPUT / "s115l_search.txt"
COOL = (10, 11, 12, 1, 2, 3, 4, 5)
ENV_T = (0.25, 0.30, 0.35)
TAU = {1: 0.4050632911392405, 2: 0.4, 3: 0.13307984790874525}


def chain_parts(c, raw, aifs, sev, day, model):
    """(final v3.2 grid, S15 grid, list of D20-removed group masks not restored by V')."""
    r = model["rules"]
    c1 = _small(c, 0.15, 0.40, 0.149, r["S_n"], r["buf_km"])
    c2 = _small(c1, 0.40, 0.70, 0.399, r["D_n"], r["buf_km"])
    c3 = np.where(np.isfinite(c2) & (c2 >= r["M_t"]) & (c2 < 0.05), 0.05, c2)
    c3 = guard_cap(c3, raw)
    if aifs is not None:
        m = np.isfinite(c3) & (np.nan_to_num(raw, nan=0.0) >= r["Q_r"]) & (np.nan_to_num(aifs, nan=0.0) >= r["Q_in"]) & (c3 < 0.15)
        c3 = np.where(m, 0.15, c3)
    fin = sev_override(c3, c, sev, TAU[day]) if (sev is not None and day in TAU) else c3
    q1 = np.nan_to_num(c1, nan=0.0)
    m = (q1 >= 0.40) & L
    groups = []
    if m.any():
        b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=r["buf_km"]) & L
        lab, n = ndi.label(b, structure=np.ones((3, 3)))
        for k in range(1, n + 1):
            g = (lab == k) & m
            if g.any() and g.sum() < r["D_n"] and q1[g].max() < 0.70 and not (np.nan_to_num(fin)[g] >= 0.40).any():
                groups.append(g)
    return fin, c1, groups


_AIF = {}
WIN45 = {4: (90, 96, 102, 108), 5: (114, 120, 126, 132)}  # 6-h periods ending at these leads (12Z-12Z valid day)


def aifs_day45(init, day):
    """AIFS Single 24-h QPF (in) for lead Day 4 or 5 from data/processed/aifs_single (same regrid as Days 1-3)."""
    from scripts.build_v20_inputs import aifs_to_grid
    f = C.PROCESSED / "aifs_single" / f"aifs_{init}.npz"
    if not f.exists() or day not in WIN45:
        return None
    with np.load(f) as az:
        lead = list(az["lead_h"])
        if not all(h in lead for h in WIN45[day]):
            return None
        tp = az["tp6"].astype(np.float32)
        return (np.sum([aifs_to_grid(tp[lead.index(h)], az["lat"], az["lon"]) for h in WIN45[day]], 0) / 25.4).astype(np.float32)


def ens_feats(g, init, day):
    """Max over the group of AIFS ENS P(24-h > 50 / 25 mm) and AIGEFS member fraction > 50 mm (115l.2 candidates)."""
    from ero import stack
    key = (str(init), int(day))
    if key not in _AIF:
        try:
            _AIF[key] = stack.ai_fields(dt.datetime.strptime(str(init), "%Y%m%d"), int(day))
        except Exception:
            _AIF[key] = {}
    f = _AIF[key]
    mx = lambda k: float(np.nanmax(f[k][g])) if k in f and np.isfinite(f[k][g]).any() else np.nan
    return dict(ens_p50=mx("aifsens_ep_p50"), ens_p25=mx("aifsens_ep_p25"), ag_p50=mx("aigefs_p50"), ag_mean=mx("aigefs_mean"))


def feats(g, c1, raw, aifs, sev, prev, d30):
    q = np.nan_to_num(c1, nan=0.0)
    out = dict(n=int(g.sum()), peak=float(q[g].max()), mean=float(q[g].mean()),
               raw_peak=float(np.nanmax(raw[g])), raw_mean=float(np.nanmean(raw[g])),
               aifs_max=float(np.nanmax(aifs[g])) if aifs is not None else np.nan,
               sev_max=float(np.nanmax(sev[g])) if sev is not None else np.nan,
               d30=float(np.nanmean(d30[g])) if d30 is not None else np.nan)
    for t in (0.25, 0.30):
        lab, _ = ndi.label((q >= t) & L, structure=np.ones((3, 3)))
        ids = np.unique(lab[g]); ids = ids[ids > 0]
        out[f"env{int(t * 100)}"] = int(np.isin(lab, ids).sum())
    lab, _ = ndi.label((q >= 0.15) & L, structure=np.ones((3, 3)))
    ids = np.unique(lab[g]); ids = ids[ids > 0]
    out["slgt_area"] = int(np.isin(lab, ids).sum())
    near = grid.points_within(grid.LAT2D[g], grid.LON2D[g], km=60.0) & L
    near_all = grid.points_within(grid.LAT2D[g], grid.LON2D[g], km=60.0)
    out["landfrac"] = float(near.sum() / max(near_all.sum(), 1))  # land share of the 60-km neighbourhood (coastal < 1)
    pq = np.nan_to_num(prev, nan=0.0) if prev is not None else None
    out["prev_peak"] = float(pq[near].max()) if pq is not None else np.nan
    return out


def main():
    from scripts.s115_overlay import rows as srows, to_grids
    from scripts.s115g_rules import aifs_grids, init_map
    from scripts.s115i_sev import sev_grids
    dates, T, _ = S.load_truth()
    ML, W = S.ml_grids(), S.wpc_grids()
    REG = S.regions()
    R = srows(ML, dates, T, REG)
    zc = np.load(C.PROCESSED / "s115_C.npz")
    GC = to_grids(R, zc["p"], ML)
    AI = aifs_grids(list(GC))
    SV = sev_grids()
    IM = init_map()
    model = json.loads((C.ROOT / "models" / "impact_overlay.json").read_text())
    di = {v: i for i, v in enumerate(dates)}
    regs = [r for r in np.unique(REG) if r]
    cands, rd = [], []
    dry = {}
    for (v, d), a in sorted(GC.items()):
        if v not in di:
            continue
        raw = ML[(v, d)]
        fin, c1, groups = chain_parts(a, raw, AI.get((v, d)), SV.get((v, d)), d, model)
        y = T["I"][di[v]]
        init = IM.get((v, d))
        if init not in dry:
            f = C.PROCESSED / "dryness" / f"{init}.npz"
            dry[init] = np.load(f)["d30"] if f.exists() else None
        w = W.get((v, d))
        cf = S.cat_of(np.nan_to_num(fin, nan=0)); cf[~np.isfinite(fin)] = 0
        aifs_g = AI.get((v, d)) if d <= 3 else aifs_day45(init, d)
        if w is not None:
            for r in regs:
                rm = (REG == r) & np.isfinite(fin)
                sM, sW = rm & (cf >= 3), rm & (w >= 3)
                rd.append(dict(valid=v, day=d, region=r, ml_n=int(sM.sum()), ml_hit=int(y[sM].sum()),
                               wpc_n=int(sW.sum()), wpc_hit=int(y[sW].sum())))
        for gi, g in enumerate(groups):
            rr = REG[g]
            reg = pd.Series(rr[rr != ""]).mode()
            row = dict(valid=v, day=d, gid=gi, cool=(v // 100 % 100) in COOL, wpc_mdt=bool(w is not None and ((w >= 3) & L).any()),
                       hits=int(y[g].sum()), **feats(g, c1, raw, aifs_g, SV.get((v, d)), GC.get((v, d + 1)), dry[init]),
                       **ens_feats(g, init, d))
            # cells per region (a group can straddle regions)
            for r in regs:
                k = int((g & (REG == r)).sum())
                if k:
                    row[f"n_{r}"] = k
                    row[f"h_{r}"] = int((g & (REG == r) & y).sum())
            row["region"] = reg.iloc[0] if len(reg) else ""
            # forecaster-style footprints: the connected envelope >= t around the core (minus existing MDT cells)
            q1 = np.nan_to_num(c1, nan=0.0)
            for t in ENV_T:
                lab, _ = ndi.label((q1 >= t) & L, structure=np.ones((3, 3)))
                ids = np.unique(lab[g]); ids = ids[ids > 0]
                e = np.isin(lab, ids) & (cf < 3) | g
                tt = int(t * 100)
                row[f"e{tt}_n"] = int(e.sum())
                row[f"e{tt}_hits"] = int(y[e].sum())
                for r in regs:
                    k = int((e & (REG == r)).sum())
                    if k:
                        row[f"e{tt}_n_{r}"] = k
                        row[f"e{tt}_h_{r}"] = int((e & (REG == r) & y).sum())
            cands.append(row)
    cd, rdf = pd.DataFrame(cands), pd.DataFrame(rd)
    cd = cd.fillna({c: 0 for c in cd.columns if c.startswith(("n_", "h_")) or ("_n_" in c or "_h_" in c)})
    cd.to_parquet(OUTP)
    rdf.to_parquet(OUTRD)
    lines = [f"115l search tables, {dt.datetime.now():%Y-%m-%d %H:%M}: {len(cd)} removed groups "
             f"({int((cd.day <= 3).sum())} on Days 1-3), {len(rdf)} region-days"]
    lines.append(f"base P4 MDT+: ML-only {p4(cd.iloc[0:0], rdf)[0]}, WPC-only {p4(cd.iloc[0:0], rdf)[1]}")
    TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def p4(keep, rdf, regs=None, pre="", days=(1, 2, 3)):
    """(ML-only MDT+ busts, WPC-only) Days 1-3 when the groups in `keep` are added back as MDT. pre = "" adds the
    cores; "e30_" etc. adds the footprints."""
    regs = regs or sorted(rdf.region.unique())
    add = defaultdict(lambda: [0, 0])
    k3 = keep[keep.day.isin(days)]
    for r in regs:
        if f"{pre}n_{r}" not in k3:
            continue
        s = k3[k3[f"{pre}n_{r}"] > 0]
        for (v, d), x in s.groupby(["valid", "day"]):
            add[(v, d, r)][0] += int(x[f"{pre}n_{r}"].sum())
            add[(v, d, r)][1] += int(x[f"{pre}h_{r}"].sum())
    mo = wo = 0
    for t in rdf[rdf.day.isin(days)].itertuples():
        a = add.get((t.valid, t.day, t.region), (0, 0))
        n, h = t.ml_n + a[0], t.ml_hit + a[1]
        bm = n >= 3 and h / n < 0.15
        bw = t.wpc_n >= 3 and t.wpc_hit / t.wpc_n < 0.15
        mo += bm and not bw
        wo += bw and not bm
    return mo, wo


if __name__ == "__main__":
    main()


def oos_tables(site):
    """Same tables for the out-of-sample hindcast (published map files; valid 10/14..11/24, final truth only)."""
    import base64
    from pathlib import Path
    from scripts.s115l_truth import truth
    site = Path(site)
    REG = S.regions()
    regs = [r for r in np.unique(REG) if r]
    inp = np.load(C.PROCESSED / "shadow_hindcast_inputs.npz")
    dec = lambda s: np.frombuffer(base64.b64decode(s), np.uint8).reshape(grid.NY, grid.NX)
    prob = lambda f: (lambda e: np.where(e == 255, np.nan, e / 100))(dec(f["grid"]).astype(float))
    runs = sorted(r["init"] for r in json.loads((site / "inits.json").read_text())["runs"])
    PRE, REC = {}, {}
    for s in runs:
        rec = json.loads((site / f"{s}.json").read_text())
        for d, dd in rec["days"].items():
            if "fg_imp_pre" in dd["fields"]:
                v = int(f"{dt.date(int(s[:4]), int(s[4:6]), int(s[6:])) + dt.timedelta(days=int(d) - 1):%Y%m%d}")
                PRE[(v, int(d))] = prob(dd["fields"]["fg_imp_pre"])
                REC[(v, int(d))] = (s, dd)
    cands, rd = [], []
    for (v, d), (s, dd) in sorted(REC.items()):
        vd = dt.date(v // 10000, v // 100 % 100, v % 100)
        if vd > dt.date(2026, 11, 24):
            continue
        y, tag = truth(vd)
        if y is None or not tag.startswith("final"):
            continue
        pre, fin = PRE[(v, d)], prob(dd["fields"]["fg_imp"])
        raw = prob(dd["fg"]) if isinstance(dd.get("fg"), dict) else None
        aifs = inp[f"{s}_{d}_aifs_in"] if f"{s}_{d}_aifs_in" in inp.files else (aifs_day45(s, d) if d >= 4 else None)
        d30 = inp[f"{s}_d30"] if f"{s}_d30" in inp.files else None
        w = dd.get("wpc", {}).get("08Z")
        wc = dec(w["grid"]) if w else None
        cf = S.cat_of(np.nan_to_num(fin, nan=0)); cf[~np.isfinite(fin)] = 0
        if wc is not None:
            for r in regs:
                rm = (REG == r) & np.isfinite(fin)
                sM, sW = rm & (cf >= 3), rm & (wc >= 3)
                rd.append(dict(valid=v, day=d, region=r, ml_n=int(sM.sum()), ml_hit=int(y[sM].sum()),
                               wpc_n=int(sW.sum()), wpc_hit=int(y[sW].sum())))
        c1 = _small(pre, 0.15, 0.40, 0.149, 15, 60.0)
        q1 = np.nan_to_num(c1, nan=0.0)
        m = (q1 >= 0.40) & L
        if not m.any():
            continue
        b = grid.points_within(grid.LAT2D[m], grid.LON2D[m], km=60.0) & L
        lab, n = ndi.label(b, structure=np.ones((3, 3)))
        gi = 0
        for k in range(1, n + 1):
            g = (lab == k) & m
            if not g.any() or g.sum() >= 20 or q1[g].max() >= 0.70 or (np.nan_to_num(fin)[g] >= 0.40).any():
                continue
            rr = REG[g]
            reg = pd.Series(rr[rr != ""]).mode()
            row = dict(valid=v, day=d, gid=gi, init=s, cool=(v // 100 % 100) in COOL,
                       wpc_mdt=bool(wc is not None and ((wc >= 3) & L).any()),
                       wpc_here=bool(wc is not None and (wc[grid.points_within(grid.LAT2D[g], grid.LON2D[g], km=60.0)] >= 3).any()),
                       hits=int(y[g].sum()), **feats(g, c1, raw if raw is not None else c1, aifs, None, PRE.get((v, d + 1)), d30),
                       **ens_feats(g, s, d))
            for r in regs:
                kk = int((g & (REG == r)).sum())
                if kk:
                    row[f"n_{r}"] = kk
                    row[f"h_{r}"] = int((g & (REG == r) & y).sum())
            row["region"] = reg.iloc[0] if len(reg) else ""
            cands.append(row)
            gi += 1
    cd = pd.DataFrame(cands)
    cd = cd.fillna({c: 0 for c in cd.columns if c.startswith(("n_", "h_"))})
    return cd, pd.DataFrame(rd)
