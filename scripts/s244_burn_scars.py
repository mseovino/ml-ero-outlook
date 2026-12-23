"""Section 244: burn scars in the West as a last step (VALIDATION.md 244, pre-registered).
    V2A_TAG=2run python -m scripts.s244_burn_scars pull | grid | gate | steps B|O u|i | score Bu|Bi|Ou|Oi
pull   public wildfire perimeters (WFIGS; interagency history) of 1,000 acres or more -> data/raw/fires/*.json
grid   share of each 0.5-deg cell burned, per fire -> data/processed/s244/fires.npz"""
import os

os.environ.setdefault("V2A_TAG", "2run")
import datetime as dt
import json
import sys
import time

import numpy as np

from ero import config as C, grid
from scripts.s239_sofar import apply, table

PR, RAW = C.PROCESSED, C.RAW / "fires"
D = PR / "s244"
for q in (D, RAW):
    q.mkdir(parents=True, exist_ok=True)
L = grid.land_mask()
WEST = L & (grid.LON2D < -104)
sea = lambda v: "w" if v // 100 % 100 in (6, 7, 8, 9) else "c"
URL = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/{}/FeatureServer/0/query"
SETS = {"wfigs": ("WFIGS_Interagency_Perimeters", "poly_GISAcres>=1000", "poly_IncidentName,poly_GISAcres,poly_FeatureCategory,attr_FireDiscoveryDateTime,poly_PolygonDateTime,poly_DateCurrent,attr_POOState,attr_IncidentTypeCategory"),
        "history": ("InterAgencyFirePerimeterHistory_All_Years_View", "GIS_ACRES>=1000 AND FIRE_YEAR_INT>=2013 AND FIRE_YEAR_INT<=2025", "*")}


def pull():
    import requests
    for n, (svc, where, fields) in SETS.items():
        out, off = [], 0
        while True:
            r = requests.get(URL.format(svc), params=dict(where=where, outFields=fields, outSR=4326, f="geojson", maxAllowableOffset=.002, geometryPrecision=4, orderByFields="OBJECTID", resultOffset=off, resultRecordCount=200),
                             headers={"User-Agent": "ero-briefing-client"}, timeout=90)
            j = r.json()
            if "features" not in j:
                raise SystemExit(f"{n} at {off}: {str(j)[:200]}")
            out += j["features"]
            off += len(j["features"])
            if len(j["features"]) == 0 or (len(j["features"]) < 200 and not j.get("exceededTransferLimit") and not j.get("properties", {}).get("exceededTransferLimit")):
                break
            time.sleep(.3)
        (RAW / f"{n}.json").write_text(json.dumps(out), encoding="utf-8")
        print(n, len(out), "perimeters", round((RAW / f"{n}.json").stat().st_size / 1e6, 1), "MB", flush=True)


def build():
    """Per fire: start day and the share of every cell it touches. History perimeters carry only a year: 15 July is used."""
    from shapely import STRtree, area, box, intersection
    from shapely.errors import GEOSException
    from shapely.geometry import shape
    from shapely.validation import make_valid
    B = np.array([box(lo - .25, la - .25, lo + .25, la + .25) for la, lo in zip(grid.LAT2D.ravel(), grid.LON2D.ravel())])
    T, day_, cell, share, src, fixed = STRtree(B), [], [], [], [], []
    for k, n in enumerate(SETS):
        for f in json.loads((RAW / f"{n}.json").read_text(encoding="utf-8")):
            q = f["properties"]
            if f["geometry"] is None or (n == "wfigs" and q["attr_IncidentTypeCategory"] == "RX"):
                continue
            if n == "wfigs":
                t = q["attr_FireDiscoveryDateTime"]
                d = dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).date() if t else None
            else:
                d = dt.date(q["FIRE_YEAR_INT"], 7, 15)
            if d is None:
                continue
            try:
                g = make_valid(shape(f["geometry"]))
            except GEOSException:                            # broken after simplification: rebuild from its rings
                g = shape(f["geometry"]).buffer(0)
                fixed.append((q.get("poly_IncidentName") or q.get("INCIDENT"), round(q.get("poly_GISAcres") or q.get("GIS_ACRES")), round(float(g.area) * 247.1 * 111.2 ** 2 * np.cos(np.radians(g.centroid.y))) if not g.is_empty else 0))
            i = T.query(g, predicate="intersects")
            a = area(intersection(B[i], g)) / .25
            for c, x in zip(i[a > 0], a[a > 0]):
                day_.append(d.toordinal()), cell.append(c), share.append(x), src.append(k)
    np.savez_compressed(D / "fires.npz", day=np.array(day_), cell=np.array(cell), share=np.array(share, np.float32), src=np.array(src))
    print(len(day_), "fire-cells; rebuilt outlines (name, acres listed, acres rebuilt):", fixed)


_F = {}


def scar(v, arm):
    """Signal on the full grid for ERO day v. B: fires that started 14 days to 3 years earlier; O: 8 to 11 years earlier."""
    if not _F:
        z = np.load(D / "fires.npz")
        _F.update({k: z[k] for k in z.files})
    t = dt.datetime.strptime(str(v), "%Y%m%d").date()
    a, b, k = (t.replace(year=t.year - 3), t - dt.timedelta(days=14), 0) if arm == "B" else (t.replace(year=t.year - 11), t.replace(year=t.year - 8), 1)
    m = (_F["src"] == k) & (_F["day"] >= a.toordinal()) & (_F["day"] < b.toordinal())
    return np.clip(np.bincount(_F["cell"][m], weights=_F["share"][m], minlength=L.size), 0, 1).reshape(L.shape)


def gate():
    """Enough cases? Reports over scars, and how often scars flood against the outlook, by level (West)."""
    z, F = np.load(PR / "s238" / "maps_T_s0.npz"), {int(k): g for k, g in np.load(PR / "s200" / "flash.npz").items()}
    from scripts.s200_score import truth
    W, n = truth()[2], 0
    P, S, O, Y, I = [], [], [], [], []
    for v in sorted(int(k[:-2]) for k in z.files if k.endswith("_1")):
        if v not in W:
            continue
        fl = F.get(v, np.zeros_like(L)).astype(bool)
        P.append(z[f"{v}_1"][WEST]), S.append(scar(v, "B")[WEST]), O.append(scar(v, "O")[WEST]), Y.append(fl[WEST]), I.append((fl | W[v].astype(bool))[WEST])
    P, S, O, Y, I = map(np.concatenate, (P, S, O, Y, I))
    print(f"cell-days with a scar share of 1% or more: {(S >= .01).sum()}, with a flash flood report {(Y & (S >= .01)).sum()}, with a warning or report {(I & (S >= .01)).sum()}; healed scars: {(O >= .01).sum()}, {(Y & (O >= .01)).sum()}, {(I & (O >= .01)).sum()}")


def truths():
    from scripts.s200_score import truth
    _, UR, W = truth()
    F = {int(k): g.astype(bool) for k, g in np.load(PR / "s200" / "flash.npz").items()}
    return UR, W, F


def steps(arm, fit):
    z, (UR, W, F), out, st = np.load(PR / "s238" / "maps_T_s0.npz"), truths(), {}, {}
    Y = {v: UR[v].astype(bool) if fit == "u" else W[v].astype(bool) | F.get(v, np.zeros_like(L)) for v in UR if v in W}
    for d in range(1, 6):
        V = [v for v in sorted(int(k[:-2]) for k in z.files if k.endswith(f"_{d}")) if v in Y]
        p, y, x = np.stack([z[f"{v}_{d}"][WEST] for v in V]).astype(float), np.stack([Y[v][WEST] for v in V]).astype(float), np.stack([np.log1p(100 * scar(v, arm)[WEST]) for v in V])[None]
        mo, se = np.array([v // 100 for v in V]), np.array([sea(v) for v in V])
        for m in np.unique(mo):
            own = mo == m
            tr = (mo != m) & (se == se[own][0])
            t = table(p[tr], x[:, tr], y[tr])
            st.setdefault(f"D{d}{se[own][0]}", []).append(float(t[1][0]))
            for v, q in zip(np.array(V)[own], apply(p[own], x[:, own], t)):
                g = z[f"{v}_{d}"].astype(np.float32).copy()
                g[WEST] = q
                out[f"{v}_{d}"] = g
    np.savez_compressed(D / f"maps_{arm}{fit}.npz", **out)
    print(arm, fit, len(out), "maps; strengths", " ".join(f"{k} {np.mean(b):+.2f} ({min(b):+.2f}, {max(b):+.2f})" for k, b in st.items()), flush=True)


def score(arm):
    from scripts.s124_pp import pp_backtest
    from scripts.s225_scorecard import card
    a, b, (UR, W, F), out = np.load(PR / "s238" / "maps_T_s0.npz"), np.load(D / f"maps_{arm}.npz"), truths(), []
    ks = sorted(tuple(map(int, k.split("_"))) for k in b.files)
    P = {int(v): np.where(x > 4, 0, x) for v, x in pp_backtest(sorted({k[0] for k in ks})).items()}
    ks = [k for k in ks if k[0] in P and k[0] in W]
    A, B = ({k: z[f"{k[0]}_{k[1]}"] for k in ks} for z in (a, b))
    for nm, days in (("Days 1-3", (1, 2, 3)), ("Days 4-5", (4, 5))):
        for h in ("all", "w", "c"):
            K = [k for k in ks if k[1] in days and h in ("all", sea(k[0]))]
            card(f"{arm} {nm}, {dict(all='all', w='warm', c='cool')[h]}", {k: A[k] for k in K}, B, P, UR, W, out)
            out.append("   West only: " + "; ".join(f"{n} Brier {sum(((np.nan_to_num(B[k]) - T(k[0]))[WEST & (A[k] < .40)] ** 2).sum() for k in K) / sum(((np.nan_to_num(A[k]) - T(k[0]))[WEST & (A[k] < .40)] ** 2).sum() for k in K) - 1:+.2%}"
                       for n, T in (("reports alone", lambda v: F.get(v, np.zeros_like(L))), ("warnings or reports", lambda v: F.get(v, np.zeros_like(L)) | W[v].astype(bool)), ("UFVS + reports", lambda v: UR[v].astype(bool)))))
            t = np.zeros((2, 2, 3))
            for k in K:
                for j, G in enumerate((A[k], B[k])):
                    f = (np.nan_to_num(G) >= .15) & WEST
                    for i, y in enumerate(((P[k[0]] >= 2) & WEST, W[k[0]].astype(bool) & WEST)):
                        t[j, i] += (f & y).sum(), (f & ~y).sum(), (~f & y).sum()
            c = t[..., 0] / t.sum(-1)
            out.append(f"   West only SLGT+: PP {c[0, 0]:.3f} -> {c[1, 0]:.3f} | warnings {c[0, 1]:.3f} -> {c[1, 1]:.3f}")
    print("\n".join(out), flush=True)
    (C.OUTPUT / f"s244_{arm}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"pull": pull, "grid": build, "gate": gate, "steps": steps, "score": score}[sys.argv[1]](*sys.argv[2:])
