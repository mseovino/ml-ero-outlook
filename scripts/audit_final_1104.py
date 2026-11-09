"""AUDIT_CASES.md: score the logged cases valid 10/31 - 11/04 on final UFVS (coverage) and impacts (FFW | UFVS report
layers | IEM flood LSRs), per lead, ours vs WPC 08Z.   python -m scripts.audit_final_1104 -> output/audit_final_1104.txt
"""
import datetime as dt
import io
import zipfile

import numpy as np
import requests
import shapefile
from scipy.ndimage import binary_dilation

from ero import config as C, grid, provisional, ufvs
from scripts.live_twotruth import IEM, ffw_grids
from scripts.viewer import wpc_for

THR = [0.05, .15, .40, .70]
NAMES = ["none", "MRGL", "SLGT", "MDT", "HIGH"]
L = grid.land_mask()
LIVE = C.OUTPUT / "live"
# (valid, label, lat0, lat1, lon0, lon1)
BOXES = [
    ("20261031", "S Mississippi (Poplarville)", 30.5, 31.5, -90.5, -89.0),
    ("20261031", "central Louisiana (Turkey Creek)", 30.5, 31.5, -93.0, -92.0),
    ("20261031", "Sierra foothills", 36.5, 38.5, -121.0, -118.5),
    ("20261031", "southern Nevada", 36.0, 37.5, -115.5, -114.0),
    ("20261031", "LA basin", 33.5, 34.5, -118.5, -117.5),
    ("20261101", "SE FL coast", 25.0, 27.3, -80.9, -79.9),
    ("20261101", "FL east coast (Palm Bay 1st period)", 26.5, 29.5, -81.5, -79.8),
    ("20261101", "SW Colorado", 36.5, 38.5, -109.0, -106.5),
    ("20261101", "central Arizona", 33.0, 35.5, -113.0, -110.5),
    ("20261101", "N MS / AL / TN", 33.5, 35.5, -90.0, -86.0),
    ("20261102", "Kansas City", 38.5, 40.0, -96.0, -94.0),
    ("20261102", "SE KS / NE OK / SW MO", 36.0, 38.5, -97.0, -94.0),
    ("20261102", "E OK / N TX / AR", 33.0, 36.0, -97.5, -94.0),
    ("20261102", "Dakotas / N MN", 43.0, 49.0, -104.0, -92.0),
    ("20261102", "SD/MN (E) cells", 45.0, 45.5, -96.5, -96.0),
    ("20261102", "SE FL coast", 25.0, 27.3, -80.9, -79.9),
    ("20261102", "FL east coast (Palm Bay 2nd period)", 26.5, 29.5, -81.5, -79.8),
    ("20261103", "W KY / middle TN (WPC D3 Slight)", 35.5, 37.5, -89.0, -86.5),
    ("20261103", "Mid-South LA/MS/AR (our D3 Slight)", 32.0, 35.5, -92.5, -89.0),
    ("20261103", "middle TN / N MS / N AL", 34.0, 37.0, -89.0, -86.0),
    ("20261104", "middle TN (Nashville Moderate)", 35.0, 37.0, -88.0, -85.5),
    ("20261104", "north GA (Blue Ridge)", 34.5, 35.5, -85.0, -83.5),
]


def d(s):
    return dt.datetime.strptime(s, "%Y%m%d").date()


def layers(v):
    out = {}
    for k in ufvs.LAYERS:
        g = None
        for base in (ufvs.RAW_DIR, provisional.PRELIM_UFVS):
            sv, ufvs.RAW_DIR = ufvs.RAW_DIR, base
            try:
                g = ufvs._rasterize_day(v, [k])
            finally:
                ufvs.RAW_DIR = sv
            if g is not None:
                break
        out[k] = (np.zeros_like(L) if g is None else g) & L
    return out


def iem_lsr(v):
    s = dt.datetime.combine(v, dt.time(12))
    e = s + dt.timedelta(days=1)
    r = requests.get("https://mesonet.agron.iastate.edu/geojson/lsr.geojson",
                     params=dict(sts=f"{s:%Y%m%d%H%M}", ets=f"{e:%Y%m%d%H%M}"), timeout=300)
    q = [f["properties"] for f in r.json()["features"]]
    return [x for x in q if "FLOOD" in x["typetext"].upper() and "COASTAL" not in x["typetext"].upper()
            and "TIDAL" not in x["typetext"].upper()]


def iem_ffw(v):
    s = dt.datetime.combine(v, dt.time(12))
    r = requests.get(IEM, params=dict(accept="shapefile", sts=f"{s - dt.timedelta(hours=12):%Y-%m-%dT%H:%MZ}",
                                      ets=f"{s + dt.timedelta(days=1):%Y-%m-%dT%H:%MZ}",
                                      limitps=1, phenomena="FF", significance="W", limit1=1), timeout=300)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    st = next(n for n in z.namelist() if n.endswith(".shp"))[:-4]
    rd = shapefile.Reader(shp=io.BytesIO(z.read(st + ".shp")), dbf=io.BytesIO(z.read(st + ".dbf")),
                          shx=io.BytesIO(z.read(st + ".shx")))
    nm = [f[0] for f in rd.fields[1:]]
    t = lambda x: dt.datetime.strptime(x, "%Y%m%d%H%M")
    out = []
    for sr in rd.iterShapeRecords():
        rec = dict(zip(nm, sr.record))
        b = sr.shape.bbox
        try:
            if not (t(rec["POLY_BEG"]) < s + dt.timedelta(days=1) and t(rec["POLY_END"]) > s):
                continue
        except Exception:
            continue
        out.append(dict(rec, lat=(b[1] + b[3]) / 2, lon=(b[0] + b[2]) / 2))
    return out, nm


def main():
    rep = open(C.OUTPUT / "audit_final_1104.txt", "w", encoding="utf-8")

    def log(s=""):
        rep.write(s + "\n"); rep.flush(); print(s, flush=True)
    log("Final-UFVS scoring of the AUDIT_CASES entries valid 10/31 - 11/04 "
        "(coverage = UFVS; impacts = FFW | UFVS report layers | IEM flood LSRs).")
    log("Cells: 0.5-deg land cells with centers inside the box. Hit = share of forecast cells with an observation; "
        "'+1' = within one cell.")
    for vs in sorted({b[0] for b in BOXES}):
        v = d(vs)
        t = provisional.truth(v)
        lay = layers(v)
        cov = t["obs"] & L
        ffw = ffw_grids([v])[v] & L
        lsr = iem_lsr(v)
        lg = (grid.points_within(np.array([x["lat"] for x in lsr]), np.array([x["lon"] for x in lsr])) & L) \
            if lsr else np.zeros_like(L)
        rp = lay["LSRFLASH"] | lay["LSRREG"] | lay["USGS"]
        imp = ffw | rp | lg
        ffws, fields = iem_ffw(v)
        log(f"\n=== valid 12Z {v:%m/%d} - 12Z {v + dt.timedelta(days=1):%m/%d}: {t['source']} | CONUS coverage cells "
            f"{cov.sum()} (ST4>FFG {lay['ST4gFFG'].sum()}, ST4>ARI {lay['ST4gARI'].sum()}, LSRFLASH {lay['LSRFLASH'].sum()}, "
            f"LSRREG {lay['LSRREG'].sum()}, USGS {lay['USGS'].sum()}); impact cells {imp.sum()} (FFW {ffw.sum()}, "
            f"IEM flood LSR {len(lsr)} -> {lg.sum()} cells); FFW fields {fields}")
        fc = {}
        for lead in (1, 2, 3, 4, 5):
            run = f"{v - dt.timedelta(days=lead - 1):%Y%m%d}"
            f = LIVE / run / f"day{lead}_modelb20.npz"
            if f.exists():
                fc[("ours", lead)] = (run, np.load(f)["prob"])
            w = wpc_for(run)
            if w is not None and w.get(lead) is not None:
                fc[("WPC08Z", lead)] = (run, np.asarray(w[lead]))
        log("  CONUS (area / coverage obs inside / impact cells inside):")
        for lead in (1, 2, 3):
            s = []
            for who in ("ours", "WPC08Z"):
                if (who, lead) not in fc:
                    s.append(f"{who} n/a")
                    continue
                x = fc[(who, lead)][1]
                c = np.searchsorted(THR, x, side="right") if who == "ours" else x
                for lv in (2, 3):
                    m = (c >= lv) & L
                    s.append(f"{who} {NAMES[lv]}+ {m.sum()} / {(cov & m).sum()} / {(imp & m).sum()}")
            log(f"   D{lead}: " + " | ".join(s))
        covd = binary_dilation(cov, np.ones((3, 3)))
        impd = binary_dilation(imp, np.ones((3, 3)))
        for (vb, lab, a0, a1, o0, o1) in BOXES:
            if vb != vs:
                continue
            B = L & (grid.LAT2D >= a0) & (grid.LAT2D <= a1) & (grid.LON2D >= o0) & (grid.LON2D <= o1)
            fb = [x for x in ffws if a0 - .5 <= x["lat"] <= a1 + .5 and o0 - .5 <= x["lon"] <= o1 + .5]
            emer = sum(1 for x in fb if str(x.get("EMERGENC", x.get("IS_EMERGE", ""))).upper() in ("T", "TRUE", "1", "Y"))
            lb = [x for x in lsr if a0 - .25 <= x["lat"] <= a1 + .25 and o0 - .25 <= x["lon"] <= o1 + .25]
            log(f"\n  [{lab}] {a0}-{a1}N {-o0}-{-o1}W, {B.sum()} land cells | coverage obs {(cov & B).sum()} "
                f"(FFG {(lay['ST4gFFG'] & B).sum()}, ARI {(lay['ST4gARI'] & B).sum()}, reports {(rp & B).sum()}) | "
                f"impact cells {(imp & B).sum()} | FFW polygons {len(fb)} (emergency {emer}) | flood LSRs {len(lb)}")
            for (who, lead), (run, x) in sorted(fc.items(), key=lambda z: (z[0][1], z[0][0])):
                c = np.searchsorted(THR, x, side="right") if who == "ours" else x
                mx = (f" max {np.nanmax(np.where(B, x, 0)):.2f}" if who == "ours"
                      else f" max {NAMES[int(np.max(np.where(B, c, 0)))]}")
                s = []
                for lv in (1, 2, 3, 4):
                    m = (c == lv) & B
                    if m.sum():
                        s.append(f"{NAMES[lv]} {m.sum()}: cov {cov[m].mean():.2f} (+1 {covd[m].mean():.2f}) "
                                 f"imp {imp[m].mean():.2f} (+1 {impd[m].mean():.2f})")
                m = (c >= 2) & B
                s.append(f"POD SLGT+ cov {(cov & m).sum()}/{(cov & B).sum()} imp {(imp & m).sum()}/{(imp & B).sum()}")
                log(f"    D{lead} {who:6s} ({run}){mx}: " + "; ".join(s))
            for x in sorted(lb, key=lambda q: q["valid"])[:12]:
                log(f"      LSR {x['valid'][5:16]} {x['wfo']} {x['typetext']} {x['city']}, {x['state']}: "
                    f"{str(x.get('remark', ''))[:110]}")
            for x in fb[:8]:
                log(f"      FFW {x.get('WFO')} {x.get('ISSUED')}-{x.get('EXPIRED')} ({x['lat']:.2f}, {x['lon']:.2f}) "
                    f"{x.get('EMERGENC', '')}")
    rep.close()


if __name__ == "__main__":
    main()
