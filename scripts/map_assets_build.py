"""One-time builder for the interactive map's static overlays (committed to scripts/map_assets/, copied to the site by
scripts/map_export.py): state / province lines, country borders, coastlines and major-city labels from Natural Earth,
simplified for the web.   python -m scripts.map_assets_build
NWS office (CWA) boundaries + labels from data/raw/nws_cwa:   python -m scripts.map_assets_build cwa
"""
import json
from pathlib import Path

import cartopy.io.shapereader as shpreader
from shapely.geometry import box, mapping

OUT = Path(__file__).with_name("map_assets")
BBOX = box(-135, 18, -55, 56)  # CONUS plus neighbors


def lines(res, cat, name, tol, keep=lambda r: True):
    feats = []
    for rec in shpreader.Reader(shpreader.natural_earth(res, cat, name)).records():
        if not keep(rec.attributes):
            continue
        g = rec.geometry.intersection(BBOX)
        if g.is_empty:
            continue
        g = g.simplify(tol, preserve_topology=False)
        feats.append({"type": "Feature", "properties": {}, "geometry": mapping(g)})
    return feats


def rnd(o, nd=3):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, (list, tuple)):
        return [rnd(x, nd) for x in o]
    if isinstance(o, dict):
        return {k: rnd(v, nd) for k, v in o.items()}
    return o


def cwa():
    """NWS forecast-office (CWA) boundaries, CONUS: shared edges merged into lines, plus a label point per office."""
    from shapely import unary_union
    from scripts.office_scale import cwas
    C_ = cwas()
    from shapely import line_merge
    from shapely.geometry import MultiPolygon, Polygon

    def web(g):   # drop islands under ~0.02 sq deg and holes, then simplify (the full coastline detail is ~4 MB)
        ps = [q for q in (g.geoms if g.geom_type == "MultiPolygon" else [g]) if q.area > 0.02]
        return MultiPolygon([Polygon(q.exterior) for q in ps]).simplify(0.03)
    edges = line_merge(unary_union([web(g).boundary for _, g in C_]))
    labels = []
    for c, g in C_:
        p = g.representative_point()
        labels.append([c, round(p.y, 2), round(p.x, 2)])
    geo = {"lines": {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": mapping(edges)}]},
           "labels": sorted(labels)}
    (OUT / "cwa.json").write_text(json.dumps(rnd(geo), separators=(",", ":")), encoding="utf-8")
    print(f"cwa.json: {len(labels)} offices, {(OUT / 'cwa.json').stat().st_size / 1e3:.0f} kB")


def main():
    import sys
    if sys.argv[1:] == ["cwa"]:
        return cwa()
    OUT.mkdir(exist_ok=True)
    states = lines("50m", "cultural", "admin_1_states_provinces_lines", 0.01,
                   keep=lambda a: a.get("ADM0_A3", a.get("adm0_a3", "")) in ("USA", "CAN", "MEX"))
    countries = lines("50m", "cultural", "admin_0_boundary_lines_land", 0.01)
    coast = lines("50m", "physical", "coastline", 0.01)
    geo = {"states": {"type": "FeatureCollection", "features": states},
           "countries": {"type": "FeatureCollection", "features": countries},
           "coast": {"type": "FeatureCollection", "features": coast}}
    (OUT / "bounds.json").write_text(json.dumps(rnd(geo), separators=(",", ":")), encoding="utf-8")
    cities = []
    for rec in shpreader.Reader(shpreader.natural_earth("10m", "cultural", "populated_places_simple")).records():
        a = rec.attributes
        if a.get("adm0_a3") not in ("USA", "CAN", "MEX"):
            continue
        x, y = rec.geometry.x, rec.geometry.y
        if not BBOX.contains(rec.geometry):
            continue
        pop = int(a.get("pop_max") or 0)
        if pop < 60000:
            continue
        cities.append({"n": a.get("name"), "lat": round(y, 3), "lon": round(x, 3), "p": pop,
                       "c": 1 if a.get("adm0cap") else 0})
    cities.sort(key=lambda c: -c["p"])
    (OUT / "cities.json").write_text(json.dumps(cities, separators=(",", ":")), encoding="utf-8")
    for f in ("bounds.json", "cities.json"):
        print(f, f"{(OUT / f).stat().st_size / 1e3:.0f} kB")
    print("cities", len(cities), "state features", len(states))


if __name__ == "__main__":
    main()
