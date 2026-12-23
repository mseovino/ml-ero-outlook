"""One-time builder for the interactive map's static overlays (committed to scripts/map_assets/, copied to the site by
scripts/map_export.py): state / province lines, country borders, coastlines (Natural Earth 10m, simplified .002 deg)
and major-city labels from Natural Earth.   python -m scripts.map_assets_build
NWS office (CWA) boundaries + labels from data/raw/nws_cwa:   python -m scripts.map_assets_build cwa
Land, lakes and county lines of the map's own basemap (2026-12-23, replaces the web tiles):   python -m scripts.map_assets_build base
"""
import json
from pathlib import Path

import cartopy.io.shapereader as shpreader
from shapely.geometry import box, mapping, shape

OUT = Path(__file__).with_name("map_assets")
BBOX = box(-135, 18, -55, 56)  # CONUS plus neighbors


def lines(res, cat, name, tol, keep=lambda r: True, clip=BBOX):
    feats = []
    for rec in shpreader.Reader(shpreader.natural_earth(res, cat, name)).records():
        if not keep(rec.attributes):
            continue
        g = rec.geometry.intersection(clip)
        if g.is_empty:
            continue
        g = g.simplify(tol, preserve_topology=False)
        feats.append({"type": "Feature", "properties": {}, "geometry": mapping(g)})
    return feats


def shared_edges(tol=0.002):
    """10m state/province and international land lines (2026-12-09: the 50m lines looked coarse when zoomed in): the
    shared edges of Natural Earth 10m admin-1 polygons (USA/CAN/MEX), same country -> states, different -> countries."""
    from shapely import STRtree, line_merge, unary_union
    from shapely.geometry import LineString, MultiLineString
    recs = [(r.attributes.get("adm0_a3"), r.geometry.buffer(0))
            for r in shpreader.Reader(shpreader.natural_earth("10m", "cultural", "admin_1_states_provinces_lakes")).records()
            if r.attributes.get("adm0_a3") in ("USA", "CAN", "MEX") and r.geometry.intersects(BBOX)]
    tree = STRtree([g for _, g in recs])
    out = {True: [], False: []}

    def segs(e):
        if isinstance(e, (LineString, MultiLineString)):
            return [e]
        return [x for x in getattr(e, "geoms", []) if isinstance(x, (LineString, MultiLineString))]
    for i, (a, g) in enumerate(recs):
        for j in tree.query(g):
            if j > i:
                out[a == recs[j][0]] += segs(g.boundary.intersection(recs[j][1].boundary))
    fc = lambda L: {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                    "geometry": mapping(line_merge(unary_union(L)).intersection(BBOX).simplify(tol))}]}
    return fc(out[True]), fc(out[False])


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


def base():
    """base.json: the lower 48, neighboring land and lakes as polygons; counties.json: county lines (loaded from zoom 6)."""
    from shapely import line_merge, unary_union
    from shapely.geometry import MultiPolygon
    parts = lambda g: [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"]
    read = lambda cat, name: shpreader.Reader(shpreader.natural_earth("10m", cat, name)).records()
    wide, near = box(-175, 2, -25, 78), box(-131, 21, -61, 53)

    def polys(name, amin, clip):
        return [p for r in read("physical", name) for p in parts(r.geometry.buffer(0).intersection(clip)) if p.area >= amin]

    def simple(g, tol, amin):
        return [q for p in parts(g) if p.area >= amin for q in parts(p.simplify(tol).buffer(0))]
    us = unary_union([r.geometry.buffer(0) for r in read("cultural", "admin_1_states_provinces_lakes")
                      if r.attributes.get("adm0_a3") == "USA" and r.attributes.get("name") not in ("Alaska", "Hawaii")])
    land = unary_union(polys("land", 0.02, wide)).difference(us.buffer(0.004))
    close = us.buffer(0.3)
    lakes = unary_union([p for p in polys("lakes", 0.03, wide) + polys("lakes_north_america", 0.06, near)
                         if p.area >= 1.5 or p.intersects(close)])   # far from the U.S. only the big ones
    far = land.difference(box(-130.9, 21.1, -61.1, 52.9))            # coarser away from the U.S.; overlaps the near part, so no seam
    geo = {"us": us, "land": None, "lakes": lakes}
    geo["us"], geo["lakes"] = MultiPolygon(simple(us, 0.006, 0.002)), MultiPolygon(simple(lakes, 0.006, 0.03))
    geo["land"] = MultiPolygon(parts(unary_union(simple(land.intersection(near), 0.012, 0.02) + simple(far, 0.05, 0.4))))
    (OUT / "base.json").write_text(json.dumps(rnd({k: mapping(v) for k, v in geo.items()}), separators=(",", ":")), encoding="utf-8")
    cs = [g for g in (r.geometry.buffer(0) for r in read("cultural", "admin_2_counties_lakes")) if g.intersects(box(-125.5, 24, -66, 50))]
    e = line_merge(unary_union([g.boundary for g in cs]).simplify(0.006))
    (OUT / "counties.json").write_text(json.dumps(rnd(mapping(e)), separators=(",", ":")), encoding="utf-8")
    for f in ("base.json", "counties.json"):
        print(f, f"{(OUT / f).stat().st_size / 1e3:.0f} kB")


def main():
    import sys
    if sys.argv[1:] == ["cwa"]:
        return cwa()
    if sys.argv[1:] == ["base"]:
        return base()
    OUT.mkdir(exist_ok=True)
    states, countries = shared_edges()
    coast = [f for f in lines("10m", "physical", "coastline", 0.006, clip=box(-129, 22, -62, 51.5))
             if shape(f["geometry"]).length > 0.15]   # 10m coast near CONUS only (the full box was 630 kB: arctic islands, fjords)
    geo = {"states": states, "countries": countries,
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
                       "c": 1 if a.get("adm0cap") else 0, **({"s": a.get("adm1name")} if a.get("adm0_a3") == "USA" else {})})   # s = state, U.S. only
    cities.sort(key=lambda c: -c["p"])
    (OUT / "cities.json").write_text(json.dumps(cities, separators=(",", ":")), encoding="utf-8")
    for f in ("bounds.json", "cities.json"):
        print(f, f"{(OUT / f).stat().st_size / 1e3:.0f} kB")
    print("cities", len(cities), "state features", len(states))
    base()


if __name__ == "__main__":
    main()
