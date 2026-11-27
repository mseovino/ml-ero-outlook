"""One-time builder for the interactive map's static overlays (committed to scripts/map_assets/, copied to the site by
scripts/map_export.py): state / province lines, country borders, coastlines and major-city labels from Natural Earth,
simplified for the web.   python -m scripts.map_assets_build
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


def main():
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
