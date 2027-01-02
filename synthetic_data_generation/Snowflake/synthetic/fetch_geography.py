#!/usr/bin/env python3
"""Fetch the outlines the world model places points in, and the countries' label points.

Usage:
    uv run --with shapely --with pyarrow --with duckdb python3 synthetic/fetch_geography.py [--refresh]

Writes four files into synthetic/reference/ and their rows in sources.csv:
  municipality_areas.csv  the 308 municipal outlines (CAOP, through geoapi.pt), simplified to
                          about 50 m, each with an anchor point on its land: the seat, or the
                          nearest point 50 m inland when the seat sits on the coastline or in water;
  municipality_land.csv   the land of each municipality: its full-detail outline less the water
                          Overture Maps maps in it (the sea, bays and straits, and lakes, lagoons,
                          rivers and reservoirs of 5 ha or more, from OpenStreetMap), simplified the
                          same way. CAOP outlines take in estuaries, lagoons and the border rivers;
                          the world model places every point on this land;
  district_areas.csv      the 18 districts and the two autonomous regions, merged from the
                          full-detail municipal outlines, then simplified the same way;
  country_points.csv      label points of Portugal and the roaming partner countries
                          (Natural Earth 1:50m admin-0 countries).
Outlines are MULTIPOLYGON WKT in WGS84 with the outer rings counter-clockwise and 5 decimals
(about 1 m). Responses are cached in build/geography/; --refresh fetches them again (Overture's
water: about 10 minutes, read by bounding box from its public bucket with DuckDB).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, shape
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REF = os.path.join(HERE, "reference")
CACHE = os.path.join(ROOT, "build", "geography")
GEOAPI = "https://json.geoapi.pt"
NATURAL_EARTH = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
                 "ne_50m_admin_0_countries.geojson")
TOLERANCE = 0.0005      # degrees: about 55 m north-south, 43 m east-west at 39 N
GRID = 0.00001          # 5 decimals
MIN_PART_KM2 = 0.01     # islets under a hectare are dropped (never the part holding the seat)
CAOP = "CAOP (Direção-Geral do Território, CC BY 4.0) via geoapi.pt"
NE = "Natural Earth 1:50m Cultural Vectors, admin-0 countries (public domain), LABEL_X/LABEL_Y"
# Overture Maps' base water (from OpenStreetMap, ODbL): the sea and named bays and straits whatever
# their size, and inland water of 5 ha or more; not shoals, waterfalls or wastewater.
OVERTURE_RELEASE = "2026-11-18.0"
OVERTURE_WATER = f"s3://overturemaps-us-west-2/release/{OVERTURE_RELEASE}/theme=base/type=water/*"
OVERTURE = f"Overture Maps Foundation, base water, release {OVERTURE_RELEASE} (from OpenStreetMap, ODbL)"
WATER_SUBTYPES = {"ocean", "physical", "lake", "river", "reservoir", "water"}
NOT_WATER = {"shoal", "waterfall", "wastewater"}
MIN_WATER_KM2 = 0.05
BOXES = {"mainland": (-9.6, 36.9, -6.15, 42.2), "madeira": (-17.35, 32.55, -16.2, 33.15), "azores": (-31.4, 36.85, -24.9, 39.8)}


def fetch(url: str, name: str, refresh: bool):
    path = os.path.join(CACHE, name)
    if not refresh and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "snowtelco-synthetic/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.load(r)
            break
        except Exception as e:  # network hiccups: back off and retry
            if attempt == 4:
                raise SystemExit(f"{url}: {e}")
            time.sleep(2 ** attempt)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    return data


def km2(poly: Polygon) -> float:
    """Approximate area of a small polygon in km² (degrees scaled at its latitude)."""
    lat = poly.representative_point().y
    return poly.area * 111.32 * 111.32 * math.cos(math.radians(lat))


def polygons(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [p for g in getattr(geom, "geoms", []) for p in polygons(g)]


def clean(geom, keep: Point | None = None, simplify: bool = True) -> MultiPolygon:
    """Simplify (unless told not to), snap to the 5-decimal grid, drop islets, orient: a valid MULTIPOLYGON."""
    geom = shapely.make_valid(geom)
    if simplify:
        geom = geom.simplify(TOLERANCE, preserve_topology=True)
    geom = shapely.set_precision(shapely.make_valid(geom), GRID)
    parts = [p for p in polygons(geom) if km2(p) >= MIN_PART_KM2 or (keep is not None and p.buffer(TOLERANCE).contains(keep))]
    out = MultiPolygon([orient(p, sign=1.0) for p in parts])
    if out.is_empty or not out.is_valid:
        raise SystemExit("an outline came out empty or invalid after simplification")
    return out


def wkt(geom) -> str:
    return shapely.to_wkt(geom, rounding_precision=5, trim=True)


def anchor(area: MultiPolygon, seat: Point) -> tuple[Point, bool]:
    if area.contains(seat):
        return seat, True
    inner = area.buffer(-TOLERANCE)
    target = inner if not inner.is_empty else area
    p = nearest_points(target, seat)[0]
    p = Point(round(p.x, 6), round(p.y, 6))
    if not area.contains(p):
        p = area.representative_point()
    return p, False


def read_csv(name: str) -> list[dict]:
    with open(os.path.join(REF, name), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(name: str, fields: list[str], rows: list[dict]) -> None:
    with open(os.path.join(REF, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    size = os.path.getsize(os.path.join(REF, name))
    print(f"wrote reference/{name}: {len(rows)} rows, {size / 1e6:.2f} MB")


def iso_code(dicofre: str, region_type: str) -> str:
    return {"azores": "PT-20", "madeira": "PT-30"}.get(region_type, f"PT-{dicofre[:2]}")


def overture_water(refresh: bool) -> list:
    """Overture's water polygons over Portugal, Madeira and the Azores: from the cache, or read by bounding box from
    Overture's public bucket (GeoParquet, through DuckDB) and cached."""
    import duckdb  # reads GeoParquet over S3 by bounding box, and the cache
    path = os.path.join(CACHE, f"overture_water_{OVERTURE_RELEASE}_pt.parquet")
    con = duckdb.connect()
    if refresh or not os.path.exists(path):
        for s in ("INSTALL httpfs", "LOAD httpfs", "INSTALL spatial", "LOAD spatial", "SET s3_region = 'us-west-2'",
                  "SET geometry_always_xy = true"):
            con.execute(s)
        where = " OR ".join(f"(bbox.xmin < {x1} AND bbox.xmax > {x0} AND bbox.ymin < {y1} AND bbox.ymax > {y0})"
                            for x0, y0, x1, y1 in BOXES.values())
        print(f"reading Overture's water {OVERTURE_RELEASE} (about 10 minutes)", flush=True)
        con.execute(f"""COPY (
            SELECT id, subtype, class, names.primary AS name, ST_Area_Spheroid(geometry) / 1e6 AS km2, ST_AsWKB(geometry) AS wkb
            FROM read_parquet('{OVERTURE_WATER}', hive_partitioning = 1)
            WHERE ({where}) AND ST_GeometryType(geometry) IN ('POLYGON', 'MULTIPOLYGON') AND subtype <> 'human_made'
        ) TO '{path}' (FORMAT parquet)""")
    rows = con.execute(f"SELECT subtype, class, km2, wkb FROM read_parquet('{path}')").fetchall()
    keep = [shapely.make_valid(shapely.from_wkb(bytes(wkb))) for subtype, cls, area, wkb in rows
            if subtype in WATER_SUBTYPES and cls not in NOT_WATER and (subtype in ("ocean", "physical") or area >= MIN_WATER_KM2)]
    print(f"water: {len(keep)} of {len(rows)} Overture polygons kept", flush=True)
    return keep


def municipalities(refresh: bool) -> tuple[list[dict], list[dict], list[dict]]:
    names = fetch(f"{GEOAPI}/municipios", "municipios.json", refresh)
    ours = {r["dicofre"]: r for r in read_csv("municipalities.csv")}

    def one(name: str):
        return fetch(f"{GEOAPI}/municipio/{urllib.parse.quote(name)}", f"municipio_{name}.json", refresh)

    with ThreadPoolExecutor(max_workers=4) as pool:  # a free public service: keep it gentle
        records = list(pool.map(one, names))
    full: dict[str, object] = {}
    for rec in records:
        code = str(rec.get("codigoine") or rec["geojson"]["properties"]["Dicofre"]).zfill(4)
        full[code] = shapely.make_valid(shape(rec["geojson"]["geometry"]))
    missing = sorted(set(ours) - set(full))
    if missing or len(full) != 308:
        raise SystemExit(f"geoapi.pt outlines: {len(full)} municipalities, missing {missing}")
    water = overture_water(refresh)
    tree = shapely.STRtree(water)

    rows, lands, seats_off = [], [], []
    for code in sorted(ours):
        m = ours[code]
        seat = Point(float(m["longitude"]), float(m["latitude"]))
        area = clean(full[code], keep=seat)
        # the land: the full-detail outline less the water in it, simplified like the outline. Each is
        # simplified on its own, so on a coast or a border the land would reach up to 50 m past the
        # outline; it is cut to the outline, without simplifying again, so the land lies inside it.
        wet = [shapely.intersection(water[i], full[code]) for i in tree.query(full[code], predicate="intersects")]
        land = clean(shapely.difference(full[code], unary_union(wet)) if wet else full[code], keep=seat)
        land = clean(shapely.intersection(land, area), keep=seat, simplify=False)
        # the anchor is on the land and inside the outline, whichever way each was simplified
        a, is_seat = anchor(MultiPolygon(polygons(shapely.intersection(land, area))), seat)
        if not is_seat:
            seats_off.append(f"{m['municipality']} ({seat.distance(a) * 111:.1f} km)")
        area_km2 = round(sum(km2(p) for p in polygons(area)), 2)
        land_km2 = round(sum(km2(p) for p in polygons(land)), 2)
        rows.append({"dicofre": code, "municipality": m["municipality"], "district": m["district"],
                     "iso_3166_2": iso_code(code, m["region_type"]), "region_type": m["region_type"],
                     "area_km2": area_km2,
                     "anchor_latitude": round(a.y, 6), "anchor_longitude": round(a.x, 6), "anchor_is_seat": str(is_seat).lower(),
                     "vertices": shapely.get_num_coordinates(area), "wkt": wkt(area), "source": CAOP})
        lands.append({"dicofre": code, "municipality": m["municipality"], "land_km2": land_km2,
                      "water_km2": round(max(0.0, area_km2 - land_km2), 2), "vertices": shapely.get_num_coordinates(land),
                      "wkt": wkt(land), "source": f"{CAOP}, less {OVERTURE}"})
    print(f"municipalities: {len(rows)}, seats not on their simplified land: {', '.join(seats_off) or 'none'}")
    wettest = sorted(lands, key=lambda r: -r["water_km2"] / max(1.0, r["land_km2"] + r["water_km2"]))[:8]
    print("most water: " + ", ".join(f"{r['municipality']} {r['water_km2']} km2" for r in wettest))

    districts = []
    by_district: dict[str, list[str]] = {}
    for code, m in ours.items():
        by_district.setdefault(m["district"], []).append(code)
    for district in sorted(by_district):
        codes = sorted(by_district[district])
        area = clean(unary_union([full[c] for c in codes]))
        m = ours[codes[0]]
        districts.append({"district": district, "iso_3166_2": iso_code(codes[0], m["region_type"]), "region_type": m["region_type"],
                          "municipalities": len(codes), "area_km2": round(sum(km2(p) for p in polygons(area)), 2),
                          "vertices": shapely.get_num_coordinates(area), "wkt": wkt(area), "source": CAOP})
    if len(districts) != 20:
        raise SystemExit(f"expected 20 districts and autonomous regions, got {len(districts)}")
    return rows, lands, districts


def countries(refresh: bool) -> list[dict]:
    ne = fetch(NATURAL_EARTH, "ne_50m_admin_0_countries.geojson", refresh)
    wanted = {r["iso2"]: r["country"] for r in read_csv("roaming_countries.csv")}
    wanted["PT"] = "Portugal"
    found = {}
    for f in ne["features"]:
        p = f["properties"]
        iso = p.get("ISO_A2_EH") if p.get("ISO_A2_EH") not in (None, "-99") else p.get("ISO_A2")
        if iso in wanted and iso not in found:
            found[iso] = {"iso2": iso, "country": wanted[iso], "label_latitude": round(float(p["LABEL_Y"]), 5),
                          "label_longitude": round(float(p["LABEL_X"]), 5), "source": NE}
    missing = sorted(set(wanted) - set(found))
    if missing:
        raise SystemExit(f"Natural Earth has no label point for {missing}")
    return [found[k] for k in sorted(found)]


def record_sources(entries: list[dict]) -> None:
    path = os.path.join(REF, "sources.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields, rows = reader.fieldnames, list(reader)
    by_file = {e["file"]: e for e in entries}
    rows = [by_file.pop(r["file"], r) for r in rows] + list(by_file.values())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="fetch again instead of reading build/geography/")
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    today = datetime.date.today().isoformat()

    munis, lands, districts = municipalities(args.refresh)
    write_csv("municipality_areas.csv", list(munis[0]), munis)
    write_csv("municipality_land.csv", list(lands[0]), lands)
    write_csv("district_areas.csv", list(districts[0]), districts)
    points = countries(args.refresh)
    write_csv("country_points.csv", list(points[0]), points)

    moved = sum(1 for m in munis if m["anchor_is_seat"] == "false")
    water_km2 = round(sum(r["water_km2"] for r in lands), 1)
    record_sources([
        {"file": "municipality_areas.csv",
         "description": "Outlines of the 308 municipalities (concelhos) as MULTIPOLYGON WKT (WGS84), with an anchor point on the land of each",
         "source_urls": f"{GEOAPI}/municipios|{GEOAPI}/municipio/|https://www.dgterritorio.gov.pt/cartografia/cartografia-tematica/caop",
         "retrieved_on": today, "rows": len(munis),
         "notes": f"{len(munis)} rows fully sourced, 0 rows with estimate in source; CAOP outlines served by geoapi.pt, joined on the DICOFRE code; "
                  f"simplified to {TOLERANCE} degrees (about 50 m) with the topology kept, snapped to 5 decimals, islets under 1 ha dropped; "
                  f"anchor = the municipal seat of municipalities.csv, or for {moved} seats on the coast or in water the nearest point 50 m inland "
                  "on the land of municipality_land.csv (synthetic/fetch_geography.py)"},
        {"file": "municipality_land.csv",
         "description": "The land of the 308 municipalities: each CAOP outline less the water in it, as MULTIPOLYGON WKT (WGS84); "
                        "the world model places sites, addresses and the fibre plant on it",
         "source_urls": f"{GEOAPI}/municipio/|https://docs.overturemaps.org/guides/base/|{OVERTURE_WATER}",
         "retrieved_on": today, "rows": len(lands),
         "notes": f"{len(lands)} rows fully sourced, 0 rows with estimate in source; the full-detail CAOP outline less Overture Maps' base water "
                  f"(release {OVERTURE_RELEASE}, from OpenStreetMap, ODbL): the sea, bays and straits whatever their size, and lakes, lagoons, rivers "
                  f"and reservoirs of 5 ha or more; {water_km2} km2 of water in all (the Tagus and Sado estuaries, the Ria de Aveiro, the Ria Formosa, "
                  "the border rivers, Alqueva); then simplified like municipality_areas.csv (synthetic/fetch_geography.py)"},
        {"file": "district_areas.csv",
         "description": "Outlines of the 18 districts and the autonomous regions of the Azores and Madeira as MULTIPOLYGON WKT (WGS84)",
         "source_urls": f"{GEOAPI}/municipio/|https://www.dgterritorio.gov.pt/cartografia/cartografia-tematica/caop",
         "retrieved_on": today, "rows": len(districts),
         "notes": f"{len(districts)} rows fully sourced, 0 rows with estimate in source; union of the full-detail CAOP municipal outlines of each district "
                  "(the district names of municipalities.csv), then simplified like municipality_areas.csv; codes ISO 3166-2:PT (synthetic/fetch_geography.py)"},
        {"file": "country_points.csv",
         "description": "Label points of Portugal and the roaming partner countries (where a map places the country)",
         "source_urls": NATURAL_EARTH, "retrieved_on": today, "rows": len(points),
         "notes": f"{len(points)} rows fully sourced, 0 rows with estimate in source; Natural Earth admin-0 LABEL_Y/LABEL_X matched on ISO_A2_EH "
                  "(the 1:110m file has no Cape Verde or Malta) (synthetic/fetch_geography.py)"},
    ])
    print("updated reference/sources.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
