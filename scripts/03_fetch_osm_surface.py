"""
Fetch OpenStreetMap roads, parks, waterways, and key POIs via Overpass API
and rasterize:
  - public/data/shibuya/surface_params.rgba8  (gridSize x gridSize x 4 uint8: 16 MB @ 2048^2)
  - public/data/shibuya/pois.json             (key landmarks, stations, hospitals, substations)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw

from common_geo import (
    CACHE_DIR,
    GRID_SIZE,
    HALF_WORLD,
    HTTP_HEADERS,
    OUT_DIR,
    WORLD_SIZE,
    encode_surface_rgba,
    ensure_dirs,
    enu_to_grid,
    get_domain_lonlat_bbox,
    lonlat_to_enu,
    update_manifest,
)

OVERPASS_ENDPOINTS = [
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

# Authoritative Shibuya POIs (exact real-world WGS84 coordinates)
CURATED_SHIBUYA_POIS: list[dict[str, Any]] = [
    {"id": "poi_hachiko", "name": "涩谷站·八公口十字路口", "category": "station", "lat": 35.659482, "lon": 139.700559},
    {"id": "poi_shibuya_sta", "name": "JR 涩谷站（谷底枢纽）", "category": "station", "lat": 35.658034, "lon": 139.701636},
    {"id": "poi_dogenzaka", "name": "道玄坂（西坡汇流主道）", "category": "landmark", "lat": 35.658740, "lon": 139.696780},
    {"id": "poi_shibuya_river", "name": "涩谷川（稻荷桥暗渠出口）", "category": "landmark", "lat": 35.656320, "lon": 139.703120},
    {"id": "poi_miyashita", "name": "宫下公园 MIYASHITA PARK", "category": "landmark", "lat": 35.662020, "lon": 139.701980},
    {"id": "poi_hikarie", "name": "Shibuya Hikarie", "category": "landmark", "lat": 35.659020, "lon": 139.703470},
    {"id": "poi_scramble_sq", "name": "Shibuya Scramble Square", "category": "landmark", "lat": 35.658450, "lon": 139.702250},
    {"id": "poi_stream", "name": "Shibuya Stream", "category": "landmark", "lat": 35.657150, "lon": 139.702780},
    {"id": "poi_cerulean", "name": "Cerulean Tower（樱丘高地）", "category": "landmark", "lat": 35.656290, "lon": 139.699480},
    {"id": "poi_shinsen_sta", "name": "京王井之头线 神泉站", "category": "station", "lat": 35.657220, "lon": 139.693640},
    {"id": "poi_meiji_jingu_sta", "name": "明治神宫前站（原宿）", "category": "station", "lat": 35.668400, "lon": 139.705100},
    {"id": "poi_daikanyama_sta", "name": "东急东横线 代官山站", "category": "station", "lat": 35.648900, "lon": 139.703180},
    {"id": "poi_redcross_hosp", "name": "日本红十字会医疗中心", "category": "hospital", "lat": 35.654450, "lon": 139.711700},
    {"id": "poi_aoyama_hosp", "name": "东京都立广尾/青山诊所区", "category": "hospital", "lat": 35.660650, "lon": 139.706900},
    {"id": "poi_shibuya_substation", "name": "东京电力 涩谷地下变电所", "category": "substation", "lat": 35.660420, "lon": 139.700950},
    {"id": "poi_udagawa_substation", "name": "宇田川町配电枢纽", "category": "substation", "lat": 35.661550, "lon": 139.698200},
]

# Accurate Shibuya fallback geometry (WGS84 polylines/polygons) if all Overpass mirrors are unreachable
FALLBACK_ROADS_WGS84 = [
    # Meiji-dori (N-S through Shibuya valley)
    ([(35.6675, 139.7035), (35.6625, 139.7022), (35.6588, 139.7021), (35.6560, 139.7035), (35.6515, 139.7082), (35.6485, 139.7105)], 14),
    # Tamagawa-dori / Route 246 & Aoyama-dori (SW-NE)
    ([(35.6525, 139.6900), (35.6560, 139.6958), (35.6576, 139.7005), (35.6596, 139.7042), (35.6632, 139.7095), (35.6660, 139.7132)], 15),
    # Dogenzaka (West slope to Hachiko)
    ([(35.6584, 139.6942), (35.6588, 139.6975), (35.6595, 139.7006)], 10),
    # Miyamasuzaka (East slope to Hachiko)
    ([(35.6595, 139.7006), (35.6602, 139.7035), (35.6612, 139.7062)], 10),
    # Bunkamura-dori & Inokashira-dori
    ([(35.6668, 139.6915), (35.6625, 139.6955), (35.6604, 139.6988), (35.6595, 139.7006)], 9),
    # Koen-dori (Hachiko to Yoyogi Park)
    ([(35.6595, 139.7006), (35.6628, 139.6996), (35.6662, 139.6982)], 9),
    # Yamate-dori (West boundary N-S)
    ([(35.6675, 139.6910), (35.6600, 139.6912), (35.6530, 139.6928), (35.6485, 139.6945)], 12),
    # Roppongi-dori (SE)
    ([(35.6580, 139.7032), (35.6576, 139.7072), (35.6574, 139.7132)], 12),
    # Komazawa-dori / Hachiman-dori (South)
    ([(35.6495, 139.6970), (35.6505, 139.7035), (35.6520, 139.7090)], 9),
]

FALLBACK_RIVER_WGS84 = [
    # Shibuya River (open channel from Inaribashi south-southeast toward Ebisu)
    ([(35.6574, 139.7024), (35.6562, 139.7030), (35.6542, 139.7042), (35.6520, 139.7061), (35.6495, 139.7082), (35.6480, 139.7095)], 7),
    # Udagawa / Onden underground trunk culvert alignment (high drainage capacity)
    ([(35.6668, 139.7026), (35.6635, 139.7024), (35.6602, 139.7019), (35.6574, 139.7024)], 5),
]

FALLBACK_PARKS_WGS84 = [
    # Yoyogi Park SE corner (NW quadrant of our 2048m box)
    [(35.6675, 139.6900), (35.6675, 139.6985), (35.6650, 139.6980), (35.6645, 139.6940), (35.6635, 139.6900)],
    # Miyashita Park
    [(35.6633, 139.7016), (35.6633, 139.7024), (35.6607, 139.7022), (35.6607, 139.7015)],
    # Nabeshima Shoto Park
    [(35.6596, 139.6914), (35.6596, 139.6930), (35.6584, 139.6930), (35.6584, 139.6914)],
    # Saigoyama Park
    [(35.6505, 139.6945), (35.6505, 139.6968), (35.6488, 139.6968), (35.6488, 139.6945)],
    # Aoyama Gakuin / Green Campus Courtyard
    [(35.6622, 139.7092), (35.6622, 139.7118), (35.6592, 139.7118), (35.6592, 139.7092)],
    # Jingu-dori / Kitaya Park
    [(35.6634, 139.6996), (35.6634, 139.7008), (35.6622, 139.7008), (35.6622, 139.6996)],
]


def query_overpass(bbox: tuple[float, float, float, float]) -> tuple[dict[str, Any] | None, int, str]:
    cache_file = CACHE_DIR / "osm" / "shibuya_surface_pois.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if data.get("elements"):
            return data, 0, "OSM Overpass (cached)"

    lon_min, lat_min, lon_max, lat_max = bbox
    b = f"{lat_min:.6f},{lon_min:.6f},{lat_max:.6f},{lon_max:.6f}"
    ql = (
        f"[out:json][timeout:30];("
        f"way[highway]({b});"
        f"way[leisure=park]({b});"
        f"way[leisure=garden]({b});"
        f"way[landuse=grass]({b});"
        f"way[landuse=forest]({b});"
        f"way[natural=wood]({b});"
        f"way[natural=water]({b});"
        f"way[waterway]({b});"
        f"node[railway=station]({b});"
        f"node[amenity=hospital]({b});"
        f"way[amenity=hospital]({b});"
        f"node[power=substation]({b});"
        f"way[power=substation]({b});"
        f");out geom;"
    )
    for ep in OVERPASS_ENDPOINTS:
        try:
            print(f"[03_fetch_osm_surface] Querying {ep} ...")
            resp = requests.post(
                ep,
                data={"data": ql},
                headers={"User-Agent": "Shibuya4D-WebGPU/1.0"},
                timeout=40,
            )
            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("elements"):
                    cache_file.write_bytes(resp.content)
                    return payload, len(resp.content), f"OSM Overpass ({ep})"
            print(f"  -> HTTP {resp.status_code}, trying next mirror...")
        except Exception as exc:
            print(f"  -> Error ({str(exc)[:80]}), trying next mirror...")
        time.sleep(0.5)
    return None, 0, "Shibuya Geo Fallback"


def wgs84_pts_to_px(
    coords_latlon: list[tuple[float, float]], cell_size: float
) -> list[tuple[float, float]]:
    if not coords_latlon:
        return []
    lats = np.array([p[0] for p in coords_latlon], dtype=np.float64)
    lons = np.array([p[1] for p in coords_latlon], dtype=np.float64)
    xs, zs = lonlat_to_enu(lons, lats)
    px = (xs + HALF_WORLD) / cell_size
    pz = (zs + HALF_WORLD) / cell_size
    return list(zip(px.tolist(), pz.tolist()))


def road_width_px(highway_type: str, width_scale: float) -> int:
    # Base widths calibrated at 2.0m/px (1024^2); scaled proportionally for 1.0m/px (2048^2)
    widths = {
        "motorway": 9,
        "trunk": 9,
        "primary": 8,
        "secondary": 6,
        "tertiary": 5,
        "residential": 3,
        "unclassified": 3,
        "pedestrian": 4,
        "living_street": 3,
        "service": 2,
    }
    return max(1, int(round(widths.get(highway_type, 3) * width_scale)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rasterize OSM surface params & POIs")
    parser.add_argument("--grid", type=int, default=GRID_SIZE, choices=[1024, 2048], help="Target surface grid size")
    args = parser.parse_args()

    grid_size = args.grid
    cell_size = WORLD_SIZE / float(grid_size)
    width_scale = grid_size / 1024.0
    t0 = time.perf_counter()
    ensure_dirs()

    dem_path = OUT_DIR / "dem.f32"
    if not dem_path.exists():
        raise FileNotFoundError("dem.f32 not found! Run 01_fetch_gsi_dem.py first.")
    dem = np.fromfile(dem_path, dtype="<f4").reshape((grid_size, grid_size))

    bbox = get_domain_lonlat_bbox(pad_m=80.0)
    osm_data, dl_bytes, src_label = query_overpass(bbox)

    # Layer masks rasterized with PIL (grid_size x grid_size, row=iz North->South, col=ix West->East)
    park_img = Image.new("L", (grid_size, grid_size), 0)
    road_img = Image.new("L", (grid_size, grid_size), 0)
    river_img = Image.new("L", (grid_size, grid_size), 0)
    draw_park = ImageDraw.Draw(park_img)
    draw_road = ImageDraw.Draw(road_img)
    draw_river = ImageDraw.Draw(river_img)

    osm_pois: list[dict[str, Any]] = []
    n_roads = 0
    n_parks = 0
    n_rivers = 0

    if osm_data and osm_data.get("elements"):
        for el in osm_data["elements"]:
            tags = el.get("tags") or {}
            etype = el.get("type")

            if etype == "way" and el.get("geometry"):
                pts_latlon = [(g["lat"], g["lon"]) for g in el["geometry"]]
                pts_px = wgs84_pts_to_px(pts_latlon, cell_size)
                if len(pts_px) < 2:
                    continue

                if "waterway" in tags or tags.get("natural") == "water":
                    if len(pts_px) >= 3 and pts_px[0] == pts_px[-1]:
                        draw_river.polygon(pts_px, fill=255)
                    else:
                        base_w = 6 if tags.get("waterway") == "river" else 3
                        w_px = max(1, int(round(base_w * width_scale)))
                        draw_river.line(pts_px, fill=255, width=w_px, joint="curve")
                    n_rivers += 1
                elif (
                    "leisure" in tags
                    or tags.get("landuse")
                    in ("grass", "forest", "meadow", "recreation_ground", "village_green", "cemetery")
                    or tags.get("natural") in ("wood", "grassland")
                ):
                    if len(pts_px) >= 3:
                        draw_park.polygon(pts_px, fill=255)
                        n_parks += 1
                elif tags.get("highway") in (
                    "motorway",
                    "trunk",
                    "primary",
                    "secondary",
                    "tertiary",
                    "residential",
                    "unclassified",
                    "pedestrian",
                    "living_street",
                    "service",
                ):
                    w_px = road_width_px(str(tags["highway"]), width_scale)
                    draw_road.line(pts_px, fill=255, width=w_px, joint="curve")
                    n_roads += 1

                # Way-based hospitals / substations -> centroid POI
                if tags.get("amenity") == "hospital" or tags.get("power") == "substation":
                    cat = "hospital" if tags.get("amenity") == "hospital" else "substation"
                    name = tags.get("name") or tags.get("name:en") or ("医院" if cat == "hospital" else "变电站")
                    lat_c = float(np.mean([p[0] for p in pts_latlon]))
                    lon_c = float(np.mean([p[1] for p in pts_latlon]))
                    osm_pois.append({"name": name, "category": cat, "lat": lat_c, "lon": lon_c})

            elif etype == "node" and "lat" in el and "lon" in el:
                cat = None
                if tags.get("railway") == "station":
                    cat = "station"
                elif tags.get("amenity") == "hospital":
                    cat = "hospital"
                elif tags.get("power") == "substation":
                    cat = "substation"
                if cat:
                    name = tags.get("name") or tags.get("name:en")
                    if name:
                        osm_pois.append(
                            {"name": str(name), "category": cat, "lat": el["lat"], "lon": el["lon"]}
                        )

        # Always reinforce Shibuya River open/culvert alignment so hydrological trunk is continuous
        for line_wgs, w_px in FALLBACK_RIVER_WGS84:
            scaled_w = max(2, int(round(max(3, w_px - 2) * width_scale)))
            draw_river.line(wgs84_pts_to_px(line_wgs, cell_size), fill=255, width=scaled_w, joint="curve")
    else:
        print("[03_fetch_osm_surface] Using accurate Shibuya geographic fallback geometry.")
        for poly_wgs in FALLBACK_PARKS_WGS84:
            draw_park.polygon(wgs84_pts_to_px(poly_wgs, cell_size), fill=255)
            n_parks += 1
        for line_wgs, w_px in FALLBACK_ROADS_WGS84:
            draw_road.line(
                wgs84_pts_to_px(line_wgs, cell_size),
                fill=255,
                width=max(1, int(round(w_px * width_scale))),
                joint="curve",
            )
            n_roads += 1
        for line_wgs, w_px in FALLBACK_RIVER_WGS84:
            draw_river.line(
                wgs84_pts_to_px(line_wgs, cell_size),
                fill=255,
                width=max(1, int(round(w_px * width_scale))),
                joint="curve",
            )
            n_rivers += 1

    park_mask = np.asarray(park_img, dtype=np.uint8) > 127
    road_mask = np.asarray(road_img, dtype=np.uint8) > 127
    river_mask = np.asarray(river_img, dtype=np.uint8) > 127

    # Compose landuse priority: River(3) > Road(1) > Park(2) > General Impervious(0)
    landuse = np.zeros((grid_size, grid_size), dtype=np.uint8)
    landuse[park_mask] = 2
    landuse[road_mask] = 1
    landuse[river_mask] = 3

    # Assign physically calibrated urban hydrological parameters
    manning_n = np.full((grid_size, grid_size), 0.045, dtype=np.float32)  # 0: impervious blocks
    infil_mmh = np.full((grid_size, grid_size), 8.0, dtype=np.float32)
    drain_mmh = np.full((grid_size, grid_size), 45.0, dtype=np.float32)

    # 1: Road (low roughness -> fast runoff, municipal storm drains)
    m_road = landuse == 1
    manning_n[m_road] = 0.016
    infil_mmh[m_road] = 2.0
    drain_mmh[m_road] = 65.0

    # 2: Park / Green space (high infiltration & roughness)
    m_park = landuse == 2
    manning_n[m_park] = 0.065
    infil_mmh[m_park] = 55.0
    drain_mmh[m_park] = 35.0

    # 3: River / Underground culvert (high drainage conveyance)
    m_river = landuse == 3
    manning_n[m_river] = 0.025
    infil_mmh[m_river] = 10.0
    drain_mmh[m_river] = 120.0

    rgba = encode_surface_rgba(manning_n, infil_mmh, drain_mmh, landuse)
    surf_path = OUT_DIR / "surface_params.rgba8"
    rgba.tofile(surf_path)

    # Assemble POIs (curated authoritative Shibuya POIs + deduplicated OSM POIs inside domain)
    final_pois: list[dict[str, Any]] = []
    placed_xy: list[tuple[float, float, str]] = []

    def try_add_poi(pid: str, name: str, cat: str, lat: float, lon: float, min_dist: float = 35.0) -> None:
        x, z = lonlat_to_enu(lon, lat)
        if abs(x) > HALF_WORLD - 15.0 or abs(z) > HALF_WORLD - 15.0:
            return
        for px, pz, pcat in placed_xy:
            if pcat == cat and math.hypot(x - px, z - pz) < min_dist:
                return
        ix, iz = enu_to_grid(x, z, grid_size=grid_size)
        ix = max(0, min(grid_size - 1, ix))
        iz = max(0, min(grid_size - 1, iz))
        elev = float(dem[iz, ix])
        final_pois.append(
            {
                "id": pid,
                "name": name,
                "category": cat,
                "x": round(x, 2),
                "z": round(z, 2),
                "elev": round(elev, 2),
            }
        )
        placed_xy.append((x, z, cat))

    for p in CURATED_SHIBUYA_POIS:
        try_add_poi(p["id"], p["name"], p["category"], p["lat"], p["lon"], min_dist=10.0)

    for idx, p in enumerate(osm_pois):
        if len(final_pois) >= 40:
            break
        try_add_poi(f"poi_osm_{idx}", p["name"], p["category"], p["lat"], p["lon"], min_dist=65.0)

    pois_path = OUT_DIR / "pois.json"
    pois_path.write_text(json.dumps(final_pois, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    pct_road = float((landuse == 1).mean() * 100.0)
    pct_park = float((landuse == 2).mean() * 100.0)
    pct_river = float((landuse == 3).mean() * 100.0)

    update_manifest(
        {
            "gridSize": grid_size,
            "cellSize": cell_size,
            "sources": {
                "surface": f"{src_label} ({grid_size}x{grid_size}, roads={n_roads}, parks={n_parks}, rivers={n_rivers})"
            },
        }
    )

    print(
        f"[03_fetch_osm_surface] Done ({grid_size}x{grid_size}) in {elapsed:.2f}s | download={dl_bytes / 1024:.1f} KB | "
        f"road={pct_road:.1f}%, park={pct_park:.1f}%, river={pct_river:.1f}%, POIs={len(final_pois)}"
    )
    print(f"  -> {surf_path.name}: {surf_path.stat().st_size:,} bytes | {pois_path.name}: {pois_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
