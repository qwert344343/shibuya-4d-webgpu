"""
Common geospatial utilities for Shibuya-4D WebGPU offline ETL pipeline.
See TECHNICAL_SPEC.md for the spatial reference and dataset formats.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer

# ============================================================================
# Spatial Constants (Chapter 1.1 & 2.1)
# ============================================================================

ORIGIN_LAT = 35.658034
ORIGIN_LON = 139.701636
EPSG_PROJ = "EPSG:6677"  # JGD2011 / Japan Plane Rectangular CS IX

WORLD_SIZE = 2048.0
HALF_WORLD = 1024.0
GRID_SIZE = 2048
CELL_SIZE = 1.0
ORTHO_SIZE = 4096

# GSIGEO2011 geoid undulation at Shibuya (35.658034N, 139.701636E) in meters
TOKYO_GEOID_HEIGHT = 36.70

BUILDINGS_MAGIC = 0x53484231  # "SHB1"

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT_DIR / "public" / "data" / "shibuya"
CACHE_DIR = SCRIPTS_DIR / ".cache"

HTTP_HEADERS = {
    "User-Agent": "Shibuya4D-WebGPU-ETL/1.0 (Academic Open-Data Research; GSI/PLATEAU/OSM)"
}

# ============================================================================
# Coordinate Transformers (Singleton)
# ============================================================================

_T_WGS84_TO_6677 = Transformer.from_crs("EPSG:4326", EPSG_PROJ, always_xy=True)
_T_6677_TO_WGS84 = Transformer.from_crs(EPSG_PROJ, "EPSG:4326", always_xy=True)
_T_ECEF_TO_WGS84 = Transformer.from_crs("EPSG:4978", "EPSG:4326", always_xy=True)
_T_WGS84_TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

ORIGIN_E, ORIGIN_N = _T_WGS84_TO_6677.transform(ORIGIN_LON, ORIGIN_LAT)


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def lonlat_to_enu(lon: np.ndarray | float, lat: np.ndarray | float):
    """
    Convert WGS84 (lon, lat) -> Local ENU (x, z) in meters.
    X: East (+), Z: South (+).
    """
    e, n = _T_WGS84_TO_6677.transform(lon, lat)
    x = np.asarray(e, dtype=np.float64) - ORIGIN_E
    z = -(np.asarray(n, dtype=np.float64) - ORIGIN_N)
    if np.ndim(lon) == 0 and np.ndim(lat) == 0:
        return float(x), float(z)
    return x, z


def enu_to_lonlat(x: np.ndarray | float, z: np.ndarray | float):
    """
    Convert Local ENU (x, z) in meters -> WGS84 (lon, lat).
    """
    e = np.asarray(x, dtype=np.float64) + ORIGIN_E
    n = ORIGIN_N - np.asarray(z, dtype=np.float64)
    lon, lat = _T_6677_TO_WGS84.transform(e, n)
    if np.ndim(x) == 0 and np.ndim(z) == 0:
        return float(lon), float(lat)
    return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)


def ecef_to_enu(
    ex: np.ndarray, ey: np.ndarray, ez: np.ndarray, geoid_offset: float = TOKYO_GEOID_HEIGHT
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert WGS84 ECEF (EPSG:4978) coordinates to Local ENU (x=East, y=Up ortho, z=South).
    """
    lon, lat, h_ellip = _T_ECEF_TO_WGS84.transform(ex, ey, ez)
    x, z = lonlat_to_enu(lon, lat)
    y = np.asarray(h_ellip, dtype=np.float64) - geoid_offset
    return x, y, z


def enu_to_grid(
    x: np.ndarray | float, z: np.ndarray | float, grid_size: int = GRID_SIZE
):
    """
    Convert Local ENU (x, z) -> grid indices (ix, iz) per Chapter 1.1:
    ix = floor((x + 1024) / cell_size), iz = floor((z + 1024) / cell_size)
    """
    cell_size = WORLD_SIZE / float(grid_size)
    ix = np.floor((np.asarray(x, dtype=np.float64) + HALF_WORLD) / cell_size).astype(np.int32)
    iz = np.floor((np.asarray(z, dtype=np.float64) + HALF_WORLD) / cell_size).astype(np.int32)
    if np.ndim(x) == 0 and np.ndim(z) == 0:
        return int(ix), int(iz)
    return ix, iz


def grid_centers_enu(size: int = GRID_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """
    Return 1D arrays (xs, zs) of cell centers in Local ENU for a `size x size` grid.
    iz=0 is North boundary (z ~ -1024m), ix=0 is West boundary (x ~ -1024m).
    """
    step = WORLD_SIZE / size
    coords = -HALF_WORLD + (np.arange(size, dtype=np.float64) + 0.5) * step
    return coords, coords.copy()


def get_domain_lonlat_bbox(pad_m: float = 0.0) -> tuple[float, float, float, float]:
    """
    Return (lon_min, lat_min, lon_max, lat_max) covering [-1024-pad, +1024+pad]^2.
    """
    h = HALF_WORLD + pad_m
    corners_x = np.array([-h, h, -h, h], dtype=np.float64)
    corners_z = np.array([-h, -h, h, h], dtype=np.float64)
    lons, lats = enu_to_lonlat(corners_x, corners_z)
    return float(lons.min()), float(lats.min()), float(lons.max()), float(lats.max())


# ============================================================================
# Web Mercator XYZ Tile Utilities (EPSG:3857)
# ============================================================================

WEB_MERCATOR_HALF_WORLD = 20037508.342789244


def lonlat_to_tile_xy(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    lat_rad = math.radians(lat)
    tx = int(math.floor((lon + 180.0) / 360.0 * n))
    ty = int(
        math.floor(
            (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n
        )
    )
    return tx, ty


def tile_range_for_bbox(
    lon_min: float, lat_min: float, lon_max: float, lat_max: float, zoom: int
) -> tuple[int, int, int, int]:
    tx_min, ty_min = lonlat_to_tile_xy(lon_min, lat_max, zoom)
    tx_max, ty_max = lonlat_to_tile_xy(lon_max, lat_min, zoom)
    return tx_min, tx_max, ty_min, ty_max


def lonlat_to_tile_pixel_coords(
    lon: np.ndarray, lat: np.ndarray, zoom: int, tx_min: int, ty_min: int, tile_px: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert WGS84 (lon, lat) arrays to continuous (px_x, px_y) inside a stitched
    XYZ tile mosaic starting at (tx_min, ty_min).
    """
    n = float(2**zoom)
    lat_rad = np.radians(lat)
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - np.log(np.tan(lat_rad) + 1.0 / np.cos(lat_rad)) / np.pi) / 2.0 * n
    px_x = (fx - tx_min) * tile_px - 0.5
    px_y = (fy - ty_min) * tile_px - 0.5
    return px_x, px_y


# ============================================================================
# Manifest & Surface Params Helpers
# ============================================================================

def update_manifest(updates: dict[str, Any]) -> dict[str, Any]:
    ensure_dirs()
    manifest_path = OUT_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    else:
        data = {}

    cur_grid = int(updates.get("gridSize", data.get("gridSize", GRID_SIZE)))
    cur_cell = float(updates.get("cellSize", WORLD_SIZE / float(cur_grid)))
    base = {
        "gridSize": cur_grid,
        "worldSize": int(WORLD_SIZE),
        "cellSize": cur_cell,
        "minElev": data.get("minElev", 0.0),
        "maxElev": data.get("maxElev", 0.0),
        "buildingCount": data.get("buildingCount", 0),
        "originLatLon": [ORIGIN_LAT, ORIGIN_LON],
        "dataSource": data.get("dataSource", "real"),
        "epsg": EPSG_PROJ,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
    }
    data.update(base)

    # Deep-merge `sources` if present
    if "sources" in updates and isinstance(updates["sources"], dict):
        merged_sources = dict(data.get("sources", {}))
        merged_sources.update(updates["sources"])
        updates = dict(updates)
        updates["sources"] = merged_sources

    data.update(updates)
    data["generatedAt"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def encode_surface_rgba(
    manning_n: np.ndarray,
    infil_mmh: np.ndarray,
    drain_mmh: np.ndarray,
    landuse_code: np.ndarray,
) -> np.ndarray:
    """
    Encode surface_params.rgba8 as specified in section 2.1:
      R: n in [0.01, 0.10]
      G: I in [0, 80] mm/h
      B: D in [0, 150] mm/h
      A: landuse enum (0=impervious, 1=road, 2=park, 3=river)
    """
    r = np.clip(np.rint((manning_n - 0.01) / 0.09 * 255.0), 0, 255).astype(np.uint8)
    g = np.clip(np.rint((infil_mmh / 80.0) * 255.0), 0, 255).astype(np.uint8)
    b = np.clip(np.rint((drain_mmh / 150.0) * 255.0), 0, 255).astype(np.uint8)
    a = np.clip(landuse_code, 0, 3).astype(np.uint8)
    return np.stack([r, g, b, a], axis=-1)
