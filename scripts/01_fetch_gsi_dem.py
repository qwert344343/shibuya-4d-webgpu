"""
Fetch GSI 5m LiDAR DEM (dem5a_png, fallback dem5b_png / dem_png)
with 12-thread concurrency and bicubic resampling to generate:
  - public/data/shibuya/dem.f32 (2048x2048 Float32Array = 16,777,216 B, or --grid 1024 = 4 MB)
"""

from __future__ import annotations

import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, median_filter

from common_geo import (
    CACHE_DIR,
    GRID_SIZE,
    HTTP_HEADERS,
    OUT_DIR,
    WORLD_SIZE,
    ensure_dirs,
    enu_to_lonlat,
    get_domain_lonlat_bbox,
    grid_centers_enu,
    lonlat_to_tile_pixel_coords,
    tile_range_for_bbox,
    update_manifest,
)

ZOOM = 15
TILE_PX = 256
DEM_LAYERS = [
    ("dem5a_png", "https://cyberjapandata.gsi.go.jp/xyz/dem5a_png/{z}/{x}/{y}.png"),
    ("dem5b_png", "https://cyberjapandata.gsi.go.jp/xyz/dem5b_png/{z}/{x}/{y}.png"),
    ("dem_png", "https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png"),
]


def decode_gsi_dem_png(raw_bytes: bytes) -> np.ndarray:
    """
    Decode GSI 24-bit DEM PNG tile to float32 meters (NaN for void 128,0,0).
    Formula:
      x = R*65536 + G*256 + B
      if x == 2^23: NaN
      elif x < 2^23: h = x * 0.01
      else: h = (x - 2^24) * 0.01
    """
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.int32)
    x = arr[:, :, 0] * 65536 + arr[:, :, 1] * 256 + arr[:, :, 2]
    h = np.empty(x.shape, dtype=np.float32)
    void_mask = x == 8388608
    pos_mask = x < 8388608
    neg_mask = x > 8388608
    h[void_mask] = np.nan
    h[pos_mask] = x[pos_mask] * 0.01
    h[neg_mask] = (x[neg_mask] - 16777216) * 0.01
    return h


def fetch_tile_layer(
    session: requests.Session, layer_name: str, url_tpl: str, z: int, tx: int, ty: int
) -> tuple[np.ndarray | None, int]:
    cache_file = CACHE_DIR / "gsi_dem" / layer_name / f"{z}_{tx}_{ty}.png"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists():
        raw = cache_file.read_bytes()
        return decode_gsi_dem_png(raw), 0

    url = url_tpl.format(z=z, x=tx, y=ty)
    for attempt in range(3):
        try:
            resp = session.get(url, headers=HTTP_HEADERS, timeout=15)
            if resp.status_code == 200 and resp.content:
                cache_file.write_bytes(resp.content)
                return decode_gsi_dem_png(resp.content), len(resp.content)
            if resp.status_code == 404:
                return None, 0
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None, 0


def fetch_merged_tile(tx: int, ty: int) -> tuple[int, int, np.ndarray, int, str]:
    """
    Fetch tile from dem5a_png, automatically filling void pixels from dem5b_png and dem_png.
    """
    session = requests.Session()
    merged = np.full((TILE_PX, TILE_PX), np.nan, dtype=np.float32)
    total_bytes = 0
    used_layers: list[str] = []

    for layer_name, url_tpl in DEM_LAYERS:
        if not np.isnan(merged).any():
            break
        tile_arr, nbytes = fetch_tile_layer(session, layer_name, url_tpl, ZOOM, tx, ty)
        total_bytes += nbytes
        if tile_arr is not None:
            fill_mask = np.isnan(merged) & ~np.isnan(tile_arr)
            if fill_mask.any():
                merged[fill_mask] = tile_arr[fill_mask]
                used_layers.append(layer_name)

    return tx, ty, merged, total_bytes, "+".join(used_layers) or "void"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch GSI 5m LiDAR DEM -> dem.f32")
    parser.add_argument("--grid", type=int, default=GRID_SIZE, choices=[1024, 2048], help="Target DEM grid size")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent download threads")
    args = parser.parse_args()

    grid_size = args.grid
    cell_size = WORLD_SIZE / float(grid_size)
    t0 = time.perf_counter()
    ensure_dirs()

    # Pad bbox by 120m to guarantee clean bicubic interpolation on all borders
    lon_min, lat_min, lon_max, lat_max = get_domain_lonlat_bbox(pad_m=120.0)
    tx_min, tx_max, ty_min, ty_max = tile_range_for_bbox(lon_min, lat_min, lon_max, lat_max, ZOOM)
    nx_tiles = tx_max - tx_min + 1
    ny_tiles = ty_max - ty_min + 1
    print(
        f"[01_fetch_gsi_dem] grid={grid_size}x{grid_size} ({cell_size:.1f}m/px), workers={args.workers}, "
        f"z={ZOOM}, tiles X=[{tx_min}..{tx_max}] ({nx_tiles}), Y=[{ty_min}..{ty_max}] ({ny_tiles}), "
        f"total={nx_tiles * ny_tiles}"
    )

    mosaic = np.full((ny_tiles * TILE_PX, nx_tiles * TILE_PX), np.nan, dtype=np.float32)
    downloaded_bytes = 0
    layer_summary: set[str] = set()

    coords = [(tx, ty) for ty in range(ty_min, ty_max + 1) for tx in range(tx_min, tx_max + 1)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fetch_merged_tile, tx, ty) for tx, ty in coords]
        for fut in as_completed(futs):
            tx, ty, tile_arr, nbytes, layer_used = fut.result()
            downloaded_bytes += nbytes
            layer_summary.add(layer_used)
            ox = (tx - tx_min) * TILE_PX
            oy = (ty - ty_min) * TILE_PX
            mosaic[oy : oy + TILE_PX, ox : ox + TILE_PX] = tile_arr

    valid_ratio = float(np.isfinite(mosaic).mean())
    print(
        f"[01_fetch_gsi_dem] Downloaded {downloaded_bytes / 1024:.1f} KB "
        f"(valid pixels: {valid_ratio * 100:.2f}%, layers: {sorted(layer_summary)})"
    )
    if valid_ratio < 0.5:
        raise RuntimeError(
            "GSI DEM download failed (<50% valid pixels). Check network or run generate_dev_fallback.py."
        )

    # Fill any tiny residual void pixels via nearest valid pixel
    nan_mask = ~np.isfinite(mosaic)
    if nan_mask.any():
        _, indices = distance_transform_edt(nan_mask, return_indices=True)
        mosaic[nan_mask] = mosaic[tuple(indices[:, nan_mask])]

    # Reproject Web Mercator mosaic -> exact grid_size x grid_size Local ENU grid via bicubic resampling
    xs, zs = grid_centers_enu(grid_size)
    xx, zz = np.meshgrid(xs, zs)  # shape (N, N); row=iz (North->South), col=ix (West->East)
    lons, lats = enu_to_lonlat(xx, zz)
    px_x, px_y = lonlat_to_tile_pixel_coords(lons, lats, ZOOM, tx_min, ty_min, TILE_PX)

    # Bicubic (order=3) resampling for smooth 1.0m terrain gradients; clamp to mosaic min/max to prevent overshoot
    mosaic_min = float(mosaic.min())
    mosaic_max = float(mosaic.max())
    resample_order = 3 if grid_size >= 2048 else 1
    dem = map_coordinates(mosaic, [px_y, px_x], order=resample_order, mode="nearest").astype(np.float32)
    dem = np.clip(dem, mosaic_min, mosaic_max)

    # Suppress isolated overpass/viaduct elevation spikes while preserving valley & slopes
    med_size = 11 if grid_size >= 2048 else 7
    local_med = median_filter(dem, size=med_size)
    spike_mask = (dem - local_med) > 2.5
    if spike_mask.any():
        dem[spike_mask] = local_med[spike_mask] + 0.5
    # Mild anti-aliasing smoothing (~0.9m) for stable SWE gradients
    smooth_sigma = 0.85 if grid_size >= 2048 else 0.6
    dem = gaussian_filter(dem, sigma=smooth_sigma).astype(np.float32)

    out_path = OUT_DIR / "dem.f32"
    dem.astype("<f4").tofile(out_path)

    min_elev = float(dem.min())
    max_elev = float(dem.max())
    center_elev = float(dem[grid_size // 2, grid_size // 2])
    elapsed = time.perf_counter() - t0

    update_manifest(
        {
            "gridSize": grid_size,
            "cellSize": cell_size,
            "minElev": round(min_elev, 3),
            "maxElev": round(max_elev, 3),
            "dataSource": "real",
            "sources": {
                "dem": f"GSI dem5a_png (z={ZOOM}, bicubic {grid_size}x{grid_size} @ {cell_size:.1f}m/px, fallback dem5b/dem)"
            },
        }
    )

    print(
        f"[01_fetch_gsi_dem] Saved public/data/shibuya/{out_path.name} ({out_path.stat().st_size:,} bytes) in {elapsed:.2f}s | "
        f"elev=[{min_elev:.2f}m, {max_elev:.2f}m], center(Shibuya)={center_elev:.2f}m"
    )


if __name__ == "__main__":
    main()
