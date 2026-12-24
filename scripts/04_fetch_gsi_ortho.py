"""
Fetch GSI seamlessphoto orthophoto (z=17 for 4096x4096 @ 0.5m/px,
or z=16 for 2048x2048) with 12-thread concurrent keep-alive sessions and reproject to
public/data/shibuya/ortho.webp aligned with Local ENU [-1024, +1024].
"""

from __future__ import annotations

import argparse
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from PIL import Image
from scipy.ndimage import map_coordinates

from common_geo import (
    CACHE_DIR,
    GRID_SIZE,
    HTTP_HEADERS,
    ORTHO_SIZE,
    OUT_DIR,
    ensure_dirs,
    enu_to_lonlat,
    get_domain_lonlat_bbox,
    grid_centers_enu,
    lonlat_to_tile_pixel_coords,
    tile_range_for_bbox,
    update_manifest,
)

TILE_PX = 256
ORTHO_URL = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"
_TLS = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(HTTP_HEADERS)
        _TLS.session = sess
    return sess


def fetch_ortho_tile(zoom: int, tx: int, ty: int) -> tuple[int, int, np.ndarray | None, int]:
    cache_file = CACHE_DIR / "gsi_ortho" / f"{zoom}_{tx}_{ty}.jpg"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists():
        img = Image.open(cache_file).convert("RGB")
        return tx, ty, np.asarray(img, dtype=np.uint8), 0

    sess = _get_session()
    url = ORTHO_URL.format(z=zoom, x=tx, y=ty)
    for attempt in range(3):
        try:
            resp = sess.get(url, timeout=18)
            if resp.status_code == 200 and resp.content:
                cache_file.write_bytes(resp.content)
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                return tx, ty, np.asarray(img, dtype=np.uint8), len(resp.content)
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return tx, ty, None, 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch GSI seamlessphoto orthophoto -> ortho.webp")
    parser.add_argument("--grid", type=int, default=GRID_SIZE, choices=[1024, 2048], help="Physical grid tier (2048 -> 4096px z=17)")
    parser.add_argument("--zoom", type=int, default=None, help="Override tile zoom (default 17 for 2048, 16 for 1024)")
    parser.add_argument("--size", type=int, default=None, help="Override output WebP resolution (default 4096 for 2048, 2048 for 1024)")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent download threads")
    args = parser.parse_args()

    zoom = args.zoom if args.zoom is not None else (17 if args.grid >= 2048 else 16)
    ortho_size = args.size if args.size is not None else (ORTHO_SIZE if args.grid >= 2048 else 2048)

    t0 = time.perf_counter()
    ensure_dirs()

    lon_min, lat_min, lon_max, lat_max = get_domain_lonlat_bbox(pad_m=80.0)
    tx_min, tx_max, ty_min, ty_max = tile_range_for_bbox(lon_min, lat_min, lon_max, lat_max, zoom)
    nx_tiles = tx_max - tx_min + 1
    ny_tiles = ty_max - ty_min + 1
    print(
        f"[04_fetch_gsi_ortho] target={ortho_size}x{ortho_size}, z={zoom}, workers={args.workers}, "
        f"tiles X=[{tx_min}..{tx_max}] ({nx_tiles}), Y=[{ty_min}..{ty_max}] ({ny_tiles}), "
        f"total={nx_tiles * ny_tiles}"
    )

    mosaic = np.zeros((ny_tiles * TILE_PX, nx_tiles * TILE_PX, 3), dtype=np.uint8)
    downloaded_bytes = 0
    ok_count = 0

    coords = [(tx, ty) for ty in range(ty_min, ty_max + 1) for tx in range(tx_min, tx_max + 1)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fetch_ortho_tile, zoom, tx, ty) for tx, ty in coords]
        for fut in as_completed(futs):
            tx, ty, tile_rgb, nbytes = fut.result()
            downloaded_bytes += nbytes
            if tile_rgb is not None:
                ok_count += 1
                ox = (tx - tx_min) * TILE_PX
                oy = (ty - ty_min) * TILE_PX
                mosaic[oy : oy + TILE_PX, ox : ox + TILE_PX] = tile_rgb

    if ok_count < len(coords) * 0.5:
        raise RuntimeError(
            f"GSI seamlessphoto download failed ({ok_count}/{len(coords)} tiles)."
        )

    xs, zs = grid_centers_enu(ortho_size)
    xx, zz = np.meshgrid(xs, zs)
    lons, lats = enu_to_lonlat(xx, zz)
    px_x, px_y = lonlat_to_tile_pixel_coords(lons, lats, zoom, tx_min, ty_min, TILE_PX)

    out_rgb = np.empty((ortho_size, ortho_size, 3), dtype=np.uint8)
    for ch in range(3):
        sampled = map_coordinates(
            mosaic[:, :, ch].astype(np.float32), [px_y, px_x], order=1, mode="nearest"
        )
        out_rgb[:, :, ch] = np.clip(np.rint(sampled), 0, 255).astype(np.uint8)

    out_path = OUT_DIR / "ortho.webp"
    quality = 88 if ortho_size >= 4096 else 84
    Image.fromarray(out_rgb, mode="RGB").save(out_path, format="WEBP", quality=quality, method=4)

    elapsed = time.perf_counter() - t0
    m_per_px = 2048.0 / float(ortho_size)
    update_manifest(
        {
            "hasOrtho": True,
            "orthoSize": ortho_size,
            "sources": {
                "ortho": f"GSI seamlessphoto (z={zoom}, {ortho_size}x{ortho_size}, {m_per_px:.2f}m/px)"
            },
        }
    )

    print(
        f"[04_fetch_gsi_ortho] Downloaded {downloaded_bytes / (1024 * 1024):.2f} MB ({ok_count}/{len(coords)} tiles) | "
        f"Saved public/data/shibuya/{out_path.name} ({out_path.stat().st_size / (1024 * 1024):.2f} MB) in {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
