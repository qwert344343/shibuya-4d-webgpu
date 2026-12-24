"""
Fetch Project PLATEAU Shibuya (13113) LoD2 3D Tiles buildings
and generate:
  - public/data/shibuya/buildings.bin     (header 16B + 32B/vertex + uint32 indices; reusable via --reuse-buildings)
  - public/data/shibuya/bldg_mask.rg32f   (gridSize x gridSize x 2 float32: [roofElevMeters, buildingId])
  - public/data/shibuya/bldg_meta.json    (array indexed by buildingId - 1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import DracoPy
import numpy as np
import requests

from common_geo import (
    BUILDINGS_MAGIC,
    CACHE_DIR,
    GRID_SIZE,
    HALF_WORLD,
    HTTP_HEADERS,
    OUT_DIR,
    WORLD_SIZE,
    ecef_to_enu,
    ensure_dirs,
    enu_to_grid,
    get_domain_lonlat_bbox,
    update_manifest,
)

PLATEAU_ROOT_TILESET = (
    "https://api.plateauview.mlit.go.jp/datacatalog/3dtiles/13113-bldg-lod2-latest/tileset.json"
)
# Direct CMS fallback URL (from PLATEAU 13113 latest catalog) if API gateway is temporarily slow
PLATEAU_DIRECT_TILESET = (
    "https://assets.cms.plateau.reearth.io/assets/16/b016d3-42ef-4428-ad99-d229310b39fd/"
    "13113_shibuya-ku_pref_2025_citygml_1_op_bldg_3dtiles_13113_shibuya-ku_lod2/tileset.json"
)

# Iconic Shibuya landmark names for enriching unnamed PLATEAU footprints near exact coordinates
KNOWN_LANDMARK_BUILDINGS = [
    ("Shibuya Scramble Square", 35.65845, 139.70225, 45.0),
    ("Shibuya Hikarie", 35.65902, 139.70347, 50.0),
    ("Shibuya Stream", 35.65715, 139.70278, 45.0),
    ("Shibuya Fukuras", 35.65736, 139.70039, 45.0),
    ("Shibuya Mark City", 35.65807, 139.69960, 55.0),
    ("Cerulean Tower", 35.65629, 139.69948, 50.0),
    ("Shibuya Sakura Stage", 35.65656, 139.70160, 50.0),
    ("Shibuya 109", 35.65951, 139.69872, 35.0),
    ("MIYASHITA PARK", 35.66202, 139.70198, 55.0),
    ("Shibuya Cast", 35.66341, 139.70252, 40.0),
    ("Shibuya Solasta", 35.65656, 139.69672, 45.0),
    ("Aoyama Oval Building", 35.66261, 139.70870, 45.0),
    ("United Nations University", 35.66213, 139.70811, 50.0),
    ("NHK Broadcasting Center", 35.66424, 139.69610, 70.0),
]


def region_intersects_bbox(
    region: list[float] | None, bbox: tuple[float, float, float, float]
) -> bool:
    if not region or len(region) < 4:
        return True
    w, s, e, n = (math.degrees(region[i]) for i in range(4))
    lon_min, lat_min, lon_max, lat_max = bbox
    return not (e < lon_min or w > lon_max or n < lat_min or s > lat_max)


def fetch_json_cached(url: str, cache_subdir: str = "plateau_meta") -> tuple[dict[str, Any], int]:
    key = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    cache_file = CACHE_DIR / cache_subdir / f"{key}.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8")), 0
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
            resp.raise_for_status()
            cache_file.write_bytes(resp.content)
            return resp.json(), len(resp.content)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}")


def collect_leaf_b3dm_urls(
    tileset_url: str, bbox: tuple[float, float, float, float]
) -> tuple[list[str], int]:
    """
    Walk 3D Tiles hierarchy and collect leaf .b3dm URLs intersecting bbox.
    """
    visited_tilesets: set[str] = set()
    leaf_urls: list[str] = []
    seen_leaves: set[str] = set()
    total_meta_bytes = 0

    def walk_tileset(ts_url: str) -> None:
        nonlocal total_meta_bytes
        if ts_url in visited_tilesets:
            return
        visited_tilesets.add(ts_url)
        ts_data, nbytes = fetch_json_cached(ts_url)
        total_meta_bytes += nbytes
        root = ts_data.get("root")
        if root:
            walk_node(root, ts_url)

    def walk_node(node: dict[str, Any], base_url: str) -> None:
        bv = node.get("boundingVolume", {})
        region = bv.get("region")
        if region and not region_intersects_bbox(region, bbox):
            return

        content = node.get("content") or {}
        uri = content.get("uri") or content.get("url")
        children = node.get("children") or []

        if uri and uri.lower().endswith(".json"):
            child_ts_url = urljoin(base_url, uri)
            walk_tileset(child_ts_url)
            for ch in children:
                walk_node(ch, base_url)
            return

        if children:
            for ch in children:
                walk_node(ch, base_url)
        elif uri and uri.lower().endswith(".b3dm"):
            full_url = urljoin(base_url, uri)
            if full_url not in seen_leaves:
                seen_leaves.add(full_url)
                leaf_urls.append(full_url)

    walk_tileset(tileset_url)
    return leaf_urls, total_meta_bytes


def fetch_b3dm_bytes(url: str) -> tuple[str, bytes | None, int]:
    key = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    fname = Path(url).name
    cache_file = CACHE_DIR / "plateau_b3dm" / f"{key}_{fname}"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists():
        return url, cache_file.read_bytes(), 0

    for attempt in range(3):
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=25)
            if resp.status_code == 200 and len(resp.content) > 28:
                cache_file.write_bytes(resp.content)
                return url, resp.content, len(resp.content)
        except Exception:
            time.sleep(0.6 * (attempt + 1))
    return url, None, 0


def _read_accessor(
    gltf: dict[str, Any], bin_buf: bytes, accessor_idx: int
) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    count_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dtype = comp_map[acc["componentType"]]
    ncomp = count_map[acc["type"]]
    count = acc["count"]
    byte_off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    byte_stride = bv.get("byteStride")
    item_bytes = np.dtype(dtype).itemsize * ncomp
    if not byte_stride or byte_stride == item_bytes:
        arr = np.frombuffer(bin_buf, dtype=dtype, count=count * ncomp, offset=byte_off)
        return arr.reshape((count, ncomp)) if ncomp > 1 else arr
    out = np.empty((count, ncomp), dtype=dtype)
    for i in range(count):
        off = byte_off + i * byte_stride
        out[i] = np.frombuffer(bin_buf, dtype=dtype, count=ncomp, offset=off)
    return out if ncomp > 1 else out.ravel()


def _node_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
    m = np.eye(4, dtype=np.float64)
    if "scale" in node:
        sx, sy, sz = node["scale"]
        m = m @ np.diag([sx, sy, sz, 1.0])
    if "rotation" in node:
        qx, qy, qz, qw = node["rotation"]
        rot = np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), 0],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), 0],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        m = rot @ m
    if "translation" in node:
        tx, ty, tz = node["translation"]
        t = np.eye(4, dtype=np.float64)
        t[:3, 3] = [tx, ty, tz]
        m = t @ m
    return m


def parse_b3dm_buildings(raw: bytes) -> list[dict[str, Any]]:
    """
    Parse one PLATEAU .b3dm file and return a list of building dicts:
      {
        "gml_id": str,
        "name": str,
        "usage": str,
        "measured_height": float | None,
        "tris_enu": np.ndarray (T, 3, 3) float32 in Local ENU (X=East, Y=Up, Z=South)
      }
    """
    if len(raw) < 28 or raw[:4] != b"b3dm":
        return []

    _, _, ft_json_len, ft_bin_len, bt_json_len, bt_bin_len = struct.unpack_from("<6I", raw, 4)
    ft_json_raw = raw[28 : 28 + ft_json_len].decode("utf-8", errors="ignore").strip("\x00 \t\r\n")
    ft_json = json.loads(ft_json_raw) if ft_json_raw else {}

    bt_off = 28 + ft_json_len + ft_bin_len
    bt_json_raw = (
        raw[bt_off : bt_off + bt_json_len].decode("utf-8", errors="ignore").strip("\x00 \t\r\n")
    )
    bt_json = json.loads(bt_json_raw) if bt_json_raw else {}

    glb_off = bt_off + bt_json_len + bt_bin_len
    if glb_off + 20 > len(raw) or raw[glb_off : glb_off + 4] != b"glTF":
        return []

    c0_len, _ = struct.unpack_from("<II", raw, glb_off + 12)
    gltf = json.loads(raw[glb_off + 20 : glb_off + 20 + c0_len].decode("utf-8"))

    c1_off = glb_off + 20 + c0_len
    if c1_off + 8 <= len(raw):
        c1_len, _ = struct.unpack_from("<II", raw, c1_off)
        bin_buf = raw[c1_off + 8 : c1_off + 8 + c1_len]
    else:
        bin_buf = b""

    # Resolve RTC center (from CESIUM_RTC extension or Feature Table RTC_CENTER)
    rtc = np.zeros(3, dtype=np.float64)
    cesium_rtc = gltf.get("extensions", {}).get("CESIUM_RTC", {}).get("center")
    if cesium_rtc is not None:
        rtc = np.array(cesium_rtc, dtype=np.float64)
    elif "RTC_CENTER" in ft_json and isinstance(ft_json["RTC_CENTER"], list):
        rtc = np.array(ft_json["RTC_CENTER"], dtype=np.float64)

    # Walk scene graph to collect (mesh_idx, world_matrix)
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    root_nodes = scenes[0].get("nodes", []) if scenes else list(range(len(nodes)))
    mesh_instances: list[tuple[int, np.ndarray]] = []

    def visit_node(idx: int, parent_mat: np.ndarray) -> None:
        nd = nodes[idx]
        mat = parent_mat @ _node_matrix(nd)
        if "mesh" in nd:
            mesh_instances.append((nd["mesh"], mat))
        for ch in nd.get("children", []):
            visit_node(ch, mat)

    for r_idx in root_nodes:
        visit_node(r_idx, np.eye(4, dtype=np.float64))

    # Extract per-batch triangles
    tris_by_batch: dict[int, list[np.ndarray]] = {}
    meshes = gltf.get("meshes", [])

    for mesh_idx, node_mat in mesh_instances:
        for prim in meshes[mesh_idx].get("primitives", []):
            pts = None
            faces = None
            batch_ids = None

            dext = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
            if dext is not None:
                bv = gltf["bufferViews"][dext["bufferView"]]
                b_off = bv.get("byteOffset", 0)
                d_bytes = bin_buf[b_off : b_off + bv["byteLength"]]
                dmesh = DracoPy.decode(d_bytes)
                pts = np.asarray(dmesh.points, dtype=np.float64)
                faces = np.asarray(dmesh.faces, dtype=np.int32)
                attr_map = dext.get("attributes", {})
                bid_uid = attr_map.get("_BATCHID")
                if bid_uid is not None:
                    b_attr = dmesh.get_attribute_by_unique_id(bid_uid)
                    if b_attr is not None:
                        batch_ids = np.asarray(b_attr["data"], dtype=np.int32).ravel()
            else:
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                pts = _read_accessor(gltf, bin_buf, attrs["POSITION"]).astype(np.float64)
                if "indices" in prim:
                    idx_arr = _read_accessor(gltf, bin_buf, prim["indices"]).astype(np.int32).ravel()
                    faces = idx_arr.reshape((-1, 3))
                else:
                    faces = np.arange(len(pts), dtype=np.int32).reshape((-1, 3))
                if "_BATCHID" in attrs:
                    batch_ids = (
                        _read_accessor(gltf, bin_buf, attrs["_BATCHID"]).astype(np.int32).ravel()
                    )

            if pts is None or faces is None or len(faces) == 0:
                continue

            # Apply node transform in glTF Y-up space
            if not np.allclose(node_mat, np.eye(4)):
                ones = np.ones((len(pts), 1), dtype=np.float64)
                pts = (np.hstack([pts, ones]) @ node_mat.T)[:, :3]

            # 3D Tiles 1.0 default glTF Y-up -> ECEF Z-up: (x, -z, y) + RTC
            ecef_x = pts[:, 0] + rtc[0]
            ecef_y = -pts[:, 2] + rtc[1]
            ecef_z = pts[:, 1] + rtc[2]

            ex, ey, ez = ecef_to_enu(ecef_x, ecef_y, ecef_z)
            enu_pts = np.column_stack([ex, ey, ez]).astype(np.float32)

            if batch_ids is None or len(batch_ids) != len(pts):
                batch_ids = np.zeros(len(pts), dtype=np.int32)

            tri_pts = enu_pts[faces]  # (T, 3, 3)
            tri_bids = batch_ids[faces[:, 0]]
            for bid in np.unique(tri_bids):
                mask = tri_bids == bid
                tris_by_batch.setdefault(int(bid), []).append(tri_pts[mask])

    # Assemble per-building metadata from Batch Table
    batch_attrs = bt_json.get("attributes") if isinstance(bt_json.get("attributes"), list) else []
    gml_ids = bt_json.get("gml_id") if isinstance(bt_json.get("gml_id"), list) else []
    names = bt_json.get("gml:name") if isinstance(bt_json.get("gml:name"), list) else []
    usages = bt_json.get("bldg:usage") if isinstance(bt_json.get("bldg:usage"), list) else []
    heights = (
        bt_json.get("bldg:measuredHeight")
        if isinstance(bt_json.get("bldg:measuredHeight"), list)
        else []
    )
    addrs = bt_json.get("bldg:address") if isinstance(bt_json.get("bldg:address"), list) else []

    out_buildings: list[dict[str, Any]] = []
    for bid, tri_chunks in tris_by_batch.items():
        tris = np.concatenate(tri_chunks, axis=0)
        if len(tris) == 0:
            continue

        attr = batch_attrs[bid] if 0 <= bid < len(batch_attrs) and isinstance(batch_attrs[bid], dict) else {}
        gml_id = (
            (gml_ids[bid] if 0 <= bid < len(gml_ids) else None)
            or attr.get("gml:id")
            or f"anon_{bid}_{tris[0, 0, 0]:.1f}_{tris[0, 0, 2]:.1f}"
        )
        name = (names[bid] if 0 <= bid < len(names) else None) or attr.get("gml:name") or ""
        usage = (usages[bid] if 0 <= bid < len(usages) else None) or attr.get("bldg:usage") or "建築物"
        addr = (addrs[bid] if 0 <= bid < len(addrs) else None) or attr.get("bldg:address") or ""
        mh_raw = (
            heights[bid]
            if 0 <= bid < len(heights) and heights[bid] is not None
            else attr.get("bldg:measuredHeight")
        )
        try:
            mh = float(mh_raw) if mh_raw is not None else None
        except (TypeError, ValueError):
            mh = None

        out_buildings.append(
            {
                "gml_id": str(gml_id),
                "name": str(name).strip() if name else "",
                "address": str(addr).strip() if addr else "",
                "usage": str(usage).strip() if usage else "建築物",
                "measured_height": mh,
                "tris_enu": tris,
            }
        )

    return out_buildings


def rasterize_building_triangles(
    tris: np.ndarray,
    bldg_id: int,
    mask_roof: np.ndarray,
    mask_id: np.ndarray,
    grid_size: int = GRID_SIZE,
) -> int:
    """
    Rasterize a building's 3D triangles (T, 3, 3) onto grid_size x grid_size bldg_mask grid,
    writing max roof elevation and buildingId. Returns number of covered pixels.
    """
    cell_size = WORLD_SIZE / float(grid_size)
    # Filter to triangles with non-zero XZ footprint area (skip purely vertical walls)
    v0x, v0y, v0z = tris[:, 0, 0], tris[:, 0, 1], tris[:, 0, 2]
    v1x, v1y, v1z = tris[:, 1, 0], tris[:, 1, 1], tris[:, 1, 2]
    v2x, v2y, v2z = tris[:, 2, 0], tris[:, 2, 1], tris[:, 2, 2]

    area2 = (v1x - v0x) * (v2z - v0z) - (v2x - v0x) * (v1z - v0z)
    keep = np.abs(area2) > 0.05
    if not np.any(keep):
        # Fallback: mark centroid pixel
        cx = float(tris[:, :, 0].mean())
        cz = float(tris[:, :, 2].mean())
        ix, iz = enu_to_grid(cx, cz, grid_size=grid_size)
        if 0 <= ix < grid_size and 0 <= iz < grid_size:
            ry = float(tris[:, :, 1].max())
            if ry > mask_roof[iz, ix]:
                mask_roof[iz, ix] = ry
                mask_id[iz, ix] = float(bldg_id)
                return 1
        return 0

    covered_cells: set[tuple[int, int]] = set()
    idxs = np.nonzero(keep)[0]
    for ti in idxs:
        ax, ay, az = float(v0x[ti]), float(v0y[ti]), float(v0z[ti])
        bx, by, bz = float(v1x[ti]), float(v1y[ti]), float(v1z[ti])
        cx, cy, cz = float(v2x[ti]), float(v2y[ti]), float(v2z[ti])
        denom = float(area2[ti])

        min_x = min(ax, bx, cx)
        max_x = max(ax, bx, cx)
        min_z = min(az, bz, cz)
        max_z = max(az, bz, cz)

        ix0 = max(0, int(math.floor((min_x + HALF_WORLD) / cell_size)))
        ix1 = min(grid_size - 1, int(math.floor((max_x + HALF_WORLD) / cell_size)))
        iz0 = max(0, int(math.floor((min_z + HALF_WORLD) / cell_size)))
        iz1 = min(grid_size - 1, int(math.floor((max_z + HALF_WORLD) / cell_size)))
        if ix0 > ix1 or iz0 > iz1:
            continue

        px = -HALF_WORLD + (np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5) * cell_size
        pz = -HALF_WORLD + (np.arange(iz0, iz1 + 1, dtype=np.float32) + 0.5) * cell_size
        gpx, gpz = np.meshgrid(px, pz)

        w0 = ((bx - gpx) * (cz - gpz) - (cx - gpx) * (bz - gpz)) / denom
        w1 = ((cx - gpx) * (az - gpz) - (ax - gpx) * (cz - gpz)) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue

        ry = w0[inside] * ay + w1[inside] * by + w2[inside] * cy
        rows, cols = np.nonzero(inside)
        rows = rows + iz0
        cols = cols + ix0
        cur = mask_roof[rows, cols]
        upd = ry > cur
        if np.any(upd):
            ur = rows[upd]
            uc = cols[upd]
            mask_roof[ur, uc] = ry[upd]
            mask_id[ur, uc] = float(bldg_id)
        for r_i, c_i in zip(rows.tolist(), cols.tolist()):
            covered_cells.add((r_i, c_i))

    return len(covered_cells)


def _rasterize_chunk_from_mesh(
    tris: np.ndarray,
    tri_bids: np.ndarray,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rasterize a chunk of non-vertical triangles (K, 3, 3) into local (mask_roof, mask_id)
    for lock-free parallel reduction across 12 CPU threads.
    """
    cell_size = WORLD_SIZE / float(grid_size)
    mask_roof = np.zeros((grid_size, grid_size), dtype=np.float32)
    mask_id = np.zeros((grid_size, grid_size), dtype=np.float32)

    v0x, v0y, v0z = tris[:, 0, 0], tris[:, 0, 1], tris[:, 0, 2]
    v1x, v1y, v1z = tris[:, 1, 0], tris[:, 1, 1], tris[:, 1, 2]
    v2x, v2y, v2z = tris[:, 2, 0], tris[:, 2, 1], tris[:, 2, 2]
    area2 = (v1x - v0x) * (v2z - v0z) - (v2x - v0x) * (v1z - v0z)

    for ti in range(len(tris)):
        denom = float(area2[ti])
        if abs(denom) <= 0.05:
            continue
        ax, ay, az = float(v0x[ti]), float(v0y[ti]), float(v0z[ti])
        bx, by, bz = float(v1x[ti]), float(v1y[ti]), float(v1z[ti])
        cx, cy, cz = float(v2x[ti]), float(v2y[ti]), float(v2z[ti])
        bid_f = float(tri_bids[ti])

        min_x = min(ax, bx, cx)
        max_x = max(ax, bx, cx)
        min_z = min(az, bz, cz)
        max_z = max(az, bz, cz)

        ix0 = max(0, int(math.floor((min_x + HALF_WORLD) / cell_size)))
        ix1 = min(grid_size - 1, int(math.floor((max_x + HALF_WORLD) / cell_size)))
        iz0 = max(0, int(math.floor((min_z + HALF_WORLD) / cell_size)))
        iz1 = min(grid_size - 1, int(math.floor((max_z + HALF_WORLD) / cell_size)))
        if ix0 > ix1 or iz0 > iz1:
            continue

        px = -HALF_WORLD + (np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5) * cell_size
        pz = -HALF_WORLD + (np.arange(iz0, iz1 + 1, dtype=np.float32) + 0.5) * cell_size
        gpx, gpz = np.meshgrid(px, pz)

        inv_denom = 1.0 / denom
        w0 = ((bx - gpx) * (cz - gpz) - (cx - gpx) * (bz - gpz)) * inv_denom
        w1 = ((cx - gpx) * (az - gpz) - (ax - gpx) * (cz - gpz)) * inv_denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue

        ry = w0[inside] * ay + w1[inside] * by + w2[inside] * cy
        rows, cols = np.nonzero(inside)
        rows = rows + iz0
        cols = cols + ix0
        cur = mask_roof[rows, cols]
        upd = ry > cur
        if np.any(upd):
            ur = rows[upd]
            uc = cols[upd]
            mask_roof[ur, uc] = ry[upd]
            mask_id[ur, uc] = bid_f

    return mask_roof, mask_id


def rebake_mask_from_buildings_bin(grid_size: int, workers: int) -> None:
    """
    Fast path: Reuse existing verified public/data/shibuya/buildings.bin (7,999 LoD2 buildings)
    and bldg_meta.json, re-rasterizing bldg_mask.rg32f at 2048x2048 using parallel workers.
    """
    t0 = time.perf_counter()
    cell_size = WORLD_SIZE / float(grid_size)
    dem_path = OUT_DIR / "dem.f32"
    bin_path = OUT_DIR / "buildings.bin"
    meta_path = OUT_DIR / "bldg_meta.json"
    if not dem_path.exists():
        raise FileNotFoundError("dem.f32 not found! Run 01_fetch_gsi_dem.py first.")
    if not bin_path.exists() or not meta_path.exists():
        raise FileNotFoundError("buildings.bin or bldg_meta.json missing; run without --reuse-buildings.")

    dem = np.fromfile(dem_path, dtype="<f4").reshape((grid_size, grid_size))
    bldg_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bldg_count = len(bldg_meta)

    raw_bin = bin_path.read_bytes()
    magic, v_cnt, i_cnt, _ = struct.unpack_from("<4I", raw_bin, 0)
    if magic != BUILDINGS_MAGIC:
        raise ValueError(f"Invalid buildings.bin magic: {hex(magic)}")

    verts = np.frombuffer(raw_bin, dtype="<f4", count=v_cnt * 8, offset=16).reshape((v_cnt, 8))
    indices = np.frombuffer(raw_bin, dtype="<u4", count=i_cnt, offset=16 + v_cnt * 32).reshape((-1, 3))

    tris = verts[indices, :3]  # (T, 3, 3)
    tri_bids = np.rint(verts[indices[:, 0], 6]).astype(np.int32)

    # Pre-filter to triangles with non-zero XZ footprint area (roofs, terraces, overhangs)
    v0x, v0z = tris[:, 0, 0], tris[:, 0, 2]
    v1x, v1z = tris[:, 1, 0], tris[:, 1, 2]
    v2x, v2z = tris[:, 2, 0], tris[:, 2, 2]
    area2 = (v1x - v0x) * (v2z - v0z) - (v2x - v0x) * (v1z - v0z)
    keep = np.abs(area2) > 0.05
    horiz_tris = np.ascontiguousarray(tris[keep])
    horiz_bids = np.ascontiguousarray(tri_bids[keep])

    print(
        f"[02_fetch_plateau_bldg] Reusing {bin_path.name} ({bldg_count:,} LoD2 buildings, "
        f"{len(horiz_tris):,}/{len(tris):,} roof/footprint tris) -> rasterizing {grid_size}x{grid_size} "
        f"({cell_size:.1f}m/px) with {workers} threads..."
    )

    n_chunks = max(1, workers)
    tri_chunks = np.array_split(horiz_tris, n_chunks)
    bid_chunks = np.array_split(horiz_bids, n_chunks)

    mask_roof = np.zeros((grid_size, grid_size), dtype=np.float32)
    mask_id = np.zeros((grid_size, grid_size), dtype=np.float32)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(_rasterize_chunk_from_mesh, tc, bc, grid_size)
            for tc, bc in zip(tri_chunks, bid_chunks)
            if len(tc) > 0
        ]
        for fut in as_completed(futs):
            part_roof, part_id = fut.result()
            upd = part_roof > mask_roof
            mask_roof[upd] = part_roof[upd]
            mask_id[upd] = part_id[upd]

    # Ensure every building in bldg_meta occupies at least its centroid cell
    present_ids = set(np.unique(mask_id[mask_id > 0.5]).astype(np.int32).tolist())
    fallback_filled = 0
    for m in bldg_meta:
        bid = int(m["id"])
        if bid not in present_ids:
            cx, cz = float(m["centroid"][0]), float(m["centroid"][1])
            ix, iz = enu_to_grid(cx, cz, grid_size=grid_size)
            if 0 <= ix < grid_size and 0 <= iz < grid_size:
                ry = float(m["baseElev"]) + float(m["height"])
                if ry > mask_roof[iz, ix]:
                    mask_roof[iz, ix] = ry
                    mask_id[iz, ix] = float(bid)
                    fallback_filled += 1

    # Enforce roofElev >= DEM + 2.0m on all occupied building cells
    bldg_cells = mask_id > 0.5
    mask_roof[bldg_cells] = np.maximum(mask_roof[bldg_cells], dem[bldg_cells] + 2.0)

    bldg_mask = np.stack([mask_roof, mask_id], axis=-1).astype("<f4")
    mask_path = OUT_DIR / "bldg_mask.rg32f"
    bldg_mask.tofile(mask_path)

    cov_pct = float(bldg_cells.mean() * 100.0)
    elapsed = time.perf_counter() - t0
    update_manifest(
        {
            "gridSize": grid_size,
            "cellSize": cell_size,
            "buildingCount": bldg_count,
            "vertexCount": v_cnt,
            "indexCount": i_cnt,
        }
    )

    print(
        f"[02_fetch_plateau_bldg] Re-rasterized {mask_path.name} "
        f"({mask_path.stat().st_size / (1024 * 1024):.2f} MB) in {elapsed:.2f}s | "
        f"coverage={cov_pct:.2f}% ({int(bldg_cells.sum()):,} cells), centroidFallbacks={fallback_filled}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch/Rasterize PLATEAU 13113 LoD2 buildings")
    parser.add_argument("--grid", type=int, default=GRID_SIZE, choices=[1024, 2048], help="Target bldg_mask grid size")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent worker threads")
    parser.add_argument(
        "--reuse-buildings",
        action="store_true",
        help="Reuse existing buildings.bin & bldg_meta.json and only re-rasterize bldg_mask.rg32f",
    )
    args = parser.parse_args()

    ensure_dirs()
    if args.reuse_buildings:
        rebake_mask_from_buildings_bin(args.grid, args.workers)
        return

    grid_size = args.grid
    cell_size = WORLD_SIZE / float(grid_size)
    t0 = time.perf_counter()

    # Load DEM for accurate ground elevation reference & vertical check
    dem_path = OUT_DIR / "dem.f32"
    if not dem_path.exists():
        raise FileNotFoundError("dem.f32 not found! Run 01_fetch_gsi_dem.py first.")
    dem = np.fromfile(dem_path, dtype="<f4").reshape((grid_size, grid_size))

    # Precompute known landmark ENU positions
    from common_geo import lonlat_to_enu

    known_landmarks_enu = []
    for lname, llat, llon, rad in KNOWN_LANDMARK_BUILDINGS:
        lx, lz = lonlat_to_enu(llon, llat)
        known_landmarks_enu.append((lname, lx, lz, rad))

    bbox = get_domain_lonlat_bbox(pad_m=50.0)
    print(f"[02_fetch_plateau_bldg] Discovering PLATEAU 13113 LoD2 tiles for bbox={tuple(round(v, 5) for v in bbox)}")

    try:
        leaf_urls, meta_bytes = collect_leaf_b3dm_urls(PLATEAU_ROOT_TILESET, bbox)
    except Exception as exc:
        print(f"[02_fetch_plateau_bldg] Primary API failed ({exc}), trying direct PLATEAU CMS tileset...")
        leaf_urls, meta_bytes = collect_leaf_b3dm_urls(PLATEAU_DIRECT_TILESET, bbox)

    print(f"[02_fetch_plateau_bldg] Found {len(leaf_urls)} intersecting leaf .b3dm tiles")
    if not leaf_urls:
        raise RuntimeError("No PLATEAU leaf tiles found for Shibuya bbox.")

    downloaded_bytes = meta_bytes
    raw_tiles: list[tuple[str, bytes]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fetch_b3dm_bytes, u) for u in leaf_urls]
        for fut in as_completed(futs):
            u, content, nbytes = fut.result()
            downloaded_bytes += nbytes
            if content is not None:
                raw_tiles.append((u, content))

    raw_tiles.sort(key=lambda item: item[0])
    print(
        f"[02_fetch_plateau_bldg] Fetched {len(raw_tiles)}/{len(leaf_urls)} tiles "
        f"(network download: {downloaded_bytes / (1024 * 1024):.2f} MB)"
    )

    # Parse all tiles and deduplicate by gml_id
    buildings_by_id: dict[str, dict[str, Any]] = {}
    for _, raw in raw_tiles:
        try:
            b_list = parse_b3dm_buildings(raw)
        except Exception:
            continue
        for b in b_list:
            gid = b["gml_id"]
            if gid not in buildings_by_id:
                buildings_by_id[gid] = b
            else:
                # Merge triangles if same gml_id split across adjacent tiles
                buildings_by_id[gid]["tris_enu"] = np.concatenate(
                    [buildings_by_id[gid]["tris_enu"], b["tris_enu"]], axis=0
                )

    print(f"[02_fetch_plateau_bldg] Parsed {len(buildings_by_id)} unique raw buildings")

    # Filter buildings inside [-1024, +1024]^2, compute normals, rasterize bldg_mask, build binary buffers
    mask_roof = np.zeros((grid_size, grid_size), dtype=np.float32)
    mask_id = np.zeros((grid_size, grid_size), dtype=np.float32)

    all_vertices: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []
    bldg_meta: list[dict[str, Any]] = []

    vertex_cursor = 0
    bldg_counter = 0
    geoid_residuals: list[float] = []

    for gid in sorted(buildings_by_id.keys()):
        b = buildings_by_id[gid]
        tris = b["tris_enu"]  # (T, 3, 3)

        # Compute centroid in XZ
        all_x = tris[:, :, 0]
        all_y = tris[:, :, 1]
        all_z = tris[:, :, 2]
        cx = float(all_x.mean())
        cz = float(all_z.mean())

        # Strict domain filter: centroid within [-1022, +1022]
        if abs(cx) > HALF_WORLD - 2.0 or abs(cz) > HALF_WORLD - 2.0:
            continue

        # Clamp any stray outlier vertices safely within domain margins
        if np.any(np.abs(all_x) > HALF_WORLD + 60.0) or np.any(np.abs(all_z) > HALF_WORLD + 60.0):
            continue

        # Filter degenerate triangles and compute outward ENU normals
        v0 = tris[:, 0, :]
        v1 = tris[:, 1, :]
        v2 = tris[:, 2, :]
        e1 = v1 - v0
        e2 = v2 - v0
        cross = np.cross(e1, e2)
        norms_len = np.linalg.norm(cross, axis=1)
        valid_tri = (norms_len > 1e-4) & np.all(np.isfinite(tris), axis=(1, 2))
        if not np.any(valid_tri):
            continue

        tris = tris[valid_tri]
        cross = cross[valid_tri]
        norms_len = norms_len[valid_tri]
        fnorm = cross / norms_len[:, None]

        # Ensure roof faces point upward (+Y in right-handed Local ENU)
        horiz = np.abs(fnorm[:, 1]) > 0.7
        if np.any(horiz) and float(fnorm[horiz, 1].mean()) < 0.0:
            tris = tris[:, [0, 2, 1], :]
            fnorm = -fnorm

        ix, iz = enu_to_grid(cx, cz, grid_size=grid_size)
        ix = max(0, min(grid_size - 1, ix))
        iz = max(0, min(grid_size - 1, iz))
        dem_ground = float(dem[iz, ix])

        min_y = float(tris[:, :, 1].min())
        max_y = float(tris[:, :, 1].max())
        geoid_residuals.append(min_y - dem_ground)

        # Ground reference: keep true LoD2 roof height, ensure base sits nicely at or below DEM
        base_elev = min(dem_ground, min_y)
        height = max(max_y - dem_ground, b["measured_height"] or 0.0, 2.5)
        if max_y < dem_ground + 2.0:
            # Lift degenerate below-ground mesh artifact to DEM
            lift = (dem_ground + 0.5) - min_y
            tris = tris.copy()
            tris[:, :, 1] += lift
            min_y += lift
            max_y += lift
            base_elev = dem_ground
            height = max(max_y - base_elev, 2.5)

        bldg_counter += 1
        bldg_id = bldg_counter

        # Rasterize into bldg_mask.rg32f
        pix_count = rasterize_building_triangles(tris, bldg_id, mask_roof, mask_id, grid_size=grid_size)
        if pix_count == 0:
            # Ensure even small buildings occupy their centroid cell
            if max_y > mask_roof[iz, ix]:
                mask_roof[iz, ix] = max_y
                mask_id[iz, ix] = float(bldg_id)
            pix_count = 1

        # Compute footprint area from rasterized cells (or projected horizontal triangles)
        horiz_area = float(0.5 * np.abs(cross[horiz, 1]).sum()) if np.any(horiz) else 0.0
        footprint_area = max(pix_count * cell_size * cell_size, horiz_area * 0.5, 4.0)

        # Resolve display name
        disp_name = b["name"]
        if not disp_name and height >= 35.0:
            for lname, lx, lz, lrad in known_landmarks_enu:
                if math.hypot(cx - lx, cz - lz) <= lrad:
                    disp_name = lname
                    break
        if not disp_name:
            disp_name = b["address"] if b["address"] else f"Shibuya Bldg #{bldg_id}"

        # Drop strictly downward-facing buried ground caps (never visible, saves ~15% triangles)
        keep_vis = ~((fnorm[:, 1] < -0.92) & (tris[:, :, 1].max(axis=1) <= dem_ground + 1.2))
        if np.any(keep_vis):
            vis_tris = tris[keep_vis]
            vis_fnorm = fnorm[keep_vis]
        else:
            vis_tris = tris
            vis_fnorm = fnorm

        # Pack & deduplicate coplanar shared vertices (preserves sharp 90-deg edges via normal key)
        n_tris = len(vis_tris)
        n_raw_verts = n_tris * 3
        pos_flat = vis_tris.reshape((n_raw_verts, 3))
        norm_flat = np.repeat(vis_fnorm, 3, axis=0)
        rel_h = np.clip((pos_flat[:, 1] - dem_ground) / max(height, 1.0), 0.0, 1.0)

        # Quantized key (pos to 5mm, normal to 0.02) to weld shared vertices on same plane
        key_arr = np.column_stack(
            [
                np.rint(pos_flat * 200.0).astype(np.int32),
                np.rint(norm_flat * 50.0).astype(np.int32),
            ]
        )
        # Structured view for fast 1D unique
        key_view = np.ascontiguousarray(key_arr).view(
            np.dtype((np.void, key_arr.dtype.itemsize * key_arr.shape[1]))
        ).ravel()
        _, uniq_idx, inv_idx = np.unique(key_view, return_index=True, return_inverse=True)

        u_pos = pos_flat[uniq_idx].astype(np.float32)
        u_norm = norm_flat[uniq_idx].astype(np.float32)
        u_rel_h = rel_h[uniq_idx].astype(np.float32)
        n_uverts = len(uniq_idx)
        bid_col = np.full((n_uverts, 1), float(bldg_id), dtype=np.float32)

        verts = np.hstack([u_pos, u_norm, bid_col, u_rel_h[:, None]])
        indices = (inv_idx.astype(np.uint32) + np.uint32(vertex_cursor))
        vertex_cursor += n_uverts

        all_vertices.append(verts)
        all_indices.append(indices)
        bldg_meta.append(
            {
                "id": bldg_id,
                "name": disp_name,
                "centroid": [round(cx, 2), round(cz, 2)],
                "baseElev": round(base_elev, 2),
                "height": round(height, 2),
                "footprintArea": round(footprint_area, 1),
                "usage": b["usage"],
            }
        )

    if bldg_counter == 0:
        raise RuntimeError("Zero valid buildings extracted from PLATEAU tiles!")

    # Ensure every masked building pixel has roofElev >= dem + 2.0m
    bldg_cells = mask_id > 0.5
    mask_roof[bldg_cells] = np.maximum(mask_roof[bldg_cells], dem[bldg_cells] + 2.0)

    # Write bldg_mask.rg32f (1024x1024x2 float32 = 8,388,608 bytes)
    bldg_mask = np.stack([mask_roof, mask_id], axis=-1).astype("<f4")
    mask_path = OUT_DIR / "bldg_mask.rg32f"
    bldg_mask.tofile(mask_path)

    # Write buildings.bin (16B header + vertexCount*32B + indexCount*4B)
    verts_all = np.concatenate(all_vertices, axis=0).astype("<f4")
    indices_all = np.concatenate(all_indices, axis=0).astype("<u4")
    vertex_count = int(verts_all.shape[0])
    index_count = int(indices_all.shape[0])

    bin_path = OUT_DIR / "buildings.bin"
    with open(bin_path, "wb") as f:
        header = struct.pack("<4I", BUILDINGS_MAGIC, vertex_count, index_count, 0)
        f.write(header)
        verts_all.tofile(f)
        indices_all.tofile(f)

    # Write bldg_meta.json
    meta_path = OUT_DIR / "bldg_meta.json"
    meta_path.write_text(json.dumps(bldg_meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    cov_pct = float(bldg_cells.mean() * 100.0)
    med_res = float(np.median(geoid_residuals)) if geoid_residuals else 0.0
    max_h = max(m["height"] for m in bldg_meta)
    elapsed = time.perf_counter() - t0

    update_manifest(
        {
            "gridSize": grid_size,
            "cellSize": cell_size,
            "buildingCount": bldg_counter,
            "vertexCount": vertex_count,
            "indexCount": index_count,
            "dataSource": "real",
            "sources": {
                "buildings": f"Project PLATEAU 13113 Shibuya LoD2 3D Tiles ({len(raw_tiles)} tiles)"
            },
        }
    )

    print(
        f"[02_fetch_plateau_bldg] Done in {elapsed:.2f}s | buildings={bldg_counter:,}, "
        f"verts={vertex_count:,}, tris={index_count // 3:,}, maxHeight={max_h:.1f}m, "
        f"maskCoverage={cov_pct:.2f}%, median(bldgMinY-DEM)={med_res:+.2f}m"
    )
    print(
        f"  -> {bin_path.name}: {bin_path.stat().st_size / (1024 * 1024):.2f} MB | "
        f"{mask_path.name}: {mask_path.stat().st_size / (1024 * 1024):.2f} MB | "
        f"{meta_path.name}: {meta_path.stat().st_size / (1024 * 1024):.2f} MB"
    )


if __name__ == "__main__":
    main()
