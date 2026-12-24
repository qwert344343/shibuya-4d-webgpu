"""
Offline high-fidelity fallback dataset generator for Shibuya-4D WebGPU.
Use ONLY when external open-data endpoints (GSI / PLATEAU / OSM) are unreachable.
Produces a synthetic dataset in public/data/shibuya/
with realistic Shibuya bowl topography (~15m valley to ~38m ridges), iconic skyline
towers, urban road/park/river parameters, POIs, and 2048x2048 synthetic orthophoto.
"""

from __future__ import annotations

import json
import math
import struct
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from common_geo import (
    BUILDINGS_MAGIC,
    CELL_SIZE,
    GRID_SIZE,
    HALF_WORLD,
    ORTHO_SIZE,
    OUT_DIR,
    encode_surface_rgba,
    ensure_dirs,
    enu_to_grid,
    grid_centers_enu,
    lonlat_to_enu,
    update_manifest,
)


def make_box_mesh(
    cx: float,
    cz: float,
    wx: float,
    wz: float,
    base_y: float,
    height: float,
    yaw_rad: float,
    bldg_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a closed, outward-facing CCW box mesh (top + 4 sides) in Local ENU
    (X=East, Y=Up, Z=South), returning (verts [N, 8] f32, indices [M] u32).
    """
    hx, hz = wx * 0.5, wz * 0.5
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    # 4 corners in local XZ (CCW looking from +Y down -> X=East, Z=South)
    # Wait: in (X=East, Z=South), going (hx, -hz) -> (-hx, -hz) -> (-hx, hz) -> (hx, hz)
    # is CCW looking down from +Y! Let's verify: e1=(-2hx,0,0), e2=(-2hx,0,2hz) -> e1 x e2 = (0, 4hx*hz, 0) = +Y!
    local_corners = [
        (hx, -hz),   # 0: NE
        (-hx, -hz),  # 1: NW
        (-hx, hz),   # 2: SW
        (hx, hz),    # 3: SE
    ]
    pts_xz = [(cx + lx * c - lz * s, cz + lx * s + lz * c) for lx, lz in local_corners]
    y0 = base_y - 1.5  # embed foundation slightly below slope
    y1 = base_y + height

    verts_list: list[list[float]] = []

    def add_quad(p0, p1, p2, p3, rel0, rel1, rel2, rel3):
        v0 = np.array(p0, dtype=np.float32)
        v1 = np.array(p1, dtype=np.float32)
        v2 = np.array(p2, dtype=np.float32)
        n = np.cross(v1 - v0, v2 - v0)
        nl = float(np.linalg.norm(n))
        n = n / nl if nl > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        bid = float(bldg_id)
        for p, rh in [(p0, rel0), (p1, rel1), (p2, rel2), (p0, rel0), (p2, rel2), (p3, rel3)]:
            verts_list.append([p[0], p[1], p[2], float(n[0]), float(n[1]), float(n[2]), bid, float(rh)])

    # Roof quad (+Y normal)
    r0 = (pts_xz[0][0], y1, pts_xz[0][1])
    r1 = (pts_xz[1][0], y1, pts_xz[1][1])
    r2 = (pts_xz[2][0], y1, pts_xz[2][1])
    r3 = (pts_xz[3][0], y1, pts_xz[3][1])
    add_quad(r0, r1, r2, r3, 1.0, 1.0, 1.0, 1.0)

    # 4 Side walls (outward normals)
    for k in range(4):
        k_next = (k + 1) % 4
        b0 = (pts_xz[k][0], y0, pts_xz[k][1])
        b1 = (pts_xz[k_next][0], y0, pts_xz[k_next][1])
        t1 = (pts_xz[k_next][0], y1, pts_xz[k_next][1])
        t0 = (pts_xz[k][0], y1, pts_xz[k][1])
        # Outward CCW: b0 -> t0 -> t1 -> b1? Check: k=0(NE)->k=1(NW): b0=(hx,y0,-hz), b1=(-hx,y0,-hz)
        # Outward normal is North (-Z). e1 = t0 - b0 = (0, h, 0), e2 = b1 - b0 = (-2hx, 0, 0)
        # e1 x e2 = (0, h, 0) x (-2hx, 0, 0) = (0, 0, +2hx*h) = +Z (inward!).
        # So b0 -> b1 -> t1 -> t0 gives (b1-b0) x (t1-b0) = (-2hx,0,0) x (-2hx,h,0) = (0, 0, -2hx*h) = -Z (outward!)
        add_quad(b0, b1, t1, t0, 0.0, 0.0, 1.0, 1.0)

    verts = np.array(verts_list, dtype=np.float32)
    indices = np.arange(len(verts_list), dtype=np.uint32)
    return verts, indices


def generate_shibuya_dem() -> np.ndarray:
    """
    Generate realistic Shibuya valley bowl DEM (1024x1024 float32):
    - Shibuya Station / Shibuya River valley floor: ~14.5 - 17.5 m
    - Dogenzaka (West), Miyamasuzaka/Aoyama (East), Daikanyama (SW), Yoyogi (NW): ~34 - 41 m
    """
    xs, zs = grid_centers_enu(GRID_SIZE)
    xx, zz = np.meshgrid(xs, zs)

    # Valley trough along NNE-SSW Shibuya River / Udagawa axis: x_valley(z) ~ 60 + 0.28 * z
    d_river = (xx - (55.0 + 0.28 * zz)) / 420.0
    # Secondary Udagawa tributary coming from NW
    d_uda = (xx - (-0.65 * np.minimum(zz, 0.0) - 40.0)) / 360.0
    valley = np.minimum(1.0 - np.exp(-(d_river**2)), 1.0 - np.exp(-(d_uda**2)) * 0.85)

    # Gentle north-to-south drainage slope along Shibuya River
    ns_slope = -0.0028 * zz  # higher in North (-z), lower in South (+z)
    # Plateau ridges on West (Dogenzaka/Shoto), East (Aoyama), SW (Daikanyama)
    dem = 15.2 + 21.8 * valley + ns_slope

    # Subtle natural micro-topography
    rng = np.random.default_rng(42)
    noise = gaussian_filter(rng.normal(0.0, 1.8, (GRID_SIZE, GRID_SIZE)), sigma=18.0)
    dem = np.clip(dem + noise, 12.5, 42.0).astype(np.float32)
    return dem


def main() -> None:
    t0 = time.perf_counter()
    ensure_dirs()
    print("[generate_dev_fallback] Generating high-fidelity Shibuya offline synthetic dataset...")

    dem = generate_shibuya_dem()
    (OUT_DIR / "dem.f32").write_bytes(dem.astype("<f4").tobytes())

    # Surface params (roads, parks, Shibuya River)
    park_img = Image.new("L", (GRID_SIZE, GRID_SIZE), 0)
    road_img = Image.new("L", (GRID_SIZE, GRID_SIZE), 0)
    river_img = Image.new("L", (GRID_SIZE, GRID_SIZE), 0)
    dp = ImageDraw.Draw(park_img)
    dr = ImageDraw.Draw(road_img)
    drv = ImageDraw.Draw(river_img)

    # Arterial roads + urban grid
    arterials = [
        [(512, 0), (540, 512), (690, 1023)],   # Meiji-dori
        [(0, 740), (512, 520), (1023, 210)],   # R246 / Aoyama-dori
        [(180, 490), (490, 465), (780, 410)],  # Dogenzaka + Miyamasuzaka
        [(120, 120), (490, 465)],              # Bunkamura-dori
        [(490, 465), (430, 100)],              # Koen-dori
        [(60, 0), (100, 520), (220, 1023)],    # Yamate-dori
    ]
    for line in arterials:
        dr.line(line, fill=255, width=10, joint="curve")
    for g in range(64, GRID_SIZE, 64):
        dr.line([(g, 0), (g, GRID_SIZE - 1)], fill=255, width=3)
        dr.line([(0, g), (GRID_SIZE - 1, g)], fill=255, width=3)

    # Parks (Yoyogi SE, Miyashita, Shoto, Aoyama)
    dp.polygon([(0, 0), (360, 0), (340, 200), (160, 260), (0, 220)], fill=255)
    dp.rectangle([508, 260, 540, 390], fill=255)
    dp.rectangle([80, 440, 170, 530], fill=255)
    dp.rectangle([790, 300, 920, 460], fill=255)

    # Shibuya River
    drv.line([(545, 530), (580, 640), (645, 790), (740, 1023)], fill=255, width=6, joint="curve")
    drv.line([(535, 60), (535, 360), (545, 530)], fill=255, width=4, joint="curve")

    road_mask = np.asarray(road_img) > 127
    park_mask = np.asarray(park_img) > 127
    river_mask = np.asarray(river_img) > 127

    landuse = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    landuse[park_mask] = 2
    landuse[road_mask] = 1
    landuse[river_mask] = 3

    manning_n = np.full((GRID_SIZE, GRID_SIZE), 0.045, dtype=np.float32)
    infil_mmh = np.full((GRID_SIZE, GRID_SIZE), 8.0, dtype=np.float32)
    drain_mmh = np.full((GRID_SIZE, GRID_SIZE), 45.0, dtype=np.float32)

    manning_n[landuse == 1], infil_mmh[landuse == 1], drain_mmh[landuse == 1] = 0.016, 2.0, 65.0
    manning_n[landuse == 2], infil_mmh[landuse == 2], drain_mmh[landuse == 2] = 0.065, 55.0, 35.0
    manning_n[landuse == 3], infil_mmh[landuse == 3], drain_mmh[landuse == 3] = 0.025, 10.0, 120.0

    rgba = encode_surface_rgba(manning_n, infil_mmh, drain_mmh, landuse)
    (OUT_DIR / "surface_params.rgba8").write_bytes(rgba.tobytes())

    # Procedural Shibuya buildings (iconic towers + dense urban blocks)
    rng = np.random.default_rng(2025)
    mask_roof = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    mask_id = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    all_verts: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []
    bldg_meta: list[dict[str, Any]] = []
    v_cursor = 0
    bldg_id = 0

    def place_building(
        name: str, cx: float, cz: float, wx: float, wz: float, h: float, yaw: float, usage: str
    ) -> None:
        nonlocal v_cursor, bldg_id
        ix0 = max(0, int(math.floor((cx - wx * 0.5 + HALF_WORLD) / CELL_SIZE)))
        ix1 = min(GRID_SIZE - 1, int(math.floor((cx + wx * 0.5 + HALF_WORLD) / CELL_SIZE)))
        iz0 = max(0, int(math.floor((cz - wz * 0.5 + HALF_WORLD) / CELL_SIZE)))
        iz1 = min(GRID_SIZE - 1, int(math.floor((cz + wz * 0.5 + HALF_WORLD) / CELL_SIZE)))
        if ix0 >= ix1 or iz0 >= iz1:
            return
        # Skip if overlapping parks/rivers/existing buildings
        if np.any(mask_id[iz0 : iz1 + 1, ix0 : ix1 + 1] > 0.5):
            return
        if name.startswith("Shibuya Block") and np.mean(landuse[iz0 : iz1 + 1, ix0 : ix1 + 1] != 0) > 0.25:
            return

        cix, ciz = enu_to_grid(cx, cz)
        cix = max(0, min(GRID_SIZE - 1, cix))
        ciz = max(0, min(GRID_SIZE - 1, ciz))
        base_y = float(dem[ciz, cix])
        bldg_id += 1

        verts, idxs = make_box_mesh(cx, cz, wx, wz, base_y, h, yaw, bldg_id)
        all_verts.append(verts)
        all_indices.append(idxs + v_cursor)
        v_cursor += len(verts)

        mask_roof[iz0 : iz1 + 1, ix0 : ix1 + 1] = base_y + h
        mask_id[iz0 : iz1 + 1, ix0 : ix1 + 1] = float(bldg_id)

        bldg_meta.append(
            {
                "id": bldg_id,
                "name": name,
                "centroid": [round(cx, 2), round(cz, 2)],
                "baseElev": round(base_y, 2),
                "height": round(h, 2),
                "footprintArea": round(wx * wz, 1),
                "usage": usage,
            }
        )

    # Iconic Shibuya towers at real coordinates
    iconic = [
        ("Shibuya Scramble Square", 35.65845, 139.70225, 58, 48, 229.7, 0.12, "商業施設"),
        ("Shibuya Hikarie", 35.65902, 139.70347, 54, 46, 182.5, 0.10, "商業施設"),
        ("Shibuya Stream", 35.65715, 139.70278, 52, 44, 179.9, 0.20, "業務施設"),
        ("Cerulean Tower", 35.65629, 139.69948, 46, 46, 184.0, 0.08, "宿泊施設"),
        ("Shibuya Sakura Stage", 35.65656, 139.70160, 56, 42, 179.0, 0.14, "複合施設"),
        ("Shibuya Fukuras", 35.65736, 139.70039, 48, 40, 103.3, 0.10, "商業施設"),
        ("Shibuya Mark City", 35.65807, 139.69960, 72, 34, 104.0, -0.15, "複合施設"),
        ("Shibuya 109", 35.65951, 139.69872, 32, 32, 49.0, 0.0, "商業施設"),
        ("Shibuya Solasta", 35.65656, 139.69672, 44, 38, 107.0, 0.05, "業務施設"),
        ("Aoyama Oval Building", 35.66261, 139.70870, 50, 38, 78.0, 0.25, "業務施設"),
    ]
    for name, lat, lon, wx, wz, h, yaw, usage in iconic:
        x, z = lonlat_to_enu(lon, lat)
        place_building(name, x, z, wx, wz, h, yaw, usage)

    # Dense surrounding Shibuya fabric
    for gz in range(-980, 980, 36):
        for gx in range(-980, 980, 36):
            cx = gx + float(rng.uniform(-6.0, 6.0))
            cz = gz + float(rng.uniform(-6.0, 6.0))
            dist = math.hypot(cx, cz)
            wx = float(rng.uniform(14.0, 28.0))
            wz = float(rng.uniform(14.0, 28.0))
            # CBD core taller, outer residential shorter
            h_mean = 48.0 * math.exp(-dist / 520.0) + 12.0
            h = float(np.clip(rng.normal(h_mean, h_mean * 0.35), 6.0, 140.0))
            usage = "商業施設" if dist < 450 else "共同住宅"
            place_building(f"Shibuya Block #{bldg_id + 1}", cx, cz, wx, wz, h, 0.0, usage)

    bldg_mask = np.stack([mask_roof, mask_id], axis=-1).astype("<f4")
    (OUT_DIR / "bldg_mask.rg32f").write_bytes(bldg_mask.tobytes())

    verts_all = np.concatenate(all_verts, axis=0).astype("<f4")
    indices_all = np.concatenate(all_indices, axis=0).astype("<u4")
    with open(OUT_DIR / "buildings.bin", "wb") as f:
        f.write(struct.pack("<4I", BUILDINGS_MAGIC, len(verts_all), len(indices_all), 0))
        verts_all.tofile(f)
        indices_all.tofile(f)

    (OUT_DIR / "bldg_meta.json").write_text(
        json.dumps(bldg_meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    # Curated POIs
    poi_specs = [
        ("poi_hachiko", "涩谷站·八公口十字路口", "station", 35.659482, 139.700559),
        ("poi_shibuya_sta", "JR 涩谷站（谷底枢纽）", "station", 35.658034, 139.701636),
        ("poi_dogenzaka", "道玄坂（西坡汇流主道）", "landmark", 35.658740, 139.696780),
        ("poi_shibuya_river", "涩谷川（稻荷桥暗渠出口）", "landmark", 35.656320, 139.703120),
        ("poi_miyashita", "宫下公园 MIYASHITA PARK", "landmark", 35.662020, 139.701980),
        ("poi_hikarie", "Shibuya Hikarie", "landmark", 35.659020, 139.703470),
        ("poi_redcross_hosp", "日本红十字会医疗中心", "hospital", 35.654450, 139.711700),
        ("poi_shibuya_substation", "东京电力 涩谷地下变电所", "substation", 35.660420, 139.700950),
    ]
    pois = []
    for pid, pname, pcat, plat, plon in poi_specs:
        px, pz = lonlat_to_enu(plon, plat)
        ix, iz = enu_to_grid(px, pz)
        ix = max(0, min(GRID_SIZE - 1, ix))
        iz = max(0, min(GRID_SIZE - 1, iz))
        pois.append(
            {
                "id": pid,
                "name": pname,
                "category": pcat,
                "x": round(px, 2),
                "z": round(pz, 2),
                "elev": round(float(dem[iz, ix]), 2),
            }
        )
    (OUT_DIR / "pois.json").write_text(json.dumps(pois, ensure_ascii=False, indent=2), encoding="utf-8")

    # Synthetic 2048x2048 ortho.webp matching landuse & elevation shading
    base_rgb = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)
    shade = np.clip((dem - dem.min()) / max(dem.max() - dem.min(), 1.0), 0.0, 1.0)
    base_rgb[:, :, 0] = (55 + shade * 35).astype(np.uint8)
    base_rgb[:, :, 1] = (60 + shade * 38).astype(np.uint8)
    base_rgb[:, :, 2] = (68 + shade * 35).astype(np.uint8)
    base_rgb[landuse == 1] = [95, 100, 108]
    base_rgb[landuse == 2] = [56, 108, 66]
    base_rgb[landuse == 3] = [38, 86, 128]
    base_rgb[mask_id > 0.5] = [132, 138, 146]
    ortho_img = Image.fromarray(base_rgb, mode="RGB").resize((ORTHO_SIZE, ORTHO_SIZE), Image.Resampling.BILINEAR)
    ortho_img.save(OUT_DIR / "ortho.webp", format="WEBP", quality=82)

    update_manifest(
        {
            "minElev": round(float(dem.min()), 3),
            "maxElev": round(float(dem.max()), 3),
            "buildingCount": bldg_id,
            "vertexCount": int(len(verts_all)),
            "indexCount": int(len(indices_all)),
            "dataSource": "synthetic",
            "hasOrtho": True,
            "sources": {
                "dem": "Synthetic Shibuya Bowl DEM",
                "buildings": "Synthetic Shibuya Skyline + Urban Fabric",
                "surface": "Synthetic Shibuya Hydrology & POIs",
                "ortho": "Synthetic Shibuya Aerial Basemap",
            },
        }
    )

    elapsed = time.perf_counter() - t0
    print(
        f"[generate_dev_fallback] Done in {elapsed:.2f}s | buildings={bldg_id:,}, "
        f"elev=[{dem.min():.2f}m, {dem.max():.2f}m]"
    )


if __name__ == "__main__":
    main()
