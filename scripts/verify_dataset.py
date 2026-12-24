"""
Dataset Integrity Checker for Shibuya-4D WebGPU.
Supports both standard (1024^2, 2.0m/px, 2048^2 ortho) and Ultra (2048^2, 1.0m/px, 4096^2 ortho).
Verifies every binary byte length, numeric sanity, mesh index validity,
elevation plausibility, and metadata schema defined in TECHNICAL_SPEC.md Chapter 2.1.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys

import numpy as np
from PIL import Image

from common_geo import (
    BUILDINGS_MAGIC,
    HALF_WORLD,
    ORIGIN_LAT,
    ORIGIN_LON,
    OUT_DIR,
    WORLD_SIZE,
)


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.warnings: list[str] = []

    def check(self, cond: bool, name: str, detail: str = "") -> None:
        if cond:
            self.passed += 1
            print(f"  [PASS] {name}" + (f" — {detail}" if detail else ""))
        else:
            self.failed += 1
            print(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"  [WARN] {msg}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Shibuya-4D offline dataset contracts")
    parser.add_argument("--grid", type=int, default=None, choices=[1024, 2048], help="Enforce expected gridSize")
    parser.add_argument("--ortho", type=int, default=None, choices=[2048, 4096], help="Enforce expected ortho size")
    args = parser.parse_args()

    v = Verifier()
    print("=" * 72)
    print("Shibuya-4D Dataset Verification | Dir: public/data/shibuya/")
    print("=" * 72)

    required_files = [
        "manifest.json",
        "dem.f32",
        "bldg_mask.rg32f",
        "surface_params.rgba8",
        "buildings.bin",
        "bldg_meta.json",
        "pois.json",
        "ortho.webp",
    ]

    total_bytes = 0
    print("\n1. File Presence & Size Audit")
    for fname in required_files:
        p = OUT_DIR / fname
        exists = p.exists()
        sz = p.stat().st_size if exists else 0
        total_bytes += sz
        v.check(exists and sz > 0, f"File {fname}", f"{sz:,} bytes ({sz / (1024 * 1024):.2f} MB)")

    if v.failed > 0:
        print("\nAborting detailed checks due to missing required files.")
        return 1

    # 2. manifest.json
    print("\n2. manifest.json Contract Audit")
    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    grid_size = int(manifest.get("gridSize", 0))
    expected_grid = args.grid if args.grid is not None else grid_size
    expected_cell = WORLD_SIZE / float(expected_grid) if expected_grid > 0 else 0.0
    expected_ortho = args.ortho if args.ortho is not None else (4096 if expected_grid >= 2048 else 2048)

    v.check(
        grid_size in (1024, 2048) and grid_size == expected_grid,
        f"manifest.gridSize == {expected_grid}",
        str(grid_size),
    )
    v.check(manifest.get("worldSize") == int(WORLD_SIZE), "manifest.worldSize == 2048", str(manifest.get("worldSize")))
    v.check(
        abs(float(manifest.get("cellSize", 0)) - expected_cell) < 1e-6,
        f"manifest.cellSize == {expected_cell:.1f}",
        str(manifest.get("cellSize")),
    )
    orig = manifest.get("originLatLon", [0, 0])
    v.check(
        len(orig) == 2 and abs(orig[0] - ORIGIN_LAT) < 1e-5 and abs(orig[1] - ORIGIN_LON) < 1e-5,
        "manifest.originLatLon",
        str(orig),
    )
    v.check(
        manifest.get("dataSource") in ("real", "synthetic"),
        "manifest.dataSource valid",
        str(manifest.get("dataSource")),
    )
    bldg_count = int(manifest.get("buildingCount", 0))
    v.check(bldg_count > 100, "manifest.buildingCount > 100", f"{bldg_count:,}")

    expected_dem_bytes = grid_size * grid_size * 4
    expected_mask_bytes = grid_size * grid_size * 2 * 4
    expected_surf_bytes = grid_size * grid_size * 4

    # 3. dem.f32
    print("\n3. dem.f32 Audit")
    dem_path = OUT_DIR / "dem.f32"
    v.check(
        dem_path.stat().st_size == expected_dem_bytes,
        f"dem.f32 exact byte length ({expected_dem_bytes:,} B)",
        f"{dem_path.stat().st_size:,}",
    )
    dem = np.fromfile(dem_path, dtype="<f4").reshape((grid_size, grid_size))
    v.check(bool(np.all(np.isfinite(dem))), "dem.f32 finite (no NaN/Inf)")
    min_e, max_e = float(dem.min()), float(dem.max())
    center_e = float(dem[grid_size // 2, grid_size // 2])
    edge_mean = float(np.mean([dem[0, :].mean(), dem[-1, :].mean(), dem[:, 0].mean(), dem[:, -1].mean()]))
    v.check(
        5.0 <= min_e <= 22.0 and 30.0 <= max_e <= 55.0 and (max_e - min_e) >= 15.0,
        "dem.f32 Shibuya elevation range",
        f"min={min_e:.2f}m, max={max_e:.2f}m, relief={max_e - min_e:.2f}m",
    )
    v.check(
        center_e < edge_mean,
        "dem.f32 Shibuya valley bowl shape (center < rim)",
        f"center={center_e:.2f}m < rim_avg={edge_mean:.2f}m",
    )

    # 4. bldg_mask.rg32f
    print("\n4. bldg_mask.rg32f Audit")
    mask_path = OUT_DIR / "bldg_mask.rg32f"
    v.check(
        mask_path.stat().st_size == expected_mask_bytes,
        f"bldg_mask.rg32f exact byte length ({expected_mask_bytes:,} B)",
        f"{mask_path.stat().st_size:,}",
    )
    bmask = np.fromfile(mask_path, dtype="<f4").reshape((grid_size, grid_size, 2))
    v.check(bool(np.all(np.isfinite(bmask))), "bldg_mask.rg32f finite (no NaN/Inf)")
    roof = bmask[:, :, 0]
    bid = bmask[:, :, 1]
    occ = bid > 0.5
    cov_pct = float(occ.mean() * 100.0)
    v.check(5.0 <= cov_pct <= 70.0, "bldg_mask coverage ratio", f"{cov_pct:.2f}% ({int(occ.sum()):,} cells)")
    v.check(
        float(bid.min()) >= 0.0 and float(bid.max()) <= bldg_count + 0.01,
        "bldg_mask buildingId range",
        f"[0, {int(bid.max())}] vs buildingCount={bldg_count}",
    )
    v.check(
        bool(np.all(roof[occ] >= dem[occ] - 0.5)),
        "bldg_mask roofElev >= DEM on occupied cells",
        f"min(roof-dem)={float((roof[occ] - dem[occ]).min()):.2f}m, maxRoof={float(roof[occ].max()):.2f}m",
    )
    non_occ_zero = bool(np.all(roof[~occ] == 0.0) and np.all(bid[~occ] == 0.0))
    v.check(non_occ_zero, "bldg_mask non-building cells are [0.0, 0.0]")

    # 5. surface_params.rgba8
    print("\n5. surface_params.rgba8 Audit")
    surf_path = OUT_DIR / "surface_params.rgba8"
    v.check(
        surf_path.stat().st_size == expected_surf_bytes,
        f"surface_params.rgba8 exact byte length ({expected_surf_bytes:,} B)",
        f"{surf_path.stat().st_size:,}",
    )
    surf = np.fromfile(surf_path, dtype=np.uint8).reshape((grid_size, grid_size, 4))
    n_vals = 0.01 + (surf[:, :, 0].astype(np.float32) / 255.0) * 0.09
    i_vals = (surf[:, :, 1].astype(np.float32) / 255.0) * 80.0
    d_vals = (surf[:, :, 2].astype(np.float32) / 255.0) * 150.0
    lu = surf[:, :, 3]
    v.check(int(lu.max()) <= 3, "landuse enum in {0,1,2,3}", f"unique={np.unique(lu).tolist()}")
    v.check(
        float(n_vals.min()) >= 0.01 and float(n_vals.max()) <= 0.1001,
        "Manning n in [0.01, 0.10]",
        f"[{n_vals.min():.4f}, {n_vals.max():.4f}]",
    )
    road_pct = float((lu == 1).mean() * 100.0)
    park_pct = float((lu == 2).mean() * 100.0)
    river_pct = float((lu == 3).mean() * 100.0)
    v.check(
        road_pct > 1.0 and park_pct > 0.2 and river_pct > 0.05,
        "surface landuse mix non-trivial",
        f"road={road_pct:.1f}%, park={park_pct:.1f}%, river={river_pct:.2f}%, I_max={i_vals.max():.1f}, D_max={d_vals.max():.1f}",
    )

    # 6. buildings.bin
    print("\n6. buildings.bin Contract Audit")
    bin_path = OUT_DIR / "buildings.bin"
    raw_bin = bin_path.read_bytes()
    magic, v_cnt, i_cnt, reserved = struct.unpack_from("<4I", raw_bin, 0)
    v.check(magic == BUILDINGS_MAGIC, "buildings.bin magic == 0x53484231", hex(magic))
    expected_bin_len = 16 + v_cnt * 32 + i_cnt * 4
    v.check(
        len(raw_bin) == expected_bin_len,
        "buildings.bin exact byte layout (16 + V*32 + I*4)",
        f"{len(raw_bin):,} bytes (V={v_cnt:,}, I={i_cnt:,}, tris={i_cnt // 3:,})",
    )
    v.check(i_cnt > 0 and i_cnt % 3 == 0, "indexCount divisible by 3")

    verts = np.frombuffer(raw_bin, dtype="<f4", count=v_cnt * 8, offset=16).reshape((v_cnt, 8))
    indices = np.frombuffer(raw_bin, dtype="<u4", count=i_cnt, offset=16 + v_cnt * 32)

    v.check(bool(np.all(np.isfinite(verts))), "buildings.bin vertices finite (no NaN/Inf)")
    v.check(int(indices.max()) < v_cnt, "buildings.bin all indices < vertexCount", f"maxIdx={int(indices.max()):,}")

    n_lens = np.linalg.norm(verts[:, 3:6], axis=1)
    v.check(
        float(n_lens.min()) > 0.95 and float(n_lens.max()) < 1.05,
        "buildings.bin normals unit-length",
        f"[{n_lens.min():.4f}, {n_lens.max():.4f}]",
    )
    rel_h = verts[:, 7]
    v.check(
        float(rel_h.min()) >= -1e-4 and float(rel_h.max()) <= 1.0001,
        "buildings.bin relHeight01 in [0, 1]",
        f"[{rel_h.min():.4f}, {rel_h.max():.4f}]",
    )
    v_bids = verts[:, 6]
    v.check(
        float(v_bids.min()) >= 1.0 and float(v_bids.max()) <= bldg_count + 0.01,
        "buildings.bin bldgId in [1, buildingCount]",
        f"[{int(v_bids.min())}, {int(v_bids.max())}]",
    )

    # 7. bldg_meta.json
    print("\n7. bldg_meta.json Audit")
    bldg_meta = json.loads((OUT_DIR / "bldg_meta.json").read_text(encoding="utf-8"))
    v.check(len(bldg_meta) == bldg_count, "bldg_meta.length == buildingCount", f"{len(bldg_meta):,}")
    seq_ok = all(m.get("id") == idx + 1 for idx, m in enumerate(bldg_meta))
    v.check(seq_ok, "bldg_meta[i].id == i + 1")
    max_bldg_h = max(float(m.get("height", 0)) for m in bldg_meta)
    v.check(max_bldg_h > 80.0, "Shibuya skyline height realistic (>80m)", f"tallest={max_bldg_h:.1f}m")

    # 8. pois.json
    print("\n8. pois.json Audit")
    pois = json.loads((OUT_DIR / "pois.json").read_text(encoding="utf-8"))
    valid_cats = {"station", "hospital", "substation", "landmark"}
    v.check(len(pois) >= 8, "pois count >= 8", f"{len(pois)} POIs")
    pois_ok = all(
        p.get("category") in valid_cats
        and abs(float(p["x"])) <= HALF_WORLD
        and abs(float(p["z"])) <= HALF_WORLD
        for p in pois
    )
    v.check(pois_ok, "all POIs valid categories & inside [-1024, +1024]")

    # 9. ortho.webp
    print("\n9. ortho.webp Audit")
    ortho_img = Image.open(OUT_DIR / "ortho.webp")
    v.check(
        ortho_img.size == (expected_ortho, expected_ortho),
        f"ortho.webp dimensions == {expected_ortho}x{expected_ortho}",
        f"{ortho_img.size[0]}x{ortho_img.size[1]}, mode={ortho_img.mode}",
    )

    # 10. hazard_truth.f32
    truth_path = OUT_DIR / "hazard_truth.f32"
    if manifest.get("hasHazardTruth") or truth_path.exists():
        print("\n10. hazard_truth.f32 Audit (PLATEAU Official Truth)")
        expected_truth_bytes = grid_size * grid_size * 4
        exists_t = truth_path.exists()
        sz_t = truth_path.stat().st_size if exists_t else 0
        total_bytes += sz_t
        v.check(
            exists_t and sz_t == expected_truth_bytes,
            f"hazard_truth.f32 exact byte length ({expected_truth_bytes:,} B)",
            f"{sz_t:,}",
        )
        if exists_t and sz_t == expected_truth_bytes:
            truth = np.fromfile(truth_path, dtype="<f4").reshape((grid_size, grid_size))
            v.check(bool(np.all(np.isfinite(truth))), "hazard_truth.f32 finite (no NaN/Inf)")
            wet_ratio = float((truth >= 0.05).mean() * 100.0)
            max_t = float(truth.max())
            v.check(
                wet_ratio >= 5.0 and 0.5 <= max_t <= 25.0,
                "hazard_truth.f32 plausible inundation range",
                f"wet={wet_ratio:.2f}%, max={max_t:.2f}m",
            )

    # Summary
    print("\n" + "=" * 72)
    print(
        f"SUMMARY: {v.passed} PASSED, {v.failed} FAILED | "
        f"Grid: {grid_size}x{grid_size} ({expected_cell:.1f}m/px) | Ortho: {expected_ortho}x{expected_ortho} | "
        f"Total Asset Size: {total_bytes / (1024 * 1024):.2f} MB | "
        f"Source: {manifest.get('dataSource')} | Buildings: {bldg_count:,}"
    )
    print("=" * 72)
    return 0 if v.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
