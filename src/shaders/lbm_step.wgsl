// Shibuya-4D WebGPU — 2.5D Urban Wind Field Solver (LBM D2Q9 + Smagorinsky LES)
//
// GPU resources:
//   - Grid: 1024x1024 (2.0 m/px, 1,048,576 cells), SoA D2Q9 distributions (36 MB x 2 = 72 MB)
//   - Output: windFieldTex (1024x1024 rgba16float: [ux_ms, uy_ms, speed_ms, curl_s1]) for zero-copy particle advection
//   - Dynamic solid obstacle mask: merges 2048^2 bldg_mask.rg32f (2x2 mapping) + editLayer.w
//     (new skyscrapers > +0.5m obstruct, demolished buildings < -0.5 clear) by roofElev > dem + z_slice
//   - Physics: Pull-scheme streaming + Half-way Bounce-Back + BGK + Smagorinsky LES subgrid eddy viscosity
//              + 360-deg Zou-He velocity inlet + Zero-Gradient non-reflecting outlet

struct LbmUniforms {
  lbmSize: u32,       // 1024
  srcGridSize: u32,   // 2048 (manifest.gridSize)
  stepCount: u32,
  _pad0: u32,
  inletUx: f32,       // lattice inlet velocity x (+East)
  inletUy: f32,       // lattice inlet velocity y (+South, matches +Z ENU)
  tau0: f32,          // base BGK relaxation time (~0.518)
  smagCs: f32,        // Smagorinsky LES constant Cs (~0.18)
  sliceHeightM: f32,  // z_slice in [2, 200] m AGL
  physScale: f32,     // U_phys / U_lb (m/s per lattice velocity unit)
  cellSizeM: f32,     // 2.0 m
  inletSpeedMs: f32,  // physical freestream wind speed (5..40 m/s)
  _reserved: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: LbmUniforms;

// Group 1 bindings for update_mask (0..3)
@group(1) @binding(0) var<storage, read> dem: array<f32>;
@group(1) @binding(1) var<storage, read> bldgMask: array<vec2<f32>>;
@group(1) @binding(2) var<storage, read> editLayer: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> solidMaskOut: array<u32>;

// Group 1 bindings for init_lbm / step_lbm / write_wind_field (4..7)
@group(1) @binding(4) var<storage, read> distIn: array<f32>;
@group(1) @binding(5) var<storage, read_write> distOut: array<f32>;
@group(1) @binding(6) var<storage, read> solidMask: array<u32>;
@group(1) @binding(7) var windFieldTex: texture_storage_2d<rgba16float, write>;

// D2Q9 lattice directions:
//   0:(0,0), 1:(+1,0), 2:(0,+1), 3:(-1,0), 4:(0,-1),
//   5:(+1,+1), 6:(-1,+1), 7:(-1,-1), 8:(+1,-1)
const CX = array<i32, 9>(0, 1, 0, -1, 0, 1, -1, -1, 1);
const CY = array<i32, 9>(0, 0, 1, 0, -1, 1, 1, -1, -1);
const OPP = array<u32, 9>(0u, 3u, 4u, 1u, 2u, 7u, 8u, 5u, 6u);
const W = array<f32, 9>(
  0.4444444444, // 4/9
  0.1111111111, // 1/9
  0.1111111111,
  0.1111111111,
  0.1111111111,
  0.0277777778, // 1/36
  0.0277777778,
  0.0277777778,
  0.0277777778,
);

fn feqSingle(q: u32, rho: f32, ux: f32, uy: f32) -> f32 {
  let eu = f32(CX[q]) * ux + f32(CY[q]) * uy;
  let u2 = ux * ux + uy * uy;
  return W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2);
}

fn readDist(q: u32, ix: u32, iz: u32, n: u32, nCells: u32) -> f32 {
  return distIn[q * nCells + iz * n + ix];
}

fn writeDist(q: u32, idx: u32, nCells: u32, val: f32) {
  distOut[q * nCells + idx] = val;
}

// ============================================================================
// Entry 1: Dynamic Obstacle Mask Baker (2048^2 -> 1024^2 2x2 mapping)
// Merges bldg_mask.rg32f + editLayer.w (new towers & demolished buildings)
// Rule: roofElev > dem + z_slice
// ============================================================================
@compute @workgroup_size(16, 16, 1)
fn update_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.lbmSize;
  if (gid.x >= n || gid.y >= n) {
    return;
  }

  let ix = gid.x;
  let iz = gid.y;
  let outIdx = iz * n + ix;

  // Keep a 3-cell open buffer along domain perimeter so 360-deg Zou-He inlet & outlet never collide with solids
  if (ix < 3u || ix >= n - 3u || iz < 3u || iz >= n - 3u) {
    solidMaskOut[outIdx] = 0u;
    return;
  }

  let srcN = params.srcGridSize;
  let ratio = max(1u, srcN / n);
  let baseX = ix * ratio;
  let baseZ = iz * ratio;
  let zSlice = params.sliceHeightM;

  var solidHits = 0u;
  var totalSamples = 0u;

  for (var dz = 0u; dz < ratio; dz = dz + 1u) {
    let sz = min(baseZ + dz, srcN - 1u);
    let rowOff = sz * srcN;
    for (var dx = 0u; dx < ratio; dx = dx + 1u) {
      let sx = min(baseX + dx, srcN - 1u);
      let sIdx = rowOff + sx;

      let groundY = dem[sIdx];
      let maskVal = bldgMask[sIdx];
      let bldgRoof = maskVal.x;
      let bldgId = maskVal.y;
      let deltaBldgH = editLayer[sIdx].w;

      var effRoof = groundY;
      if (deltaBldgH > 0.5) {
        // Newly constructed skyscraper via What-If editor (supports building on empty lot or replacing)
        let newTowerRoof = groundY + deltaBldgH;
        effRoof = select(newTowerRoof, max(bldgRoof, newTowerRoof), bldgId > 0.5);
      } else if (deltaBldgH < -0.5) {
        // Demolished PLATEAU building -> open air corridor
        effRoof = groundY;
      } else if (bldgId > 0.5) {
        // Intact PLATEAU LoD2 building
        effRoof = bldgRoof;
      }

      if (effRoof > groundY + zSlice) {
        solidHits = solidHits + 1u;
      }
      totalSamples = totalSamples + 1u;
    }
  }

  // Majority threshold (>= 2 of 4 sub-cells at 2048^2 -> 1024^2) keeps 4m narrow Shibuya alleys open
  // while faithfully preserving all building footprints and newly constructed skyscrapers.
  let threshold = select(1u, 2u, totalSamples >= 4u);
  solidMaskOut[outIdx] = select(0u, 1u, solidHits >= threshold);
}

// ============================================================================
// Entry 2: Initialize D2Q9 Distribution Field to Equilibrium
// ============================================================================
@compute @workgroup_size(16, 16, 1)
fn init_lbm(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.lbmSize;
  if (gid.x >= n || gid.y >= n) {
    return;
  }

  let idx = gid.y * n + gid.x;
  let nCells = n * n;
  let isSolid = solidMask[idx] != 0u;

  let ux = select(params.inletUx, 0.0, isSolid);
  let uy = select(params.inletUy, 0.0, isSolid);

  for (var q = 0u; q < 9u; q = q + 1u) {
    writeDist(q, idx, nCells, feqSingle(q, 1.0, ux, uy));
  }
}

// ============================================================================
// Entry 3: LBM D2Q9 Pull-Stream + Half-way Bounce-Back + Smagorinsky LES BGK
//          + 360-deg Zou-He Inlet + Zero-Gradient Non-Reflecting Outlet
// ============================================================================
@compute @workgroup_size(16, 16, 1)
fn step_lbm(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.lbmSize;
  if (gid.x >= n || gid.y >= n) {
    return;
  }

  let ix = gid.x;
  let iz = gid.y;
  let idx = iz * n + ix;
  let nCells = n * n;

  // 1. Solid obstacle cells hold quiescent equilibrium f_eq(1.0, 0, 0).
  //    If a building is later demolished or z_slice rises above its roof,
  //    the newly exposed fluid cell immediately starts from valid finite equilibrium (zero NaN/shock).
  if (solidMask[idx] != 0u) {
    for (var q = 0u; q < 9u; q = q + 1u) {
      writeDist(q, idx, nCells, W[q]);
    }
    return;
  }

  let inUx = params.inletUx;
  let inUy = params.inletUy;
  let onWest = ix == 0u;
  let onEast = ix == n - 1u;
  let onNorth = iz == 0u;
  let onSouth = iz == n - 1u;

  // 2. Domain Perimeter Boundaries (Corners, 360-deg Zou-He Inlets, Zero-Gradient Outlets)
  if (onWest || onEast || onNorth || onSouth) {
    let isCorner = (onWest || onEast) && (onNorth || onSouth);
    if (isCorner) {
      for (var q = 0u; q < 9u; q = q + 1u) {
        writeDist(q, idx, nCells, feqSingle(q, 1.0, inUx, inUy));
      }
      return;
    }

    var f: array<f32, 9>;
    var isInlet = false;

    if (onWest) {
      if (inUx > 1e-4) {
        isInlet = true;
        f[0] = readDist(0u, 0u, iz, n, nCells);
        f[2] = readDist(2u, 0u, iz - 1u, n, nCells);
        f[4] = readDist(4u, 0u, iz + 1u, n, nCells);
        f[3] = readDist(3u, 1u, iz, n, nCells);
        f[6] = readDist(6u, 1u, iz - 1u, n, nCells);
        f[7] = readDist(7u, 1u, iz + 1u, n, nCells);
        var rhoW = (f[0] + f[2] + f[4] + 2.0 * (f[3] + f[6] + f[7])) / (1.0 - inUx);
        rhoW = clamp(rhoW, 0.85, 1.15);
        f[1] = f[3] + (2.0 / 3.0) * rhoW * inUx;
        f[5] = f[7] - 0.5 * (f[2] - f[4]) + (1.0 / 6.0) * rhoW * inUx + 0.5 * rhoW * inUy;
        f[8] = f[6] + 0.5 * (f[2] - f[4]) + (1.0 / 6.0) * rhoW * inUx - 0.5 * rhoW * inUy;
      } else {
        // Zero-gradient outlet copy from interior neighbor (1, iz)
        for (var q = 0u; q < 9u; q = q + 1u) {
          f[q] = readDist(q, 1u, iz, n, nCells);
        }
      }
    } else if (onEast) {
      if (inUx < -1e-4) {
        isInlet = true;
        f[0] = readDist(0u, n - 1u, iz, n, nCells);
        f[2] = readDist(2u, n - 1u, iz - 1u, n, nCells);
        f[4] = readDist(4u, n - 1u, iz + 1u, n, nCells);
        f[1] = readDist(1u, n - 2u, iz, n, nCells);
        f[5] = readDist(5u, n - 2u, iz - 1u, n, nCells);
        f[8] = readDist(8u, n - 2u, iz + 1u, n, nCells);
        var rhoE = (f[0] + f[2] + f[4] + 2.0 * (f[1] + f[5] + f[8])) / (1.0 + inUx);
        rhoE = clamp(rhoE, 0.85, 1.15);
        f[3] = f[1] - (2.0 / 3.0) * rhoE * inUx;
        f[6] = f[8] - 0.5 * (f[2] - f[4]) - (1.0 / 6.0) * rhoE * inUx + 0.5 * rhoE * inUy;
        f[7] = f[5] + 0.5 * (f[2] - f[4]) - (1.0 / 6.0) * rhoE * inUx - 0.5 * rhoE * inUy;
      } else {
        for (var q = 0u; q < 9u; q = q + 1u) {
          f[q] = readDist(q, n - 2u, iz, n, nCells);
        }
      }
    } else if (onNorth) {
      if (inUy > 1e-4) {
        isInlet = true;
        f[0] = readDist(0u, ix, 0u, n, nCells);
        f[1] = readDist(1u, ix - 1u, 0u, n, nCells);
        f[3] = readDist(3u, ix + 1u, 0u, n, nCells);
        f[4] = readDist(4u, ix, 1u, n, nCells);
        f[7] = readDist(7u, ix + 1u, 1u, n, nCells);
        f[8] = readDist(8u, ix - 1u, 1u, n, nCells);
        var rhoN = (f[0] + f[1] + f[3] + 2.0 * (f[4] + f[7] + f[8])) / (1.0 - inUy);
        rhoN = clamp(rhoN, 0.85, 1.15);
        f[2] = f[4] + (2.0 / 3.0) * rhoN * inUy;
        f[5] = f[7] - 0.5 * (f[1] - f[3]) + (1.0 / 6.0) * rhoN * inUy + 0.5 * rhoN * inUx;
        f[6] = f[8] + 0.5 * (f[1] - f[3]) + (1.0 / 6.0) * rhoN * inUy - 0.5 * rhoN * inUx;
      } else {
        for (var q = 0u; q < 9u; q = q + 1u) {
          f[q] = readDist(q, ix, 1u, n, nCells);
        }
      }
    } else {
      // onSouth
      if (inUy < -1e-4) {
        isInlet = true;
        f[0] = readDist(0u, ix, n - 1u, n, nCells);
        f[1] = readDist(1u, ix - 1u, n - 1u, n, nCells);
        f[3] = readDist(3u, ix + 1u, n - 1u, n, nCells);
        f[2] = readDist(2u, ix, n - 2u, n, nCells);
        f[5] = readDist(5u, ix - 1u, n - 2u, n, nCells);
        f[6] = readDist(6u, ix + 1u, n - 2u, n, nCells);
        var rhoS = (f[0] + f[1] + f[3] + 2.0 * (f[2] + f[5] + f[6])) / (1.0 + inUy);
        rhoS = clamp(rhoS, 0.85, 1.15);
        f[4] = f[2] - (2.0 / 3.0) * rhoS * inUy;
        f[7] = f[5] + 0.5 * (f[1] - f[3]) - (1.0 / 6.0) * rhoS * inUy - 0.5 * rhoS * inUx;
        f[8] = f[6] - 0.5 * (f[1] - f[3]) - (1.0 / 6.0) * rhoS * inUy + 0.5 * rhoS * inUx;
      } else {
        for (var q = 0u; q < 9u; q = q + 1u) {
          f[q] = readDist(q, ix, n - 2u, n, nCells);
        }
      }
    }

    if (isInlet) {
      // Post-Zou-He gentle collision preserving exact (rho, inletU)
      var rhoB = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
      if (!(rhoB > 0.7 && rhoB < 1.3)) {
        rhoB = 1.0;
        for (var q = 0u; q < 9u; q = q + 1u) {
          writeDist(q, idx, nCells, feqSingle(q, 1.0, inUx, inUy));
        }
        return;
      }
      let omegaIn = 1.0 / max(params.tau0, 0.58);
      for (var q = 0u; q < 9u; q = q + 1u) {
        let eq = feqSingle(q, rhoB, inUx, inUy);
        writeDist(q, idx, nCells, max(0.0, f[q] - omegaIn * (f[q] - eq)));
      }
    } else {
      // Zero-gradient outlet with gentle 6% non-reflecting pressure anchor toward rho0 = 1.0
      var rhoO = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
      if (!(rhoO > 0.7 && rhoO < 1.3)) {
        for (var q = 0u; q < 9u; q = q + 1u) {
          writeDist(q, idx, nCells, feqSingle(q, 1.0, inUx, inUy));
        }
        return;
      }
      var uxO = ((f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7])) / rhoO;
      var uyO = ((f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8])) / rhoO;
      let spdO = sqrt(uxO * uxO + uyO * uyO);
      if (spdO > 0.28) {
        let sc = 0.28 / spdO;
        uxO *= sc;
        uyO *= sc;
      }
      for (var q = 0u; q < 9u; q = q + 1u) {
        let eqAnchor = feqSingle(q, 1.0, uxO, uyO);
        writeDist(q, idx, nCells, max(0.0, mix(f[q], eqAnchor, 0.06)));
      }
    }
    return;
  }

  // 3. Interior Fluid Cell: Pull-Scheme Streaming + Exact Half-way Bounce-Back
  var f: array<f32, 9>;
  f[0] = distIn[idx];

  let ixI = i32(ix);
  let izI = i32(iz);

  for (var q = 1u; q < 9u; q = q + 1u) {
    let sx = u32(ixI - CX[q]);
    let sz = u32(izI - CY[q]);
    let sIdx = sz * n + sx;

    if (solidMask[sIdx] != 0u) {
      // Half-way Bounce-Back: reflect outgoing post-collision population from opposite link
      f[q] = distIn[OPP[q] * nCells + idx];
    } else {
      f[q] = distIn[q * nCells + sIdx];
    }
  }

  // 4. Macroscopic Density & Velocity with NaN/Compressibility Firewall
  var rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
  if (!(rho > 0.65 && rho < 1.45)) {
    for (var q = 0u; q < 9u; q = q + 1u) {
      writeDist(q, idx, nCells, feqSingle(q, 1.0, inUx, inUy));
    }
    return;
  }

  var ux = ((f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7])) / rho;
  var uy = ((f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8])) / rho;

  // Hard Mach limiter (|u_lb| <= 0.30, Ma <= 0.52) guarantees 0 NaN even under 40 m/s typhoon + sudden tower drop
  let uMag = sqrt(ux * ux + uy * uy);
  if (!(uMag >= 0.0 && uMag < 10.0)) {
    ux = inUx;
    uy = inUy;
  } else if (uMag > 0.30) {
    let clampScale = 0.30 / uMag;
    ux *= clampScale;
    uy *= clampScale;
  }

  // 5. Equilibrium Distribution & Non-Equilibrium Stress Tensor Pi^(1)
  var feq: array<f32, 9>;
  let u2 = ux * ux + uy * uy;
  var qxx = 0.0;
  var qyy = 0.0;
  var qxy = 0.0;

  for (var q = 0u; q < 9u; q = q + 1u) {
    let cx = f32(CX[q]);
    let cy = f32(CY[q]);
    let eu = cx * ux + cy * uy;
    let eq = W[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * u2);
    feq[q] = eq;

    let fneq = f[q] - eq;
    qxx += cx * cx * fneq;
    qyy += cy * cy * fneq;
    qxy += cx * cy * fneq;
  }

  // 6. Smagorinsky LES Effective Relaxation Time tau_eff
  //    tau_eff = 0.5 * (tau0 + sqrt(tau0^2 + 18*sqrt(2) * Cs^2 * |Pi^(1)| / rho))
  let piNorm = sqrt(qxx * qxx + qyy * qyy + 2.0 * qxy * qxy);
  let cs2 = params.smagCs * params.smagCs;
  var tauEff = 0.5 * (params.tau0 + sqrt(params.tau0 * params.tau0 + 25.455844 * cs2 * piNorm / rho));

  // Subtle 10-cell outlet acoustic sponge prevents boundary pressure reflections
  var sponge = 0.0;
  if (inUx <= 1e-4 && ix < 10u) {
    let t = f32(10u - ix) / 10.0;
    sponge = max(sponge, t * t);
  }
  if (inUx >= -1e-4 && ix >= n - 10u) {
    let t = f32(ix - (n - 11u)) / 10.0;
    sponge = max(sponge, t * t);
  }
  if (inUy <= 1e-4 && iz < 10u) {
    let t = f32(10u - iz) / 10.0;
    sponge = max(sponge, t * t);
  }
  if (inUy >= -1e-4 && iz >= n - 10u) {
    let t = f32(iz - (n - 11u)) / 10.0;
    sponge = max(sponge, t * t);
  }
  tauEff = clamp(tauEff + sponge * 0.42, 0.515, 2.5);

  let omega = 1.0 / tauEff;

  // 7. BGK-LES Collision & Write Out
  for (var q = 0u; q < 9u; q = q + 1u) {
    let fNew = f[q] - omega * (f[q] - feq[q]);
    writeDist(q, idx, nCells, max(0.0, fNew));
  }
}

// ============================================================================
// Entry 4: Macroscopic Wind & 2D Vorticity Writer -> windFieldTex (rgba16float)
// Uses 18x18 workgroup shared tile for single-pass exact central-difference curl:
//   omega = du_y/dx - du_x/dy  [s^-1], stored as [ux_ms, uy_ms, speed_ms, curl_s1]
// ============================================================================
var<workgroup> tileVel: array<vec2<f32>, 324>; // 18 x 18

fn evalPhysicalVelocity(ix: u32, iz: u32, n: u32, nCells: u32) -> vec2<f32> {
  let idx = iz * n + ix;
  if (solidMask[idx] != 0u) {
    return vec2<f32>(0.0, 0.0);
  }
  let f0 = distIn[idx];
  let f1 = distIn[1u * nCells + idx];
  let f2 = distIn[2u * nCells + idx];
  let f3 = distIn[3u * nCells + idx];
  let f4 = distIn[4u * nCells + idx];
  let f5 = distIn[5u * nCells + idx];
  let f6 = distIn[6u * nCells + idx];
  let f7 = distIn[7u * nCells + idx];
  let f8 = distIn[8u * nCells + idx];

  let rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
  if (!(rho > 0.5 && rho < 1.8)) {
    return vec2<f32>(0.0, 0.0);
  }
  let uxLb = ((f1 + f5 + f8) - (f3 + f6 + f7)) / rho;
  let uyLb = ((f2 + f5 + f6) - (f4 + f7 + f8)) / rho;
  return vec2<f32>(uxLb * params.physScale, uyLb * params.physScale);
}

@compute @workgroup_size(16, 16, 1)
fn write_wind_field(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let n = params.lbmSize;
  let nCells = n * n;
  let gx = min(gid.x, n - 1u);
  let gz = min(gid.y, n - 1u);

  let lx = lid.x + 1u;
  let ly = lid.y + 1u;
  let centerVel = evalPhysicalVelocity(gx, gz, n, nCells);
  tileVel[ly * 18u + lx] = centerVel;

  // Populate 1-cell cardinal halo in shared memory
  if (lid.x == 0u) {
    let hx = select(gx - 1u, 0u, gx == 0u);
    tileVel[ly * 18u + 0u] = evalPhysicalVelocity(hx, gz, n, nCells);
  }
  if (lid.x == 15u) {
    let hx = min(gx + 1u, n - 1u);
    tileVel[ly * 18u + 17u] = evalPhysicalVelocity(hx, gz, n, nCells);
  }
  if (lid.y == 0u) {
    let hz = select(gz - 1u, 0u, gz == 0u);
    tileVel[0u * 18u + lx] = evalPhysicalVelocity(gx, hz, n, nCells);
  }
  if (lid.y == 15u) {
    let hz = min(gz + 1u, n - 1u);
    tileVel[17u * 18u + lx] = evalPhysicalVelocity(gx, hz, n, nCells);
  }

  workgroupBarrier();

  if (gid.x >= n || gid.y >= n) {
    return;
  }

  let idx = gz * n + gx;
  if (solidMask[idx] != 0u) {
    textureStore(windFieldTex, vec2<i32>(i32(gx), i32(gz)), vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let vL = tileVel[ly * 18u + (lx - 1u)];
  let vR = tileVel[ly * 18u + (lx + 1u)];
  let vU = tileVel[(ly - 1u) * 18u + lx];
  let vD = tileVel[(ly + 1u) * 18u + lx];

  let invTwoDx = 1.0 / (2.0 * params.cellSizeM);
  let duyDx = (vR.y - vL.y) * invTwoDx;
  let duxDy = (vD.x - vU.x) * invTwoDx;
  let curl = clamp(duyDx - duxDy, -25.0, 25.0);

  let speed = length(centerVel);
  textureStore(
    windFieldTex,
    vec2<i32>(i32(gx), i32(gz)),
    vec4<f32>(centerVel.x, centerVel.y, speed, curl),
  );
}
